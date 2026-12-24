"""
FastAPI service: ingestion + human review over HTTP.

    uv run email-orchestrator serve          # then open http://localhost:8000
    (or) uv run uvicorn email_orchestrator.api:app --reload

Endpoints
    POST /emails                 ingest one email or a list (202; processed in background)
    POST /emails?wait=true       ...or process inline and return the result
    POST /emails/demo            ingest the bundled dummy emails
    GET  /emails                 recent emails and their status
    GET  /emails/{id}            status, ticket, draft and full audit trail
    GET  /reviews                drafts paused at human_review (LangGraph interrupts)
    GET  /reviews/{id}           one pending review
    POST /reviews/{id}           approve / edit / reject -> resumes the graph
    GET  /                       review UI (static HTML calling the endpoints above)
    GET  /health

How the pause works: human_review calls `interrupt()`. LangGraph saves the
whole state in the SQLite checkpointer (checkpoints.db) under
thread_id = message_id and returns. GET /reviews reads that saved state;
POST /reviews/{id} calls `graph.invoke(Command(resume=...))` on the same
thread_id. Because the checkpoint is on disk, pending reviews survive a restart.
"""

import json
import sqlite3
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel

from .config import DATA_DIR, PACKAGE_DIR, get_settings
from .graph import build_graph
from .models import Email, ReviewDecision
from .store import get_store


class IngestResponse(BaseModel):
    accepted: list[str]
    duplicates: list[str]
    results: dict[str, dict] | None = None  # only with ?wait=true


@asynccontextmanager
async def lifespan(app: FastAPI):
    conn = sqlite3.connect(get_settings().checkpoint_db_path, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    app.state.graph = build_graph(saver)
    app.state.in_flight: set[str] = set()
    app.state.locks: dict[str, threading.Lock] = {}
    yield
    conn.close()


app = FastAPI(title="Insurance Email Orchestrator", version="0.2.0", lifespan=lifespan)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _cfg(message_id: str) -> dict:
    return {"configurable": {"thread_id": message_id}}


def _lock(message_id: str) -> threading.Lock:
    return app.state.locks.setdefault(message_id, threading.Lock())


def _summary(message_id: str, state: dict | None = None) -> dict:
    """Small, UI-friendly view of where an email is."""
    graph = app.state.graph
    state = state if state is not None else graph.get_state(_cfg(message_id)).values
    row = get_store().email_row(message_id) or {}
    return {
        "message_id": message_id,
        "status": state.get("status") or row.get("status") or
                  ("queued" if message_id in app.state.in_flight else "unknown"),
        "intent": state.get("intent"),
        "confidence": state.get("confidence"),
        "tool_call": state.get("tool_call"),
        "ticket": get_store().ticket_for(message_id),
        "draft": state.get("draft"),
    }


def _run_new_email(email: Email) -> dict:
    with _lock(email.message_id):
        try:
            app.state.graph.invoke({"email": email.model_dump()}, _cfg(email.message_id))
        finally:
            app.state.in_flight.discard(email.message_id)
    return _summary(email.message_id)


def _pending_payload(message_id: str) -> dict | None:
    snap = app.state.graph.get_state(_cfg(message_id))
    return snap.interrupts[0].value if snap.interrupts else None


# ---------------------------------------------------------------------------
# ingestion
# ---------------------------------------------------------------------------
@app.post("/emails", response_model=IngestResponse, status_code=202)
def ingest_emails(
    emails: Email | list[Email],
    background: BackgroundTasks,
    wait: bool = Query(False, description="process inline and return results"),
):
    emails = emails if isinstance(emails, list) else [emails]
    accepted, duplicates, results = [], [], {}
    for email in emails:
        # Same message_id = transport-level duplicate: reject before touching the graph.
        # (Same *content* with a new id is caught inside the graph by dedup_and_context.)
        if get_store().email_row(email.message_id) or email.message_id in app.state.in_flight:
            duplicates.append(email.message_id)
            continue
        app.state.in_flight.add(email.message_id)
        accepted.append(email.message_id)
        if wait:
            results[email.message_id] = _run_new_email(email)
        else:
            background.add_task(_run_new_email, email)
    return IngestResponse(accepted=accepted, duplicates=duplicates, results=results if wait else None)


@app.post("/emails/demo", response_model=IngestResponse, status_code=202)
def ingest_demo(background: BackgroundTasks, wait: bool = False):
    raw = json.loads((DATA_DIR / "dummy_emails.json").read_text())
    return ingest_emails([Email.model_validate(e) for e in raw], background, wait)


@app.get("/emails")
def list_emails(limit: int = 50):
    rows = get_store()._read(
        "SELECT message_id, sender, subject, intent, status, received_at FROM emails"
        " ORDER BY received_at DESC LIMIT ?", (limit,))
    listed = [dict(r) for r in rows]
    queued = [{"message_id": m, "status": "queued"} for m in app.state.in_flight
              if m not in {r["message_id"] for r in listed}]
    return queued + listed


@app.get("/emails/{message_id}")
def get_email(message_id: str):
    if not get_store().email_row(message_id) and message_id not in app.state.in_flight:
        raise HTTPException(404, "unknown message_id")
    return {**_summary(message_id), "audit_trail": get_store().audit_trail(message_id)}


# ---------------------------------------------------------------------------
# human review
# ---------------------------------------------------------------------------
@app.get("/reviews")
def list_reviews():
    out = []
    for mid in get_store().ids_with_status("awaiting_review"):
        payload = _pending_payload(mid)
        if payload:
            out.append(payload)
    return out


@app.get("/reviews/{message_id}")
def get_review(message_id: str):
    payload = _pending_payload(message_id)
    if not payload:
        raise HTTPException(404, "no pending review for this email")
    return payload


@app.post("/reviews/{message_id}")
def submit_review(message_id: str, decision: ReviewDecision):
    lock = _lock(message_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "this email is being processed right now")
    try:
        if not _pending_payload(message_id):
            raise HTTPException(404, "no pending review for this email")
        state = app.state.graph.invoke(Command(resume=decision.model_dump()), _cfg(message_id))
    finally:
        lock.release()
    # After an "edit" the graph redrafts and pauses again -> return the new draft.
    return {**_summary(message_id, state), "next_review": _pending_payload(message_id)}


# ---------------------------------------------------------------------------
# UI + health
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def ui():
    return (PACKAGE_DIR / "static" / "review.html").read_text()


@app.get("/health")
def health():
    s = get_settings()
    llm = "mock (no model)" if s.llm_provider == "mock" else f"{s.llm_provider}:{s.llm_model}"
    return {"ok": True, "llm": llm, "threshold": s.confidence_threshold}
