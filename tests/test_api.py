"""HTTP flow: ingest -> pending review -> edit -> approve / reject, with a restart in between."""

import json

import pytest
from fastapi.testclient import TestClient

from email_orchestrator.config import DATA_DIR

EMAILS = {e["message_id"]: e for e in json.loads((DATA_DIR / "dummy_emails.json").read_text())}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(tmp_path / "ckpt.db"))
    from email_orchestrator.api import app
    with TestClient(app) as c:
        yield c


def _clean(e):
    return {k: v for k, v in e.items() if not k.startswith("_")}


def test_ingest_review_edit_approve(client):
    r = client.post("/emails?wait=true", json=_clean(EMAILS["msg-001"]))
    assert r.status_code == 202
    assert r.json()["results"]["msg-001"]["status"] == "awaiting_review"

    reviews = client.get("/reviews").json()
    assert [p["message_id"] for p in reviews] == ["msg-001"]
    assert reviews[0]["intent"] == "HEALTH_CLAIM_STATUS"

    r = client.post("/reviews/msg-001", json={"action": "edit", "feedback": "be shorter"}).json()
    assert r["next_review"]["revision"] == 1           # redrafted, paused again

    r = client.post("/reviews/msg-001", json={"action": "approve", "edited_body": "Final text by human"}).json()
    assert r["status"] == "sent" and r["next_review"] is None
    assert r["draft"]["body"] == "Final text by human"
    assert client.get("/reviews").json() == []

    trail = [s["node"] for s in client.get("/emails/msg-001").json()["audit_trail"]]
    assert trail[-1] == "send_email" and trail.count("human_review") == 2


def test_non_review_paths_and_duplicates(client):
    batch = [_clean(EMAILS[i]) for i in ("msg-004", "msg-006")]
    res = client.post("/emails?wait=true", json=batch).json()["results"]
    assert res["msg-004"]["status"] == "escalated" and res["msg-004"]["ticket"]["queue"] == "tier2-escalations"
    assert res["msg-006"]["status"] == "human_ticket"
    again = client.post("/emails?wait=true", json=_clean(EMAILS["msg-004"])).json()
    assert again["duplicates"] == ["msg-004"]


def test_reject_and_unknown(client):
    client.post("/emails?wait=true", json=_clean(EMAILS["msg-003"]))
    r = client.post("/reviews/msg-003", json={"action": "reject", "feedback": "call customer"}).json()
    assert r["status"] == "rejected_by_reviewer"
    assert client.post("/reviews/msg-003", json={"action": "approve"}).status_code == 404
    assert client.get("/emails/nope").status_code == 404


def test_pending_review_survives_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(tmp_path / "ckpt.db"))
    from email_orchestrator.api import app
    with TestClient(app) as c:
        c.post("/emails?wait=true", json=_clean(EMAILS["msg-011"]))
    with TestClient(app) as c:  # new lifespan = new graph, same SQLite files
        assert [p["message_id"] for p in c.get("/reviews").json()] == ["msg-011"]
        assert c.post("/reviews/msg-011", json={"action": "approve"}).json()["status"] == "sent"


def test_background_ingest_and_ui(client):
    r = client.post("/emails/demo")
    assert r.status_code == 202 and len(r.json()["accepted"]) == 14
    # TestClient runs background tasks before returning, so everything is processed now.
    statuses = {e["message_id"]: e["status"] for e in client.get("/emails").json()}
    assert statuses["msg-007"] == "duplicate"
    assert statuses["msg-001"] == "awaiting_review"
    assert len(client.get("/reviews").json()) == 7
    assert "Email review desk" in client.get("/").text
