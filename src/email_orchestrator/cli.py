"""
Command line entry point.

    uv run email-orchestrator run                      # all dummy emails, scripted reviewer
    uv run email-orchestrator run --review interactive # you approve/edit/reject each draft
    uv run email-orchestrator run --only msg-002       # a single email
    uv run email-orchestrator serve                    # FastAPI + review UI on http://localhost:8000
    uv run email-orchestrator graph                    # print the Mermaid diagram of the compiled graph
    uv run email-orchestrator audit msg-001            # show the stored audit trail
"""

import argparse
import logging
import os
import queue
import sys

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from .config import DATA_DIR, get_settings

console = Console()

# Scripted reviewer decisions for the demo (a stand-in for a support agent UI).
DEMO_REVIEWS = {
    "msg-002": [
        {"action": "edit", "feedback": "Mention the garage name and that the surveyor visit is on 11 Dec."},
        {"action": "approve"},
    ],
    "msg-010": [{"action": "reject", "feedback": "Lapsed > 90 days: call the customer to book a vehicle inspection."}],
}


def scripted_reviewer(payload: dict) -> dict:
    queue_ = DEMO_REVIEWS.get(payload["message_id"], [])
    decision = queue_.pop(0) if queue_ else {"action": "approve"}
    _show_draft(payload)
    console.print(f"  [bold magenta]reviewer (scripted)[/] -> {decision}")
    return {**decision, "reviewer": "demo-script"}


def interactive_reviewer(payload: dict) -> dict:
    _show_draft(payload)
    action = Prompt.ask("  approve / edit / reject", choices=["approve", "edit", "reject"], default="approve")
    feedback = Prompt.ask("  feedback") if action != "approve" else ""
    return {"action": action, "feedback": feedback, "reviewer": os.getenv("USER", "agent")}


def _show_draft(p: dict) -> None:
    console.print(Panel(
        f"[bold]To:[/] {p['to']}\n[bold]Subject:[/] {p['draft']['subject']}\n\n{p['draft']['body']}",
        title=f"Draft for {p['message_id']} (intent={p['intent']}, conf={p['confidence']}, rev={p['revision']})",
        border_style="cyan",
    ))


def _print_header(email) -> None:
    console.rule(f"[bold]{email.message_id}[/]  {email.sender}  '{email.subject}'")


def _print_trace(email, result: dict) -> None:
    console.print("  [dim]trace:[/]")
    for step in result.get("audit_log", []):
        node = step.pop("node")
        console.print(f"  [green]{node:<22}[/] {step}")
    console.print(f"  [bold yellow]STATUS:[/] {result.get('status')}"
                  + (f"   ticket={result['ticket_id']}" if result.get("ticket_id") else ""))


def cmd_run(args) -> None:
    if args.reset and os.path.exists(get_settings().audit_db_path):
        os.remove(get_settings().audit_db_path)

    from .worker import EmailWorker, ingest, load_dummy_emails  # import after reset

    s = get_settings()
    llm_label = "mock (no model)" if s.llm_provider == "mock" else f"{s.llm_provider}:{s.llm_model}"
    console.print(f"[bold]LLM:[/] {llm_label}   "
                  f"[bold]threshold:[/] {s.confidence_threshold}   [bold]db:[/] {s.audit_db_path}")
    raw = load_dummy_emails(args.emails)
    if args.only:
        raw = [e for e in raw if e["message_id"] in args.only]
    q = queue.Queue()
    rejected = ingest(raw, q)
    if rejected:
        console.print(f"[red]rejected at ingestion:[/] {rejected}")

    reviewer = interactive_reviewer if args.review == "interactive" else scripted_reviewer
    results = EmailWorker(reviewer).drain(q, on_start=_print_header, on_done=_print_trace)

    table = Table(title="Summary")
    for col in ("message_id", "intent", "confidence", "tool", "status"):
        table.add_column(col)
    for r in results:
        table.add_row(r["email"]["message_id"], str(r.get("intent", "-")), str(r.get("confidence", "-")),
                      (r.get("tool_call") or {}).get("tool_name", "-"), str(r.get("status")))
    console.print(table)


def cmd_serve(args) -> None:
    import uvicorn
    uvicorn.run("email_orchestrator.api:app", host=args.host, port=args.port, reload=args.reload)


def cmd_graph(_args) -> None:
    from .graph import build_graph
    print(build_graph().get_graph().draw_mermaid())


def cmd_audit(args) -> None:
    from .store import get_store
    rows = get_store().conn.execute(
        "SELECT node, detail, at FROM audit_events WHERE message_id = ? ORDER BY id", (args.message_id,)
    ).fetchall()
    for r in rows:
        console.print(f"{r['at']}  [green]{r['node']:<22}[/] {r['detail']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="email-orchestrator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="process emails through the graph")
    run.add_argument("--emails", default=str(DATA_DIR / "dummy_emails.json"))
    run.add_argument("--review", choices=["scripted", "interactive"], default="scripted")
    run.add_argument("--only", nargs="*", help="message ids to process")
    run.add_argument("--keep-db", dest="reset", action="store_false",
                     help="keep the audit DB from previous runs (dedup will then skip repeats)")
    run.set_defaults(func=cmd_run)

    serve = sub.add_parser("serve", help="start the FastAPI review service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(func=cmd_serve)

    sub.add_parser("graph", help="print Mermaid for the compiled graph").set_defaults(func=cmd_graph)
    audit = sub.add_parser("audit", help="show audit trail for one email")
    audit.add_argument("message_id")
    audit.set_defaults(func=cmd_audit)

    args = parser.parse_args(argv)
    logging.basicConfig(level=get_settings().log_level if args.cmd != "run" else "WARNING",
                        stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
