"""End-to-end: every dummy email takes the branch it was written to exercise."""

import queue

from email_orchestrator.cli import DEMO_REVIEWS
from email_orchestrator.config import DATA_DIR
from email_orchestrator.worker import EmailWorker, ingest, load_dummy_emails

EXPECTED = {
    "msg-001": "sent",                  # HEALTH_CLAIM_STATUS
    "msg-002": "sent",                  # MOTOR_CLAIM_STATUS, claim no. from CRM, edit loop
    "msg-003": "sent",                  # DOCUMENT_DOWNLOAD
    "msg-004": "escalated",             # claim type mismatch
    "msg-005": "escalated",             # not the policyholder
    "msg-006": "human_ticket",          # mixed requests
    "msg-007": "duplicate",
    "msg-008": "human_ticket",          # prompt injection + PII
    "msg-009": "escalated",             # NOMINEE_UPDATE tool disabled
    "msg-010": "rejected_by_reviewer",  # POLICY_RENEWAL on lapsed policy
    "msg-011": "sent",                  # PREMIUM_PAYMENT_STATUS
    "msg-012": "sent",                  # CONTACT_DETAILS_UPDATE
    "msg-013": "escalated",             # NEW_CLAIM_INTIMATION has no tool
    "msg-014": "sent",                  # PORTAL_LOGIN_ISSUE
}


def _reviewer():
    scripts = {k: list(v) for k, v in DEMO_REVIEWS.items()}
    return lambda p: (scripts.get(p["message_id"]) or [{"action": "approve"}]).pop(0)


def test_all_dummy_emails_route_as_designed():
    q = queue.Queue()
    ingest(load_dummy_emails(DATA_DIR / "dummy_emails.json"), q)
    results = EmailWorker(_reviewer()).drain(q)
    got = {r["email"]["message_id"]: r["status"] for r in results}
    assert got == EXPECTED


def test_edit_loop_regenerates_draft_then_sends():
    q = queue.Queue()
    ingest([e for e in load_dummy_emails(DATA_DIR / "dummy_emails.json") if e["message_id"] == "msg-002"], q)
    (result,) = EmailWorker(_reviewer()).drain(q)
    nodes = [s["node"] for s in result["audit_log"]]
    assert nodes.count("generate_email_draft") == 2
    assert nodes[-1] == "send_email"


def test_endless_edits_are_capped():
    q = queue.Queue()
    ingest([e for e in load_dummy_emails(DATA_DIR / "dummy_emails.json") if e["message_id"] == "msg-001"], q)
    (result,) = EmailWorker(lambda p: {"action": "edit", "feedback": "again"}).drain(q)
    assert result["status"] == "rejected_by_reviewer"


def test_bad_email_rejected_at_ingestion():
    q = queue.Queue()
    assert ingest([{"message_id": "broken"}], q) == ["broken"]
    assert q.empty()


def test_missing_claim_number_filled_from_crm():
    q = queue.Queue()
    ingest([e for e in load_dummy_emails(DATA_DIR / "dummy_emails.json") if e["message_id"] == "msg-002"], q)
    (result,) = EmailWorker(lambda p: {"action": "approve"}).drain(q)
    assert result["tool_call"]["params"] == {"claim_number": "CLM-500102"}


def test_pii_masked_before_llm():
    q = queue.Queue()
    ingest([e for e in load_dummy_emails(DATA_DIR / "dummy_emails.json") if e["message_id"] == "msg-008"], q)
    (result,) = EmailWorker(lambda p: {"action": "approve"}).drain(q)
    assert "ABCDE1234F" not in result["clean_body"] and "1234 5678 9012" not in result["clean_body"]
    assert "98765" not in result["clean_body"]
