"""
Exercise the real LangChain + ChatOllama code path against a tiny stub of the
Ollama HTTP API, so the LLM wiring is tested without a GPU or a model download.
"""

import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from email_orchestrator import llm
from email_orchestrator.config import DATA_DIR, get_settings
from email_orchestrator.worker import EmailWorker, ingest, load_dummy_emails

CALLS: list[dict] = []


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        CALLS.append(req)
        schema_title = (req.get("format") or {}).get("title")
        if schema_title == "IntentResult":
            content = {"intent": "HEALTH_CLAIM_STATUS", "confidence": 0.9, "reasoning": "asks for claim status",
                       "entities": {"claim_number": "CLM-500101"}}
        else:
            content = {"subject": "Re: Status of my health claim",
                       "body": "Dear Priya, claim CLM-500101 is under review. Customer Care, Acme General Insurance"}
        line = {"model": req["model"], "created_at": "2026-01-01T00:00:00Z",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True, "done_reason": "stop"}
        body = (json.dumps(line) + "\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def fake_ollama(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("OLLAMA_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    get_settings.cache_clear()
    llm.get_llm_service.cache_clear()
    CALLS.clear()
    yield
    server.shutdown()


def test_happy_path_through_chat_ollama(fake_ollama):
    q = queue.Queue()
    ingest([e for e in load_dummy_emails(DATA_DIR / "dummy_emails.json") if e["message_id"] == "msg-001"], q)
    (result,) = EmailWorker(lambda p: {"action": "approve"}).drain(q)
    assert result["status"] == "sent"
    assert result["draft"]["body"].startswith("Dear Priya")
    assert [c["model"] for c in CALLS] == ["test-model", "test-model"]
    assert CALLS[0]["format"]["title"] == "IntentResult"  # structured output via JSON schema
