"""
Email State / Audit Store (diagram layer 2) and a tiny CRM for context retrieval.

SQLite keeps it dependency-free. In production this would be Postgres/DynamoDB,
and the CRM lookup would be a real API.
"""

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from .config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS emails (
    message_id   TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    sender       TEXT NOT NULL,
    subject      TEXT,
    intent       TEXT,
    status       TEXT,
    received_at  TEXT,
    processed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_emails_hash ON emails(content_hash);
CREATE INDEX IF NOT EXISTS idx_emails_sender ON emails(sender);

CREATE TABLE IF NOT EXISTS audit_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id TEXT NOT NULL,
    node       TEXT NOT NULL,
    detail     TEXT,
    at         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id  TEXT PRIMARY KEY,
    message_id TEXT NOT NULL,
    queue      TEXT NOT NULL,
    reason     TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS outbox (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id TEXT NOT NULL,
    to_addr    TEXT NOT NULL,
    subject    TEXT,
    body       TEXT,
    sent_at    TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def content_hash(sender: str, subject: str, body: str) -> str:
    norm = " ".join(f"{sender}|{subject}|{body}".lower().split())
    return hashlib.sha256(norm.encode()).hexdigest()


class AuditStore:
    def __init__(self, path: str):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        # The API runs graph steps on a thread pool; serialise access to the shared connection.
        self.lock = threading.RLock()

    def _write(self, sql: str, params: tuple) -> None:
        with self.lock:
            self.conn.execute(sql, params)
            self.conn.commit()

    def _read(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self.lock:
            return self.conn.execute(sql, params).fetchall()

    # --- dedup ---------------------------------------------------------------
    def find_duplicate(self, message_id: str, chash: str) -> bool:
        rows = self._read(
            "SELECT 1 FROM emails WHERE message_id = ? OR content_hash = ? LIMIT 1", (message_id, chash)
        )
        return bool(rows)

    def register_email(self, email: dict, chash: str) -> None:
        self._write(
            "INSERT OR IGNORE INTO emails(message_id, content_hash, sender, subject, received_at, status)"
            " VALUES (?,?,?,?,?, 'processing')",
            (email["message_id"], chash, email["sender"], email["subject"], email["received_at"]),
        )

    def history_for(self, sender: str, exclude_id: str, limit: int = 5) -> list[dict]:
        rows = self._read(
            "SELECT message_id, subject, intent, status, received_at FROM emails"
            " WHERE sender = ? AND message_id != ? ORDER BY received_at DESC LIMIT ?",
            (sender, exclude_id, limit),
        )
        return [dict(r) for r in rows]

    def finalize(self, message_id: str, intent: str | None, status: str) -> None:
        self._write(
            "UPDATE emails SET intent = ?, status = ?, processed_at = ? WHERE message_id = ?",
            (intent, status, now(), message_id),
        )

    def set_status(self, message_id: str, status: str, intent: str | None = None) -> None:
        self._write("UPDATE emails SET status = ?, intent = COALESCE(?, intent) WHERE message_id = ?",
                    (status, intent, message_id))

    def email_row(self, message_id: str) -> dict | None:
        rows = self._read("SELECT * FROM emails WHERE message_id = ?", (message_id,))
        return dict(rows[0]) if rows else None

    def ids_with_status(self, status: str) -> list[str]:
        return [r["message_id"] for r in self._read(
            "SELECT message_id FROM emails WHERE status = ? ORDER BY received_at", (status,))]

    def audit_trail(self, message_id: str) -> list[dict]:
        rows = self._read("SELECT node, detail, at FROM audit_events WHERE message_id = ? ORDER BY id", (message_id,))
        return [{"node": r["node"], "detail": json.loads(r["detail"]), "at": r["at"]} for r in rows]

    def ticket_for(self, message_id: str) -> dict | None:
        rows = self._read("SELECT * FROM tickets WHERE message_id = ? ORDER BY created_at DESC LIMIT 1", (message_id,))
        return dict(rows[0]) if rows else None

    # --- audit / tickets / outbox -------------------------------------------
    def audit(self, message_id: str, node: str, detail: dict) -> None:
        self._write(
            "INSERT INTO audit_events(message_id, node, detail, at) VALUES (?,?,?,?)",
            (message_id, node, json.dumps(detail, default=str), now()),
        )

    def create_ticket(self, message_id: str, queue: str, reason: str) -> str:
        ticket_id = "TCK-" + hashlib.sha1(f"{message_id}{queue}".encode()).hexdigest()[:8].upper()
        self._write("INSERT OR REPLACE INTO tickets VALUES (?,?,?,?,?)", (ticket_id, message_id, queue, reason, now()))
        return ticket_id

    def send_email(self, message_id: str, to_addr: str, subject: str, body: str) -> None:
        """Stand-in for SMTP / Graph API / SES. Writes to an outbox table instead."""
        self._write(
            "INSERT INTO outbox(message_id, to_addr, subject, body, sent_at) VALUES (?,?,?,?,?)",
            (message_id, to_addr, subject, body, now()),
        )


@lru_cache
def get_store() -> AuditStore:
    return AuditStore(get_settings().audit_db_path)


@lru_cache
def _customers() -> dict:
    return json.loads(Path(get_settings().customers_path).read_text())


def lookup_customer(email_addr: str) -> dict | None:
    return _customers().get(email_addr.lower())
