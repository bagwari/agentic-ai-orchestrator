"""
Channel & ingestion + Email Processing Worker (diagram layers 1 and 2), simplified.

`ingest()` stands in for the mailbox listener: it validates raw messages and
puts them on a queue (in production: SQS / Pub/Sub). `EmailWorker` pulls from
the queue and runs each email through the LangGraph workflow, handling the
human-in-the-loop pause/resume.
"""

import json
import queue
from collections.abc import Callable
from pathlib import Path

from langgraph.types import Command
from pydantic import ValidationError

from .graph import build_graph
from .models import Email

Reviewer = Callable[[dict], dict]  # interrupt payload -> ReviewDecision dict


def load_dummy_emails(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text())


def ingest(raw_messages: list[dict], q: "queue.Queue[Email]") -> list[str]:
    """Email validation (schema) + enqueue. Returns ids that were rejected."""
    rejected = []
    for raw in raw_messages:
        try:
            q.put(Email.model_validate(raw))
        except ValidationError:
            rejected.append(raw.get("message_id", "?"))
    return rejected


class EmailWorker:
    def __init__(self, reviewer: Reviewer, graph=None):
        self.graph = graph or build_graph()
        self.reviewer = reviewer

    def process(self, email: Email) -> dict:
        # thread_id = checkpoint key. One per email so each can be paused/resumed independently.
        config = {"configurable": {"thread_id": email.message_id}}
        result = self.graph.invoke({"email": email.model_dump()}, config)

        # When a node calls interrupt(), invoke() returns early with "__interrupt__".
        # We ask the reviewer and resume with Command(resume=...). Loops for edits.
        while "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            decision = self.reviewer(payload)
            result = self.graph.invoke(Command(resume=decision), config)
        return result

    def drain(
        self,
        q: "queue.Queue[Email]",
        on_start: Callable[[Email], None] | None = None,
        on_done: Callable[[Email, dict], None] | None = None,
    ) -> list[dict]:
        results = []
        while not q.empty():
            email = q.get()
            if on_start:
                on_start(email)
            res = self.process(email)
            results.append(res)
            if on_done:
                on_done(email, res)
            q.task_done()
        return results
