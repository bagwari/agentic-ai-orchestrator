"""
The LangGraph state: one dict that flows through every node.

Each node returns only the keys it changes; LangGraph merges them in.
`audit_log` uses an `operator.add` reducer, so every node *appends* its own
entry instead of overwriting the list. That gives a full per-email trace.
"""

import operator
from typing import Annotated, Any, TypedDict


class EmailState(TypedDict, total=False):
    # Input
    email: dict                      # raw Email.model_dump()

    # Preprocessing
    clean_body: str
    security_flags: list[str]        # e.g. ["prompt_injection", "pii:credit_card"]

    # Dedup & context
    is_duplicate: bool
    customer: dict | None            # CRM record for the sender
    history: list[dict]              # previous emails from the same sender

    # Classification & scoring
    intent: str
    llm_confidence: float
    entities: dict
    classification_reasoning: str
    confidence: float                # final, blended score
    confidence_breakdown: dict

    # Tooling
    tool_call: dict | None           # {"tool_name": ..., "params": {...}}
    tool_metadata: dict | None       # row from the approved tool config DB
    validation_errors: list[str]
    tool_result: dict | None

    # Response
    draft: dict | None               # {"subject": ..., "body": ...}
    revision: int
    review: dict | None              # ReviewDecision.model_dump()

    # Outcome
    ticket_id: str | None
    status: str                      # sent | human_ticket | escalated | rejected_by_reviewer | duplicate
    audit_log: Annotated[list[dict[str, Any]], operator.add]
