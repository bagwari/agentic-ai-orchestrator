"""Pydantic models shared across the workflow (and used as LLM structured-output schemas)."""

from typing import Literal

from pydantic import BaseModel, Field

# General-insurance servicing intents. Keep in sync with INTENT_DESCRIPTIONS in llm.py
# and `allowed_intents` in data/tool_config.json.
Intent = Literal[
    "DOCUMENT_DOWNLOAD",        # policy schedule, 80D tax certificate, NCB certificate, renewal notice
    "HEALTH_CLAIM_STATUS",
    "MOTOR_CLAIM_STATUS",
    "POLICY_RENEWAL",           # renewal quote / how to renew
    "PREMIUM_PAYMENT_STATUS",   # was my premium received?
    "CONTACT_DETAILS_UPDATE",   # change registered email
    "NOMINEE_UPDATE",
    "POLICY_CANCELLATION",
    "NEW_CLAIM_INTIMATION",     # report a new accident / hospitalisation
    "PORTAL_LOGIN_ISSUE",       # password reset for the customer portal
    "COMPLAINT",
    "OTHER",
]

DocumentType = Literal[
    "policy_schedule",
    "tax_certificate_80d",
    "ncb_certificate",
    "renewal_notice",
]


class Email(BaseModel):
    message_id: str
    sender: str
    subject: str
    body: str
    received_at: str


class Entities(BaseModel):
    """Structured facts pulled out of the email body."""

    policy_number: str | None = Field(None, description="Policy number such as HLT-100234 or MOT-200118")
    claim_number: str | None = Field(None, description="Claim number such as CLM-500101")
    document_type: DocumentType | None = Field(None, description="Which document the customer wants, if any")
    new_email: str | None = Field(None, description="New email address the customer wants registered, if any")


class IntentResult(BaseModel):
    """What the classifier LLM must return."""

    intent: Intent = Field(description="The single best intent for this email")
    confidence: float = Field(ge=0, le=1, description="Your confidence in the intent, 0 to 1")
    reasoning: str = Field(description="One short sentence explaining the choice")
    entities: Entities = Field(default_factory=Entities)


class DraftReply(BaseModel):
    """What the response-generation LLM must return."""

    subject: str
    body: str


class ToolCall(BaseModel):
    tool_name: str
    params: dict


class ReviewDecision(BaseModel):
    """What a human reviewer sends back to resume the graph."""

    action: Literal["approve", "edit", "reject"]
    feedback: str = ""            # edit: instructions for the LLM to redraft; reject: reason
    edited_body: str | None = None  # approve: reviewer's own hand-edited final text (optional)
    reviewer: str = "support-agent"
