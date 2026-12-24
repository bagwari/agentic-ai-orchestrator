"""
Graph nodes. One function per box in the flow diagram, plus the three routers
(the dashed decision diamonds).

Contract for every node:  (state) -> partial state update (dict).
"""

import logging

from langgraph.types import interrupt

from . import security
from .config import get_settings
from .llm import get_llm_service
from .models import ReviewDecision
from .state import EmailState
from .store import content_hash, get_store, lookup_customer
from .tools import enterprise_api, registry

log = logging.getLogger(__name__)

# Which entities an intent needs before we can act on it automatically.
REQUIRED_ENTITIES = {
    "HEALTH_CLAIM_STATUS": ["claim_number"],
    "MOTOR_CLAIM_STATUS": ["claim_number"],
    "DOCUMENT_DOWNLOAD": ["policy_number", "document_type"],
    "POLICY_RENEWAL": ["policy_number"],
    "PREMIUM_PAYMENT_STATUS": ["policy_number"],
    "CONTACT_DETAILS_UPDATE": ["policy_number", "new_email"],
    "NOMINEE_UPDATE": ["policy_number"],
    "POLICY_CANCELLATION": ["policy_number"],
}

# For claim-status intents we can look up the customer's claims of that type.
CLAIM_INTENT_TYPE = {"HEALTH_CLAIM_STATUS": "health", "MOTOR_CLAIM_STATUS": "motor"}


def _audit(state: EmailState, node: str, **detail) -> dict:
    """Persist an audit event and append it to the in-graph trace."""
    mid = state["email"]["message_id"]
    get_store().audit(mid, node, detail)
    log.info("[%s] %s %s", mid, node, detail)
    return {"audit_log": [{"node": node, **detail}]}


# ---------------------------------------------------------------------------
# 1. Email Preprocessing Node
# ---------------------------------------------------------------------------
def preprocess(state: EmailState) -> dict:
    body = security.clean_email_body(state["email"]["body"])
    flags = security.detect_injection(body)
    body, pii = security.mask_pii(body)
    flags += pii
    return {"clean_body": body, "security_flags": flags, "revision": 0,
            **_audit(state, "preprocess", flags=flags, chars=len(body))}


# ---------------------------------------------------------------------------
# 2. Deduplication & Context Retrieval
# ---------------------------------------------------------------------------
def dedup_and_context(state: EmailState) -> dict:
    email, store = state["email"], get_store()
    chash = content_hash(email["sender"], email["subject"], state["clean_body"])
    if store.find_duplicate(email["message_id"], chash):
        if not store.email_row(email["message_id"]):
            # Same content, new message id: record it so it is visible as a duplicate.
            store.register_email(email, chash)
            store.finalize(email["message_id"], None, "duplicate")
        return {"is_duplicate": True, "status": "duplicate",
                **_audit(state, "dedup_and_context", duplicate=True)}
    store.register_email(email, chash)
    customer = lookup_customer(email["sender"])
    if customer:
        # Context retrieval from policy admin + claims systems.
        customer = {**customer,
                    "policies": enterprise_api.policies_for(customer["customer_id"]),
                    "claims": enterprise_api.claims_for(customer["customer_id"])}
    history = store.history_for(email["sender"], email["message_id"])
    return {"is_duplicate": False, "customer": customer, "history": history,
            **_audit(state, "dedup_and_context", duplicate=False,
                     customer=customer and customer["customer_id"], prior_emails=len(history))}


def route_after_dedup(state: EmailState) -> str:
    return "duplicate" if state["is_duplicate"] else "new"


# ---------------------------------------------------------------------------
# 3. Intent Classification Node (LLM)
# ---------------------------------------------------------------------------
def classify_intent(state: EmailState) -> dict:
    customer = state.get("customer")
    context = (
        f"Registered customer {customer['name']} ({customer['segment']}). "
        f"Policies: {customer['policies']}. Claims: {customer['claims']}. "
        f"Previous emails: {[h['intent'] for h in state.get('history', [])]}"
        if customer else "Sender is not a registered customer."
    )
    text = f"Subject: {state['email']['subject']}\n\n{state['clean_body']}"
    llm = get_llm_service()
    result = llm.classify(text, context)
    entities = result.entities.model_dump()
    enriched = _enrich_from_context(result.intent, entities, customer)
    return {
        "intent": result.intent,
        "llm_confidence": result.confidence,
        "entities": entities,
        "classification_reasoning": result.reasoning,
        **_audit(state, "classify_intent", model=llm.name, intent=result.intent,
                 llm_confidence=result.confidence,
                 entities={k: v for k, v in entities.items() if v is not None}, filled_from_crm=enriched),
    }


def _enrich_from_context(intent: str, entities: dict, customer: dict | None) -> list[str]:
    """Fill a missing policy/claim number when the customer has exactly one candidate.
    Customers often forget to quote numbers; guessing between several is not allowed."""
    filled = []
    if not customer:
        return filled
    if intent in CLAIM_INTENT_TYPE and not entities.get("claim_number"):
        candidates = [c for c in customer["claims"] if c["type"] == CLAIM_INTENT_TYPE[intent]]
        if len(candidates) == 1:
            entities["claim_number"] = candidates[0]["claim_number"]
            filled.append("claim_number")
    if "policy_number" in REQUIRED_ENTITIES.get(intent, []) and not entities.get("policy_number"):
        if len(customer["policies"]) == 1:
            entities["policy_number"] = customer["policies"][0]["policy_number"]
            filled.append("policy_number")
    return filled


# ---------------------------------------------------------------------------
# 4. Confidence Scoring Node
#    LLM self-reported confidence is not enough on its own, so blend in
#    deterministic signals. Every adjustment is recorded for explainability.
# ---------------------------------------------------------------------------
def score_confidence(state: EmailState) -> dict:
    score = state["llm_confidence"]
    breakdown = {"llm_confidence": score}

    if "prompt_injection" in state["security_flags"]:
        breakdown["prompt_injection_penalty"] = -0.5
    if any(f.startswith("pii:") for f in state["security_flags"]):
        breakdown["sensitive_pii_penalty"] = -0.1
    missing = [e for e in REQUIRED_ENTITIES.get(state["intent"], []) if not state["entities"].get(e)]
    if missing:
        breakdown[f"missing_entities_penalty({','.join(missing)})"] = -0.3
    if not state.get("customer"):
        breakdown["unknown_sender_penalty"] = -0.15
    if state["intent"] == "OTHER":
        breakdown["intent_other_cap"] = min(0, 0.4 - score)

    final = round(max(0.0, min(1.0, sum(breakdown.values()))), 3)
    return {"confidence": final, "confidence_breakdown": breakdown,
            **_audit(state, "score_confidence", final=final, breakdown=breakdown)}


def route_on_confidence(state: EmailState) -> str:
    return "high" if state["confidence"] >= get_settings().confidence_threshold else "low"


# ---------------------------------------------------------------------------
# Low-confidence branch: Create Human Support Ticket -> Human Support Queue
# ---------------------------------------------------------------------------
def create_human_ticket(state: EmailState) -> dict:
    reason = f"low confidence {state['confidence']} (intent={state['intent']})"
    ticket_id = get_store().create_ticket(state["email"]["message_id"], "tier1-support", reason)
    return {"ticket_id": ticket_id, **_audit(state, "create_human_ticket", ticket_id=ticket_id, reason=reason)}


def human_support_queue(state: EmailState) -> dict:
    # In production: push to Zendesk/ServiceNow queue. Here we just record it.
    return {"status": "human_ticket", **_audit(state, "human_support_queue", queue="tier1-support")}


# ---------------------------------------------------------------------------
# High-confidence branch: Tool Selection -> Read Metadata -> Validate
# ---------------------------------------------------------------------------
def select_tool(state: EmailState) -> dict:
    tool = registry.select_tool_for_intent(state["intent"])
    call = None
    if tool:
        params = registry.build_params(tool, state["entities"], state["email"]["sender"])
        call = {"tool_name": tool, "params": params}
    return {"tool_call": call, **_audit(state, "select_tool", tool_call=call)}


def load_tool_metadata(state: EmailState) -> dict:
    call = state.get("tool_call")
    meta = registry.load_tool_config().get(call["tool_name"]) if call else None
    return {"tool_metadata": meta,
            **_audit(state, "load_tool_metadata", found=meta is not None,
                     risk=meta and meta.get("risk"), enabled=meta and meta.get("enabled"))}


def validate_tool(state: EmailState) -> dict:
    call = state.get("tool_call")
    if not call:
        errors = [f"no approved tool handles intent '{state['intent']}'"]
    else:
        errors = registry.validate(call["tool_name"], call["params"], state.get("customer"))
    return {"validation_errors": errors, **_audit(state, "validate_tool", errors=errors)}


def route_on_validation(state: EmailState) -> str:
    return "invalid" if state["validation_errors"] else "valid"


def reject_escalate(state: EmailState) -> dict:
    reason = "; ".join(state["validation_errors"])
    ticket_id = get_store().create_ticket(state["email"]["message_id"], "tier2-escalations", reason)
    return {"ticket_id": ticket_id, "status": "escalated",
            **_audit(state, "reject_escalate", ticket_id=ticket_id, reason=reason)}


# ---------------------------------------------------------------------------
# Tool Execution -> Approved Enterprise API -> Capture API Result
# ---------------------------------------------------------------------------
def execute_tool(state: EmailState) -> dict:
    call = state["tool_call"]
    result = registry.execute(call["tool_name"], call["params"])
    return {"tool_result": result, **_audit(state, "execute_tool", tool=call["tool_name"], ok=result.get("ok"))}


def capture_api_result(state: EmailState) -> dict:
    # Normalise: make sure the drafter can always tell success from failure.
    result = dict(state["tool_result"])
    result.setdefault("ok", False)
    return {"tool_result": result, **_audit(state, "capture_api_result", result=result)}


# ---------------------------------------------------------------------------
# Response Generation -> Generate Email Draft (LLM) <-(edit)- Human Review
# ---------------------------------------------------------------------------
def response_generation(state: EmailState) -> dict:
    """Decide *what* to say: pick facts the draft may use. (Keeps LLM grounded.)"""
    facts = {k: v for k, v in state["tool_result"].items() if v is not None}
    return {"tool_result": facts, **_audit(state, "response_generation", facts=list(facts))}


def generate_email_draft(state: EmailState) -> dict:
    """Decide *how* to say it: LLM writes the email, applying reviewer feedback on edits."""
    review = state.get("review") or {}
    feedback = review.get("feedback", "") if review.get("action") == "edit" else ""
    customer = state.get("customer") or {}
    draft = get_llm_service().draft(
        subject=state["email"]["subject"],
        body=state["clean_body"],
        intent=state["intent"],
        tool_result=state["tool_result"],
        customer_name=customer.get("name", "Customer").split()[0],
        feedback=feedback,
    )
    # Output guardrail: never send PII the model might have echoed.
    body, pii = security.mask_pii(draft.body)
    revision = state.get("revision", 0) + (1 if feedback else 0)
    return {"draft": {"subject": draft.subject, "body": body}, "revision": revision, "review": None,
            **_audit(state, "generate_email_draft", revision=revision, pii_masked=pii)}


# ---------------------------------------------------------------------------
# Human Review & Approval  (LangGraph interrupt = pause until a human answers)
# ---------------------------------------------------------------------------
def human_review(state: EmailState) -> dict:
    # Mark as waiting so GET /reviews can list it. (On resume LangGraph re-runs this
    # node from the top, so this line runs again; that is harmless.)
    get_store().set_status(state["email"]["message_id"], "awaiting_review", state["intent"])
    decision = interrupt(
        {
            "message_id": state["email"]["message_id"],
            "to": state["email"]["sender"],
            "intent": state["intent"],
            "confidence": state["confidence"],
            "tool_call": state["tool_call"],
            "tool_result": state["tool_result"],
            "draft": state["draft"],
            "revision": state.get("revision", 0),
        }
    )
    review = ReviewDecision.model_validate(decision)
    # Too many edit rounds -> stop looping and hand over to a person.
    if review.action == "edit" and state.get("revision", 0) >= get_settings().max_draft_revisions:
        review = ReviewDecision(action="reject", feedback="max revisions reached", reviewer=review.reviewer)
    update: dict = {"review": review.model_dump()}
    if review.action == "approve" and review.edited_body:
        # Reviewer fixed the text by hand: send exactly that (still PII-masked).
        update["draft"] = {**state["draft"], "body": security.mask_pii(review.edited_body)[0]}
    return {**update,
            **_audit(state, "human_review", action=review.action, feedback=review.feedback,
                     reviewer=review.reviewer, hand_edited=bool(review.edited_body))}


def route_on_review(state: EmailState) -> str:
    return state["review"]["action"]  # approve | edit | reject


def send_email(state: EmailState) -> dict:
    draft = state["draft"]
    get_store().send_email(state["email"]["message_id"], state["email"]["sender"], draft["subject"], draft["body"])
    get_store().finalize(state["email"]["message_id"], state["intent"], "sent")
    return {"status": "sent", **_audit(state, "send_email", to=state["email"]["sender"])}


def end_human_handling(state: EmailState) -> dict:
    """Shared terminal for every path that ends with a person taking over."""
    status = state.get("status")
    if state.get("review", {}) and state["review"]["action"] == "reject":
        status = "rejected_by_reviewer"
        state_update = {"ticket_id": get_store().create_ticket(
            state["email"]["message_id"], "tier1-support", f"draft rejected: {state['review']['feedback']}")}
    else:
        state_update = {}
    get_store().finalize(state["email"]["message_id"], state.get("intent"), status)
    return {"status": status, **state_update, **_audit(state, "end_human_handling", status=status)}
