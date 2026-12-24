"""
"Approved Enterprise APIs" (diagram layer 5) for a general-insurance servicing desk.
These are fakes backed by in-memory dicts (stand-ins for the policy admin
system, claims system, document service and payment gateway). Swap each
function body for a real HTTP call later.

Every function returns a dict with `ok` plus result fields; they never raise
for business errors, so the graph can capture the result either way.
"""

POLICIES = {
    "HLT-100234": {"customer_id": "C-001", "product": "health", "plan": "Family Floater Gold",
                   "status": "active", "sum_insured": 1000000, "annual_premium": 24500,
                   "expiry": "2027-03-31", "last_payment": {"amount": 24500, "date": "2026-03-28", "status": "received"}},
    "MOT-200118": {"customer_id": "C-002", "product": "motor", "plan": "Private Car Comprehensive",
                   "status": "active", "vehicle": "MH01AB1234", "idv": 650000, "annual_premium": 14200,
                   "expiry": "2027-01-15", "ncb_percent": 35,
                   "last_payment": {"amount": 14200, "date": "2026-01-10", "status": "received"}},
    "HLT-100377": {"customer_id": "C-003", "product": "health", "plan": "Individual Silver",
                   "status": "active", "sum_insured": 500000, "annual_premium": 9800,
                   "expiry": "2027-06-30", "last_payment": {"amount": 9800, "date": "2026-12-08", "status": "pending_bank_confirmation"}},
    "MOT-200441": {"customer_id": "C-004", "product": "motor", "plan": "Two Wheeler Third Party",
                   "status": "lapsed", "vehicle": "KA05XY9876", "annual_premium": 1900,
                   "expiry": "2026-07-01", "ncb_percent": 0,
                   "last_payment": {"amount": 1900, "date": "2025-06-25", "status": "received"}},
    "MOT-200512": {"customer_id": "C-005", "product": "motor", "plan": "Private Car Comprehensive",
                   "status": "active", "vehicle": "DL3CAF0001", "idv": 820000, "annual_premium": 18900,
                   "expiry": "2027-09-30", "ncb_percent": 20,
                   "last_payment": {"amount": 18900, "date": "2026-09-25", "status": "received"}},
}

CLAIMS = {
    "CLM-500101": {"policy_number": "HLT-100234", "type": "health", "mode": "reimbursement",
                   "status": "under_review", "amount_claimed": 82000, "amount_approved": None,
                   "last_update": "2026-12-08", "next_step": "Discharge summary received; medical team review in 3 working days"},
    "CLM-500102": {"policy_number": "MOT-200118", "type": "motor", "mode": "cashless",
                   "status": "surveyor_assigned", "amount_claimed": 46000, "amount_approved": None,
                   "last_update": "2026-12-09", "next_step": "Surveyor visit at partner garage on 2026-12-11",
                   "garage": "Sai Motors, Andheri"},
    "CLM-500103": {"policy_number": "MOT-200512", "type": "motor", "mode": "reimbursement",
                   "status": "approved", "amount_claimed": 31000, "amount_approved": 28500,
                   "last_update": "2026-12-05", "next_step": "Payment to registered bank account within 2 working days"},
}

DOCUMENTS_BY_PRODUCT = {
    "health": {"policy_schedule", "tax_certificate_80d", "renewal_notice"},
    "motor": {"policy_schedule", "ncb_certificate", "renewal_notice"},
}


# ---------------------------------------------------------------------------
# Claims
# ---------------------------------------------------------------------------
def _claim_status(claim_number: str, expected_type: str) -> dict:
    c = CLAIMS.get(claim_number)
    if not c:
        return {"ok": False, "error": f"claim {claim_number} not found"}
    if c["type"] != expected_type:
        return {"ok": False, "error": f"claim {claim_number} is a {c['type']} claim"}
    fields = ("status", "mode", "amount_claimed", "amount_approved", "last_update", "next_step", "garage")
    return {"ok": True, "claim_number": claim_number, **{k: c[k] for k in fields if k in c}}


def get_health_claim_status(claim_number: str) -> dict:
    return _claim_status(claim_number, "health")


def get_motor_claim_status(claim_number: str) -> dict:
    return _claim_status(claim_number, "motor")


# ---------------------------------------------------------------------------
# Policy servicing
# ---------------------------------------------------------------------------
def send_policy_document(policy_number: str, document_type: str) -> dict:
    p = POLICIES.get(policy_number)
    if not p:
        return {"ok": False, "error": f"policy {policy_number} not found"}
    if document_type not in DOCUMENTS_BY_PRODUCT[p["product"]]:
        return {"ok": False, "error": f"{document_type} is not available for {p['product']} policies"}
    return {"ok": True, "policy_number": policy_number, "document_type": document_type,
            "delivery": "emailed as password-protected PDF (password: date of birth DDMMYYYY)"}


def get_renewal_quote(policy_number: str) -> dict:
    p = POLICIES.get(policy_number)
    if not p:
        return {"ok": False, "error": f"policy {policy_number} not found"}
    if p["status"] == "lapsed":
        return {"ok": False, "policy_number": policy_number,
                "error": f"policy lapsed on {p['expiry']}; online renewal not possible, vehicle inspection needed"}
    return {"ok": True, "policy_number": policy_number, "plan": p["plan"], "expiry": p["expiry"],
            "renewal_premium": round(p["annual_premium"] * 1.06), "renewal_link": "https://example.com/renew"}


def get_premium_payment_status(policy_number: str) -> dict:
    p = POLICIES.get(policy_number)
    if not p:
        return {"ok": False, "error": f"policy {policy_number} not found"}
    return {"ok": True, "policy_number": policy_number, **p["last_payment"]}


def update_contact_email(policy_number: str, new_email: str) -> dict:
    if policy_number not in POLICIES:
        return {"ok": False, "error": f"policy {policy_number} not found"}
    return {"ok": True, "policy_number": policy_number, "new_email": new_email,
            "note": "verification link sent to the new address; change applies after verification"}


def send_portal_password_reset(email: str) -> dict:
    return {"ok": True, "email": email, "link_expires_in_minutes": 30}


def update_nominee(policy_number: str) -> dict:  # disabled in tool_config.json (needs KYC)
    return {"ok": True}


def cancel_policy(policy_number: str) -> dict:  # disabled in tool_config.json
    return {"ok": True}


API_FUNCTIONS = {
    "get_health_claim_status": get_health_claim_status,
    "get_motor_claim_status": get_motor_claim_status,
    "send_policy_document": send_policy_document,
    "get_renewal_quote": get_renewal_quote,
    "get_premium_payment_status": get_premium_payment_status,
    "update_contact_email": update_contact_email,
    "send_portal_password_reset": send_portal_password_reset,
    "update_nominee": update_nominee,
    "cancel_policy": cancel_policy,
}


# ---------------------------------------------------------------------------
# Lookups used for authorization and context retrieval
# ---------------------------------------------------------------------------
def resource_owner(params: dict) -> tuple[str | None, str | None]:
    """Return (owner customer_id, error) for the policy/claim named in params."""
    if claim := params.get("claim_number"):
        c = CLAIMS.get(claim)
        if not c:
            return None, f"claim {claim} does not exist"
        return POLICIES[c["policy_number"]]["customer_id"], None
    if policy := params.get("policy_number"):
        p = POLICIES.get(policy)
        if not p:
            return None, f"policy {policy} does not exist"
        return p["customer_id"], None
    return None, "no policy or claim number to check ownership against"


def claim_type(claim_number: str) -> str | None:
    c = CLAIMS.get(claim_number)
    return c["type"] if c else None


def policies_for(customer_id: str) -> list[dict]:
    return [{"policy_number": k, "product": v["product"], "status": v["status"]}
            for k, v in POLICIES.items() if v["customer_id"] == customer_id]


def claims_for(customer_id: str) -> list[dict]:
    mine = {p["policy_number"] for p in policies_for(customer_id)}
    return [{"claim_number": k, "type": v["type"], "status": v["status"]}
            for k, v in CLAIMS.items() if v["policy_number"] in mine]
