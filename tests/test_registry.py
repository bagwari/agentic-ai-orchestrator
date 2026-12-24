from email_orchestrator.tools import registry

PRIYA = {"customer_id": "C-001"}   # owns HLT-100234 and claim CLM-500101
MEERA = {"customer_id": "C-005"}   # owns MOT-200512 and motor claim CLM-500103


def test_valid_health_claim_lookup():
    assert registry.validate("get_health_claim_status", {"claim_number": "CLM-500101"}, PRIYA) == []


def test_bad_format_and_ownership():
    errs = registry.validate("get_health_claim_status", {"claim_number": "500101"}, PRIYA)
    assert any("invalid format" in e for e in errs)
    errs = registry.validate("get_motor_claim_status", {"claim_number": "CLM-500102"}, PRIYA)
    assert any("not the policyholder" in e for e in errs)


def test_claim_type_must_match_tool():
    errs = registry.validate("get_health_claim_status", {"claim_number": "CLM-500103"}, MEERA)
    assert errs == ["CLM-500103 is a motor claim, not health"]


def test_document_type_enum():
    ok = {"policy_number": "HLT-100234", "document_type": "tax_certificate_80d"}
    assert registry.validate("send_policy_document", ok, PRIYA) == []
    bad = {"policy_number": "HLT-100234", "document_type": "bank_statement"}
    assert any("not one of" in e for e in registry.validate("send_policy_document", bad, PRIYA))


def test_disabled_and_unknown_tools():
    assert any("disabled" in e for e in registry.validate("update_nominee", {"policy_number": "HLT-100234"}, PRIYA))
    assert registry.validate("drop_database", {}, PRIYA) == ["tool 'drop_database' is not in the approved registry"]
