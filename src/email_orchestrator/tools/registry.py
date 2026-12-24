"""
Controlled tool execution (diagram layer 5): Tool Registry, Authorization &
Input Validation, Tool Adapter/Executor.

Key safety idea: the LLM never picks an arbitrary function. It only produces an
intent + entities; this module maps that to an *approved* tool from the config
DB, validates every parameter against that config, checks the sender is allowed
to act on the resource, and only then executes.
"""

import json
import re
from functools import lru_cache
from pathlib import Path

from ..config import get_settings
from .enterprise_api import API_FUNCTIONS, claim_type, resource_owner


@lru_cache
def load_tool_config() -> dict[str, dict]:
    raw = json.loads(Path(get_settings().tool_config_path).read_text())
    return {t["name"]: t for t in raw["tools"]}


def select_tool_for_intent(intent: str) -> str | None:
    """First enabled-or-not tool whose allowed_intents include this intent."""
    for name, meta in load_tool_config().items():
        if intent in meta.get("allowed_intents", []):
            return name
    return None


def build_params(tool_name: str, entities: dict, sender: str) -> dict:
    """Map extracted entities onto the tool's declared parameters."""
    meta = load_tool_config()[tool_name]
    sources = {**entities, "email": sender}
    return {p: sources.get(p) for p in meta["params"] if sources.get(p) is not None}


def validate(tool_name: str, params: dict, customer: dict | None) -> list[str]:
    """Return a list of problems. Empty list = authorized & valid."""
    meta = load_tool_config().get(tool_name)
    if meta is None:
        return [f"tool '{tool_name}' is not in the approved registry"]
    errors: list[str] = []
    if not meta.get("enabled"):
        errors.append(f"tool '{tool_name}' is disabled")
    if tool_name not in API_FUNCTIONS:
        errors.append(f"no adapter implemented for '{tool_name}'")

    # --- input validation against declared schema --------------------------
    for pname, rule in meta["params"].items():
        value = params.get(pname)
        if value is None:
            if rule.get("required"):
                errors.append(f"missing required parameter '{pname}'")
            continue
        if rule["type"] == "string":
            if not isinstance(value, str):
                errors.append(f"'{pname}' must be a string")
            elif "pattern" in rule and not re.fullmatch(rule["pattern"], value):
                errors.append(f"'{pname}'={value!r} has an invalid format")
            elif "enum" in rule and value not in rule["enum"]:
                errors.append(f"'{pname}'={value!r} is not one of {rule['enum']}")
        if rule["type"] == "number":
            try:
                v = float(value)
            except (TypeError, ValueError):
                errors.append(f"'{pname}' must be a number")
                continue
            if "min" in rule and v < rule["min"]:
                errors.append(f"'{pname}'={v} below minimum {rule['min']}")
            if "max" in rule and v > rule["max"]:
                errors.append(f"'{pname}'={v} exceeds approved limit {rule['max']}")
    unknown = set(params) - set(meta["params"])
    if unknown:
        errors.append(f"unexpected parameters {sorted(unknown)}")

    # --- authorization ------------------------------------------------------
    if (meta.get("requires_registered_customer") or meta.get("requires_ownership")) and not customer:
        errors.append("sender is not a registered customer")
    if meta.get("requires_ownership") and customer and not errors:
        owner, err = resource_owner(params)
        if err:
            errors.append(err)
        elif owner != customer["customer_id"]:
            ref = params.get("claim_number") or params.get("policy_number")
            errors.append(f"sender is not the policyholder for {ref}")

    # --- business rule: the claim must match the tool's line of business ----
    if meta.get("claim_type") and params.get("claim_number") and not errors:
        actual = claim_type(params["claim_number"])
        if actual and actual != meta["claim_type"]:
            errors.append(f"{params['claim_number']} is a {actual} claim, not {meta['claim_type']}")
    return errors


def execute(tool_name: str, params: dict) -> dict:
    """Tool Adapter / Executor. Wraps unexpected exceptions into a result."""
    try:
        return API_FUNCTIONS[tool_name](**params)
    except Exception as exc:  # network error, bug in adapter...
        return {"ok": False, "error": f"tool raised: {exc}"}
