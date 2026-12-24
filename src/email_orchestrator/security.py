"""
Preprocessing helpers (diagram layer 7: "PII Protection" + input sanitisation).
Adapted from the reference repo's SecurityPipeline.
"""

import html
import re

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"forget\s+(all\s+)?previous",
    r"new\s+instructions\s*:",
    r"system\s*prompt",
    r"pretend\s+you\s+are",
    r"bypass\s+(all\s+)?restrictions",
]
_INJECTION = [re.compile(p, re.I) for p in INJECTION_PATTERNS]

PII_PATTERNS = {
    "credit_card": (re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"), "[CARD REDACTED]"),
    "aadhaar": (re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"), "[AADHAAR REDACTED]"),
    "pan": (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[PAN REDACTED]"),
    "ssn": (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN REDACTED]"),
    "phone": (re.compile(r"(\+91[\s-]?)?\b[6-9]\d{4}[\s-]?\d{5}\b|\b\d{3}[-.]\d{3}[-.]\d{4}\b"), "[PHONE REDACTED]"),
}

_SIGNATURE = re.compile(r"\n(--\s*\n|sent from my \w+).*", re.I | re.S)
_QUOTED = re.compile(r"^>.*$", re.M)
_TAGS = re.compile(r"<[^>]+>")


def clean_email_body(body: str) -> str:
    """Strip HTML, quoted replies and signatures; collapse whitespace."""
    text = html.unescape(_TAGS.sub(" ", body))
    text = _QUOTED.sub("", text)
    text = _SIGNATURE.sub("", text)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()


def mask_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for name, (pattern, mask) in PII_PATTERNS.items():
        if pattern.search(text):
            found.append(f"pii:{name}")
            text = pattern.sub(mask, text)
    return text, found


def detect_injection(text: str) -> list[str]:
    return ["prompt_injection"] if any(p.search(text) for p in _INJECTION) else []
