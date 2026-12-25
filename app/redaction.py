"""PII redaction applied to every chunk/answer before it leaves the API.

Deliberately simple and explainable: regexes for structured identifiers
(email, phone, patient ID) plus a configurable known-names list.
Limitation: free-text names not in the list are missed -- production systems
use NER models. That gap is on the roadmap, and the README says so.
"""

import re

# Fictional people who appear in the synthetic corpus. In a real deployment
# this list would come from a patient/staff directory or an NER model.
KNOWN_NAMES = ["Asha Verma", "Rohan Mehta"]

_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[REDACTED_EMAIL]"),
    # Indian mobile-style numbers, with or without +91 and spacing.
    (re.compile(r"\+?\d{2}[\s-]?\d{5}[\s-]?\d{5}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\bPT-\d{3,}\b"), "[REDACTED_PATIENT_ID]"),
]


def redact(text: str, known_names: list[str] | None = None) -> str:
    """Return `text` with emails, phones, patient IDs and known names masked."""
    out = text
    for pattern, replacement in _PATTERNS:
        out = pattern.sub(replacement, out)
    for name in known_names if known_names is not None else KNOWN_NAMES:
        out = re.sub(re.escape(name), "[REDACTED_NAME]", out, flags=re.IGNORECASE)
    return out
