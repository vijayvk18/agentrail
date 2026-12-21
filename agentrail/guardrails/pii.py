"""PII redaction applied to tool outputs before they reach the model, and to final answers.

Covers common global identifiers plus Indian ones (PAN, Aadhaar, +91 mobiles).
Card numbers are Luhn-checked to avoid redacting order ids.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("AADHAAR", re.compile(r"\b[2-9][0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b")),
    ("PHONE", re.compile(
        r"(?<!\w)(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}\b"  # Indian mobile
        r"|\+\d{1,3}[\s-]?\d{3}[\s-]?\d{3}[\s-]?\d{4}\b"  # international
    )),
]


def _luhn_ok(digits: str) -> bool:
    nums = [int(c) for c in digits][::-1]
    total = sum(nums[0::2]) + sum(sum(divmod(2 * d, 10)) for d in nums[1::2])
    return total % 10 == 0


@dataclass
class RedactionResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def redacted(self) -> bool:
        return bool(self.counts)


def redact(text: str) -> RedactionResult:
    counts: dict[str, int] = {}

    for label, pattern in _PATTERNS:
        def _sub(m: re.Match[str], label: str = label) -> str:
            if label == "CARD":
                digits = re.sub(r"\D", "", m.group(0))
                if not (13 <= len(digits) <= 19 and _luhn_ok(digits)):
                    return m.group(0)
            counts[label] = counts.get(label, 0) + 1
            return f"[REDACTED_{label}]"

        text = pattern.sub(_sub, text)
    return RedactionResult(text=text, counts=counts)
