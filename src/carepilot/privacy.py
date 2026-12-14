"""Remove protected health information (PHI) before any text leaves the agency's systems for an LLM.

Names are replaced with stable tokens (CLIENT_1, CAREGIVER_3) so the model can still reason about who is who,
and the mapping stays on our side so the final message can be re-personalised locally.
"""
from __future__ import annotations

import re

PHONE = re.compile(r"(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
DOB = re.compile(r"\b(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b")
ADDRESS = re.compile(r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s){1,3}(?:St|Street|Ave|Avenue|Rd|Road|Dr|Drive|Ln|Lane|Blvd|Ct|Way)\b\.?")
MEDICARE = re.compile(r"\b\d[A-Z][A-Z0-9]\d[A-Z][A-Z0-9]\d[A-Z]{2}\d{2}\b")  # MBI format


class Redactor:
    def __init__(self, names: dict[str, str] | None = None):
        """names: real name -> token, e.g. {"Margaret Ellis": "CLIENT_1"}."""
        self.names = dict(sorted((names or {}).items(), key=lambda kv: -len(kv[0])))
        self.reverse = {v: k for k, v in self.names.items()}

    def redact(self, text: str) -> str:
        for real, token in self.names.items():
            text = re.sub(re.escape(real), token, text, flags=re.IGNORECASE)
            first = real.split()[0]
            if len(first) > 2:
                text = re.sub(rf"\b{re.escape(first)}\b", token, text)
        for pat, tag in ((SSN, "[SSN]"), (MEDICARE, "[MEDICARE_ID]"), (EMAIL, "[EMAIL]"), (PHONE, "[PHONE]"),
                         (DOB, "[DOB]"), (ADDRESS, "[ADDRESS]")):
            text = pat.sub(tag, text)
        return text

    def restore(self, text: str) -> str:
        for token, real in sorted(self.reverse.items(), key=lambda kv: -len(kv[0])):
            text = text.replace(token, real)
        return text
