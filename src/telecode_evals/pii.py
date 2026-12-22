"""Phone and e-mail detection by regular expressions (no external calls, SPEC §7.1)."""

from __future__ import annotations

import re

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# International or local phone numbers: at least 10 digits with optional separators.
PHONE_RE = re.compile(r"(?<![\w])(?:\+?\d[\s\-().]*){10,15}(?![\w])")


def find_pii(text: str) -> list[str]:
    """Return the kinds of personal data found in ``text`` (``email``, ``phone``)."""
    found: list[str] = []
    if EMAIL_RE.search(text):
        found.append("email")
    for match in PHONE_RE.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if 10 <= len(digits) <= 15:
            found.append("phone")
            break
    return found
