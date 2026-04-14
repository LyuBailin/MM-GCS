"""
Patient ID extraction / normalization utilities.

This module is dependency-light on purpose so it can be imported in tests
without requiring FastAPI or other server-only deps.
"""

from __future__ import annotations

import re
from typing import Optional


_KNOWN_YEAR_TOKENS = {"2019", "2024", "2025", "2026"}


def strip_leading_zeros(num: str | int | None) -> Optional[str]:
    """Normalize numeric identifiers so they match clinical JSON keys (e.g. '001' -> '1')."""
    if num is None:
        return None
    num = str(num)
    if not num:
        return None
    if not num.isdigit():
        return num
    stripped = num.lstrip("0")
    return stripped if stripped != "" else "0"


def extract_patient_id(value: str | int | None) -> Optional[str]:
    """
    Extract a stable numeric patient id from various frontend/backoffice identifiers.

    Examples:
      - "GC2019-001_01" -> "1"
      - "Surgery_2019_1-437-1(13).jpg" -> "437"
      - "001" -> "1"
      - "159" -> "159"
    """
    if value is None:
        return None
    s = str(value)
    if not s:
        return None

    # Student package naming: GC2019-280_05 -> 280
    m = re.search(r"GC\d{4}-(\d+)", s, flags=re.IGNORECASE)
    if m:
        return strip_leading_zeros(m.group(1))

    # Legacy naming: "1-437-1" -> 437 (middle token is patient id in 2019 clinical tables)
    m = re.search(r"\b\d+-([0-9]{1,6})-\d+\b", s)
    if m:
        return strip_leading_zeros(m.group(1))

    # Generic fallback: choose the longest numeric token, excluding known cohort years when possible.
    all_digits = re.findall(r"\d+", s)
    if not all_digits:
        return None
    filtered = [d for d in all_digits if d not in _KNOWN_YEAR_TOKENS] or all_digits
    picked = max(filtered, key=len)
    return strip_leading_zeros(picked)


# Backwards-compatible name used by existing endpoints.
extract_longest_id = extract_patient_id

