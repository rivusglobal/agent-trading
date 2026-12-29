"""Exact-Decimal parsing for Polymarket US gateway responses.

Amounts ``{value, currency}`` use a strict rule: a JSON string or integer, never a float. Money
and quantities that arrive as JSON numbers (order quantities, balances) go through
``Decimal(str(x))`` (the shortest round-trip form of the float) and a finite, non-negative check.
Missing keys raise ``KeyError``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal

from rivus.adapters.polymarket_us.trading.constant import (
    POLYMARKET_US_SLUG_PATTERN,
    VENUE_US_CURRENCY,
)

_SLUG_RE = re.compile(POLYMARKET_US_SLUG_PATTERN)


def checked_slug(slug: str) -> str:
    if not _SLUG_RE.fullmatch(slug) or ".." in slug:
        raise ValueError(f"invalid Polymarket US slug {slug!r}")
    return slug


def _finite_non_negative(value: Decimal, field: str) -> Decimal:
    if not value.is_finite() or value < 0:
        raise ValueError(f"{field} must be a finite, non-negative number, got {value}")
    return value


def json_object(raw: object, field: str) -> Mapping[str, object]:
    if not isinstance(raw, Mapping):
        raise TypeError(f"{field} must be a JSON object, got {type(raw).__name__}")
    return raw


def json_string(raw: object, field: str) -> str:
    if not isinstance(raw, str):
        raise TypeError(f"{field} must be a JSON string, got {type(raw).__name__}")
    return raw


def amount(entry: object) -> Decimal:
    """Exact Decimal of a ``{value, currency}`` USD amount; a JSON float already lost precision."""
    raw = json_object(entry, "amount")
    if raw["currency"] != VENUE_US_CURRENCY:
        raise ValueError(f"expected USD amount, got currency {raw['currency']!r}")
    value = raw["value"]
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError(
            f"amount value must be a JSON string or integer, got {type(value).__name__}"
        )
    return _finite_non_negative(Decimal(value), "amount value")


def optional_amount(raw: Mapping[str, object], key: str) -> Decimal | None:
    return amount(raw[key]) if key in raw else None


def optional_signed_amount(raw: Mapping[str, object], key: str) -> Decimal | None:
    """A USD amount whose sign is NOT checked here (a commission may be a rebate); caller
    decides."""
    if key not in raw:
        return None
    entry = json_object(raw[key], key)
    if entry["currency"] != VENUE_US_CURRENCY:
        raise ValueError(f"{key} expected a USD amount, got currency {entry['currency']!r}")
    value = entry["value"]
    # Same accepted JSON types as ``amount`` (string or integer), sign left to the caller.
    return signed_string_decimal(str(value) if type(value) is int else value, key)


def number_decimal(raw: object, field: str) -> Decimal:
    """Decimal from a JSON number (int or float); strings and bools are refused."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(f"{field} must be a JSON number, got {type(raw).__name__}")
    return _finite_non_negative(Decimal(str(raw)), field)


def signed_string_decimal(raw: object, field: str) -> Decimal:
    """Finite Decimal from a JSON string, sign allowed (a NO position is negative)."""
    if not isinstance(raw, str):
        raise TypeError(f"{field} must be a JSON string, got {type(raw).__name__}")
    value = Decimal(raw)
    if not value.is_finite():
        raise ValueError(f"{field} must be finite, got {value}")
    return value


def aware_time(raw: object, field: str) -> datetime:
    if not isinstance(raw, str):
        raise TypeError(f"{field} must be an ISO-8601 string, got {type(raw).__name__}")
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must carry a timezone, got {raw!r}")
    return parsed


def signed_amount(raw: Mapping[str, object], key: str) -> Decimal:
    """Required USD amount at ``raw[key]`` whose sign is the caller's business (a cost may be <
    0)."""
    value = optional_signed_amount(raw, key)
    if value is None:
        raise KeyError(key)
    return value
