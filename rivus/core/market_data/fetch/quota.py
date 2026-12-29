"""Vendor quota exhaustion: the window a spent quota resets on and the observed response markers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final


class QuotaWindow(StrEnum):
    """HOURLY / DAILY resume on a window boundary. MONTHLY_* and UNKNOWN have no auto-resume
    instant: the run is deferred indefinitely and an operator must act."""

    HOURLY = "hourly"
    DAILY = "daily"
    MONTHLY_BANDWIDTH = "monthly_bandwidth"
    MONTHLY_UNIQUE_SYMBOLS = "monthly_unique_symbols"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class QuotaMarker:
    """``body_fragment`` is matched case-insensitively against the vendor's raw response body
    (not against a caller-worded message) and only for ``provider_name`` + ``http_status``."""

    provider_name: str
    http_status: int
    body_fragment: str
    window: QuotaWindow


# Only responses actually observed belong here. A 429 whose body matches nothing below is an
# ordinary rate limit (bounded retry), never a quota wait. Add an entry only with the vendor's
# real text; do not invent texts for the other QuotaWindow values.
#
# Empty on purpose: no vendor is treated as a spent quota. Tiingo (paid Commercial plan) enforces
# its own limits and its 429 is an ordinary rate-limited failure with backoff.
KNOWN_QUOTA_MARKERS: Final[tuple[QuotaMarker, ...]] = ()


def match_quota_marker(provider_name: str, http_status: int, body: str) -> QuotaMarker | None:
    """The known marker this response matches, or ``None`` (an ordinary fault, never a guess)."""
    lowered = body.lower()
    for marker in KNOWN_QUOTA_MARKERS:
        if (
            marker.provider_name == provider_name
            and marker.http_status == http_status
            and marker.body_fragment.lower() in lowered
        ):
            return marker
    return None
