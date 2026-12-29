"""``IntradayBackfillOutcome`` — trustworthiness of one per-date cache entry."""

from __future__ import annotations

from enum import StrEnum


class IntradayBackfillOutcome(StrEnum):
    """Trustworthiness of one per-date intraday-backfill cache entry."""

    NONEMPTY = "nonempty"
    """Real specs found — the payload itself is the evidence."""

    CONFIRMED_EMPTY = "confirmed_empty"
    """Walk(s) terminated cleanly, zero specs — corroborated per the read rule
    in :mod:`intraday_backfill_disposition`."""

    UNCONFIRMED_EMPTY = "unconfirmed_empty"
    """Zero specs but the walk did not terminate cleanly — treat as cache miss."""
