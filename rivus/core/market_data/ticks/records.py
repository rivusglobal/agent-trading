"""Tick / depth / gap records for the historical tick archive.

``Decimal`` precision, exchange timestamps, partitioned per instrument x UTC day of
the print (``utc_day()``). Gaps are recorded, never interpolated.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from enum import StrEnum

# A single (price, size) order-book level.
BookLevel = tuple[Decimal, Decimal]


class TickRecordKind(StrEnum):
    """Kinds of records persisted in the tick archive."""

    TRADE = "trade"
    BOOK_L2 = "book_l2"
    GAP = "gap"


class TickChannel(StrEnum):
    """Venue public WebSocket channels the capture service subscribes to."""

    TRADES = "trades"
    BOOKS = "books"


def _require_utc(ts: datetime, field_name: str) -> None:
    """Reject naive timestamps — every archived record is UTC-anchored."""
    if ts.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware (UTC), got naive: {ts!r}")


def utc_day_str(ts: datetime) -> str:
    """UTC calendar-day partition key (``YYYY-MM-DD``) for an exchange timestamp."""
    return ts.astimezone(timezone.utc).strftime("%Y-%m-%d")


@dataclass(frozen=True)
class TradeTick:
    """A single executed trade print."""

    instrument_id: str
    timestamp: datetime  # Exchange timestamp (UTC, tz-aware)
    sequence: int
    price: Decimal
    size: Decimal
    side: str  # "buy" | "sell" (aggressor side, as reported by the exchange)
    trade_id: str

    def __post_init__(self) -> None:
        _require_utc(self.timestamp, "timestamp")

    def utc_day(self) -> str:
        return utc_day_str(self.timestamp)


@dataclass(frozen=True)
class BookL2Tick:
    """An L2 order-book snapshot/increment for one instrument at one timestamp."""

    instrument_id: str
    timestamp: datetime  # Exchange timestamp (UTC, tz-aware)
    sequence: int
    bids: list[BookLevel]  # [(price, size), ...] descending by price
    asks: list[BookLevel]  # [(price, size), ...] ascending by price
    checksum: str | None = None

    def __post_init__(self) -> None:
        _require_utc(self.timestamp, "timestamp")

    def utc_day(self) -> str:
        return utc_day_str(self.timestamp)


@dataclass(frozen=True)
class GapRecord:
    """A window ``[gap_start, gap_end)`` where the capture feed was disconnected.

    Recorded explicitly so replay can fail loud rather than emit bars across
    missing data. Never interpolated.
    """

    instrument_id: str
    channel: TickChannel
    gap_start: datetime  # UTC, tz-aware — last known-good moment before the gap
    gap_end: datetime  # UTC, tz-aware — first known-good moment after the gap
    reason: str

    def __post_init__(self) -> None:
        _require_utc(self.gap_start, "gap_start")
        _require_utc(self.gap_end, "gap_end")
        if self.gap_end <= self.gap_start:
            raise ValueError(
                f"gap_end ({self.gap_end}) must be strictly after gap_start ({self.gap_start})"
            )

    def utc_day(self) -> str:
        """Gaps are keyed by the day of their start."""
        return utc_day_str(self.gap_start)

    def duration_seconds(self) -> float:
        return (self.gap_end - self.gap_start).total_seconds()
