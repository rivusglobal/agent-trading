"""A span where one instrument of a run has no bars, so it cannot trade."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Sequence


class UntradableReason(StrEnum):
    NOT_YET_LISTED = "not_yet_listed"
    NO_VENDOR_BARS = "no_vendor_bars"
    NO_TRADING_OR_DATA = "no_trading_or_data"
    SUSPENDED = "suspended"
    DELISTED = "delisted"


@dataclass(frozen=True)
class UntradableSpan:
    """``[start, end)`` in bar-open time; ``end`` None is the rest of the run. ``frequency`` is the
    bar series that is empty."""

    instrument_id: str
    frequency: str
    start: datetime
    end: datetime | None
    reason: UntradableReason

    def covers(self, at: datetime) -> bool:
        return self.start <= at and (self.end is None or at < self.end)

    def to_row(self) -> dict[str, str | None]:
        return {
            "instrument_id": self.instrument_id,
            "frequency": self.frequency,
            "start": self.start.isoformat(),
            "end": None if self.end is None else self.end.isoformat(),
            "reason": self.reason.value,
        }

    @classmethod
    def from_row(cls, row: dict[str, str | None]) -> UntradableSpan:
        end = row["end"]
        return cls(
            str(row["instrument_id"]),
            str(row["frequency"]),
            datetime.fromisoformat(str(row["start"])),
            None if end is None else datetime.fromisoformat(end),
            UntradableReason(str(row["reason"])),
        )


def tradable_coverage(
    spans: Sequence[UntradableSpan], universe_size: int, start: datetime
) -> list[dict[str, str | int]]:
    """``{"from", "tradable"}`` at the run start and at every instant the count changes."""
    instants = sorted(
        {start, *(t for s in spans for t in (s.start, s.end) if t is not None and t > start)}
    )
    rows: list[dict[str, str | int]] = []
    for at in instants:
        tradable = universe_size - len({s.instrument_id for s in spans if s.covers(at)})
        if not rows or rows[-1]["tradable"] != tradable:
            rows.append({"from": at.isoformat(), "tradable": tradable})
    return rows
