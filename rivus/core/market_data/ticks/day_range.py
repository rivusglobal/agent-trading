"""Skip an empty day in a tick-archive day range instead of aborting the range.

An empty day logs ``tick_range_day_skipped`` and is kept in ``skipped``; the range
fails only if no day had data. Any other error propagates at once, so a bad key cannot
burn paid vendor calls across the range.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable

logger = logging.getLogger(__name__)

#: Consecutive empty days, with NOTHING usable yet, after which the range is given up on. A
#: weekend plus a holiday is at most ~4 empty days, so 10 means a wrong symbol / dataset /
#: window, not a calendar gap; failing here bounds the vendor calls a typo can spend.
MAX_LEADING_EMPTY_DAYS = 10


class EmptyDayError(RuntimeError):
    """The vendor returned no records for one requested UTC day (never synthesize)."""


class NoUsableDayError(RuntimeError):
    """Every day in the requested range was empty: nothing usable remains."""


@dataclass(frozen=True)
class SkippedDay:
    day: date
    reason: str


def _clean(text: str) -> str:
    """One bounded line: control characters (a request-supplied symbol) cannot forge log lines."""
    return "".join(c if c.isprintable() else "?" for c in text)[:300]


def run_day_range(
    download_day: Callable[[date], int],
    start_day: date,
    end_day: date,
    *,
    label: str,
    skipped: list[SkippedDay],
) -> int:
    """Total records written over the inclusive range; empty days land in ``skipped``."""
    if end_day < start_day:
        raise ValueError(f"end_day {end_day} is before start_day {start_day}")
    total = 0
    usable_days = 0
    leading_empty = 0
    cur = start_day
    while cur <= end_day:
        try:
            written = download_day(cur)
        except EmptyDayError as exc:
            reason = _clean(str(exc))
            skipped.append(SkippedDay(day=cur, reason=reason))
            logger.warning(
                "tick_range_day_skipped",
                extra={"label": _clean(label), "day": cur.isoformat(), "reason": reason},
            )
            if usable_days == 0:
                leading_empty += 1
                if leading_empty >= MAX_LEADING_EMPTY_DAYS:
                    raise NoUsableDayError(
                        f"{_clean(label)}: the first {leading_empty} requested days were all "
                        f"empty ({start_day.isoformat()}..{cur.isoformat()}); not walking on to "
                        f"{end_day.isoformat()} (wrong symbol or dataset, or start the range "
                        f"nearer the first listing date); first: {skipped[0].reason}"
                    ) from exc
        else:
            total += written
            usable_days += 1
        cur += timedelta(days=1)
    if usable_days == 0:
        raise NoUsableDayError(
            f"{_clean(label)}: all {len(skipped)} requested day(s) were empty "
            f"({start_day.isoformat()}..{end_day.isoformat()}); first: {skipped[0].reason}"
        )
    return total
