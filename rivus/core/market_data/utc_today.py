"""The UTC calendar date: the one clock basket coverage reads (a start is never "future" by
timezone)."""

from __future__ import annotations

from datetime import date, datetime, timezone


def utc_today() -> date:
    return datetime.now(timezone.utc).date()
