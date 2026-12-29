"""XSHG session helpers: the only place the PIT package touches the exchange calendar."""

from __future__ import annotations

import pandas as pd

from rivus.core.market_data.trading_calendar import MarketCalendar, calendar_through


def _calendar(through: str):
    return calendar_through(MarketCalendar.XSHG, pd.Timestamp(through))


def sessions_in_range(start: str, end: str) -> list[str]:
    days = _calendar(end).sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))
    return [d.strftime("%Y-%m-%d") for d in days]


def is_session(day: str) -> bool:
    return bool(_calendar(day).is_session(pd.Timestamp(day)))


def last_session() -> str:
    """The calendar's last session: a notice on/after it has no computable next session."""
    # Any recorded date: the calendar's bound is fixed.
    return _calendar("1990-12-31").last_session.strftime("%Y-%m-%d")


def available_from(day: str) -> str:
    """
    First XSHG session strictly after ``day`` (``next_expected_session`` would return ``day``).
    """
    calendar = _calendar(day)
    following = pd.Timestamp(day) + pd.Timedelta(days=1)
    if following < calendar.first_session:
        # Before the calendar window (EM history reaches 2006-04): any in-window as-of date is
        # later than this announcement, so the next calendar day is a safe visibility date.
        return following.strftime("%Y-%m-%d")
    if following > calendar.last_session:
        raise ValueError(
            f"{day}: after the XSHG calendar's last session {calendar.last_session:%Y-%m-%d}"
        )
    return calendar.date_to_session(following, direction="next").strftime("%Y-%m-%d")
