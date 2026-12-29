"""The stand-in log names each unrecorded date reached, once, and nothing inside the record."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import pytest

from rivus.adapters.akshare.ashare_pit import sessions as pit_sessions
from rivus.core.market_data.trading_calendar import (
    MarketCalendar,
    expected_session_dates,
    is_trading_session,
)

# Dates no other test asks about: the log is emitted once per date and process.


def _utc(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


def _logged(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.__dict__["date"]
        for record in caplog.records
        if "weekdays_stand_in_for_sessions" in record.getMessage()
    ]


def test_the_log_fires_once_per_date_past_the_record(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.ERROR)

    is_trading_session("ashare_equity:600519.SH", _utc(2026, 12, 31))
    assert _logged(caplog) == []

    expected_session_dates(_utc(2026, 12, 1), _utc(2029, 3, 7), MarketCalendar.XSHG)
    expected_session_dates(_utc(2026, 12, 1), _utc(2029, 3, 7), MarketCalendar.XSHG)
    pit_sessions.sessions_in_range("2026-12-01", "2029-03-08")
    pit_sessions.is_session("2029-03-09")

    assert _logged(caplog) == ["2029-03-07", "2029-03-08", "2029-03-09"]


def test_a_calendar_without_bounds_answers_decades_back() -> None:
    assert is_trading_session("tiingo_iex:AAPL", _utc(1995, 3, 1))
