"""XSHG past the library's record (2026): announced 2027 closures, then weekdays, loudly."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import pandas as pd
import pytest
from exchange_calendars.errors import DateOutOfBounds

from rivus.adapters.akshare.ashare_pit import sessions as pit_sessions
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.trading_calendar import (
    MarketCalendar,
    exchange_calendar,
    expected_session_dates,
    is_trading_now,
    is_trading_session,
    last_expected_session,
    next_expected_session,
    session_close,
)
from rivus.core.research.features.bar.grid import BarGrid

ASHARE = "ashare_equity:600519.SH"
STAND_IN_EVENT = "weekdays_stand_in_for_sessions"


def _utc(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, tzinfo=timezone.utc)


def test_2027_closes_the_weekdays_of_the_state_council_notice() -> None:
    # Holiday ranges as the notice words them, weekends included.
    notice = [
        ("01-01", "01-03"),
        ("02-05", "02-13"),
        ("04-03", "04-05"),
        ("05-01", "05-05"),
        ("06-09", "06-09"),
        ("09-15", "09-15"),
        ("10-01", "10-07"),
    ]
    off = {day for a, b in notice for day in pd.date_range(f"2027-{a}", f"2027-{b}", tz="UTC")}
    sessions = expected_session_dates(_utc(2027, 1, 1), _utc(2027, 12, 31), MarketCalendar.XSHG)
    weekdays = pd.bdate_range("2027-01-01", "2027-12-31", tz="UTC")
    assert set(sessions) == set(weekdays) - off


def test_session_helpers_answer_in_2027() -> None:
    # 2027-01-01 is a holiday and 01-02/03 a weekend.
    assert is_trading_session(ASHARE, _utc(2027, 1, 4))
    assert not is_trading_session(ASHARE, _utc(2027, 1, 2))
    assert last_expected_session(ASHARE, _utc(2027, 1, 10)) == _utc(2027, 1, 8)
    assert next_expected_session(ASHARE, _utc(2027, 1, 2)) == _utc(2027, 1, 4)
    assert session_close(ASHARE, _utc(2027, 1, 4)) == _utc(2027, 1, 4, 7)
    assert is_trading_now(ASHARE, _utc(2027, 1, 4, 2))
    assert not is_trading_now(ASHARE, _utc(2027, 1, 4, 8))
    assert expected_session_dates(_utc(2026, 12, 31), _utc(2027, 1, 5), MarketCalendar.XSHG) == [
        _utc(2026, 12, 31),
        _utc(2027, 1, 4),
        _utc(2027, 1, 5),
    ]


def test_session_grid_crosses_the_end_of_the_record() -> None:
    grid = BarGrid(Frequency.D_1, MarketCalendar.XSHG)
    assert grid.points_ending_at(_utc(2027, 1, 4), 2) == [_utc(2026, 12, 31), _utc(2027, 1, 4)]
    positions = grid.session_positions(
        pd.DatetimeIndex([_utc(2026, 12, 31), _utc(2027, 1, 2), _utc(2027, 1, 4)])
    )
    assert positions.tolist() == [0, -1, 1]


def test_ashare_pit_visibility_crosses_the_end_of_the_record() -> None:
    assert pit_sessions.available_from("2027-01-01") == "2027-01-04"
    assert pit_sessions.is_session("2027-01-04")
    assert pit_sessions.sessions_in_range("2027-01-02", "2027-01-05") == [
        "2027-01-04",
        "2027-01-05",
    ]
    assert pit_sessions.last_session() > "2027-12-31"


def test_only_dates_past_the_known_holidays_use_the_stand_in_and_say_so(caplog) -> None:
    caplog.set_level(logging.ERROR)
    assert not is_trading_session(ASHARE, _utc(2026, 10, 5))  # recorded holiday
    assert not is_trading_session(ASHARE, _utc(2027, 10, 1))  # announced holiday
    assert STAND_IN_EVENT not in caplog.text
    # A date no other test asks about: the log is emitted once per date and process.
    assert is_trading_session(ASHARE, _utc(2028, 10, 2))  # National Day: the known cost
    assert STAND_IN_EVENT in caplog.text


@pytest.mark.parametrize("year", [2027, 2040])
def test_a_calendar_with_rule_based_holidays_keeps_them(year: int) -> None:
    assert not is_trading_session("tiingo_iex:AAPL", _utc(year, 12, 25))


def test_a_count_reaches_the_announced_closures_and_is_refused_after_them() -> None:
    calendar = exchange_calendar(MarketCalendar.XSHG)
    # 1 January is closed, 4 to 6 January are open: across the library's last year end.
    sessions = calendar.sessions_in_range(pd.Timestamp("2027-01-01"), pd.Timestamp("2027-01-06"))
    assert [day.day for day in sessions] == [4, 5, 6]
    with pytest.raises(DateOutOfBounds):
        calendar.sessions_in_range(pd.Timestamp("2027-12-01"), pd.Timestamp("2028-01-04"))
