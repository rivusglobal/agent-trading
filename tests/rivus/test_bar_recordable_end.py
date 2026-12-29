"""Recordable coverage end: whole-bar lag for continuous markets and exchange-close finality for
calendar-bound daily series."""

from __future__ import annotations

import datetime as dt

import pytest

from rivus.core.market_data.bars.freshness import (
    BAR_COMPLETENESS_LAG,
    EQUITY_SESSION_FINALITY_DELAY,
    latest_final_session,
    recordable_coverage_end,
    series_key_recordable_end,
)
from rivus.core.market_data.series.identity import SeriesId

_UTC = dt.timezone.utc
_INSTRUMENT = "okx_swap:BTC-USDT-SWAP"
_US = "tiingo_iex:AAPL"
_US_GENERIC = "us_equity:SPY"
_ASHARE = "ashare_equity:600519.SH"


def _utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> dt.datetime:
    return dt.datetime(year, month, day, hour, minute, tzinfo=_UTC)


def test_daily_end_floors_to_utc_midnight_inside_the_lag() -> None:
    now = dt.datetime(2026, 12, 10, 6, 11, tzinfo=_UTC)
    assert recordable_coverage_end(_INSTRUMENT, now, "1d") == dt.datetime(2026, 12, 9, tzinfo=_UTC)


def test_daily_bar_becomes_recordable_once_its_end_clears_the_lag() -> None:
    now = dt.datetime(2026, 12, 11, 0, 0, tzinfo=_UTC)
    assert recordable_coverage_end(_INSTRUMENT, now, "1d") == dt.datetime(2026, 12, 10, tzinfo=_UTC)


def test_hourly_end_floors_to_the_hour() -> None:
    now = dt.datetime(2026, 12, 10, 6, 11, tzinfo=_UTC)
    assert recordable_coverage_end(_INSTRUMENT, now, "1h") == dt.datetime(
        2026, 12, 9, 6, tzinfo=_UTC
    )


@pytest.mark.parametrize(
    ("instrument_id", "now", "expected_session"),
    [
        # EST normal close 21:00Z + 4h = 01:00Z next day (Tuesday 06:00Z requires Monday).
        (_US, _utc(2026, 12, 15, 0, 59), _utc(2026, 12, 11)),
        (_US, _utc(2026, 12, 15, 1, 0), _utc(2026, 12, 14)),
        (_US, _utc(2026, 12, 15, 6, 0), _utc(2026, 12, 14)),
        # Friday Dec 18 rollover on Saturday Dec 19 (EST 21:00Z + 4h = Sat 01:00Z).
        (_US, _utc(2026, 12, 19, 0, 59), _utc(2026, 12, 17)),
        (_US, _utc(2026, 12, 19, 1, 0), _utc(2026, 12, 18)),
        (_US, _utc(2026, 12, 19, 6, 0), _utc(2026, 12, 18)),
        # EDT normal close 20:00Z + 4h = 00:00Z next day.
        (_US, _utc(2026, 6, 29, 23, 59), _utc(2026, 6, 26)),
        (_US, _utc(2026, 6, 30, 0, 0), _utc(2026, 6, 29)),
        # EST early close (Black Friday 2026-11-27 13:00 EST = 18:00Z + 4h = 22:00Z).
        (_US, _utc(2026, 11, 27, 21, 59), _utc(2026, 11, 25)),
        (_US, _utc(2026, 11, 27, 22, 0), _utc(2026, 11, 27)),
        # EDT early close (2025-07-03 13:00 EDT = 17:00Z + 4h = 21:00Z).
        (_US, _utc(2025, 7, 3, 20, 59), _utc(2025, 7, 2)),
        (_US, _utc(2025, 7, 3, 21, 0), _utc(2025, 7, 3)),
        # Holiday (MLK Day 2026-01-19): Tuesday morning still expects Friday 2026-01-16.
        (_US_GENERIC, _utc(2026, 1, 20, 11, 0), _utc(2026, 1, 16)),
        # XSHG close 07:00Z + 4h = 11:00Z.
        (_ASHARE, _utc(2026, 12, 14, 10, 59), _utc(2026, 12, 11)),
        (_ASHARE, _utc(2026, 12, 14, 11, 0), _utc(2026, 12, 14)),
    ],
)
def test_calendar_bound_daily_recordable_end_follows_exchange_close_finality(
    instrument_id: str, now: dt.datetime, expected_session: dt.datetime
) -> None:
    assert EQUITY_SESSION_FINALITY_DELAY == dt.timedelta(hours=4)
    assert latest_final_session(instrument_id, now) == expected_session
    expected_end = expected_session + dt.timedelta(days=1)
    assert recordable_coverage_end(instrument_id, now, "1d") == expected_end
    series_key = SeriesId(instrument_id, "1d").coverage_key
    assert series_key_recordable_end(series_key, now) == expected_end


def test_series_key_recordable_end_preserves_24h_lag_for_crypto_and_equity_intraday() -> None:
    now = dt.datetime(2026, 12, 15, 6, 0, tzinfo=_UTC)
    assert series_key_recordable_end(SeriesId(_INSTRUMENT, "1d").coverage_key, now) == (
        now - BAR_COMPLETENESS_LAG
    )
    assert series_key_recordable_end(SeriesId(_US, "1h").coverage_key, now) == (
        now - BAR_COMPLETENESS_LAG
    )
