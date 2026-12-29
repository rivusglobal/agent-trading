"""Tests for Tiingo EOD halted flat carry-forward bar filtering."""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import cast

import pandas as pd
import pytest
import requests

from rivus.adapters.local.http import BarRowSkipReason
from rivus.adapters.tiingo.adapter import (
    TIINGO_DAILY_CARRY_LOOKBACK_DAYS,
    TIINGO_HALT_CARRY_CLOSE_TOL,
    TIINGO_HALT_CARRY_MIN_CLOSE,
    TIINGO_HALT_CARRY_MIN_PRIOR_DOLLAR_RANGE,
    TIINGO_HALT_CARRY_MIN_PRIOR_RANGE_PCT,
    TIINGO_HALT_CARRY_MIN_PRIOR_VOLUME,
    TIINGO_HALT_CARRY_MIN_TRAILING_MEDIAN_VOLUME,
    TIINGO_HALT_CARRY_TRAILING_WINDOW,
    TiingoDailyBarObservation,
    TiingoIexBarFetchSource,
    _padded_daily_start,
    filter_halted_carry_forward_rows,
    is_halted_carry_forward_row,
)
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.signal import Signal, SignalType
from rivus.core.contracts.untradable_span import UntradableReason, UntradableSpan
from rivus.core.market_data.bars.bar_builder import Bar as EngineBar
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.catalog.index_membership import MembershipSchedule
from rivus.core.market_data.clients.bar_row_skip_collector import collect_skipped_bar_rows
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.trading_engine import TradingEngine


def _utc(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


def _eod_row(
    day: str,
    ohlc: tuple[float, float, float, float],
    volume: float,
    *,
    actions: tuple[float, float] = (1.0, 0.0),
    adj_volume: float | None = None,
) -> dict[str, object]:
    open_px, high_px, low_px, close_px = ohlc
    split_factor, div_cash = actions
    return {
        "date": f"{day}T00:00:00.000Z",
        "open": open_px,
        "high": high_px,
        "low": low_px,
        "close": close_px,
        "volume": volume,
        "adjClose": close_px,
        "adjVolume": volume if adj_volume is None else adj_volume,
        "splitFactor": split_factor,
        "divCash": div_cash,
    }


def _obs(
    day: tuple[int, int, int],
    ohlc: tuple[float, float, float, float],
    volume: float,
    *,
    actions: tuple[float, float] = (1.0, 0.0),
) -> TiingoDailyBarObservation:
    open_px, high_px, low_px, close_px = ohlc
    split_factor, div_cash = actions
    return TiingoDailyBarObservation(
        timestamp=_utc(*day),
        open=open_px,
        high=high_px,
        low=low_px,
        close=close_px,
        volume=volume,
        split_factor=split_factor,
        div_cash=div_cash,
    )


class _FakeResponse:
    ok = True
    status_code = 200

    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows

    def json(self) -> list[dict[str, object]]:
        return self._rows


class _FakeTiingoSession:
    def __init__(self, daily_rows: list[dict[str, object]]) -> None:
        self._daily_rows = daily_rows
        self.daily_requests: list[tuple[str, str]] = []

    def get(
        self,
        url: str,
        *,
        params: dict[str, str],
        headers: dict[str, str] | None = None,
        timeout: int = 20,
    ) -> _FakeResponse:
        del url, headers, timeout
        self.daily_requests.append((params["startDate"], params["endDate"]))
        inside = [
            row
            for row in self._daily_rows
            if not isinstance(row.get("date"), str)
            or params["startDate"] <= str(row["date"])[:10] <= params["endDate"]
        ]
        return _FakeResponse(inside)


def _sivbq_eod_rows() -> list[dict[str, object]]:
    return [
        _eod_row("2023-03-08", (268.00, 270.00, 263.00, 267.83), 2_500_000.0),
        _eod_row("2023-03-09", (167.00, 170.00, 92.25, 106.04), 33_570_000.0),
        _eod_row("2023-03-10", (106.04, 106.04, 106.04, 106.04), 11_485_729.0),
        _eod_row("2023-03-13", (106.04, 106.04, 106.04, 106.04), 2_404.0),
        _eod_row("2023-03-14", (106.04, 106.04, 106.04, 106.04), 6.0),
        _eod_row("2023-03-21", (106.04, 106.04, 106.04, 106.04), 4.0),
        _eod_row("2023-03-28", (0.53, 0.74, 0.01, 0.40), 25_000_000.0),
        _eod_row("2023-03-29", (0.42, 0.55, 0.35, 0.45), 18_000_000.0),
    ]


def test_sivbq_halt_replay_drops_all_four_carry_rows_and_keeps_active_sessions() -> None:
    session = _FakeTiingoSession(_sivbq_eod_rows())
    source = TiingoIexBarFetchSource(
        api_key="test-key",
        session=cast(requests.Session, session),
    )

    with collect_skipped_bar_rows() as skipped:
        bars = source.fetch_window("tiingo_iex:SIVBQ", _utc(2023, 3, 8), _utc(2023, 3, 29), "1d")

    assert [bar.timestamp.date() for bar in bars] == [
        date(2023, 3, 8),
        date(2023, 3, 9),
        date(2023, 3, 28),
    ]
    assert [bar.close for bar in bars] == pytest.approx([267.83, 106.04, 0.40])
    assert skipped == {BarRowSkipReason.HALTED_CARRY_FORWARD.value: 4}

    audit = source.fetch_corporate_action_audit(
        "tiingo_iex:SIVBQ", _utc(2023, 3, 8), _utc(2023, 3, 29)
    )
    assert [bar.timestamp.date() for bar in audit] == [
        date(2023, 3, 8),
        date(2023, 3, 9),
        date(2023, 3, 28),
    ]


def test_frcb_halt_drops_carry_row_and_keeps_sub_penny_otc_bar() -> None:
    rows = [
        _eod_row("2023-04-28", (5.80, 6.00, 2.385, 3.51), 176_850_000.0),
        _eod_row("2023-05-01", (3.51, 3.51, 3.51, 3.51), 18_241_527.0),
        _eod_row("2023-05-03", (0.396, 0.488, 0.295, 0.3336), 50_000_000.0),
        _eod_row("2026-12-23", (0.0002, 0.0004, 0.0002, 0.0003), 200_000.0),
        _eod_row("2026-12-24", (0.0003, 0.0003, 0.0003, 0.0003), 43_130.0),
    ]
    session = _FakeTiingoSession(rows)
    source = TiingoIexBarFetchSource(
        api_key="test-key",
        session=cast(requests.Session, session),
    )

    with collect_skipped_bar_rows() as halt_skipped:
        halt_bars = source.fetch_window(
            "tiingo_iex:FRCB", _utc(2023, 4, 28), _utc(2023, 5, 4), "1d"
        )
    assert [bar.timestamp.date() for bar in halt_bars] == [date(2023, 4, 28), date(2023, 5, 3)]
    assert [bar.close for bar in halt_bars] == pytest.approx([3.51, 0.3336])
    assert halt_skipped == {BarRowSkipReason.HALTED_CARRY_FORWARD.value: 1}

    with collect_skipped_bar_rows() as otc_skipped:
        otc_bars = source.fetch_window(
            "tiingo_iex:FRCB", _utc(2026, 12, 23), _utc(2026, 12, 25), "1d"
        )
    assert [bar.timestamp.date() for bar in otc_bars] == [date(2026, 12, 23), date(2026, 12, 24)]
    assert otc_bars[-1].close == pytest.approx(0.0003)
    assert otc_skipped == {}


def test_incremental_single_day_fetch_pads_lookback_without_double_counting_skips() -> None:
    rows = [
        _eod_row("2023-03-07", (270.0, 272.0, 265.0, 268.0), 0.0, adj_volume=0.0),
        *_sivbq_eod_rows(),
    ]
    session = _FakeTiingoSession(rows)
    source = TiingoIexBarFetchSource(
        api_key="test-key",
        session=cast(requests.Session, session),
    )

    with collect_skipped_bar_rows() as skipped:
        bars = source.fetch_window("tiingo_iex:SIVBQ", _utc(2023, 3, 21), _utc(2023, 3, 22), "1d")

    expected_start = (
        date(2023, 3, 21) - timedelta(days=TIINGO_DAILY_CARRY_LOOKBACK_DAYS)
    ).isoformat()
    assert session.daily_requests == [(expected_start, "2023-03-22")]
    assert bars == []
    assert skipped == {BarRowSkipReason.HALTED_CARRY_FORWARD.value: 1}


def test_daily_lookback_padding_clamps_safely_near_min_date() -> None:
    session = _FakeTiingoSession([])
    source = TiingoIexBarFetchSource(
        api_key="test-key",
        session=cast(requests.Session, session),
    )

    bars = source.fetch_window("tiingo_iex:EARLY", _utc(1, 1, 10), _utc(1, 1, 20), "1d")

    assert bars == []
    assert session.daily_requests == [("0001-01-01", "0001-01-20")]


@pytest.mark.parametrize(
    ("start_ts", "expected"),
    [
        (
            pd.Timestamp("2026-01-15T00:00:00Z").as_unit("ns"),
            datetime(2025, 12, 11, 0, 0, tzinfo=timezone.utc),
        ),
        (
            pd.Timestamp("2026-01-15T22:00:00", tz="America/New_York").as_unit("ns"),
            datetime(2025, 12, 12, 3, 0, tzinfo=timezone.utc),
        ),
        (
            pd.Timestamp("2026-01-15T00:00:00").as_unit("ns"),
            datetime(2025, 12, 11, 0, 0, tzinfo=timezone.utc),
        ),
        (
            pd.Timestamp("1677-09-22T00:00:00Z").as_unit("ns"),
            datetime(1677, 8, 18, 0, 0, tzinfo=timezone.utc),
        ),
    ],
)
def test_padded_daily_start_accepts_pandas_timestamp_without_ns_overflow(
    start_ts: pd.Timestamp,
    expected: datetime,
) -> None:
    padded = _padded_daily_start(start_ts)

    assert type(padded) is datetime
    assert padded == expected


def test_fetch_window_and_audit_accept_nanosecond_pandas_timestamps() -> None:
    session = _FakeTiingoSession(_sivbq_eod_rows())
    source = TiingoIexBarFetchSource(
        api_key="test-key",
        session=cast(requests.Session, session),
    )
    start_ts = pd.Timestamp("2023-03-21T00:00:00Z").as_unit("ns")
    end_ts = pd.Timestamp("2023-03-29T00:00:00Z").as_unit("ns")

    with collect_skipped_bar_rows() as skipped:
        bars = source.fetch_window("tiingo_iex:SIVBQ", start_ts, end_ts, "1d")

    expected_start = (
        date(2023, 3, 21) - timedelta(days=TIINGO_DAILY_CARRY_LOOKBACK_DAYS)
    ).isoformat()
    assert session.daily_requests == [(expected_start, "2023-03-29")]
    assert [bar.timestamp.date() for bar in bars] == [date(2023, 3, 28)]
    assert [bar.close for bar in bars] == pytest.approx([0.40])
    assert skipped == {BarRowSkipReason.HALTED_CARRY_FORWARD.value: 1}

    audit = source.fetch_corporate_action_audit("tiingo_iex:SIVBQ", start_ts, end_ts)
    assert [bar.timestamp.date() for bar in audit] == [date(2023, 3, 28)]
    assert len(session.daily_requests) == 1


def test_padded_daily_start_and_fetch_window_handle_datetime_subclass_min_subtraction() -> None:
    class _MinOverflowDatetime(datetime):
        def __sub__(self, other: object) -> datetime | timedelta:
            if isinstance(other, datetime) and other.year == 1:
                raise OverflowError("datetime.min subtraction overflow")
            if isinstance(other, datetime):
                return datetime.__sub__(self, other)
            if isinstance(other, timedelta):
                return datetime.__sub__(self, other)
            return NotImplemented

    start_sub = _MinOverflowDatetime(2023, 3, 21, tzinfo=timezone.utc)
    end_sub = _MinOverflowDatetime(2023, 3, 29, tzinfo=timezone.utc)
    padded = _padded_daily_start(start_sub)
    assert type(padded) is datetime
    assert padded == datetime(2023, 2, 14, 0, 0, tzinfo=timezone.utc)

    early_sub = _MinOverflowDatetime(1, 1, 10, tzinfo=timezone.utc)
    assert _padded_daily_start(early_sub) == datetime.min.replace(tzinfo=timezone.utc)

    session = _FakeTiingoSession(_sivbq_eod_rows())
    source = TiingoIexBarFetchSource(
        api_key="test-key",
        session=cast(requests.Session, session),
    )
    bars = source.fetch_window("tiingo_iex:SIVBQ", start_sub, end_sub, "1d")
    assert [bar.timestamp.date() for bar in bars] == [date(2023, 3, 28)]
    assert session.daily_requests == [("2023-02-14", "2023-03-29")]


def test_filter_sorts_chronologically_and_handles_duplicate_dates() -> None:
    unsorted = [
        _obs((2023, 3, 21), (106.04, 106.04, 106.04, 106.04), 4.0),
        _obs((2023, 3, 10), (106.04, 106.04, 106.04, 106.04), 11_485_729.0),
        _obs((2023, 3, 10), (106.04, 106.04, 106.04, 106.04), 11_485_729.0),
        _obs((2023, 3, 9), (167.00, 170.00, 92.25, 106.04), 33_570_000.0),
        _obs((2023, 3, 28), (0.53, 0.74, 0.01, 0.40), 25_000_000.0),
    ]
    kept, skipped = filter_halted_carry_forward_rows(unsorted)

    assert [row.timestamp.date() for row in kept] == [date(2023, 3, 9), date(2023, 3, 28)]
    assert [d.observation.timestamp.date() for d in skipped] == [
        date(2023, 3, 10),
        date(2023, 3, 10),
        date(2023, 3, 21),
    ]
    assert all(d.prior_active.timestamp.date() == date(2023, 3, 9) for d in skipped)

    # Duplicate active rows on the same date must not occupy multiple slots in the 5-day window.
    duplicate_active = [
        _obs((2023, 4, 1), (20.0, 21.0, 19.0, 20.0), 10_000.0),
        _obs((2023, 4, 2), (20.0, 21.0, 19.0, 20.0), 10_000.0),
        _obs((2023, 4, 3), (20.0, 21.0, 19.0, 20.0), 10_000.0),
        _obs((2023, 4, 4), (20.0, 21.0, 19.0, 20.0), 200_000.0),
        _obs((2023, 4, 4), (20.0, 21.0, 19.0, 20.0), 200_000.0),
        _obs((2023, 4, 5), (20.0, 20.0, 20.0, 20.0), 10_000.0),
    ]
    kept_dup, skipped_dup = filter_halted_carry_forward_rows(duplicate_active)
    assert len(skipped_dup) == 0
    assert kept_dup[-1].timestamp.date() == date(2023, 4, 5)


@pytest.mark.parametrize(
    ("label", "prior", "candidate", "volumes"),
    [
        (
            "tbill_etf_sgov",
            _obs((2023, 3, 9), (100.19, 100.21, 100.19, 100.20), 5_000_000.0),
            _obs((2023, 3, 10), (100.20, 100.20, 100.20, 100.20), 4_500_000.0),
            (5_000_000.0,),
        ),
        (
            "pinned_merger_arb",
            _obs((2023, 3, 9), (94.95, 95.05, 94.955, 95.00), 2_000_000.0),
            _obs((2023, 3, 10), (95.00, 95.00, 95.00, 95.00), 1_500_000.0),
            (2_000_000.0,),
        ),
        (
            "illiquid_microcap_supn",
            _obs((2023, 3, 9), (29.00, 30.50, 29.00, 30.00), 20.0),
            _obs((2023, 3, 10), (30.00, 30.00, 30.00, 30.00), 15.0),
            (10.0, 20.0, 20.0, 35.0, 20.0),
        ),
        (
            "split_day",
            _obs((2023, 3, 9), (100.0, 105.0, 95.0, 100.0), 1_000_000.0),
            _obs((2023, 3, 10), (100.0, 100.0, 100.0, 100.0), 500_000.0, actions=(2.0, 0.0)),
            (1_000_000.0,),
        ),
        (
            "dividend_day",
            _obs((2023, 3, 9), (100.0, 105.0, 95.0, 100.0), 1_000_000.0),
            _obs((2023, 3, 10), (100.0, 100.0, 100.0, 100.0), 500_000.0, actions=(1.0, 0.25)),
            (1_000_000.0,),
        ),
        (
            "nan_candidate_close",
            _obs((2023, 3, 9), (100.0, 105.0, 95.0, 100.0), 1_000_000.0),
            _obs((2023, 3, 10), (math.nan, math.nan, math.nan, math.nan), 100_000.0),
            (1_000_000.0,),
        ),
        (
            "inf_prices",
            _obs((2023, 3, 9), (100.0, math.inf, 95.0, math.inf), 1_000_000.0),
            _obs((2023, 3, 10), (math.inf, math.inf, math.inf, math.inf), 100_000.0),
            (1_000_000.0,),
        ),
        (
            "nan_trailing_volume",
            _obs((2023, 3, 9), (100.0, 105.0, 95.0, 100.0), 1_000_000.0),
            _obs((2023, 3, 10), (100.0, 100.0, 100.0, 100.0), 100_000.0),
            (math.nan, 1_000_000.0),
        ),
        (
            "nan_last_active_volume",
            _obs((2023, 3, 9), (100.0, 105.0, 95.0, 100.0), math.nan),
            _obs((2023, 3, 10), (100.0, 100.0, 100.0, 100.0), 100_000.0),
            (1_000_000.0,),
        ),
        (
            "inf_last_active_volume",
            _obs((2023, 3, 9), (100.0, 105.0, 95.0, 100.0), math.inf),
            _obs((2023, 3, 10), (100.0, 100.0, 100.0, 100.0), 100_000.0),
            (1_000_000.0,),
        ),
    ],
)
def test_zero_fp_negative_controls_are_kept(
    label: str,
    prior: TiingoDailyBarObservation,
    candidate: TiingoDailyBarObservation,
    volumes: tuple[float, ...],
) -> None:
    assert is_halted_carry_forward_row(candidate, prior, volumes) is False, label


@pytest.mark.parametrize(
    ("label", "trailing_obs", "volumes", "expected"),
    [
        (
            "trailing_median_range_exact_threshold",
            (
                _obs((2023, 3, 7), (100.0, 100.4, 100.0, 100.0), 100_000.0),
                _obs((2023, 3, 8), (100.0, 100.5, 100.0, 100.0), 100_000.0),
                _obs((2023, 3, 9), (100.0, 101.0, 100.0, 100.0), 100_000.0),
            ),
            (100_000.0, 100_000.0, 100_000.0),
            True,
        ),
        (
            "trailing_median_range_just_below_threshold",
            (
                _obs((2023, 3, 7), (100.0, 100.4, 100.0, 100.0), 100_000.0),
                _obs((2023, 3, 8), (100.0, 100.499, 100.0, 100.0), 100_000.0),
                _obs((2023, 3, 9), (100.0, 101.0, 100.0, 100.0), 100_000.0),
            ),
            (100_000.0, 100_000.0, 100_000.0),
            False,
        ),
        (
            "trailing_even_median_range_exact_threshold",
            (
                _obs((2023, 3, 8), (100.0, 100.25, 100.0, 100.0), 100_000.0),
                _obs((2023, 3, 9), (100.0, 100.75, 100.0, 100.0), 100_000.0),
            ),
            (100_000.0, 100_000.0),
            True,
        ),
        (
            "trailing_even_median_range_below_threshold",
            (
                _obs((2023, 3, 8), (100.0, 100.25, 100.0, 100.0), 100_000.0),
                _obs((2023, 3, 9), (100.0, 100.749, 100.0, 100.0), 100_000.0),
            ),
            (100_000.0, 100_000.0),
            False,
        ),
        (
            "zero_flat_bars_in_trailing_window",
            (
                _obs((2023, 3, 8), (100.0, 101.0, 99.0, 100.0), 100_000.0),
                _obs((2023, 3, 9), (100.0, 102.0, 98.0, 100.0), 100_000.0),
            ),
            (100_000.0, 100_000.0),
            True,
        ),
        (
            "one_exact_flat_bar_in_trailing_window",
            (
                _obs((2023, 3, 7), (100.0, 100.0, 100.0, 100.0), 100_000.0),
                _obs((2023, 3, 8), (100.0, 102.0, 98.0, 100.0), 100_000.0),
                _obs((2023, 3, 9), (100.0, 102.0, 98.0, 100.0), 100_000.0),
            ),
            (100_000.0, 100_000.0, 100_000.0),
            False,
        ),
        (
            "one_within_tolerance_flat_bar_in_trailing_window",
            (
                _obs(
                    (2023, 3, 7),
                    (100.0, 100.0 + 50.0 * TIINGO_HALT_CARRY_CLOSE_TOL, 100.0, 100.0),
                    100_000.0,
                ),
                _obs((2023, 3, 8), (100.0, 102.0, 98.0, 100.0), 100_000.0),
                _obs((2023, 3, 9), (100.0, 102.0, 98.0, 100.0), 100_000.0),
            ),
            (100_000.0, 100_000.0, 100_000.0),
            False,
        ),
        (
            "last_active_volume_exact_threshold",
            (
                _obs((2023, 3, 7), (100.0, 102.0, 98.0, 100.0), 200_000.0),
                _obs((2023, 3, 8), (100.0, 102.0, 98.0, 100.0), 200_000.0),
                _obs(
                    (2023, 3, 9),
                    (100.0, 102.0, 98.0, 100.0),
                    TIINGO_HALT_CARRY_MIN_PRIOR_VOLUME,
                ),
            ),
            (200_000.0, 200_000.0, TIINGO_HALT_CARRY_MIN_PRIOR_VOLUME),
            True,
        ),
        (
            "last_active_volume_just_below_threshold",
            (
                _obs((2023, 3, 7), (100.0, 102.0, 98.0, 100.0), 200_000.0),
                _obs((2023, 3, 8), (100.0, 102.0, 98.0, 100.0), 200_000.0),
                _obs((2023, 3, 9), (100.0, 102.0, 98.0, 100.0), 49_999.9),
            ),
            (200_000.0, 200_000.0, 49_999.9),
            False,
        ),
        (
            "nan_in_trailing_active_observations",
            (
                _obs((2023, 3, 8), (100.0, math.nan, 98.0, 100.0), 100_000.0),
                _obs((2023, 3, 9), (100.0, 102.0, 98.0, 100.0), 100_000.0),
            ),
            (100_000.0, 100_000.0),
            False,
        ),
        (
            "inverted_high_low_in_trailing_active_observations",
            (
                _obs((2023, 3, 8), (100.0, 98.0, 102.0, 100.0), 100_000.0),
                _obs((2023, 3, 9), (100.0, 102.0, 98.0, 100.0), 100_000.0),
            ),
            (100_000.0, 100_000.0),
            False,
        ),
        (
            "empty_trailing_active_observations",
            (),
            (100_000.0,),
            False,
        ),
    ],
)
def test_tightened_predicate_boundaries(
    label: str,
    trailing_obs: tuple[TiingoDailyBarObservation, ...],
    volumes: tuple[float, ...],
    expected: bool,
) -> None:
    prior = (
        trailing_obs[-1]
        if trailing_obs
        else _obs((2023, 3, 9), (100.0, 102.0, 98.0, 100.0), 100_000.0)
    )
    candidate = _obs((2023, 3, 10), (100.0, 100.0, 100.0, 100.0), 10.0)
    assert (
        is_halted_carry_forward_row(
            candidate,
            prior,
            volumes,
            trailing_active_observations=trailing_obs,
        )
        is expected
    ), label


@pytest.mark.parametrize(
    ("prior", "candidate", "volumes", "expected"),
    [
        (
            _obs((2023, 3, 9), (0.99, 1.05, 0.95, 0.9999), 100_000.0),
            _obs((2023, 3, 10), (0.9999, 0.9999, 0.9999, 0.9999), 50_000.0),
            (100_000.0,),
            False,
        ),
        (
            _obs(
                (2023, 3, 9),
                (
                    1.0,
                    1.0 + TIINGO_HALT_CARRY_MIN_PRIOR_DOLLAR_RANGE,
                    1.0,
                    TIINGO_HALT_CARRY_MIN_CLOSE,
                ),
                TIINGO_HALT_CARRY_MIN_TRAILING_MEDIAN_VOLUME,
            ),
            _obs((2023, 3, 10), (1.0, 1.0, 1.0, 1.0), 10.0),
            (TIINGO_HALT_CARRY_MIN_TRAILING_MEDIAN_VOLUME,),
            True,
        ),
        (
            _obs((2023, 3, 9), (1.0, 1.0299, 1.0, 1.0), 100_000.0),
            _obs((2023, 3, 10), (1.0, 1.0, 1.0, 1.0), 10.0),
            (100_000.0,),
            False,
        ),
        (
            _obs(
                (2023, 3, 9),
                (100.0, 100.0 + 100.0 * TIINGO_HALT_CARRY_MIN_PRIOR_RANGE_PCT, 100.0, 100.0),
                100_000.0,
            ),
            _obs((2023, 3, 10), (100.0, 100.0, 100.0, 100.0), 10.0),
            (100_000.0,),
            True,
        ),
        (
            _obs((2023, 3, 9), (100.0, 100.499, 100.0, 100.0), 100_000.0),
            _obs((2023, 3, 10), (100.0, 100.0, 100.0, 100.0), 10.0),
            (100_000.0,),
            False,
        ),
        (
            _obs((2023, 3, 9), (100.0, 105.0, 95.0, 100.0), 49_999.0),
            _obs((2023, 3, 10), (100.0, 100.0, 100.0, 100.0), 10.0),
            (49_999.0,),
            False,
        ),
        (
            _obs((2023, 3, 9), (100.0, 105.0, 95.0, 100.0), 50_000.0),
            _obs((2023, 3, 10), (100.0, 100.0, 100.0, 100.0), 10.0),
            (50_000.0,),
            True,
        ),
        (
            _obs((2023, 3, 9), (100.0, 105.0, 95.0, 100.0), 100_000.0),
            _obs((2023, 3, 10), (100.01, 100.01, 100.01, 100.01), 10.0),
            (100_000.0,),
            False,
        ),
    ],
)
def test_exact_threshold_boundaries(
    prior: TiingoDailyBarObservation,
    candidate: TiingoDailyBarObservation,
    volumes: tuple[float, ...],
    expected: bool,
) -> None:
    assert is_halted_carry_forward_row(candidate, prior, volumes) is expected


def test_sbny_halt_drops_march_2023_crash_carries_and_keeps_2024_thin_otc_row() -> None:
    rows = [
        _eod_row("2023-03-06", (112.00, 114.50, 110.20, 111.80), 1_450_000.0),
        _eod_row("2023-03-07", (111.50, 113.00, 108.40, 109.10), 1_820_000.0),
        _eod_row("2023-03-08", (109.00, 110.80, 105.50, 106.40), 2_310_000.0),
        _eod_row("2023-03-09", (105.00, 106.20, 89.00, 90.76), 5_900_000.0),
        _eod_row("2023-03-10", (82.00, 86.50, 57.17, 70.00), 16_400_000.0),
        _eod_row("2023-03-13", (70.00, 70.00, 70.00, 70.00), 2_605.0),
        _eod_row("2023-03-24", (70.00, 70.00, 70.00, 70.00), 1.0),
        _eod_row("2023-03-28", (0.20, 0.25, 0.08, 0.13), 12_500_000.0),
        _eod_row("2024-10-28", (1.24, 1.24, 1.24, 1.24), 800.0),
        _eod_row("2024-10-29", (1.22, 1.26, 1.21, 1.25), 62_000.0),
        _eod_row("2024-10-30", (1.24, 1.28, 1.23, 1.25), 58_000.0),
        _eod_row("2024-10-31", (1.23, 1.27, 1.22, 1.25), 14_200.0),
        _eod_row("2024-11-01", (1.25, 1.25, 1.25, 1.25), 359.0),
    ]
    session = _FakeTiingoSession(rows)
    source = TiingoIexBarFetchSource(
        api_key="test-key",
        session=cast(requests.Session, session),
    )

    with collect_skipped_bar_rows() as halt_skipped:
        halt_bars = source.fetch_window(
            "tiingo_iex:SBNY", _utc(2023, 3, 6), _utc(2023, 3, 29), "1d"
        )
    assert [bar.timestamp.date() for bar in halt_bars] == [
        date(2023, 3, 6),
        date(2023, 3, 7),
        date(2023, 3, 8),
        date(2023, 3, 9),
        date(2023, 3, 10),
        date(2023, 3, 28),
    ]
    assert halt_bars[-1].close == pytest.approx(0.13)
    assert halt_skipped == {BarRowSkipReason.HALTED_CARRY_FORWARD.value: 2}

    with collect_skipped_bar_rows() as otc_skipped:
        otc_bars = source.fetch_window(
            "tiingo_iex:SBNY", _utc(2024, 10, 28), _utc(2024, 11, 2), "1d"
        )
    assert [bar.timestamp.date() for bar in otc_bars] == [
        date(2024, 10, 28),
        date(2024, 10, 29),
        date(2024, 10, 30),
        date(2024, 10, 31),
        date(2024, 11, 1),
    ]
    assert otc_bars[-1].close == pytest.approx(1.25)
    assert otc_skipped == {}


def test_spac_low_trailing_median_range_is_kept_despite_last_active_wick() -> None:
    rows = [
        _obs((2026, 12, 1), (10.12, 10.13, 10.12, 10.12), 120_000.0),
        _obs((2026, 12, 2), (10.12, 10.14, 10.12, 10.13), 110_000.0),
        _obs((2026, 12, 3), (10.13, 10.15, 10.13, 10.13), 95_000.0),
        _obs((2026, 12, 4), (10.13, 10.15, 10.12, 10.13), 105_000.0),
        _obs((2026, 12, 5), (10.12, 10.20, 10.12, 10.13), 115_000.0),
        _obs((2026, 12, 7), (10.13, 10.13, 10.13, 10.13), 180.0),
    ]
    kept, skipped = filter_halted_carry_forward_rows(rows)

    assert skipped == ()
    assert [row.timestamp.date() for row in kept] == [row.timestamp.date() for row in rows]


def test_trailing_active_flat_bar_blocks_flagging_and_respects_same_date_overwrite() -> None:
    rows = [
        _obs((2026, 12, 1), (10.10, 10.10, 10.10, 10.10), 100_000.0),
        _obs((2026, 12, 2), (10.10, 10.22, 10.08, 10.15), 110_000.0),
        _obs((2026, 12, 3), (10.15, 10.28, 10.12, 10.20), 120_000.0),
        _obs((2026, 12, 4), (10.20, 10.35, 10.18, 10.25), 130_000.0),
        _obs((2026, 12, 5), (10.25, 10.40, 10.22, 10.30), 140_000.0),
        _obs((2026, 12, 5), (10.25, 10.40, 10.22, 10.30), 140_000.0),
        _obs((2026, 12, 6), (10.30, 10.30, 10.30, 10.30), 250.0),
    ]
    kept, skipped = filter_halted_carry_forward_rows(rows)
    assert skipped == ()
    assert kept[-1].timestamp.date() == date(2026, 12, 6)

    # Once five non-flat active sessions evict the earlier flat bar, a halt carry is caught.
    evicted = [
        _obs((2026, 12, 1), (10.10, 10.10, 10.10, 10.10), 100_000.0),
        _obs((2026, 12, 2), (10.10, 10.22, 10.08, 10.15), 110_000.0),
        _obs((2026, 12, 3), (10.15, 10.28, 10.12, 10.20), 120_000.0),
        _obs((2026, 12, 4), (10.20, 10.35, 10.18, 10.25), 130_000.0),
        _obs((2026, 12, 5), (10.25, 10.40, 10.22, 10.30), 140_000.0),
        _obs((2026, 12, 6), (10.30, 10.45, 10.26, 10.35), 150_000.0),
        _obs((2026, 12, 7), (10.35, 10.35, 10.35, 10.35), 12.0),
        _obs((2026, 12, 8), (10.35, 10.35, 10.35, 10.35), 4.0),
    ]
    kept_evicted, skipped_evicted = filter_halted_carry_forward_rows(evicted)
    assert [d.observation.timestamp.date() for d in skipped_evicted] == [
        date(2026, 12, 7),
        date(2026, 12, 8),
    ]
    assert all(
        d.trailing_median_range_pct is not None
        and d.trailing_median_range_pct >= TIINGO_HALT_CARRY_MIN_PRIOR_RANGE_PCT
        for d in skipped_evicted
    )
    assert kept_evicted[-1].timestamp.date() == date(2026, 12, 6)


@pytest.mark.parametrize("last_active_volume", [1_339.0, 24_316.0])
def test_thin_last_active_volume_is_kept_even_when_block_prints_raise_median(
    last_active_volume: float,
) -> None:
    rows = [
        _obs((2017, 11, 2), (18.20, 18.60, 18.10, 18.40), 250_000.0),
        _obs((2017, 11, 3), (18.40, 18.80, 18.30, 18.50), 220_000.0),
        _obs((2017, 11, 6), (18.50, 18.90, 18.40, 18.60), 210_000.0),
        _obs((2017, 11, 7), (18.60, 18.95, 18.50, 18.70), 30_000.0),
        _obs((2017, 11, 8), (18.70, 19.00, 18.60, 18.80), last_active_volume),
        _obs((2017, 11, 9), (18.80, 18.80, 18.80, 18.80), 679.0),
    ]
    kept, skipped = filter_halted_carry_forward_rows(rows)

    assert skipped == ()
    assert kept[-1].timestamp.date() == date(2017, 11, 9)


def test_trailing_median_window_uses_only_last_five_active_sessions() -> None:
    assert TIINGO_HALT_CARRY_TRAILING_WINDOW == 5
    rows = [
        _obs((2023, 3, 1), (50.0, 52.0, 48.0, 50.0), 500_000.0),
        _obs((2023, 3, 2), (50.0, 52.0, 48.0, 50.0), 500_000.0),
        _obs((2023, 3, 3), (50.0, 52.0, 48.0, 50.0), 500_000.0),
        _obs((2023, 3, 6), (50.0, 52.0, 48.0, 50.0), 10_000.0),
        _obs((2023, 3, 7), (50.0, 52.0, 48.0, 50.0), 10_000.0),
        _obs((2023, 3, 8), (50.0, 52.0, 48.0, 50.0), 10_000.0),
        _obs((2023, 3, 9), (50.0, 50.0, 50.0, 50.0), 10_000.0),
    ]
    kept, skipped = filter_halted_carry_forward_rows(rows)
    assert len(skipped) == 0
    assert kept[-1].timestamp.date() == date(2023, 3, 9)


class _BuyOnceStrategy(StrategyBase):
    def __init__(self, instrument_id: str, buy_day: date) -> None:
        self._instrument_id = instrument_id
        self._buy_day = buy_day

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        if (context.timestamp - timedelta(days=1)).date() != self._buy_day:
            return []
        return [
            Signal(
                signal_id="buy-sivbq",
                strategy_id="buy-once",
                instrument_id=self._instrument_id,
                timestamp=context.timestamp,
                confidence=1.0,
                signal_type=SignalType.TARGET_QUANTITY,
                value=Decimal("100"),
            )
        ]


def test_engine_leaver_exit_waits_through_halt_and_fills_on_otc_resumption() -> None:
    sivbq = "us_equity:SIVBQ"
    stayer = "us_equity:AAPL"
    session = _FakeTiingoSession(_sivbq_eod_rows())
    source = TiingoIexBarFetchSource(
        api_key="test-key",
        session=cast(requests.Session, session),
    )
    fetched = source.fetch_window("tiingo_iex:SIVBQ", _utc(2023, 3, 8), _utc(2023, 3, 30), "1d")
    sivbq_by_day = {
        bar.timestamp.date(): EngineBar(
            instrument_id=sivbq,
            timestamp=bar.timestamp,
            frequency=Frequency.D_1,
            open=bar.open,
            high=bar.high,
            low=bar.low,
            close=bar.close,
            volume=bar.volume,
            trade_count=1,
            is_sealed=True,
        )
        for bar in fetched
    }
    assert sorted(sivbq_by_day) == [
        date(2023, 3, 8),
        date(2023, 3, 9),
        date(2023, 3, 28),
        date(2023, 3, 29),
    ]

    membership = MembershipSchedule.from_snapshots(
        [
            (date(2023, 3, 1), frozenset({"SIVBQ", "AAPL"})),
            (date(2023, 3, 15), frozenset({"AAPL"})),
        ]
    )
    halt_span = UntradableSpan(
        instrument_id=sivbq,
        frequency="1d",
        start=_utc(2023, 3, 10),
        end=_utc(2023, 3, 28),
        reason=UntradableReason.NO_VENDOR_BARS,
    )
    engine = TradingEngine(
        strategy=_BuyOnceStrategy(sivbq, date(2023, 3, 8)),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("100000"),
            primary_frequency="1d",
            frequencies=["1d"],
            universe_membership=membership,
            untradable_spans=(halt_span,),
        ),
    )

    session_days = [
        date(2023, 3, 8),
        date(2023, 3, 9),
        date(2023, 3, 10),
        date(2023, 3, 13),
        date(2023, 3, 14),
        date(2023, 3, 15),
        date(2023, 3, 21),
        date(2023, 3, 28),
        date(2023, 3, 29),
    ]
    for day in session_days:
        step_bars = [
            EngineBar(
                instrument_id=stayer,
                timestamp=_utc(day.year, day.month, day.day),
                frequency=Frequency.D_1,
                open=150.0,
                high=152.0,
                low=149.0,
                close=151.0,
                volume=10_000_000.0,
                trade_count=1,
                is_sealed=True,
            )
        ]
        if day in sivbq_by_day:
            step_bars.append(sivbq_by_day[day])
        engine.process_step(step_bars)

    sivbq_trades = [trade for trade in engine.trades if trade.instrument_id == sivbq]
    assert len(sivbq_trades) == 2
    entry_trade, exit_trade = sivbq_trades
    assert entry_trade.quantity == Decimal("100")
    assert entry_trade.price == Decimal("167")
    assert exit_trade.quantity == Decimal("-100")
    assert exit_trade.reason == "index_leaver_exit"
    assert exit_trade.timestamp >= _utc(2023, 3, 29)
    assert Decimal("0.40") <= exit_trade.price <= Decimal("0.53")
    assert (exit_trade.price - Decimal("106.04")) / Decimal("106.04") < Decimal("-0.99")
