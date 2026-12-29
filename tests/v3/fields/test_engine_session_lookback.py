"""A daily engine lookback on an exchange-calendar instrument counts sessions."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd
import pytest

from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.market_data.catalog.field_store import builtin_bar_field_definitions
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.fields.errors import MixedCalendarLookbackError
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.instrument_meta import InstrumentMeta
from rivus.core.market_data.fields.types import CarryRoute, ResolvedUniverse
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid, Frequency
from rivus.core.research.ml.model_alpha_family import MLModelAlphaFamily
from rivus.core.research.ml.training_kinds import FeatureSourceKind

ONE_DAY = timedelta(days=1)
ENGINE_GRID = BarGrid(Frequency.D_1, MarketCalendar.CONTINUOUS)


def _utc(month: int, day: int, year: int = 2023) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


def _context(tmp_path, series: dict[str, list[datetime]], asof: datetime) -> DataContext:
    """The engine's route and grid; each name's closes are numbered by position."""
    live = {
        name: {"1d": [Bar(name, d, Frequency.D_1, n, n, n, n, 1.0) for n, d in enumerate(days, 1)]}
        for name, days in series.items()
    }
    store = FieldStore(
        {d.name: d for d in builtin_bar_field_definitions()},
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(live_bars=live, carry_route=CarryRoute.ENGINE),
    )
    names = tuple(series)
    universe = ResolvedUniverse(names, names, {n: InstrumentMeta(n) for n in names})
    return DataContext(timestamp=asof, universe=universe, _store=store, bar_grid=ENGINE_GRID)


def _read(
    tmp_path, instrument_id: str, days: list[datetime], asof: datetime, lookback: int
) -> list[float]:
    ctx = _context(tmp_path, {instrument_id: days}, asof)
    return ctx.get_field(instrument_id, "close", lookback)


@pytest.mark.parametrize(
    ("instrument_id", "calendar"),
    [
        ("ashare_equity:600519.SH", MarketCalendar.XSHG),
        ("tiingo_iex:AAPL", MarketCalendar.XNYS),
    ],
)
@pytest.mark.parametrize("stamp_hour", [0, 21])
def test_lookback_is_the_trailing_sessions(tmp_path, instrument_id, calendar, stamp_hour) -> None:
    sessions = BarGrid(Frequency.D_1, calendar).points_in_range(_utc(1, 3), _utc(6, 30))
    days = [s + timedelta(hours=stamp_hour) for s in sessions]
    # Every decision instant, so weekends, holidays and mid-week bars are all covered.
    for last in range(20, len(days)):
        window = _read(tmp_path, instrument_id, days, days[last] + ONE_DAY, 20)
        assert window == [float(n) for n in range(last - 18, last + 2)]


def test_continuous_venue_still_counts_elapsed_days(tmp_path) -> None:
    days = [_utc(3, d) for d in (1, 2, 3, 6, 7)]  # 4 and 5 are holes
    window = _read(tmp_path, "okx_perp:BTC-USDT-SWAP", days, _utc(3, 7) + ONE_DAY, 6)
    assert window == [2.0, 3.0, 3.0, 3.0, 4.0, 5.0]


@pytest.mark.parametrize("instrument_id", ["ashare_equity:600519.SH", "tiingo_iex:AAPL"])
def test_reads_past_the_exchange_calendar_record(tmp_path, instrument_id) -> None:
    # 2027-01-04..08 are weekdays after XSHG's last recorded session (2026-12-31).
    days = [_utc(12, 30, 2026), _utc(12, 31, 2026)] + [_utc(1, d, 2027) for d in (4, 5, 6)]
    window = _read(tmp_path, instrument_id, days, _utc(1, 6, 2027) + ONE_DAY, 4)
    assert window == [2.0, 3.0, 4.0, 5.0]


@pytest.mark.parametrize(
    ("instrument_id", "start"),
    [("ashare_equity:600519.SH", _utc(1, 2, 1992)), ("tiingo_iex:AAPL", _utc(1, 2, 1970))],
)
def test_old_history_does_not_depend_on_the_run_date(instrument_id, start) -> None:
    grid, end = ENGINE_GRID.instrument_window(instrument_id, start + timedelta(days=60))
    window = grid.points_ending_at(end, 30)
    assert len(window) == 30 and start < window[0] < window[-1] == end


@pytest.mark.parametrize("other", ["okx_perp:BTC-USDT-SWAP", "tiingo_iex:AAPL"])
def test_a_second_calendar_refuses_a_session_lookback(tmp_path, other) -> None:
    days = [_utc(3, d) for d in (1, 2, 3, 6, 7)]
    stock = "ashare_equity:600519.SH"
    ctx = _context(tmp_path, {stock: days, other: days}, _utc(3, 7) + ONE_DAY)
    with pytest.raises(MixedCalendarLookbackError, match="XSHG"):
        ctx.get_field(stock, "close", 2)
    # One slot is the latest value: nothing to misalign.
    assert ctx.get_field(stock, "close", 1) == [5.0]


def test_a_crypto_read_in_a_mixed_universe_is_unchanged(tmp_path) -> None:
    days = [_utc(3, d) for d in (1, 2, 3, 6, 7)]
    coin = "okx_perp:BTC-USDT-SWAP"
    ctx = _context(tmp_path, {coin: days, "tiingo_iex:AAPL": days}, _utc(3, 7) + ONE_DAY)
    assert ctx.get_field(coin, "close", 3) == [3.0, 4.0, 5.0]


def _score_window(tmp_path, stamps: list[datetime], row_at: datetime, lookback: int) -> list[float]:
    """The ML family's stored-score history on the engine grid; scores numbered by position."""
    stock = "tiingo_iex:AAPL"
    scores = np.arange(1.0, len(stamps) + 1)
    family = SimpleNamespace(
        _alpha_series={(stock, "a"): (pd.DatetimeIndex(stamps).as_unit("ns").asi8, scores)},
        _feature_set={FeatureSourceKind.RAW_OHLCV},
        _grid_window_key=None,
    )
    ctx = _context(tmp_path, {stock: stamps}, row_at)
    return MLModelAlphaFamily._alpha_window(
        cast(MLModelAlphaFamily, family), ctx, stock, "a", row_at, lookback
    )


# UTC midnight, New York midnight and the New York close.
@pytest.mark.parametrize("stamp_hour", [0, 5, 21])
def test_ml_score_window_matches_scores_by_session_date(tmp_path, stamp_hour) -> None:
    stamps = [_utc(3, d) + timedelta(hours=stamp_hour) for d in (1, 2, 3, 6)]
    window = _score_window(tmp_path, stamps, stamps[-1], 3)
    np.testing.assert_array_equal(window, [2.0, 3.0, 4.0])


@pytest.mark.parametrize("stamp_hour", [0, 5, 21])
def test_ml_score_window_never_takes_a_later_score(tmp_path, stamp_hour) -> None:
    # A score row on Saturday 03-04: its session window ends on Monday 03-06, still unscored then.
    stamps = [_utc(3, d) + timedelta(hours=stamp_hour) for d in (2, 3, 4, 6)]
    window = _score_window(tmp_path, stamps, stamps[2], 3)
    np.testing.assert_array_equal(window, [1.0, 2.0, np.nan])
