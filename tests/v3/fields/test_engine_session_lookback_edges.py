"""Edges of the daily session lookback: grid choice, growing series and annualisation."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd
import pytest

from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.field_store import builtin_bar_field_definitions
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.field.types import FieldCadence, FieldObservation
from rivus.core.market_data.fields.instrument_meta import InstrumentMeta
from rivus.core.market_data.fields.types import (
    AlignmentPolicy,
    CarryRoute,
    ResolvedUniverse,
)
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid, Frequency
from rivus.core.research.ml.model_alpha_family import MLModelAlphaFamily
from rivus.core.research.ml.training_kinds import FeatureSourceKind
from rivus.core.strategies.pipeline.construction import ConstructedBookStrategy

STOCK = "tiingo_iex:AAPL"
COIN = "okx_perp:BTC-USDT-SWAP"
ENGINE_GRID = BarGrid(Frequency.D_1, MarketCalendar.CONTINUOUS)


def _utc(month: int, day: int, hour: int = 0) -> datetime:
    return datetime(2023, month, day, hour, tzinfo=timezone.utc)


def _bar(day: datetime, value: float) -> Bar:
    return Bar(STOCK, day, Frequency.D_1, value, value, value, value, 1.0)


def _context(store: FieldStore, asof: datetime) -> DataContext:
    universe = ResolvedUniverse((STOCK,), (STOCK,), {STOCK: InstrumentMeta(STOCK)})
    return DataContext(timestamp=asof, universe=universe, _store=store, bar_grid=ENGINE_GRID)


def test_an_intraday_equity_read_keeps_the_engine_grid() -> None:
    hourly = BarGrid(Frequency.H_1, MarketCalendar.CONTINUOUS)
    asof = _utc(3, 4, 15)

    assert hourly.instrument_window(STOCK, asof) == (hourly, asof)


def test_a_naive_asof_is_refused() -> None:
    with pytest.raises(ValueError, match="tz-aware"):
        ENGINE_GRID.instrument_window(STOCK, datetime(2023, 3, 4))


@pytest.mark.parametrize("second_hour", [21, 0])
def test_a_bar_arriving_after_a_read_is_read(tmp_path: Path, second_hour: int) -> None:
    # Close-stamped history, so the store reads a projection of it; then one more bar.
    bars = [_bar(_utc(3, d, 21), n) for n, d in enumerate((1, 2, 3), 1)]
    store = FieldStore(
        {d.name: d for d in builtin_bar_field_definitions()},
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(live_bars={STOCK: {"1d": bars}}, carry_route=CarryRoute.ENGINE),
    )
    assert _context(store, _utc(3, 4)).get_field(STOCK, "close", 3) == [1.0, 2.0, 3.0]

    bars.append(_bar(_utc(3, 6, second_hour), 4.0))

    assert _context(store, _utc(3, 7)).get_field(STOCK, "close", 3) == [2.0, 3.0, 4.0]


def test_an_external_field_read_on_a_weekend_ends_on_a_session(tmp_path: Path) -> None:
    definition = FieldDefinition(
        name="ext_daily",
        cadence=FieldCadence.BAR,
        alignment_policy=AlignmentPolicy.LAST_IN_GRID,
        carry=UNBOUNDED_CARRY,
        description="test field",
    )
    store = FieldStore(
        {"ext_daily": definition},
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.ENGINE),
    )
    rows = [FieldObservation(_utc(3, d), float(n)) for n, d in enumerate((1, 2, 3), 1)]
    store.append_many(STOCK, "ext_daily", rows)

    # 2023-03-05 is a Sunday.
    values = _context(store, _utc(3, 5)).get_field(STOCK, "ext_daily", 2)

    assert len(values) == 2 and values[0] == 3.0 and math.isnan(values[1])


def test_the_latest_score_of_a_session_date_wins(tmp_path: Path) -> None:
    stamps = [_utc(3, 1), _utc(3, 2, 5), _utc(3, 2, 21), _utc(3, 3, 21)]
    family = SimpleNamespace(
        _alpha_series={(STOCK, "a"): (pd.DatetimeIndex(stamps).as_unit("ns").asi8, np.arange(4.0))},
        _feature_set={FeatureSourceKind.RAW_OHLCV},
        _grid_window_key=None,
    )
    store = FieldStore(
        {d.name: d for d in builtin_bar_field_definitions()},
        location=FieldStoreLocation(root=tmp_path),
    )

    window = MLModelAlphaFamily._alpha_window(
        cast(MLModelAlphaFamily, family),
        _context(store, stamps[-1]),
        STOCK,
        "a",
        stamps[-1],
        3,
    )

    assert window == [0.0, 2.0, 3.0]


def _vol_scale(freq: str, names: tuple[str, ...]) -> float:
    book = SimpleNamespace(_target_vol=0.1, _vt_n=4, _vt_basis="basket", _vt_max=1000.0, _freq=freq)
    closes = {name: [100.0, 101.0, 99.0, 102.0, 100.0] for name in names}
    scores = {name: 1.0 for name in names}
    weights = {name: 1.0 / len(names) for name in names}
    return ConstructedBookStrategy._vol_scale(
        cast(ConstructedBookStrategy, book), closes, scores, weights, {}
    )


def test_only_a_daily_all_equity_book_annualises_over_trading_days() -> None:
    crypto = _vol_scale("1d", (COIN,))
    equity = _vol_scale("1d", (STOCK,))
    mixed = _vol_scale("1d", (STOCK, COIN))

    assert equity / crypto == pytest.approx(math.sqrt(365 / 252))
    assert mixed == pytest.approx(crypto)
    assert _vol_scale("1h", (STOCK,)) == pytest.approx(_vol_scale("1h", (COIN,)))
