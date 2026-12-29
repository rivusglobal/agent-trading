"""Native bar VWAP parsing, null-preserving shard persistence, OKX fallback, and venue refusal."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
from numpy.testing import assert_allclose

from rivus.adapters.alpaca.adapter import AlpacaEquityBarFetchSource
from rivus.adapters.local.http import VendorHttpResponse
from rivus.adapters.massive.bars import MassiveEquityBarFetchSource
from rivus.adapters.polygon.adapter import PolygonEquityBarFetchSource
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.bars.provider import (
    HistoricalBarProvider,
    _bar_shard_row,
    _merge_bar_rows_into_feather_bytes,
)
from rivus.core.market_data.bars.rest_conversion import convert_rest_bars_to_engine_bars
from rivus.core.market_data.catalog.field_store import _BUILTIN_BAR_FIELD_DEFINITIONS
from rivus.core.market_data.client import Bar as MarketDataBar
from rivus.core.market_data.fields.bar_field_unavailable_for_venue_error import (
    BarFieldUnavailableForVenueError,
)
from rivus.core.market_data.fields.bar_field_venue import require_bar_field_available
from rivus.core.market_data.fields.constant import FIELD_VWAP
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.types import CarryRoute
from rivus.core.market_data.history_seeder import HistorySeeder
from rivus.core.market_data.hooks.live_fetch_hook import BAR_NO_BACKFILL_ENV
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.research.features.bar.types import BarShardTarget

_START = datetime(2024, 6, 1, tzinfo=timezone.utc)
_END = datetime(2024, 6, 30, tzinfo=timezone.utc)
_DAY_1 = datetime(2024, 6, 3, tzinfo=timezone.utc)
_DAY_2 = datetime(2024, 6, 4, tzinfo=timezone.utc)
_DAY_3 = datetime(2024, 6, 5, tzinfo=timezone.utc)
_DAY_1_MS = int(datetime(2024, 6, 3, 4, 0, tzinfo=timezone.utc).timestamp() * 1000)
_DAY_2_MS = int(datetime(2024, 6, 4, 4, 0, tzinfo=timezone.utc).timestamp() * 1000)
_DAY_3_MS = int(datetime(2024, 6, 5, 4, 0, tzinfo=timezone.utc).timestamp() * 1000)


class _StaticSession:
    def __init__(self, body: dict[str, object]) -> None:
        self._text = json.dumps(body)

    def get(self, url, params, headers, timeout):
        del url, params, headers, timeout
        return VendorHttpResponse(200, self._text)


def test_massive_and_polygon_parse_native_vw_and_reject_invalid_values() -> None:
    payload: dict[str, object] = {
        "status": "OK",
        "results": [
            {
                "t": _DAY_1_MS,
                "o": 100.0,
                "h": 110.0,
                "l": 95.0,
                "c": 105.0,
                "v": 1000.0,
                "vw": 102.75,
            },
            {"t": _DAY_2_MS, "o": 105.0, "h": 112.0, "l": 101.0, "c": 108.0, "v": 500.0},
            {"t": _DAY_3_MS, "o": 108.0, "h": 115.0, "l": 104.0, "c": 110.0, "v": 0.0, "vw": 0.0},
        ],
    }

    massive_bars = MassiveEquityBarFetchSource(
        "test-key", session=_StaticSession(payload)
    ).fetch_window("massive_equity:AAPL", _START, _END, "1d")
    polygon_bars = PolygonEquityBarFetchSource(
        "test-key", session=_StaticSession(payload)
    ).fetch_window("polygon_equity:AAPL", _START, _END, "1d")

    for bars, expected_id in (
        (massive_bars, "massive_equity:AAPL"),
        (polygon_bars, "polygon_equity:AAPL"),
    ):
        assert [b.instrument_id for b in bars] == [expected_id] * 3
        assert bars[0].vwap == pytest.approx(102.75)
        assert bars[0].vwap != pytest.approx((110.0 + 95.0 + 105.0) / 3.0)
        assert bars[1].vwap is None
        assert bars[2].vwap is None


def test_alpaca_parses_native_vw_and_drops_non_positive_or_absent_values() -> None:
    payload: dict[str, object] = {
        "bars": {
            "NVDA": [
                {
                    "t": "2024-06-03T04:00:00Z",
                    "o": 120.0,
                    "h": 130.0,
                    "l": 118.0,
                    "c": 125.0,
                    "v": 2000.0,
                    "vw": 123.45,
                },
                {
                    "t": "2024-06-04T04:00:00Z",
                    "o": 125.0,
                    "h": 131.0,
                    "l": 122.0,
                    "c": 129.0,
                    "v": 1500.0,
                },
                {
                    "t": "2024-06-05T04:00:00Z",
                    "o": 129.0,
                    "h": 135.0,
                    "l": 126.0,
                    "c": 132.0,
                    "v": 100.0,
                    "vw": -1.5,
                },
            ]
        }
    }

    bars = AlpacaEquityBarFetchSource(
        "test-key", "test-secret", session=_StaticSession(payload)
    ).fetch_window("alpaca_equity:NVDA", _START, _END, "1d")

    assert len(bars) == 3
    assert bars[0].vwap == pytest.approx(123.45)
    assert bars[1].vwap is None
    assert bars[2].vwap is None


def test_bar_shard_round_trip_preserves_native_vwap_across_null_top_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(BAR_NO_BACKFILL_ENV, "1")
    instrument_id = "polygon_equity:AAPL"
    target = BarShardTarget(
        instrument_id=instrument_id,
        frequency="1d",
        month_key="202406",
        shard_key="test_shard",
        epoch=0,
    )

    initial_bar = MarketDataBar(
        instrument_id=instrument_id,
        timestamp=_DAY_1,
        open=100.0,
        high=110.0,
        low=95.0,
        close=105.0,
        volume=1000.0,
        vwap=102.75,
    )
    first_bytes = _merge_bar_rows_into_feather_bytes(
        None,
        [_bar_shard_row(initial_bar, instrument_id, pd.Timestamp(_DAY_1), None)],
        target,
    )

    # A later re-fetch lacking native vwap (None -> NaN) must not erase the stored vwap.
    top_up_without_vwap = MarketDataBar(
        instrument_id=instrument_id,
        timestamp=_DAY_1,
        open=100.0,
        high=110.0,
        low=95.0,
        close=105.0,
        volume=1000.0,
        vwap=None,
    )
    second_bar = MarketDataBar(
        instrument_id=instrument_id,
        timestamp=_DAY_2,
        open=105.0,
        high=112.0,
        low=101.0,
        close=108.0,
        volume=500.0,
        vwap=None,
    )
    merged_bytes = _merge_bar_rows_into_feather_bytes(
        first_bytes,
        [
            _bar_shard_row(top_up_without_vwap, instrument_id, pd.Timestamp(_DAY_1), None),
            _bar_shard_row(second_bar, instrument_id, pd.Timestamp(_DAY_2), None),
        ],
        target,
    )

    consolidated = tmp_path / "consolidated"
    consolidated.mkdir()
    shard_path = consolidated / f"{SeriesId(instrument_id, '1d').shard_prefix}202406.feather"
    shard_path.write_bytes(merged_bytes)

    history = HistoricalBarProvider(tmp_path, fetch_missing=False)
    loaded = history.get_bars(instrument_id, 0, "1d")

    assert len(loaded) == 2
    assert loaded[0].vwap == pytest.approx(102.75)
    assert math.isnan(loaded[1].vwap)


def test_okx_shard_falls_back_to_quote_over_base_volume_when_vwap_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(BAR_NO_BACKFILL_ENV, "1")
    instrument_id = "okx_spot:BTC-USDT"
    okx_bar = MarketDataBar(
        instrument_id=instrument_id,
        timestamp=_DAY_1,
        open=60000.0,
        high=62000.0,
        low=59000.0,
        close=61000.0,
        volume=10.0,
        quote_volume=605000.0,
        base_volume=10.0,
        vwap=None,
    )
    row = _bar_shard_row(okx_bar, instrument_id, pd.Timestamp(_DAY_1), None)
    consolidated = tmp_path / "consolidated"
    consolidated.mkdir()
    shard_path = consolidated / f"{SeriesId(instrument_id, '1d').shard_prefix}202406.feather"
    pd.DataFrame([row]).to_feather(shard_path)

    history = HistoricalBarProvider(tmp_path, fetch_missing=False)
    loaded = history.get_bars(instrument_id, 0, "1d")

    assert len(loaded) == 1
    assert_allclose([float(loaded[0].vwap)], [60500.0])


def test_rest_and_history_seeder_conversions_prefer_native_vwap_then_quote_base_ratio() -> None:
    native_bar = MarketDataBar(
        instrument_id="polygon_equity:AAPL",
        timestamp=_DAY_1,
        open=100.0,
        high=110.0,
        low=95.0,
        close=105.0,
        volume=1000.0,
        vwap=101.25,
    )
    okx_bar = MarketDataBar(
        instrument_id="okx_spot:BTC-USDT",
        timestamp=_DAY_1,
        open=60000.0,
        high=62000.0,
        low=59000.0,
        close=61000.0,
        volume=10.0,
        quote_volume=604000.0,
        base_volume=10.0,
        vwap=None,
    )
    bare_bar = MarketDataBar(
        instrument_id="tiingo_iex:AAPL",
        timestamp=_DAY_1,
        open=100.0,
        high=110.0,
        low=95.0,
        close=105.0,
        volume=1000.0,
        vwap=None,
    )

    seeded_native = HistorySeeder._convert_bar(native_bar, Frequency.D_1)
    seeded_okx = HistorySeeder._convert_bar(okx_bar, Frequency.D_1)
    seeded_bare = HistorySeeder._convert_bar(bare_bar, Frequency.D_1)
    assert seeded_native.vwap == pytest.approx(101.25)
    assert seeded_okx.vwap == pytest.approx(60400.0)
    assert math.isnan(seeded_bare.vwap)

    converted = convert_rest_bars_to_engine_bars(
        {
            "polygon_equity:AAPL": {"1d": [native_bar]},
            "okx_spot:BTC-USDT": {"1d": [okx_bar]},
            "tiingo_iex:AAPL": {"1d": [bare_bar]},
        }
    )
    assert converted["polygon_equity:AAPL"]["1d"][0].vwap == pytest.approx(101.25)
    assert converted["okx_spot:BTC-USDT"]["1d"][0].vwap == pytest.approx(60400.0)
    assert math.isnan(converted["tiingo_iex:AAPL"]["1d"][0].vwap)


def test_field_store_refuses_vwap_loudly_on_tiingo_and_yfinance_and_allows_native_venues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(BAR_NO_BACKFILL_ENV, "1")
    for allowed in (
        "okx:BTC-USDT",
        "okx_spot:BTC-USDT",
        "okx_perp:BTC-USDT-SWAP",
        "okx_swap:BTC-USDT-SWAP",
        "okx_futures:BTC-USD-260327",
        "polygon_equity:AAPL",
        "massive_equity:MSFT",
        "alpaca_equity:NVDA",
    ):
        require_bar_field_available(FIELD_VWAP, (allowed,))

    instrument_id = "polygon_equity:AAPL"
    bar = MarketDataBar(
        instrument_id=instrument_id,
        timestamp=_DAY_1,
        open=100.0,
        high=110.0,
        low=95.0,
        close=105.0,
        volume=1000.0,
        vwap=102.75,
    )
    consolidated = tmp_path / "consolidated"
    consolidated.mkdir()
    shard = consolidated / f"{SeriesId(instrument_id, '1d').shard_prefix}202406.feather"
    pd.DataFrame([_bar_shard_row(bar, instrument_id, pd.Timestamp(_DAY_1), None)]).to_feather(shard)

    history = HistoricalBarProvider(tmp_path, fetch_missing=False)
    defs = {d.name: d for d in _BUILTIN_BAR_FIELD_DEFINITIONS}
    store = FieldStore(
        defs,
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(bar_provider=history, carry_route=CarryRoute.EVAL),
    )
    grid = BarGrid(Frequency.D_1, MarketCalendar.CONTINUOUS)
    asof = _DAY_1 + timedelta(days=1)

    series = store.read_aligned(instrument_id, FIELD_VWAP, asof=asof, grid=grid, lookback=1)
    assert_allclose(series, [102.75])

    for refused in ("tiingo_iex:AAPL", "yfinance_equity:SPY", "us_equity:AAPL"):
        with pytest.raises(BarFieldUnavailableForVenueError, match="vwap"):
            require_bar_field_available(FIELD_VWAP, (refused,))
        with pytest.raises(BarFieldUnavailableForVenueError, match="vwap"):
            store.read_aligned(refused, FIELD_VWAP, asof=asof, grid=grid, lookback=1)


def test_history_seeder_preserves_buy_and_sell_volume_via_rest_conversion() -> None:
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    bar_with_sides = MarketDataBar(
        instrument_id="polymarket:event-1",
        timestamp=now - timedelta(minutes=2),
        open=0.45,
        high=0.55,
        low=0.40,
        close=0.52,
        volume=50.0,
        quote_volume=25.0,
        base_volume=50.0,
        buy_volume=35.0,
        sell_volume=15.0,
        vwap=0.50,
    )
    bar_without_sides = MarketDataBar(
        instrument_id="polymarket:event-1",
        timestamp=now - timedelta(minutes=1),
        open=0.52,
        high=0.54,
        low=0.50,
        close=0.51,
        volume=10.0,
    )

    class _StubClient:
        def get_historical_bars(
            self,
            instrument_id: str,
            start: datetime,
            end: datetime,
            frequency: str,
        ) -> list[MarketDataBar]:
            del instrument_id, start, end, frequency
            return [bar_without_sides, bar_with_sides]

    seeded = HistorySeeder(_StubClient()).seed(["polymarket:event-1"], ["1m"], {"1m": 5})[
        "polymarket:event-1"
    ]["1m"]
    converted = convert_rest_bars_to_engine_bars(
        {"polymarket:event-1": {"1m": [bar_with_sides, bar_without_sides]}}
    )["polymarket:event-1"]["1m"]

    assert [b.timestamp for b in seeded] == [b.timestamp for b in converted]
    assert seeded[0].buy_volume == pytest.approx(35.0)
    assert seeded[0].sell_volume == pytest.approx(15.0)
    assert seeded[0].vwap == pytest.approx(0.50)
    assert seeded[0].is_sealed is True
    assert math.isnan(seeded[1].buy_volume)
    assert math.isnan(seeded[1].sell_volume)
    assert seeded[0] == converted[0]
    assert seeded[1] == converted[1]
