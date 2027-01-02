"""Per-share SEC values are split-adjusted on read by the factor stored on the daily bars."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pandas as pd
import pytest

from rivus.adapters.finra.short_interest_job import settlement_timestamp
from rivus.adapters.finra.source import finra_short_interest_field_definition
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polygon.financials_client import _derive_dividend_only_records
from rivus.adapters.polygon.fundamentals_source import polygon_field_definitions
from rivus.adapters.sec.sec_13f_source import sec_13f_field_definitions
from rivus.adapters.sec.xbrl_source import xbrl_field_definitions
from rivus.adapters.tiingo.adapter import _split_adjusted_daily_bars
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.market_data.bars import provider
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.bars.provider import (
    BarProvider,
    HistoricalBarProvider,
    _bar_shard_row,
)
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    GENERIC_US_EQUITY_PREFIX,
    YFINANCE_EQUITY,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.client import Bar as MarketDataBar
from rivus.core.market_data.fields.constant import FIELD_CACHE_ROOT_ENV
from rivus.core.market_data.fields.data_context import (
    DataContext,
    read_field_or_none,
    read_raw_field_or_empty,
)
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.field.filing_observations import (
    end_of_filing_day_timestamp,
)
from rivus.core.market_data.fields.ingestion.field.writer import (
    read_full_series,
    write_field_series,
)
from rivus.core.market_data.fields.split_adjustment import (
    FINRA_SPLIT_FLAGS_DIRNAME,
    SPLIT_FACTORS_FILENAME,
    FinraSplitMetadata,
    SplitFactors,
    _classify_step_changes,
    factors_from_bars,
    read_finra_split_metadata,
    split_factors,
    write_finra_split_metadata,
    write_split_factors,
)
from rivus.core.market_data.fields.types import CarryRoute, InstrumentMeta, ResolvedUniverse
from rivus.core.market_data.hooks.live_fetch_hook import BAR_NO_BACKFILL_ENV
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter
from rivus.core.trading.engine.run_spec import RunSpec
from rivus.core.trading.engine.trading_engine import EngineAttachments, TradingEngine

_ID = "tiingo_iex:NVDA"
_UNFACTORED = "alpaca_equity:NVDA"
_FIELD = "xbrl_book_value_ps"
_DAILY = BarGrid(Frequency.D_1, MarketCalendar.CONTINUOUS)
_SPLIT = date(2024, 6, 10)
_AS_TRADED_CLOSE = 1100.0


def _at(month: int, day: int) -> datetime:
    return datetime(2024, month, day, 12, tzinfo=timezone.utc)


def _vendor_bar(day: date) -> Bar:
    """What the Tiingo adapter stores for a row served after the 10:1 split."""
    factor = 10.0 if day < _SPLIT else 1.0
    close = _AS_TRADED_CLOSE if day < _SPLIT else _AS_TRADED_CLOSE / 10.0
    [served] = _split_adjusted_daily_bars(
        _ID,
        [
            {
                "date": f"{day}T00:00:00Z",
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "volume": 100.0,
                "adjVolume": 100.0 * factor,
                "splitFactor": 1.0,
            }
        ],
    )
    assert served.split_factor is not None
    return Bar(
        instrument_id=_ID,
        timestamp=served.timestamp,
        frequency=Frequency.D_1,
        open=served.open,
        high=served.high,
        low=served.low,
        close=served.close,
        volume=served.volume,
        split_factor=served.split_factor,
    )


class _History:
    def __init__(self, first: date, last: date) -> None:
        days = (first + timedelta(days=n) for n in range((last - first).days + 1))
        self._bars = [_vendor_bar(day) for day in days]

    def get_bars(self, instrument_id: str, lookback: int, frequency: str) -> list[Bar]:
        return self._bars if instrument_id == _ID else []


def _store(root: Path, history: _History) -> FieldStore:
    store = FieldStore(
        {d.name: d for d in xbrl_field_definitions()},
        location=FieldStoreLocation(root=root),
        policy=FieldSeriesPolicy(bar_provider=history, carry_route=CarryRoute.ENGINE),
    )
    filed = [FieldObservation(_at(5, 29), 100.0), FieldObservation(_at(8, 28), 12.0)]
    write_field_series(store, "NVDA", _FIELD, filed)
    return store


_FULL = _History(date(2024, 5, 1), date(2024, 9, 1))


def _read(store: FieldStore, instrument_id: str, asof: datetime) -> list[float]:
    return [o.value for o in store.read_raw(instrument_id, _FIELD, None, asof)]


def test_split_inside_the_window_restates_only_the_earlier_filing(tmp_path: Path) -> None:
    store = _store(tmp_path, _FULL)
    assert _read(store, _ID, _at(9, 1)) == [10.0, 12.0]
    assert store.read_aligned(_ID, _FIELD, 3, _DAILY, asof=_at(8, 29)) == [10.0, 10.0, 12.0]
    assert [o.value for o in read_full_series(store, "NVDA", _FIELD)] == [100.0, 12.0]


def test_a_read_before_the_split_gives_the_ratio_a_trader_saw_then(tmp_path: Path) -> None:
    store = _store(tmp_path, _FULL)
    (value,) = _read(store, _ID, _at(6, 5))
    close = _FULL.get_bars(_ID, 0, "1d")[0].close
    assert value / float(close) == pytest.approx(100.0 / _AS_TRADED_CLOSE)


@pytest.mark.parametrize(
    ("instrument_id", "history"),
    (
        (_UNFACTORED, _FULL),
        ("NVDA", _FULL),
        (_ID, _History(date(2024, 6, 1), date(2024, 9, 1))),
        (_ID, _History(date(2024, 5, 1), date(2024, 5, 28))),
    ),
)
def test_an_unknown_factor_reads_as_missing_and_is_labelled_not_raised(
    tmp_path: Path, instrument_id: str, history: _History
) -> None:
    context = DataContext(
        timestamp=_at(6, 5),
        universe=cast(ResolvedUniverse, None),
        _store=_store(tmp_path, history),
        bar_grid=_DAILY,
    )
    assert context.get_raw_field(instrument_id, _FIELD) == []
    assert math.isnan(context.get_field(instrument_id, _FIELD, 1)[0])
    assert {(e["instrument_id"], e["reason"]) for e in context.field_coverage_events()} == {
        (instrument_id, "SPLIT_FACTOR_UNKNOWN")
    }


def test_an_intraday_read_is_the_same_labelled_skip(tmp_path: Path) -> None:
    context = DataContext(
        timestamp=_at(9, 1),
        universe=cast(ResolvedUniverse, None),
        _store=_store(tmp_path, _FULL),
        bar_grid=BarGrid(Frequency.H_1, MarketCalendar.CONTINUOUS),
    )
    assert context.get_raw_field(_ID, _FIELD) == []
    assert [math.isnan(v) for v in context.get_field(_ID, _FIELD, 2)] == [True, True]
    assert {(e["instrument_id"], e["reason"]) for e in context.field_coverage_events()} == {
        (_ID, "SPLIT_FACTOR_UNKNOWN")
    }


def test_thin_days_take_their_spans_one_factor() -> None:
    # 1:10 reverse split on 06-10; whole-share adjVolume makes thin days read 0.0959 and 0.0870.
    rows = [
        (6, 5, 73, 7, 1.0),
        (6, 6, 100_000, 10_000, 1.0),
        (6, 7, 23, 2, 1.0),
        (6, 10, 40, 40, 0.1),
    ]
    bars = _split_adjusted_daily_bars(
        _ID,
        [
            {
                "date": date(2024, m, d).isoformat(),
                "open": 1.0,
                "high": 1.0,
                "low": 1.0,
                "close": 1.0,
                "volume": v,
                "adjVolume": a,
                "splitFactor": s,
            }
            for m, d, v, a, s in rows
        ],
    )
    factor = 10_009 / 100_096
    assert [b.split_factor for b in bars] == pytest.approx([factor, factor, factor, 1.0])
    assert [b.close for b in bars] == pytest.approx([1 / factor] * 3 + [1.0])


def test_a_child_with_only_window_bars_uses_the_parents_whole_history(tmp_path: Path) -> None:
    child = _store(tmp_path, _History(date(2024, 7, 1), date(2024, 9, 1)))
    write_split_factors(tmp_path, _FULL, [_ID, "okx:BTC-USDT-SWAP"])
    assert _read(child, _ID, _at(9, 1)) == [10.0, 12.0]


def test_the_factor_survives_the_bar_shard_and_a_missing_series_is_not_fetched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(BAR_NO_BACKFILL_ENV, "1")
    bar = _vendor_bar(date(2024, 6, 5))
    (tmp_path / "consolidated").mkdir()
    shard = f"{SeriesId(_ID, '1d').shard_prefix}202406.feather"
    row = _bar_shard_row(cast(MarketDataBar, bar), _ID, pd.Timestamp(bar.timestamp), None)
    pd.DataFrame([row]).to_feather(tmp_path / "consolidated" / shard)
    history = HistoricalBarProvider(tmp_path, fetch_missing=False)
    assert [b.split_factor for b in history.get_bars(_ID, 0, "1d")] == [10.0]
    assert history.get_bars("tiingo_iex:ABSENT", 0, "1d") == []


def test_a_parent_with_an_empty_bar_root_reads_factors_from_the_cold_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bar = _vendor_bar(date(2024, 6, 5))
    stored = tmp_path / "store" / "bar" / "consolidated"
    stored.mkdir(parents=True)
    shard = f"{SeriesId(_ID, '1d').shard_prefix}202406_M.feather"
    pd.DataFrame(
        [_bar_shard_row(cast(MarketDataBar, bar), _ID, pd.Timestamp(bar.timestamp), None)]
    ).to_feather(stored / shard)
    monkeypatch.delenv(BAR_NO_BACKFILL_ENV, raising=False)
    monkeypatch.setattr(provider, "_is_gcp_cloud_backend", lambda: False)
    monkeypatch.setattr(provider, "_s3_bucket_configured", lambda: True)
    monkeypatch.setattr(
        provider, "_get_cold_store_backend", lambda: LocalStorageBackend(tmp_path / "store")
    )
    monkeypatch.setattr(provider, "current_series_epoch", lambda _key: 0)
    history = HistoricalBarProvider(tmp_path / "node_bars", fetch_missing=False)
    write_split_factors(tmp_path / "run", history, [_ID])
    staged = (tmp_path / "run" / SPLIT_FACTORS_FILENAME).read_text()
    assert json.loads(staged)[_ID]["steps"] == [["2024-06-05", 10.0]]


class _FactorBars:
    """Daily bars that carry only a day and a factor."""

    def __init__(self, factors: list[float]) -> None:
        self._bars = [
            SimpleNamespace(timestamp=_at(6, 1 + n), split_factor=f) for n, f in enumerate(factors)
        ]

    def get_bars(self, instrument_id: str, lookback: int, frequency: str) -> list[SimpleNamespace]:
        return self._bars


def _steps(factors: list[float], instrument_id: str = _ID) -> SplitFactors:
    return factors_from_bars(cast(BarProvider, _FactorBars(factors)), instrument_id)


def test_a_factor_applies_from_its_first_day_through_the_last_bar() -> None:
    first, second, last = date(2024, 6, 1), date(2024, 6, 10), date(2024, 6, 20)
    factors = SplitFactors(((first, 1.0), (second, 10.0)), last)

    assert factors.at(second) == 10.0
    assert factors.at(last) == 10.0
    assert math.isnan(factors.at(last + timedelta(days=1)))
    assert math.isnan(factors.at(first - timedelta(days=1)))


def test_equal_factors_merge_into_one_step_and_a_real_change_starts_a_new_one() -> None:
    assert [f for _, f in _steps([1.0, 1.0000001]).steps] == [1.0]
    assert [f for _, f in _steps([1.0, 1.01]).steps] == [1.0, 1.01]
    assert len(_steps([math.nan, math.nan]).steps) == 1
    assert len(_steps([1.0, math.nan]).steps) == 2


def test_only_us_equity_series_carry_factors() -> None:
    assert len(_steps([1.0], f"{GENERIC_US_EQUITY_PREFIX}:NVDA").steps) == 1
    assert len(_steps([1.0], f"{YFINANCE_EQUITY}:NVDA").steps) == 1
    assert _steps([1.0], "alpaca_equity:NVDA").steps == ()
    assert _steps([1.0], "okx:BTC-USDT-SWAP").steps == ()
    assert _steps([1.0], "NVDA").steps == ()


def test_a_staged_root_never_falls_back_to_bars_for_a_name_it_lacks(tmp_path: Path) -> None:
    write_split_factors(tmp_path, _FULL, [_ID, "okx:BTC-USDT-SWAP"])
    staged = json.loads((tmp_path / SPLIT_FACTORS_FILENAME).read_text())
    assert list(staged) == [_ID]

    other = "tiingo_iex:AAPL"
    assert split_factors(tmp_path, cast(BarProvider, _FactorBars([2.0])), other).steps == ()


def test_a_store_that_is_not_frozen_sees_a_resynced_history_on_the_next_read(
    tmp_path: Path,
) -> None:
    history = _History(date(2024, 5, 1), date(2024, 9, 1))
    store = _store(tmp_path, history)
    assert _read(store, _ID, _at(9, 1)) == [10.0, 12.0]

    history._bars = _History(date(2024, 7, 1), date(2024, 9, 1))._bars

    assert _read(store, _ID, _at(9, 1)) == [12.0]


def test_a_filing_with_an_unknown_factor_is_flagged_from_its_own_instant(tmp_path: Path) -> None:
    store = _store(tmp_path, _History(date(2024, 6, 1), date(2024, 9, 1)))
    assert _read(store, _ID, _at(9, 1)) == [12.0]

    assert store.split_factor_unknown(_ID, _FIELD, _at(5, 29), "1d")
    assert not store.split_factor_unknown(_ID, _FIELD, _at(5, 28), "1d")


class _DatedFactorHistory:
    """Daily bar history with explicit per-day split factors for one or more instruments."""

    def __init__(self, bars_by_id: dict[str, list[tuple[date, float]]]) -> None:
        self._bars = {
            iid: [
                Bar(
                    instrument_id=iid,
                    timestamp=datetime(d.year, d.month, d.day, tzinfo=timezone.utc),
                    frequency=Frequency.D_1,
                    open=100.0,
                    high=100.0,
                    low=100.0,
                    close=100.0,
                    volume=1000.0,
                    split_factor=factor,
                )
                for d, factor in rows
            ]
            for iid, rows in bars_by_id.items()
        }

    def get_bars(self, instrument_id: str, lookback: int, frequency: str) -> list[Bar]:
        return self._bars.get(instrument_id, [])


def _daily_range(
    first: date, last: date, factor_fn: Callable[[date], float]
) -> list[tuple[date, float]]:
    return [
        (day, float(factor_fn(day)))
        for n in range((last - first).days + 1)
        for day in (first + timedelta(days=n),)
    ]


_XBRL_SPLIT_FIELDS = (
    "xbrl_book_value_ps",
    "xbrl_cfo_ps",
    "xbrl_sales_ps",
    "xbrl_shares_outstanding",
)


def _stage_pre_bar_split_fixture(tmp_path: Path) -> tuple[FieldStore, ResolvedUniverse]:
    amt = "tiingo_iex:AMT"
    agilent = "yfinance_equity:A"
    aapl = "tiingo_iex:AAPL"
    nvda = "yfinance_equity:NVDA"
    bar_start, bar_end = date(2015, 1, 2), date(2025, 12, 31)
    history = _DatedFactorHistory(
        {
            amt: _daily_range(bar_start, bar_end, lambda _d: 1.0),
            agilent: _daily_range(bar_start, bar_end, lambda _d: 1.0),
            aapl: _daily_range(bar_start, bar_end, lambda d: 4.0 if d < date(2020, 8, 31) else 1.0),
            nvda: _daily_range(
                bar_start, bar_end, lambda d: 10.0 if d < date(2024, 6, 10) else 1.0
            ),
        }
    )
    defs = {
        d.name: d
        for d in [
            *xbrl_field_definitions(),
            *polygon_field_definitions(),
            *sec_13f_field_definitions(),
            finra_short_interest_field_definition(),
        ]
    }
    store = FieldStore(
        defs,
        location=FieldStoreLocation(root=tmp_path / "canonical"),
        policy=FieldSeriesPolicy(
            bar_provider=history, frozen_history=True, carry_route=CarryRoute.ENGINE
        ),
    )
    pre_bar_ts = datetime(2009, 5, 1, 20, tzinfo=timezone.utc)
    series_by_symbol: dict[str, list[FieldObservation]] = {
        "AMT": [
            FieldObservation(pre_bar_ts, 50.0),
            FieldObservation(datetime(2020, 5, 1, 20, tzinfo=timezone.utc), 80.0),
            FieldObservation(datetime(2024, 5, 1, 20, tzinfo=timezone.utc), 120.0),
        ],
        "A": [
            FieldObservation(pre_bar_ts, 50.0),
            FieldObservation(datetime(2020, 5, 1, 20, tzinfo=timezone.utc), 80.0),
            FieldObservation(datetime(2024, 5, 1, 20, tzinfo=timezone.utc), 120.0),
        ],
        "AAPL": [
            FieldObservation(pre_bar_ts, 16.0),
            FieldObservation(datetime(2020, 5, 1, 20, tzinfo=timezone.utc), 40.0),
            FieldObservation(datetime(2020, 11, 2, 20, tzinfo=timezone.utc), 12.0),
        ],
        "NVDA": [
            FieldObservation(pre_bar_ts, 20.0),
            FieldObservation(datetime(2024, 5, 29, 20, tzinfo=timezone.utc), 100.0),
            FieldObservation(datetime(2024, 8, 28, 20, tzinfo=timezone.utc), 15.0),
        ],
    }
    for sym, observations in series_by_symbol.items():
        for fname in _XBRL_SPLIT_FIELDS:
            write_field_series(store, sym, fname, observations)
    for sym in ("AMT", "NVDA"):
        for fname, raw_val in (
            ("div_ttm_ps", 6.5),
            ("sec_13f_institutional_shares_held", 5_000_000.0),
            ("short_interest_shares", 1_250_000.0),
        ):
            write_field_series(
                store,
                sym,
                fname,
                [
                    FieldObservation(pre_bar_ts, raw_val / 2.0),
                    FieldObservation(datetime(2024, 5, 29, 20, tzinfo=timezone.utc), raw_val),
                ],
            )

    # Read through staged split_factors.json (Batch sandbox path, including yfinance_equity).
    staged_root = tmp_path / "staged"
    for fname in defs:
        for sym in series_by_symbol:
            src = store.series_path(fname, sym)
            if src.exists():
                dst = staged_root / src.parent.name / src.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src.read_bytes())
    universe_ids = (amt, agilent, aapl, nvda)
    write_finra_split_metadata(
        staged_root, aapl, [date(2020, 8, 14), date(2020, 9, 15)], [date(2020, 9, 15)]
    )
    write_finra_split_metadata(
        staged_root, nvda, [date(2024, 5, 31), date(2024, 6, 14)], [date(2024, 6, 14)]
    )
    write_split_factors(staged_root, history, universe_ids)
    staged_store = FieldStore(
        defs,
        location=FieldStoreLocation(root=staged_root),
        policy=FieldSeriesPolicy(
            bar_provider=_DatedFactorHistory({}),
            frozen_history=True,
            carry_route=CarryRoute.ENGINE,
        ),
    )
    universe = ResolvedUniverse(
        full_instruments=universe_ids,
        active_instruments=universe_ids,
        metas={iid: InstrumentMeta(instrument_id=iid) for iid in universe_ids},
    )
    return staged_store, universe


def test_pre_bar_2009_filing_never_poisons_in_span_reads_for_non_splitting_and_splitting_stocks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    staged_store, universe = _stage_pre_bar_split_fixture(tmp_path)
    amt, agilent, aapl, nvda = universe.full_instruments
    caplog.clear()

    # Non-splitting AMT (tiingo_iex) and A (yfinance_equity) in 2024: exact values, 0 skips.
    ctx_2024 = DataContext(
        timestamp=datetime(2024, 7, 15, 0, tzinfo=timezone.utc),
        universe=universe,
        _store=staged_store,
        bar_grid=_DAILY,
    )
    for iid in (amt, agilent):
        for fname in _XBRL_SPLIT_FIELDS:
            assert ctx_2024.get_field(iid, fname, 5) == pytest.approx([120.0] * 5)
            raw_obs = ctx_2024.get_raw_field(iid, fname, window=2)
            assert [o.value for o in raw_obs] == pytest.approx([80.0, 120.0])

    # Splitting AAPL (4:1 on 2020-08-31) read across the split on 2020-09-15.
    ctx_aapl = DataContext(
        timestamp=datetime(2020, 9, 15, 0, tzinfo=timezone.utc),
        universe=universe,
        _store=staged_store,
        bar_grid=_DAILY,
    )
    for fname in ("xbrl_book_value_ps", "xbrl_cfo_ps", "xbrl_sales_ps"):
        assert ctx_aapl.get_field(aapl, fname, 3) == pytest.approx([10.0, 10.0, 10.0])
    assert ctx_aapl.get_field(aapl, "xbrl_shares_outstanding", 3) == pytest.approx(
        [160.0, 160.0, 160.0]
    )

    # Splitting NVDA (10:1 on 2024-06-10) on yfinance_equity.
    for fname in ("xbrl_book_value_ps", "xbrl_cfo_ps", "xbrl_sales_ps"):
        assert ctx_2024.get_field(nvda, fname, 3) == pytest.approx([10.0, 10.0, 10.0])
    assert ctx_2024.get_field(nvda, "xbrl_shares_outstanding", 3) == pytest.approx(
        [1000.0, 1000.0, 1000.0]
    )

    # div_ttm_ps, 13F shares, and FINRA short interest are split-adjusted on read:
    # non-splitting AMT stays unchanged; 10:1-splitting NVDA scales by 1/10 (div) and 10x (shares).
    assert ctx_2024.get_field(amt, "div_ttm_ps", 1) == pytest.approx([6.5])
    assert ctx_2024.get_field(amt, "sec_13f_institutional_shares_held", 1) == pytest.approx(
        [5_000_000.0]
    )
    assert ctx_2024.get_field(amt, "short_interest_shares", 1) == pytest.approx([1_250_000.0])
    assert ctx_2024.get_field(nvda, "div_ttm_ps", 1) == pytest.approx([0.65])
    assert ctx_2024.get_field(nvda, "sec_13f_institutional_shares_held", 1) == pytest.approx(
        [50_000_000.0]
    )
    assert ctx_2024.get_field(nvda, "short_interest_shares", 1) == pytest.approx([12_500_000.0])

    assert ctx_2024.field_coverage_events() == []
    assert ctx_aapl.field_coverage_events() == []
    assert not any(rec.message == "split_factor_unknown" for rec in caplog.records)

    # Reading at 2010 (only the pre-bar 2009 filing exists) STILL fails loudly.
    ctx_2010 = DataContext(
        timestamp=datetime(2010, 6, 1, 0, tzinfo=timezone.utc),
        universe=universe,
        _store=staged_store,
        bar_grid=_DAILY,
    )
    assert math.isnan(ctx_2010.get_field(amt, "xbrl_book_value_ps", 1)[0])
    assert {(e["instrument_id"], e["reason"]) for e in ctx_2010.field_coverage_events()} == {
        (amt, "SPLIT_FACTOR_UNKNOWN")
    }

    # Unbounded get_raw_field(window=None) spans 2009, omits that filing, and flags skip.
    ctx_unbounded = DataContext(
        timestamp=datetime(2024, 9, 15, 0, tzinfo=timezone.utc),
        universe=universe,
        _store=staged_store,
        bar_grid=_DAILY,
    )
    unbounded_obs = ctx_unbounded.get_raw_field(nvda, "xbrl_book_value_ps")
    assert [o.value for o in unbounded_obs] == pytest.approx([10.0, 15.0])
    assert {(e["instrument_id"], e["reason"]) for e in ctx_unbounded.field_coverage_events()} == {
        (nvda, "SPLIT_FACTOR_UNKNOWN")
    }


def test_interior_nan_truncated_tail_and_corrupt_split_factor_fail_loudly(tmp_path: Path) -> None:
    # Interior NaN shard between May filing and August read must refuse, never assume 1.0.
    gapped_id = "tiingo_iex:NVDA"
    corrupt_id = "yfinance_equity:BAD"
    truncated_id = "tiingo_iex:TRUNC"
    unbackfilled_id = "yfinance_equity:NAN"

    gapped_bars = [
        (date(2024, 5, 1) + timedelta(days=n), f)
        for n in range(124)
        for d in (date(2024, 5, 1) + timedelta(days=n),)
        for f in (10.0 if d < date(2024, 6, 10) else (math.nan if d < date(2024, 7, 1) else 1.0),)
    ]
    history = _DatedFactorHistory(
        {
            gapped_id: gapped_bars,
            corrupt_id: _daily_range(date(2024, 5, 1), date(2024, 9, 1), lambda _d: 0.0),
            truncated_id: _daily_range(date(2024, 5, 1), date(2024, 6, 3), lambda _d: 1.0),
            unbackfilled_id: _daily_range(date(2024, 5, 1), date(2024, 9, 1), lambda _d: math.nan),
        }
    )
    store = FieldStore(
        {d.name: d for d in xbrl_field_definitions()},
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(
            bar_provider=history, frozen_history=True, carry_route=CarryRoute.ENGINE
        ),
    )
    may_filing = FieldObservation(_at(5, 29), 100.0)
    aug_filing = FieldObservation(_at(8, 28), 12.0)
    write_field_series(store, "NVDA", _FIELD, [may_filing, aug_filing])
    write_field_series(store, "BAD", _FIELD, [may_filing])
    write_field_series(store, "TRUNC", _FIELD, [may_filing])
    write_field_series(store, "NAN", _FIELD, [may_filing])

    # Before the June NaN gap, [5/29, 6/05] is verified -> exact 10.0, 0 skips.
    ctx_before_gap = DataContext(
        timestamp=_at(6, 5),
        universe=cast(ResolvedUniverse, None),
        _store=store,
        bar_grid=_DAILY,
    )
    assert ctx_before_gap.get_field(gapped_id, _FIELD, 1) == pytest.approx([10.0])
    assert ctx_before_gap.field_coverage_events() == []

    # Across the June NaN gap (May filing read on Aug 1): must return NaN + SPLIT_FACTOR_UNKNOWN.
    ctx_across_gap = DataContext(
        timestamp=_at(8, 1),
        universe=cast(ResolvedUniverse, None),
        _store=store,
        bar_grid=_DAILY,
    )
    assert math.isnan(ctx_across_gap.get_field(gapped_id, _FIELD, 1)[0])
    assert ctx_across_gap.get_raw_field(gapped_id, _FIELD, window=1) == []
    assert {(e["instrument_id"], e["reason"]) for e in ctx_across_gap.field_coverage_events()} == {
        (gapped_id, "SPLIT_FACTOR_UNKNOWN")
    }

    # After the Aug filing (post-gap [8/28, 8/29] is clean): returns exact 12.0, 0 skips.
    ctx_after_gap = DataContext(
        timestamp=_at(8, 29),
        universe=cast(ResolvedUniverse, None),
        _store=store,
        bar_grid=_DAILY,
    )
    assert ctx_after_gap.get_field(gapped_id, _FIELD, 1) == pytest.approx([12.0])
    assert ctx_after_gap.field_coverage_events() == []

    # Corrupt (0.0), truncated tail (6/03 < 6/05), and unbackfilled (all-NaN) all refuse.
    ctx_refusals = DataContext(
        timestamp=_at(6, 5),
        universe=cast(ResolvedUniverse, None),
        _store=store,
        bar_grid=_DAILY,
    )
    for bad_id in (corrupt_id, truncated_id, unbackfilled_id):
        assert math.isnan(ctx_refusals.get_field(bad_id, _FIELD, 1)[0])
        assert ctx_refusals.get_raw_field(bad_id, _FIELD, window=1) == []
    assert {(e["instrument_id"], e["reason"]) for e in ctx_refusals.field_coverage_events()} == {
        (corrupt_id, "SPLIT_FACTOR_UNKNOWN"),
        (truncated_id, "SPLIT_FACTOR_UNKNOWN"),
        (unbackfilled_id, "SPLIT_FACTOR_UNKNOWN"),
    }


def test_weekend_bar_end_instant_and_holiday_session_do_not_false_flag_tail(tmp_path: Path) -> None:
    # Last trading bar is Friday 2024-08-30; Monday 2024-09-02 is Labor Day (XNYS closed).
    history = _DatedFactorHistory(
        {_ID: _daily_range(date(2024, 5, 1), date(2024, 8, 30), lambda _d: 1.0)}
    )
    store = FieldStore(
        {d.name: d for d in xbrl_field_definitions()},
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(bar_provider=history, carry_route=CarryRoute.ENGINE),
    )
    write_field_series(store, "NVDA", _FIELD, [FieldObservation(_at(8, 28), 12.0)])

    # Saturday 00:00 UTC (Friday bar_end_instant) and Tuesday 00:00 UTC (pre-seal): ok.
    for ts in (
        datetime(2024, 8, 31, 0, tzinfo=timezone.utc),
        datetime(2024, 9, 3, 0, tzinfo=timezone.utc),
    ):
        ctx = DataContext(
            timestamp=ts,
            universe=cast(ResolvedUniverse, None),
            _store=store,
            bar_grid=_DAILY,
        )
        assert ctx.get_field(_ID, _FIELD, 1) == pytest.approx([12.0])
        assert ctx.field_coverage_events() == []

    # Wednesday 00:00 UTC: Tuesday 2024-09-03 bar sealed, so tail ending 8/30 is missing.
    ctx_missing_tue = DataContext(
        timestamp=datetime(2024, 9, 4, 0, tzinfo=timezone.utc),
        universe=cast(ResolvedUniverse, None),
        _store=store,
        bar_grid=_DAILY,
    )
    assert math.isnan(ctx_missing_tue.get_field(_ID, _FIELD, 1)[0])
    assert {(e["instrument_id"], e["reason"]) for e in ctx_missing_tue.field_coverage_events()} == {
        (_ID, "SPLIT_FACTOR_UNKNOWN")
    }


def test_intraday_1h_grid_with_staged_1d_reference_bars_serves_all_split_xbrl_fields(
    tmp_path: Path,
) -> None:
    staged_store, universe = _stage_pre_bar_split_fixture(tmp_path)
    amt, _agilent, _aapl, nvda = universe.full_instruments
    hourly_grid = BarGrid(Frequency.H_1, MarketCalendar.CONTINUOUS)
    ctx = DataContext(
        timestamp=datetime(2024, 7, 15, 20, tzinfo=timezone.utc),
        universe=universe,
        _store=staged_store,
        bar_grid=hourly_grid,
        _served_bar_grids=frozenset({"1h", "1d"}),
    )

    for fname in ("xbrl_book_value_ps", "xbrl_cfo_ps", "xbrl_sales_ps"):
        assert [o.value for o in ctx.get_raw_field(nvda, fname, window=1)] == pytest.approx([10.0])
        assert [o.value for o in read_raw_field_or_empty(ctx, nvda, fname, window=1)] == (
            pytest.approx([10.0])
        )
        assert ctx.get_field(nvda, fname, 3) == pytest.approx([10.0, 10.0, 10.0])
        assert read_field_or_none(ctx, nvda, fname, 3) == pytest.approx([10.0, 10.0, 10.0])

    assert [o.value for o in ctx.get_raw_field(nvda, "xbrl_shares_outstanding", window=1)] == (
        pytest.approx([1000.0])
    )
    assert ctx.get_field(nvda, "xbrl_shares_outstanding", 3) == pytest.approx(
        [1000.0, 1000.0, 1000.0]
    )
    assert [o.value for o in ctx.get_raw_field(amt, "xbrl_cfo_ps", window=2)] == pytest.approx(
        [80.0, 120.0]
    )
    assert ctx.field_coverage_events() == []

    # An unfactored prefix or instrument absent from split_factors.json still fails closed.
    missing_id = "us_equity:NVDA"
    for bad_id in (_UNFACTORED, missing_id):
        assert ctx.get_raw_field(bad_id, "xbrl_cfo_ps", window=1) == []
        assert math.isnan(ctx.get_field(bad_id, "xbrl_cfo_ps", 1)[0])
    assert {(e["instrument_id"], e["reason"]) for e in ctx.field_coverage_events()} == {
        (_UNFACTORED, "SPLIT_FACTOR_UNKNOWN"),
        (missing_id, "SPLIT_FACTOR_UNKNOWN"),
    }


def test_intraday_1h_grid_without_1d_reference_bars_preserves_unknown_semantics(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path, _FULL)
    write_field_series(store, "NVDA", "xbrl_cfo_ps", [FieldObservation(_at(5, 29), 50.0)])
    write_field_series(store, "NVDA", "xbrl_sales_ps", [FieldObservation(_at(5, 29), 200.0)])
    write_field_series(
        store, "NVDA", "xbrl_shares_outstanding", [FieldObservation(_at(5, 29), 2_400_000_000.0)]
    )
    write_field_series(store, "NVDA", "xbrl_roe", [FieldObservation(_at(5, 29), 0.45)])
    ctx = DataContext(
        timestamp=_at(9, 1),
        universe=cast(ResolvedUniverse, None),
        _store=store,
        bar_grid=BarGrid(Frequency.H_1, MarketCalendar.CONTINUOUS),
        _served_bar_grids=frozenset({"1h"}),
    )

    for fname in _XBRL_SPLIT_FIELDS:
        assert ctx.get_raw_field(_ID, fname) == []
        assert read_raw_field_or_empty(ctx, _ID, fname) == []
        assert [math.isnan(v) for v in ctx.get_field(_ID, fname, 2)] == [True, True]
        aligned = read_field_or_none(ctx, _ID, fname, 2)
        assert aligned is not None and [math.isnan(v) for v in aligned] == [True, True]

    assert [o.value for o in ctx.get_raw_field(_ID, "xbrl_roe")] == pytest.approx([0.45])
    assert ctx.get_field(_ID, "xbrl_roe", 2) == pytest.approx([0.45, 0.45])
    assert {
        (e["instrument_id"], e["field_name"], e["reason"]) for e in ctx.field_coverage_events()
    } == {(_ID, fname, "SPLIT_FACTOR_UNKNOWN") for fname in _XBRL_SPLIT_FIELDS}


def test_intraday_1h_ex_split_boundary_is_strictly_causal_with_no_lookahead(
    tmp_path: Path,
) -> None:
    hourly_grid = BarGrid(Frequency.H_1, MarketCalendar.CONTINUOUS)
    served = frozenset({"1h", "1d"})
    nvda_id = "us_equity:NVDA"
    pre_filing = datetime(2024, 5, 29, 20, tzinfo=timezone.utc)
    ex_split_filing = datetime(2024, 6, 10, 16, tzinfo=timezone.utc)
    history = _DatedFactorHistory(
        {
            nvda_id: _daily_range(
                date(2024, 5, 1),
                date(2024, 6, 20),
                lambda d: 10.0 if d < _SPLIT else 1.0,
            )
        }
    )
    write_finra_split_metadata(
        tmp_path / "full", nvda_id, [date(2024, 5, 31), date(2024, 6, 14)], [date(2024, 6, 14)]
    )
    store = FieldStore(
        {d.name: d for d in xbrl_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "full"),
        policy=FieldSeriesPolicy(
            bar_provider=history, frozen_history=True, carry_route=CarryRoute.ENGINE
        ),
    )
    write_field_series(
        store,
        "NVDA",
        "xbrl_cfo_ps",
        [FieldObservation(pre_filing, 50.0), FieldObservation(ex_split_filing, 5.5)],
    )
    write_field_series(
        store,
        "NVDA",
        "xbrl_shares_outstanding",
        [
            FieldObservation(pre_filing, 2_400_000_000.0),
            FieldObservation(ex_split_filing, 24_200_000_000.0),
        ],
    )

    # Pre-split Friday: ratio matches split-adjusted 1h close ($1100 / 10 = $110).
    pre_ctx = DataContext(
        timestamp=datetime(2024, 6, 7, 19, tzinfo=timezone.utc),
        universe=cast(ResolvedUniverse, None),
        _store=store,
        bar_grid=hourly_grid,
        _served_bar_grids=served,
    )
    (pre_cfo,) = [o.value for o in pre_ctx.get_raw_field(nvda_id, "xbrl_cfo_ps")]
    assert pre_cfo / 110.0 == pytest.approx(50.0 / 1100.0)
    assert [o.value for o in pre_ctx.get_raw_field(nvda_id, "xbrl_shares_outstanding")] == (
        pytest.approx([24_000_000_000.0])
    )
    assert pre_ctx.field_coverage_events() == []

    # Ex-split Monday 15:00 UTC (1h before the 16:00 filing): zero filing lookahead.
    before_filing_ctx = DataContext(
        timestamp=datetime(2024, 6, 10, 15, tzinfo=timezone.utc),
        universe=cast(ResolvedUniverse, None),
        _store=store,
        bar_grid=hourly_grid,
        _served_bar_grids=served,
    )
    assert [o.value for o in before_filing_ctx.get_raw_field(nvda_id, "xbrl_cfo_ps")] == (
        pytest.approx([5.0])
    )
    assert before_filing_ctx.get_field(nvda_id, "xbrl_cfo_ps", 2) == pytest.approx([5.0, 5.0])
    assert before_filing_ctx.field_coverage_events() == []

    # At 16:00 UTC: post-split filing arrives on its exact slot; share ratio across split is causal.
    at_filing_ctx = DataContext(
        timestamp=ex_split_filing,
        universe=cast(ResolvedUniverse, None),
        _store=store,
        bar_grid=hourly_grid,
        _served_bar_grids=served,
    )
    assert [o.value for o in at_filing_ctx.get_raw_field(nvda_id, "xbrl_cfo_ps")] == (
        pytest.approx([5.0, 5.5])
    )
    assert at_filing_ctx.get_field(nvda_id, "xbrl_cfo_ps", 2) == pytest.approx([5.0, 5.5])
    shares = [o.value for o in at_filing_ctx.get_raw_field(nvda_id, "xbrl_shares_outstanding")]
    assert shares == pytest.approx([24_000_000_000.0, 24_200_000_000.0])
    assert shares[1] / shares[0] == pytest.approx(24.2 / 24.0)
    assert at_filing_ctx.field_coverage_events() == []

    # A split-factor NaN starting on the ex-split session must not leak backward
    # to Friday or Monday midnight, and must fail closed once Monday's session begins.
    truncated_history = _DatedFactorHistory(
        {
            nvda_id: _daily_range(
                date(2024, 5, 1),
                date(2024, 6, 20),
                lambda d: 10.0 if d < _SPLIT else math.nan,
            )
        }
    )
    truncated_store = FieldStore(
        {d.name: d for d in xbrl_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "truncated"),
        policy=FieldSeriesPolicy(
            bar_provider=truncated_history, frozen_history=True, carry_route=CarryRoute.ENGINE
        ),
    )
    write_field_series(truncated_store, "NVDA", "xbrl_cfo_ps", [FieldObservation(pre_filing, 50.0)])

    for pre_session_ts in (
        datetime(2024, 6, 7, 19, tzinfo=timezone.utc),
        datetime(2024, 6, 10, 0, tzinfo=timezone.utc),
    ):
        ok_ctx = DataContext(
            timestamp=pre_session_ts,
            universe=cast(ResolvedUniverse, None),
            _store=truncated_store,
            bar_grid=hourly_grid,
            _served_bar_grids=served,
        )
        assert [o.value for o in ok_ctx.get_raw_field(nvda_id, "xbrl_cfo_ps")] == pytest.approx(
            [5.0]
        )
        assert ok_ctx.get_field(nvda_id, "xbrl_cfo_ps", 2) == pytest.approx([5.0, 5.0])
        assert ok_ctx.field_coverage_events() == []

    ex_session_ctx = DataContext(
        timestamp=datetime(2024, 6, 10, 14, tzinfo=timezone.utc),
        universe=cast(ResolvedUniverse, None),
        _store=truncated_store,
        bar_grid=hourly_grid,
        _served_bar_grids=served,
    )
    assert ex_session_ctx.get_raw_field(nvda_id, "xbrl_cfo_ps") == []
    assert [math.isnan(v) for v in ex_session_ctx.get_field(nvda_id, "xbrl_cfo_ps", 2)] == [
        True,
        True,
    ]
    assert {(e["instrument_id"], e["reason"]) for e in ex_session_ctx.field_coverage_events()} == {
        (nvda_id, "SPLIT_FACTOR_UNKNOWN")
    }


def test_trading_engine_1h_with_staged_1d_bars_builds_daily_basis_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged_root = tmp_path / "field_cache"
    nvda_id = "us_equity:NVDA"
    defs = {d.name: d for d in xbrl_field_definitions()}
    seed_store = FieldStore(defs, location=FieldStoreLocation(root=staged_root))
    write_field_series(seed_store, "NVDA", "xbrl_cfo_ps", [FieldObservation(_at(5, 29), 50.0)])
    write_field_series(
        seed_store,
        "NVDA",
        "xbrl_shares_outstanding",
        [FieldObservation(_at(5, 29), 2_400_000_000.0)],
    )
    history = _DatedFactorHistory(
        {
            nvda_id: _daily_range(
                date(2024, 5, 1),
                date(2024, 9, 1),
                lambda d: 10.0 if d < _SPLIT else 1.0,
            )
        }
    )
    write_finra_split_metadata(
        staged_root, nvda_id, [date(2024, 5, 31), date(2024, 6, 14)], [date(2024, 6, 14)]
    )
    write_split_factors(staged_root, history, [nvda_id])
    monkeypatch.setenv(FIELD_CACHE_ROOT_ENV, str(staged_root))

    class _NoopStrategy:
        def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
            return []

    engine_with_1d = TradingEngine(
        strategy=_NoopStrategy(),
        execution_adapter=SimulatedAdapter(),
        config=EngineConfig(primary_frequency="1h", frequencies=["1h", "1d"]),
        attachments=EngineAttachments(run_spec=RunSpec(effective_fields=defs)),
    )
    ctx_with_1d = engine_with_1d._build_data_context(datetime(2024, 7, 15, 20, tzinfo=timezone.utc))
    assert [o.value for o in ctx_with_1d.get_raw_field(nvda_id, "xbrl_cfo_ps")] == pytest.approx(
        [5.0]
    )
    assert [
        o.value for o in ctx_with_1d.get_raw_field(nvda_id, "xbrl_shares_outstanding")
    ] == pytest.approx([24_000_000_000.0])
    assert ctx_with_1d.get_field(nvda_id, "xbrl_cfo_ps", 2) == pytest.approx([5.0, 5.0])
    assert ctx_with_1d.field_coverage_events() == []

    engine_1h_only = TradingEngine(
        strategy=_NoopStrategy(),
        execution_adapter=SimulatedAdapter(),
        config=EngineConfig(primary_frequency="1h", frequencies=["1h"]),
        attachments=EngineAttachments(run_spec=RunSpec(effective_fields=defs)),
    )
    ctx_1h_only = engine_1h_only._build_data_context(datetime(2024, 7, 15, 20, tzinfo=timezone.utc))
    assert ctx_1h_only.get_raw_field(nvda_id, "xbrl_cfo_ps") == []
    assert [math.isnan(v) for v in ctx_1h_only.get_field(nvda_id, "xbrl_cfo_ps", 2)] == [True, True]
    assert {(e["instrument_id"], e["reason"]) for e in ctx_1h_only.field_coverage_events()} == {
        (nvda_id, "SPLIT_FACTOR_UNKNOWN")
    }


def _all_split_defs() -> dict[str, FieldDefinition]:
    return {
        d.name: d
        for d in [
            *xbrl_field_definitions(),
            *polygon_field_definitions(),
            *sec_13f_field_definitions(),
            finra_short_interest_field_definition(),
        ]
    }


def test_ten_for_one_split_uses_asof_dates_for_short_interest_13f_and_mid_year_dividends(
    tmp_path: Path,
) -> None:
    nvda_id = "us_equity:NVDA"
    split_day = date(2024, 6, 10)
    history = _DatedFactorHistory(
        {
            nvda_id: _daily_range(
                date(2023, 8, 1),
                date(2024, 10, 1),
                lambda d: 10.0 if d < split_day else 1.0,
            )
        }
    )
    write_finra_split_metadata(
        tmp_path,
        nvda_id,
        [date(2024, 5, 15), date(2024, 5, 31), date(2024, 6, 14), date(2024, 6, 28)],
        [date(2024, 6, 14)],
    )
    store = FieldStore(
        _all_split_defs(),
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(bar_provider=history, carry_route=CarryRoute.ENGINE),
    )

    # XBRL shares: 2.46B pre-split (filed 2024-05-29), 24.6B post-split (filed 2024-08-28).
    write_field_series(
        store,
        "NVDA",
        "xbrl_shares_outstanding",
        [
            FieldObservation(datetime(2024, 5, 29, 20, tzinfo=timezone.utc), 2.46e9),
            FieldObservation(datetime(2024, 8, 28, 20, tzinfo=timezone.utc), 24.6e9),
        ],
    )

    # FINRA short interest: 2024-05-31 settlement (pre-split 28.9M) is published 2024-06-11
    # (POST-SPLIT!). Must compare against settlement 2024-05-31 (10x), not publication 2024-06-11.
    # 2024-06-14 settlement (post-split 289M) published 2024-06-25 uses factor 1.0.
    write_field_series(
        store,
        "NVDA",
        "short_interest_shares",
        [
            FieldObservation(settlement_timestamp(date(2024, 5, 15)), 28.9e6),
            FieldObservation(settlement_timestamp(date(2024, 5, 31)), 28.9e6),
            FieldObservation(settlement_timestamp(date(2024, 6, 14)), 289.0e6),
        ],
    )

    # SEC 13F shares: Q1 (quarter-end 2024-03-31, pre-split 1.5B) filed late on 2024-06-15
    # (POST-SPLIT!). Must compare against quarter-end 2024-03-31 (10x), not filing 2024-06-15.
    # Q2 (quarter-end 2024-06-30, post-split 15.0B) filed 2024-08-14 uses factor 1.0.
    write_field_series(
        store,
        "NVDA",
        "sec_13f_institutional_shares_held",
        [
            FieldObservation(end_of_filing_day_timestamp(date(2024, 6, 15)), 1.5e9),
            FieldObservation(end_of_filing_day_timestamp(date(2024, 8, 14)), 15.0e9),
        ],
    )

    # Polygon div_ttm_ps with mid-year 10:1 split: per-payment split factors applied before sum.
    div_records = _derive_dividend_only_records(
        nvda_id,
        [
            (date(2023, 9, 6), Decimal("0.04")),
            (date(2023, 12, 5), Decimal("0.04")),
            (date(2024, 3, 5), Decimal("0.04")),
            (date(2024, 6, 11), Decimal("0.01")),
        ],
        start=date(2024, 1, 1),
        end=date(2024, 9, 30),
        splits=[(split_day, Decimal("10"))],
    )
    write_field_series(
        store,
        "NVDA",
        "div_ttm_ps",
        [
            FieldObservation(end_of_filing_day_timestamp(r.filing_date), r.div_ttm_ps)
            for r in div_records
            if r.div_ttm_ps is not None
        ],
    )

    # Read after 2024-05-31 SI publication (2024-06-12) and after 2024-06-14 SI (2024-07-01).
    for asof in (
        datetime(2024, 6, 7, 12, tzinfo=timezone.utc),
        datetime(2024, 6, 12, 12, tzinfo=timezone.utc),
        datetime(2024, 7, 1, 12, tzinfo=timezone.utc),
    ):
        si = store.read_aligned(nvda_id, "short_interest_shares", 1, _DAILY, asof=asof)[-1]
        sh = store.read_aligned(nvda_id, "xbrl_shares_outstanding", 1, _DAILY, asof=asof)[-1]
        assert si == pytest.approx(289.0e6)
        assert si / sh == pytest.approx(28.9e6 / 2.46e9)

    # 13F Q1 (filed post-split 2024-06-15) and Q2 (filed 2024-08-14) both read 15.0B.
    q1_13f = store.read_aligned(
        nvda_id,
        "sec_13f_institutional_shares_held",
        1,
        _DAILY,
        asof=datetime(2024, 6, 20, 12, tzinfo=timezone.utc),
    )[-1]
    q2_13f = store.read_aligned(
        nvda_id,
        "sec_13f_institutional_shares_held",
        1,
        _DAILY,
        asof=datetime(2024, 8, 20, 12, tzinfo=timezone.utc),
    )[-1]
    assert q1_13f == pytest.approx(15.0e9)
    assert q2_13f == pytest.approx(15.0e9)

    # Dividends across split: pre-split $0.12 -> $0.012 on 6/7 & 6/10; 2024-06-11 record is
    # stamped 23:59 EDT (2024-06-12 03:59Z), so daily read sees $0.012 on 6/12 and $0.022 on 6/13.
    div_pre = store.read_aligned(
        nvda_id, "div_ttm_ps", 1, _DAILY, asof=datetime(2024, 6, 7, 12, tzinfo=timezone.utc)
    )[-1]
    div_split_day = store.read_aligned(
        nvda_id, "div_ttm_ps", 1, _DAILY, asof=datetime(2024, 6, 10, 12, tzinfo=timezone.utc)
    )[-1]
    div_pre_release = store.read_aligned(
        nvda_id, "div_ttm_ps", 1, _DAILY, asof=datetime(2024, 6, 12, 0, tzinfo=timezone.utc)
    )[-1]
    div_post = store.read_aligned(
        nvda_id, "div_ttm_ps", 1, _DAILY, asof=datetime(2024, 6, 13, 0, tzinfo=timezone.utc)
    )[-1]
    assert div_pre == pytest.approx(0.012)
    assert div_split_day == pytest.approx(0.012)
    assert div_pre_release == pytest.approx(0.012)
    assert div_post == pytest.approx(0.022)


def test_spinoff_excluded_from_all_three_share_count_fields_and_distinguished_by_finra_flag(
    tmp_path: Path,
) -> None:
    # Two symbols with identical 1.25x vendor factor change on 2024-04-01:
    # SPIN has no FINRA stockSplitFlag (spin-off); SPLT has stockSplitFlag=S (5-for-4 split).
    spin_id = "us_equity:SPIN"
    splt_id = "us_equity:SPLT"
    event_day = date(2024, 4, 1)
    history = _DatedFactorHistory(
        {
            spin_id: _daily_range(
                date(2023, 12, 1), date(2024, 9, 1), lambda d: 1.25 if d < event_day else 1.0
            ),
            splt_id: _daily_range(
                date(2023, 12, 1), date(2024, 9, 1), lambda d: 1.25 if d < event_day else 1.0
            ),
        }
    )
    settlements = [date(2024, 3, 28), date(2024, 4, 15), date(2024, 4, 30)]
    write_finra_split_metadata(tmp_path, spin_id, settlements, [])
    write_finra_split_metadata(tmp_path, splt_id, settlements, [date(2024, 4, 15)])

    store = FieldStore(
        _all_split_defs(),
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(bar_provider=history, carry_route=CarryRoute.ENGINE),
    )
    for sym, post_mult in (("SPIN", 1.0), ("SPLT", 1.25)):
        write_field_series(
            store,
            sym,
            "xbrl_shares_outstanding",
            [
                FieldObservation(datetime(2024, 2, 20, 20, tzinfo=timezone.utc), 555.0e6),
                FieldObservation(
                    datetime(2024, 5, 5, 20, tzinfo=timezone.utc), 555.0e6 * post_mult
                ),
            ],
        )
        write_field_series(
            store,
            sym,
            "short_interest_shares",
            [
                FieldObservation(settlement_timestamp(date(2024, 3, 15)), 10.0e6),
                FieldObservation(settlement_timestamp(date(2024, 4, 15)), 10.0e6 * post_mult),
            ],
        )
        write_field_series(
            store,
            sym,
            "sec_13f_institutional_shares_held",
            [
                FieldObservation(end_of_filing_day_timestamp(date(2024, 2, 14)), 300.0e6),
                FieldObservation(
                    end_of_filing_day_timestamp(date(2024, 8, 14)), 300.0e6 * post_mult
                ),
            ],
        )
        write_field_series(
            store,
            sym,
            "xbrl_book_value_ps",
            [FieldObservation(datetime(2024, 2, 20, 20, tzinfo=timezone.utc), 25.0)],
        )

    # Before the spin-off (2024-03-28): future spin-off factor stays in (matches stored prices).
    pre_asof = datetime(2024, 3, 29, 0, tzinfo=timezone.utc)
    assert store.read_aligned(spin_id, "xbrl_shares_outstanding", 1, _DAILY, asof=pre_asof) == (
        pytest.approx([555.0e6 * 1.25])
    )
    assert store.read_aligned(spin_id, "short_interest_shares", 1, _DAILY, asof=pre_asof) == (
        pytest.approx([10.0e6 * 1.25])
    )
    assert store.read_aligned(
        spin_id, "sec_13f_institutional_shares_held", 1, _DAILY, asof=pre_asof
    ) == pytest.approx([300.0e6 * 1.25])

    # After the spin-off, aligned look-back slots match each slot's own stored price basis
    # (pre-spinoff retains the future 1.25x spin-off factor so close * shares equals historical
    # market cap; post-spinoff excludes it). read_raw stays on the single asof_end basis.
    post_asof = datetime(2024, 8, 20, 0, tzinfo=timezone.utc)
    spin_sh_window = store.read_aligned(
        spin_id, "xbrl_shares_outstanding", 120, _DAILY, asof=post_asof
    )
    assert spin_sh_window[0] == pytest.approx(555.0e6 * 1.25)
    assert spin_sh_window[-1] == pytest.approx(555.0e6)
    assert [
        o.value for o in store.read_raw(spin_id, "xbrl_shares_outstanding", None, post_asof)
    ] == pytest.approx([555.0e6, 555.0e6])
    assert [
        o.value for o in store.read_raw(spin_id, "short_interest_shares", None, post_asof)
    ] == pytest.approx([10.0e6, 10.0e6])
    assert [
        o.value
        for o in store.read_raw(spin_id, "sec_13f_institutional_shares_held", None, post_asof)
    ] == pytest.approx([300.0e6, 300.0e6])

    # Per-share dollar field still divides by the spin-off factor 1.25 to match stored closes.
    assert store.read_aligned(spin_id, "xbrl_book_value_ps", 1, _DAILY, asof=post_asof) == (
        pytest.approx([20.0])
    )

    # Identical 1.25x ratio WITH FINRA stockSplitFlag=S IS treated as a real 5-for-4 stock split.
    assert [
        o.value for o in store.read_raw(splt_id, "xbrl_shares_outstanding", None, post_asof)
    ] == pytest.approx([555.0e6 * 1.25, 555.0e6 * 1.25])
    assert [
        o.value for o in store.read_raw(splt_id, "short_interest_shares", None, post_asof)
    ] == pytest.approx([10.0e6 * 1.25, 10.0e6 * 1.25])
    assert [
        o.value
        for o in store.read_raw(splt_id, "sec_13f_institutional_shares_held", None, post_asof)
    ] == pytest.approx([300.0e6 * 1.25, 300.0e6 * 1.25])


def test_combined_spinoff_real_split_and_future_spinoff_on_share_counts(tmp_path: Path) -> None:
    sym_id = "us_equity:DHR"
    so1_day, split_day, so2_day = date(2023, 10, 2), date(2024, 6, 10), date(2025, 4, 1)

    def _factor(d: date) -> float:
        f = 1.0
        if d < so1_day:
            f *= 1.13185
        if d < split_day:
            f *= 10.0
        if d < so2_day:
            f *= 1.2
        return f

    history = _DatedFactorHistory(
        {sym_id: _daily_range(date(2023, 7, 1), date(2025, 6, 1), _factor)}
    )
    write_finra_split_metadata(
        tmp_path,
        sym_id,
        [date(2023, 10, 13), date(2024, 6, 14), date(2025, 4, 15)],
        [date(2024, 6, 14)],
    )
    store = FieldStore(
        _all_split_defs(),
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(bar_provider=history, carry_route=CarryRoute.ENGINE),
    )
    write_field_series(
        store,
        "DHR",
        "xbrl_shares_outstanding",
        [
            FieldObservation(datetime(2023, 8, 1, 20, tzinfo=timezone.utc), 100.0e6),
            FieldObservation(datetime(2024, 2, 1, 20, tzinfo=timezone.utc), 100.0e6),
            FieldObservation(datetime(2024, 8, 1, 20, tzinfo=timezone.utc), 1000.0e6),
            FieldObservation(datetime(2025, 5, 1, 20, tzinfo=timezone.utc), 1000.0e6),
        ],
    )

    # Read on 2024-09-01: excludes so1 (1.13185), keeps 10:1 split and future so2 (1.2) -> 1200M.
    mid_asof = datetime(2024, 9, 2, 0, tzinfo=timezone.utc)
    assert [
        o.value for o in store.read_raw(sym_id, "xbrl_shares_outstanding", None, mid_asof)
    ] == pytest.approx([1200.0e6, 1200.0e6, 1200.0e6])

    # Read on 2025-05-15: excludes both so1 and so2, keeps 10:1 split -> 1000M on all 4 filings.
    late_asof = datetime(2025, 5, 15, 0, tzinfo=timezone.utc)
    assert [
        o.value for o in store.read_raw(sym_id, "xbrl_shares_outstanding", None, late_asof)
    ] == pytest.approx([1000.0e6, 1000.0e6, 1000.0e6, 1000.0e6])


def test_missing_gapped_or_ambiguous_finra_metadata_fails_closed_for_share_counts_only(
    tmp_path: Path,
) -> None:
    missing_id = "us_equity:MISS"
    gapped_id = "us_equity:GAP"
    ambig_id = "us_equity:AMBIG"
    step_day = date(2024, 4, 1)
    history = _DatedFactorHistory(
        {
            missing_id: _daily_range(
                date(2024, 1, 1), date(2024, 6, 1), lambda d: 2.0 if d < step_day else 1.0
            ),
            gapped_id: _daily_range(
                date(2024, 1, 1), date(2024, 6, 1), lambda d: 2.0 if d < step_day else 1.0
            ),
            ambig_id: _daily_range(
                date(2024, 1, 1),
                date(2024, 6, 1),
                lambda d: 4.0 if d < date(2024, 4, 2) else (2.0 if d < date(2024, 4, 5) else 1.0),
            ),
        }
    )
    # GAP has only a settlement 45 days after step_day (> 25d match window).
    write_finra_split_metadata(tmp_path, gapped_id, [date(2024, 5, 15)], [])
    # AMBIG has two distinct factor step changes inside one stockSplitFlag=S settlement cycle.
    write_finra_split_metadata(tmp_path, ambig_id, [date(2024, 4, 15)], [date(2024, 4, 15)])

    store = FieldStore(
        _all_split_defs(),
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(bar_provider=history, carry_route=CarryRoute.ENGINE),
    )
    filing = FieldObservation(datetime(2024, 2, 20, 20, tzinfo=timezone.utc), 100.0)
    for sym in ("MISS", "GAP", "AMBIG"):
        write_field_series(store, sym, "xbrl_shares_outstanding", [filing])
        write_field_series(store, sym, "xbrl_book_value_ps", [filing])

    ctx = DataContext(
        timestamp=datetime(2024, 5, 20, 0, tzinfo=timezone.utc),
        universe=cast(ResolvedUniverse, None),
        _store=store,
        bar_grid=_DAILY,
    )
    for iid in (missing_id, gapped_id, ambig_id):
        assert math.isnan(ctx.get_field(iid, "xbrl_shares_outstanding", 1)[0])
        assert ctx.get_raw_field(iid, "xbrl_shares_outstanding") == []
    assert {(e["instrument_id"], e["reason"]) for e in ctx.field_coverage_events()} == {
        (missing_id, "SPLIT_FACTOR_UNKNOWN"),
        (gapped_id, "SPLIT_FACTOR_UNKNOWN"),
        (ambig_id, "SPLIT_FACTOR_UNKNOWN"),
    }

    # Per-share dollar field does not depend on split-vs-spin-off distinction and still resolves.
    assert store.read_aligned(
        missing_id,
        "xbrl_book_value_ps",
        1,
        _DAILY,
        asof=datetime(2024, 5, 20, 0, tzinfo=timezone.utc),
    ) == pytest.approx([50.0])

    # Legacy staged split_factors.json lacking classification keys also fails closed on steps.
    legacy_root = tmp_path / "legacy_staged"
    legacy_root.mkdir()
    (legacy_root / SPLIT_FACTORS_FILENAME).write_text(
        json.dumps(
            {
                missing_id: {
                    "last": "2024-06-01",
                    "steps": [["2024-01-01", 2.0], ["2024-04-01", 1.0]],
                }
            }
        ),
        encoding="utf-8",
    )
    legacy_factors = split_factors(legacy_root, _DatedFactorHistory({}), missing_id)
    assert math.isnan(
        legacy_factors.share_count_factor_for_interval(date(2024, 2, 20), date(2024, 5, 20))
    )
    assert legacy_factors.factor_for_interval(
        date(2024, 2, 20), date(2024, 5, 20)
    ) == pytest.approx(2.0)


def test_field_descriptions_document_split_adjusted_basis() -> None:
    si_desc = finra_short_interest_field_definition().description
    f13_desc = next(
        d.description
        for d in sec_13f_field_definitions()
        if d.name == "sec_13f_institutional_shares_held"
    )
    div_desc = next(d.description for d in polygon_field_definitions() if d.name == "div_ttm_ps")

    assert "settlement date" in si_desc.lower()
    assert "spin-off" in si_desc.lower()
    assert "not split-adjusted" not in f13_desc.lower()
    assert "quarter end" in f13_desc.lower()
    assert "spin-off" in f13_desc.lower()
    assert "exit records" in div_desc.lower()
    assert "split" in div_desc.lower()


@pytest.mark.parametrize("spinoff_factor", [1.25, 1.196, 1.32])
def test_spinoff_lookback_slots_preserve_historical_market_cap_and_book_value(
    tmp_path: Path, spinoff_factor: float
) -> None:
    sym_id = "us_equity:SPIN"
    spinoff_day = date(2024, 4, 1)
    filing_ts = datetime(2024, 2, 10, 20, tzinfo=timezone.utc)
    post_asof = datetime(2024, 4, 30, 0, tzinfo=timezone.utc)
    raw_close = 100.0
    raw_shares = 500.0e6
    raw_bvps = 25.0
    true_mcap = raw_close * raw_shares
    true_book = raw_bvps * raw_shares

    history = _DatedFactorHistory(
        {
            sym_id: _daily_range(
                date(2024, 1, 1),
                date(2024, 6, 1),
                lambda d: spinoff_factor if d < spinoff_day else 1.0,
            )
        }
    )
    write_finra_split_metadata(tmp_path, sym_id, [date(2024, 3, 28), date(2024, 4, 15)], [])
    store = FieldStore(
        _all_split_defs(),
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(bar_provider=history, carry_route=CarryRoute.ENGINE),
    )
    write_field_series(
        store, "SPIN", "xbrl_shares_outstanding", [FieldObservation(filing_ts, raw_shares)]
    )
    write_field_series(store, "SPIN", "xbrl_book_value_ps", [FieldObservation(filing_ts, raw_bvps)])

    lookback = 45
    effective_grid, effective_end = _DAILY.instrument_window(sym_id, post_asof)
    grid = effective_grid.points_ending_at(effective_end, lookback)
    shares_window = store.read_aligned(
        sym_id, "xbrl_shares_outstanding", lookback, _DAILY, asof=post_asof
    )
    bvps_window = store.read_aligned(sym_id, "xbrl_book_value_ps", lookback, _DAILY, asof=post_asof)
    for slot_ts, shares_val, bvps_val in zip(grid, shares_window, bvps_window, strict=True):
        if slot_ts.date() < spinoff_day:
            assert (raw_close / spinoff_factor) * shares_val == pytest.approx(true_mcap)
            assert bvps_val * shares_val == pytest.approx(true_book)
        else:
            assert raw_close * shares_val == pytest.approx(true_mcap)
            assert bvps_val * shares_val == pytest.approx(true_book / spinoff_factor)

    assert shares_window[0] == pytest.approx(raw_shares * spinoff_factor)
    assert shares_window[-1] == pytest.approx(raw_shares)
    assert [
        o.value for o in store.read_raw(sym_id, "xbrl_shares_outstanding", None, post_asof)
    ] == pytest.approx([raw_shares])


def test_pending_unverified_step_does_not_poison_earlier_lookback_slots(tmp_path: Path) -> None:
    sym_id = "us_equity:PEND"
    step_day = date(2024, 4, 1)
    filing_ts = datetime(2024, 2, 10, 20, tzinfo=timezone.utc)
    post_asof = datetime(2024, 4, 10, 0, tzinfo=timezone.utc)
    raw_shares = 400.0e6
    step_factor = 1.25

    history = _DatedFactorHistory(
        {
            sym_id: _daily_range(
                date(2024, 1, 1),
                date(2024, 5, 1),
                lambda d: step_factor if d < step_day else 1.0,
            )
        }
    )
    store = FieldStore(
        _all_split_defs(),
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(bar_provider=history, carry_route=CarryRoute.ENGINE),
    )
    write_field_series(
        store, "PEND", "xbrl_shares_outstanding", [FieldObservation(filing_ts, raw_shares)]
    )

    lookback = 30
    effective_grid, effective_end = _DAILY.instrument_window(sym_id, post_asof)
    grid = effective_grid.points_ending_at(effective_end, lookback)
    ctx = DataContext(
        timestamp=effective_end,
        universe=cast(ResolvedUniverse, None),
        _store=store,
        bar_grid=effective_grid,
    )
    window = ctx.get_field(sym_id, "xbrl_shares_outstanding", lookback)
    pre_slots = [v for t, v in zip(grid, window, strict=True) if t.date() < step_day]
    post_slots = [v for t, v in zip(grid, window, strict=True) if t.date() >= step_day]
    assert pre_slots
    assert post_slots
    assert pre_slots == pytest.approx([raw_shares * step_factor] * len(pre_slots))
    assert all(math.isnan(v) for v in post_slots)
    assert {(e["instrument_id"], e["reason"]) for e in ctx.field_coverage_events()} == {
        (sym_id, "SPLIT_FACTOR_UNKNOWN")
    }
    assert ctx.get_raw_field(sym_id, "xbrl_shares_outstanding") == []


def test_finra_settlement_cutoff_handles_t1_t2_lag_and_fails_closed_when_next_cycle_missing() -> (
    None
):
    # T+1: ex_date == settlement_date (2024-06-14); stockSplitFlag=S lands on next cycle 2024-06-28.
    t1_steps = ((date(2024, 1, 1), 10.0), (date(2024, 6, 14), 1.0))
    t1_meta = FinraSplitMetadata(
        settlement_dates=(date(2024, 6, 14), date(2024, 6, 28)),
        split_settlement_dates=frozenset({date(2024, 6, 28)}),
    )
    assert _classify_step_changes(t1_steps, t1_meta) == ((), ())

    # T+1 cutoff with next cycle not yet published must fail closed as unverified (never spin-off).
    t1_pending = FinraSplitMetadata(
        settlement_dates=(date(2024, 6, 14),),
        split_settlement_dates=frozenset(),
    )
    assert _classify_step_changes(t1_steps, t1_pending) == ((), (date(2024, 6, 14),))

    # T+1 true spin-off on settlement_date once next cycle confirms no stockSplitFlag=S.
    t1_spinoff = FinraSplitMetadata(
        settlement_dates=(date(2024, 6, 14), date(2024, 6, 28)),
        split_settlement_dates=frozenset(),
    )
    assert _classify_step_changes(t1_steps, t1_spinoff) == (((date(2024, 6, 14), 10.0),), ())

    # T+2 (before 2024-05-28): ex_date == settlement_date - 1 (2023-06-14 vs 2023-06-15).
    t2_steps = ((date(2023, 1, 1), 4.0), (date(2023, 6, 14), 1.0))
    t2_meta = FinraSplitMetadata(
        settlement_dates=(date(2023, 6, 15), date(2023, 6, 30)),
        split_settlement_dates=frozenset({date(2023, 6, 30)}),
    )
    assert _classify_step_changes(t2_steps, t2_meta) == ((), ())

    # T+2 cutoff with next cycle missing must also fail closed as unverified.
    t2_pending = FinraSplitMetadata(
        settlement_dates=(date(2023, 6, 15),),
        split_settlement_dates=frozenset(),
    )
    assert _classify_step_changes(t2_steps, t2_pending) == ((), (date(2023, 6, 14),))

    # True spin-off well before settlement cutoff classifies immediately on first settlement cycle.
    early_steps = ((date(2024, 1, 1), 1.185), (date(2024, 4, 1), 1.0))
    early_meta = FinraSplitMetadata(
        settlement_dates=(date(2024, 4, 15),),
        split_settlement_dates=frozenset(),
    )
    spinoffs, unverified = _classify_step_changes(early_steps, early_meta)
    assert unverified == ()
    assert len(spinoffs) == 1
    assert spinoffs[0][0] == date(2024, 4, 1)
    assert spinoffs[0][1] == pytest.approx(1.185)


def test_write_finra_split_metadata_is_thread_safe_under_concurrent_updates(
    tmp_path: Path,
) -> None:
    batch_a = [date(2020, 1, 1) + timedelta(days=i) for i in range(40)]
    batch_b = [date(2021, 1, 1) + timedelta(days=i) for i in range(40)]
    splits_a = {batch_a[5], batch_a[20]}
    splits_b = {batch_b[10], batch_b[30]}

    def _writer(dates: list[date], splits: set[date]) -> None:
        for day in dates:
            write_finra_split_metadata(
                tmp_path,
                "us_equity:NVDA",
                [day],
                [day] if day in splits else [],
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_writer, batch_a, splits_a)
        f2 = pool.submit(_writer, batch_b, splits_b)
        f1.result()
        f2.result()

    meta = read_finra_split_metadata(tmp_path, "us_equity:NVDA")
    assert meta is not None
    assert len(meta.settlement_dates) == 80
    assert set(meta.settlement_dates) == set(batch_a) | set(batch_b)
    assert meta.split_settlement_dates == frozenset(splits_a | splits_b)


def test_finra_metadata_path_rejects_symlinks_and_supports_class_shares(tmp_path: Path) -> None:
    write_finra_split_metadata(tmp_path, "us_equity:BRK-B", [date(2024, 6, 14)], [])
    meta = read_finra_split_metadata(tmp_path, "us_equity:BRK-B")
    assert meta is not None and meta.settlement_dates == (date(2024, 6, 14),)

    meta_dir = tmp_path / FINRA_SPLIT_FLAGS_DIRNAME
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    symlink_file = meta_dir / "EVIL.json"
    symlink_file.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        read_finra_split_metadata(tmp_path, "us_equity:EVIL")
    with pytest.raises(ValueError, match="symlink"):
        write_finra_split_metadata(tmp_path, "us_equity:EVIL", [date(2024, 6, 14)], [])
