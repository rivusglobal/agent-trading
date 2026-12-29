"""Determinism and exact Decimal parity tests for backtest simulation hot-path optimizations.

Covers:
(a) Lazy ``MarketEvent.event_id`` SHA-256 identity and ``Bar.end_ts`` caching.
(b) Lazy ``ExecutionFeedbackSnapshot`` snapshot fidelity and ``DataContext``-only dispatch.
(c) Incremental ``_other_book_exposure`` exact 28-digit Decimal parity vs brute-force scan.
(d) Step-cached ``BarGrid`` + ``SeriesView``/``FieldStore.read_aligned`` aligned fast-path parity.
(e) End-to-end multi-instrument backtest simulation Decimal parity.
"""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError, dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rivus.core.backtesting.market_context import ExecutionFeedbackSnapshot, MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.market_event import BarValues, EventHeader, EventType, MarketEvent
from rivus.core.contracts.portfolio import Portfolio, Trade
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.market_data.bars.bar_builder import Bar, Frequency, bar_interval
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.fields.field.series_view import SeriesView, _bar_view
from rivus.core.market_data.fields.field.store import (
    FfillPolicy,
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
    _align_ffill,
    _sealed_bar_cut,
)
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.types import (
    AlignmentPolicy,
    Carry,
    CarryRoute,
)
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.strategies.pipeline.order_type import OrderType
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.orders.types import SubmitOrder
from rivus.core.trading.engine.risk.pre_trade_admission import (
    BinaryPriceOutOfRangeError,
)
from rivus.core.trading.engine.risk.pre_trade_limits import pre_trade_limits_for_leverage
from rivus.core.trading.engine.signal_sizing import EngineSignalSizing
from rivus.core.trading.engine.trading_engine import TradingEngine

_T0 = datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc)


def _bar(
    inst: str,
    ts: datetime,
    close: float,
    *,
    volume: float = 1000.0,
    freq: Frequency = Frequency.M_1,
) -> Bar:
    return Bar(
        instrument_id=inst,
        timestamp=ts,
        frequency=freq,
        open=close,
        high=close * 1.001,
        low=close * 0.999,
        close=close,
        volume=volume,
        is_sealed=True,
    )


def _signal(
    inst: str,
    ts: datetime,
    signal_id: str = "sig-1",
    order_type: SignalOrderType = SignalOrderType.MARKET,
    price: Optional[Decimal] = None,
) -> Signal:
    return Signal(
        signal_id=signal_id,
        strategy_id="test_strat",
        instrument_id=inst,
        timestamp=ts,
        signal_type=SignalType.TARGET_WEIGHT,
        value=Decimal("0.1"),
        confidence=1.0,
        reason="test",
        order_type=order_type,
        limit_price=price if order_type is SignalOrderType.LIMIT else None,
        stop_price=price if order_type is SignalOrderType.STOP else None,
    )


# ---------------------------------------------------------------------------
# (a) Lazy MarketEvent.event_id & Bar.end_ts caching
# ---------------------------------------------------------------------------


def test_lazy_market_event_id_matches_compute_event_id_and_preserves_contracts() -> None:
    header = EventHeader(
        instrument_id="okx_perp:BTC-USDT-SWAP",
        timestamp=_T0,
        sequence=7,
        provider="backtest_replay",
        arrival_timestamp=_T0 + timedelta(minutes=1),
    )
    bar_event = MarketEvent.create_bar_event(
        header,
        frequency=Frequency.M_1,
        values=BarValues(
            open=Decimal("50000.125"),
            high=Decimal("50100.5"),
            low=Decimal("49950.25"),
            close=Decimal("50050.75"),
            volume=Decimal("12.345"),
            buy_volume=Decimal("7.1"),
            sell_volume=Decimal("5.245"),
            trade_count=42,
            vwap=Decimal("50025.5"),
        ),
    )
    # Not materialized before first attribute read
    assert "event_id" not in bar_event.__dict__

    expected = MarketEvent.compute_event_id(
        bar_event.instrument_id,
        bar_event.timestamp,
        bar_event.event_type,
        bar_event.payload,
    )
    assert bar_event.event_id == expected
    assert "event_id" in bar_event.__dict__
    assert bar_event.event_id == expected

    # Equality and replace work seamlessly against an explicitly-constructed event
    explicit = MarketEvent(
        event_id=expected,
        instrument_id=bar_event.instrument_id,
        event_type=bar_event.event_type,
        payload=bar_event.payload,
        timestamp=bar_event.timestamp,
        sequence=bar_event.sequence,
        arrival_timestamp=bar_event.arrival_timestamp,
        provider=bar_event.provider,
    )
    lazy_fresh = MarketEvent.create_bar_event(
        header,
        frequency=Frequency.M_1,
        values=BarValues(
            open=Decimal("50000.125"),
            high=Decimal("50100.5"),
            low=Decimal("49950.25"),
            close=Decimal("50050.75"),
            volume=Decimal("12.345"),
            buy_volume=Decimal("7.1"),
            sell_volume=Decimal("5.245"),
            trade_count=42,
            vwap=Decimal("50025.5"),
        ),
    )
    assert lazy_fresh == explicit
    replaced = replace(bar_event, sequence=8)
    assert replaced.event_id == expected

    # Trade and L2 factories also stay lazy and match exact golden hashes
    trade_ev = MarketEvent.create_trade_event(
        EventHeader(
            instrument_id="coinbase_spot:BTC-USD",
            timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            sequence=1,
            arrival_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        ),
        price=50000.0,
        size=1.5,
        side="buy",
        trade_id="abc123",
    )
    assert "event_id" not in trade_ev.__dict__
    assert trade_ev.event_id == "ecd948bea4210eec"

    # Explicit event_id (including empty string) is preserved verbatim without hashing
    empty_id = MarketEvent(
        event_id="",
        instrument_id="coinbase_spot:BTC-USD",
        event_type=EventType.TRADE,
        payload={"price": 1.0, "size": 1.0, "side": "buy", "trade_id": "t"},
        timestamp=_T0,
        sequence=0,
        arrival_timestamp=_T0,
    )
    assert empty_id.event_id == ""

    event_id_attr = "event_id"
    missing_attr = "does_not_exist"
    with pytest.raises(FrozenInstanceError):
        setattr(bar_event, event_id_attr, "mutated")
    with pytest.raises(AttributeError):
        getattr(bar_event, missing_attr)


def test_bar_end_ts_cached_and_matches_bar_interval() -> None:
    utc_bar = _bar("okx_perp:BTC-USDT-SWAP", _T0, 100.0, freq=Frequency.M_5)
    expected = bar_interval(_T0, Frequency.M_5)[1]
    assert utc_bar.end_ts == expected
    assert "end_ts" in utc_bar.__dict__
    assert utc_bar.end_ts == expected

    tz_plus2 = timezone(timedelta(hours=2))
    non_utc_ts = datetime(2026, 3, 1, 2, 0, tzinfo=tz_plus2)
    non_utc_bar = _bar("okx_perp:BTC-USDT-SWAP", non_utc_ts, 100.0, freq=Frequency.H_1)
    assert non_utc_bar.end_ts == bar_interval(non_utc_ts, Frequency.H_1)[1]
    assert non_utc_bar.end_ts.tzinfo is timezone.utc

    shifted = replace(utc_bar, timestamp=_T0 + timedelta(minutes=5))
    assert shifted.end_ts == _T0 + timedelta(minutes=10)

    naive_bar = _bar("okx_perp:BTC-USDT-SWAP", datetime(2026, 3, 1, 0, 0), 100.0)
    with pytest.raises(ValueError, match="timezone-aware"):
        _ = naive_bar.end_ts

    end_ts_attr = "end_ts"
    with pytest.raises(FrozenInstanceError):
        setattr(utc_bar, end_ts_attr, _T0)


# ---------------------------------------------------------------------------
# (b) Lazy ExecutionFeedbackSnapshot & DataContext-only MarketContext skip
# ---------------------------------------------------------------------------


class _ExecutionObservingLegacyStrategy(StrategyBase):
    """Legacy StrategyBase that reads context.execution and captures snapshots across steps."""

    def __init__(self) -> None:
        self.observed_execution: List[ExecutionFeedbackSnapshot] = []
        self.captured_contexts: List[MarketContext] = []
        self._step = 0

    def generate_signals(self, context: MarketContext) -> List[Signal]:
        self._step += 1
        # Keep the first context unread until after later steps mutate orders/trades
        self.captured_contexts.append(context)
        if self._step >= 2:
            self.observed_execution.append(context.execution)
        if self._step == 1:
            return [
                _signal("okx_perp:BTC-USDT-SWAP", context.timestamp, signal_id="m1"),
                _signal(
                    "okx_perp:ETH-USDT-SWAP",
                    context.timestamp,
                    signal_id="l1",
                    order_type=SignalOrderType.LIMIT,
                    price=Decimal("50"),
                ),
            ]
        return []


def test_lazy_execution_feedback_matches_eager_and_preserves_step_snapshot() -> None:
    strat = _ExecutionObservingLegacyStrategy()
    engine = TradingEngine(
        strategy=strat,
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_taker_bps=4.0, fees_maker_bps=2.0, slippage_bps=1.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("10000"),
            primary_frequency="1m",
            frequencies=["1m"],
            limit_order_ttl_bars=5,
        ),
    )

    # Step 1: emits 1 MARKET (BTC) and 1 resting LIMIT (ETH @ 50)
    engine.process_step(
        [
            _bar("okx_perp:BTC-USDT-SWAP", _T0, 100.0),
            _bar("okx_perp:ETH-USDT-SWAP", _T0, 100.0),
        ]
    )
    # Step 2: the BTC market order fills before the strategy decides; the ETH limit stays pending.
    engine.process_step(
        [
            _bar("okx_perp:BTC-USDT-SWAP", _T0 + timedelta(minutes=1), 101.0),
            _bar("okx_perp:ETH-USDT-SWAP", _T0 + timedelta(minutes=1), 101.0),
        ]
    )
    # Step 3: the ETH limit is one bar older.
    engine.process_step(
        [
            _bar("okx_perp:BTC-USDT-SWAP", _T0 + timedelta(minutes=2), 102.0),
            _bar("okx_perp:ETH-USDT-SWAP", _T0 + timedelta(minutes=2), 102.0),
        ]
    )

    # Context 0 was never read during step 1, and MUST still see the empty step-1 state
    # even after step 2 & step 3 created pending orders and filled trades!
    ctx0 = strat.captured_contexts[0]
    assert "execution" not in ctx0.__dict__
    snap0 = ctx0.execution
    assert snap0.pending_orders == ()
    assert snap0.recent_fills == ()
    assert snap0.order_statuses == ()

    # Step 2 observed this bar's BTC fill and the resting ETH limit order
    snap1 = strat.observed_execution[0]
    assert [o.instrument_id for o in snap1.pending_orders] == ["okx_perp:ETH-USDT-SWAP"]
    assert snap1.pending_orders[0].bars_elapsed == 0
    assert [f.instrument_id for f in snap1.recent_fills] == ["okx_perp:BTC-USDT-SWAP"]

    # Step 3 observed the same, the ETH limit one bar older, matching the eager builder
    snap2 = strat.observed_execution[1]
    assert len(snap2.recent_fills) == 1
    assert snap2.recent_fills[0].instrument_id == "okx_perp:BTC-USDT-SWAP"
    assert len(snap2.pending_orders) == 1
    assert snap2.pending_orders[0].instrument_id == "okx_perp:ETH-USDT-SWAP"
    assert snap2.pending_orders[0].bars_elapsed == 1
    assert len(snap2.order_statuses) == 2

    # Direct comparison against _build_execution_feedback_snapshot at current state
    ctx_now = engine._build_market_context(_T0 + timedelta(minutes=3))
    assert "execution" not in ctx_now.__dict__
    assert ctx_now.execution == engine._build_execution_feedback_snapshot()


class _SimplePipelineStrategy:
    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        active = ctx.universe.active()
        if not active:
            return []
        return [
            TradingIntent(
                active[0], Side.LONG, Decimal("0.2"), "enter", order_type=OrderType.MARKET
            )
        ]


def test_pipeline_strategy_skips_market_context_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = TradingEngine(
        strategy=_SimplePipelineStrategy(),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_taker_bps=4.0, fees_maker_bps=2.0, slippage_bps=1.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("10000"),
            primary_frequency="1m",
            frequencies=["1m"],
        ),
    )

    def _forbid_market_context(_self: object, _ts: datetime) -> MarketContext:
        raise AssertionError("_build_market_context must not run for DataContext strategies")

    monkeypatch.setattr(TradingEngine, "_build_market_context", _forbid_market_context)
    engine.process_step([_bar("okx_perp:BTC-USDT-SWAP", _T0, 100.0)])
    engine.process_step([_bar("okx_perp:BTC-USDT-SWAP", _T0 + timedelta(minutes=1), 101.0)])
    market_trades = [t for t in engine.get_result().trades if t.fill_type == "market"]
    assert len(market_trades) == 1
    assert market_trades[0].quantity == Decimal("20")


# ---------------------------------------------------------------------------
# (c) Incremental _other_book_exposure exact Decimal parity
# ---------------------------------------------------------------------------

_INSTS = (
    "okx_perp:AAA-USDT-SWAP",
    "okx_perp:BBB-USDT-SWAP",
    "okx_perp:CCC-USDT-SWAP",
    "polymarket:COND1-YES",
    "okx_perp:UNPRICED-USDT-SWAP",
)


@settings(max_examples=40, deadline=None)
@given(
    ops=st.lists(
        st.tuples(
            st.sampled_from(["market", "limit", "stop", "cancel", "fill", "mark"]),
            st.sampled_from(_INSTS),
            st.sampled_from(
                [
                    Decimal("1.12345678901234567890123"),
                    Decimal("-2.98765432109876543210987"),
                    Decimal("0.33333333333333333333333"),
                    Decimal("-0.77777777777777777777777"),
                    Decimal("5"),
                ]
            ),
            st.sampled_from(
                [
                    Decimal("0.42"),
                    Decimal("0.73"),
                    Decimal("100.123456789"),
                    Decimal("1.25"),  # out of [0, 1] range for binary instrument
                ]
            ),
        ),
        min_size=5,
        max_size=25,
    )
)
def test_incremental_other_book_exposure_matches_full_scan_exactly(
    ops: List[Tuple[str, str, Decimal, Decimal]],
) -> None:
    engine = TradingEngine(
        strategy=_SimplePipelineStrategy(),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_taker_bps=4.0, fees_maker_bps=2.0, slippage_bps=1.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("100000"),
            primary_frequency="1m",
            frequencies=["1m"],
            limits=pre_trade_limits_for_leverage(Decimal("2.0")),
        ),
    )
    # Seed initial bars for priced instruments (leave UNPRICED without bars)
    for inst in _INSTS[:-1]:
        px = 0.55 if inst.startswith("polymarket:") else 100.0
        engine._store_bar_at_frequency(_bar(inst, _T0, px), "1m")

    order_seq = 0
    for step_idx, (op, inst, qty, price) in enumerate(ops, start=1):
        ts = _T0 + timedelta(minutes=step_idx)
        if op == "market":
            order_seq += 1
            sig = _signal(inst, ts, signal_id=f"s{order_seq}")
            engine._exchange.submit(
                SubmitOrder(
                    order_id=f"o{order_seq}",
                    signal=sig,
                    instrument_id=inst,
                    quantity=qty,
                    order_type=SignalOrderType.MARKET,
                    stop_price=None,
                    limit_price=None,
                    created_bar_end=ts,
                    ttl_bars=None,
                )
            )
        elif op == "limit":
            order_seq += 1
            sig = _signal(
                inst,
                ts,
                signal_id=f"s{order_seq}",
                order_type=SignalOrderType.LIMIT,
                price=price,
            )
            engine._exchange.submit(
                SubmitOrder(
                    order_id=f"o{order_seq}",
                    signal=sig,
                    instrument_id=inst,
                    quantity=qty,
                    order_type=SignalOrderType.LIMIT,
                    stop_price=None,
                    limit_price=price,
                    created_bar_end=ts,
                    ttl_bars=3,
                )
            )
        elif op == "stop":
            order_seq += 1
            sig = _signal(
                inst,
                ts,
                signal_id=f"s{order_seq}",
                order_type=SignalOrderType.STOP,
                price=price,
            )
            engine._exchange.submit(
                SubmitOrder(
                    order_id=f"o{order_seq}",
                    signal=sig,
                    instrument_id=inst,
                    quantity=qty,
                    order_type=SignalOrderType.STOP,
                    stop_price=price,
                    limit_price=None,
                    created_bar_end=ts,
                    ttl_bars=None,
                    reduce_only=True,
                )
            )
        elif op == "cancel":
            engine._exchange.cancel_matching(inst)
        elif op == "fill" and inst != _INSTS[-1]:
            fill_price = price if not inst.startswith("polymarket:") else min(price, Decimal("0.9"))
            engine._tracker.apply_trade(
                Trade(
                    trade_id=f"t{step_idx}",
                    instrument_id=inst,
                    timestamp=ts,
                    quantity=qty,
                    price=fill_price,
                    fees=Decimal("0.01"),
                    fill_type="market",
                )
            )
        elif op == "mark" and inst != _INSTS[-1]:
            engine._store_bar_at_frequency(_bar(inst, ts, float(price)), "1m")
            engine._tracker.mark_to_market({inst: price}, ts)

        portfolio = engine._tracker.portfolio
        for query_inst in _INSTS:
            fast_err: Optional[type[BaseException]] = None
            slow_err: Optional[type[BaseException]] = None
            fast_res: Optional[Tuple[Decimal, Decimal]] = None
            slow_res: Optional[Tuple[Decimal, Decimal]] = None
            try:
                fast_res = engine._other_book_exposure(query_inst, portfolio)
            except BinaryPriceOutOfRangeError as exc:
                fast_err = type(exc)
            try:
                slow_res = engine._other_book_exposure_full_scan(query_inst, portfolio)
            except BinaryPriceOutOfRangeError as exc:
                slow_err = type(exc)
            assert fast_err is slow_err
            assert fast_res == slow_res


# ---------------------------------------------------------------------------
# (d) Step-cached BarGrid + SeriesView/FieldStore aligned fast-path parity
# ---------------------------------------------------------------------------


def _assert_float_lists_identical(actual: list[float], expected: list[float]) -> None:
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected, strict=True):
        if math.isnan(e):
            assert math.isnan(a), f"expected NaN, got {a!r}"
        else:
            assert a == e


def _bar_field_defs(
    *,
    max_gap_bars: Optional[int],
    one_native_period: bool = False,
) -> dict[str, FieldDefinition]:
    carry = Carry(
        engine_max_gap_bars=max_gap_bars,
        eval_max_gap_bars=max_gap_bars,
        one_native_period=one_native_period,
    )
    return {
        "close": FieldDefinition(
            name="close",
            cadence=FieldCadence.BAR,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=carry,
            description="bar close",
        ),
        "volume": FieldDefinition(
            name="volume",
            cadence=FieldCadence.BAR,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=carry,
            description="bar volume",
        ),
    }


@dataclass(frozen=True)
class _FfillCase:
    offsets_min: list[int]
    asof_offset_min: float
    lookback: int
    max_gap_bars: Optional[int]
    fill_interior: bool = False
    one_period: bool = False


@pytest.mark.parametrize(
    "case",
    [
        # Perfectly aligned full window (fast path)
        _FfillCase(list(range(30)), 30, 20, 2),
        # Lookback=1 fast path
        _FfillCase(list(range(10)), 10, 1, 0),
        # Warmup leading-NaN aligned fast path (0 < cut < lookback)
        _FfillCase(list(range(5)), 5, 12, 2),
        # Empty as-of (cut == 0)
        _FfillCase(list(range(10, 20)), 5, 6, 2),
        # Interior gap inside window -> must fall back to _align_ffill
        _FfillCase([0, 1, 2, 3, 7, 8, 9, 10], 11, 10, 2),
        # Interior gap with fill_interior=True
        _FfillCase([0, 1, 2, 3, 7, 8, 9, 10], 11, 10, 1, fill_interior=True),
        # Gap BEFORE window, trailing window aligned -> fast path valid!
        _FfillCase([0, 1, 10, 11, 12, 13, 14, 15], 16, 5, 1),
        # Off-grid asof (between bars) -> fallback
        _FfillCase(list(range(15)), 15.5, 8, 2),
        # Stale tail (asof past last bar end) -> fallback
        _FfillCase(list(range(10)), 14, 8, 1),
        # Duplicate timestamp before aligned tail
        _FfillCase([0, 1, 1, 2, 3, 4, 5], 6, 3, 2),
        # Irregular timestamps + one_native_period carry
        _FfillCase([0, 1, 4, 5, 9, 10], 11, 10, None, one_period=True),
        # Historical asof (cut < len(timestamps)) on aligned series
        _FfillCase(list(range(40)), 25, 15, 2),
    ],
)
def test_field_store_aligned_fast_path_matches_align_ffill_exactly(
    tmp_path: Path,
    case: _FfillCase,
) -> None:
    inst = "okx_perp:BTC-USDT-SWAP"
    bars = [
        _bar(inst, _T0 + timedelta(minutes=m), float(100 + idx), volume=float(50 + idx))
        for idx, m in enumerate(case.offsets_min)
    ]
    live_bars: Dict[str, Dict[str, List[Bar]]] = {inst: {"1m": bars}}
    store = FieldStore(
        _bar_field_defs(max_gap_bars=case.max_gap_bars, one_native_period=case.one_period),
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(
            live_bars=live_bars,
            carry_route=CarryRoute.ENGINE,
            interior_hole_fill=(lambda _i: case.fill_interior) if case.fill_interior else None,
        ),
    )
    grid = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    asof = _T0 + timedelta(minutes=case.asof_offset_min)

    actual = store.read_aligned(inst, "close", case.lookback, grid, asof)
    # Reference: direct uncached grid points + _align_ffill
    view: SeriesView = _bar_view(bars, "close")
    delta = grid.bar_delta
    cut = _sealed_bar_cut(view.timestamps, asof, delta)
    ref_points = [asof - delta * i - delta for i in range(case.lookback - 1, -1, -1)]
    max_age = delta * (case.max_gap_bars + 1) if case.max_gap_bars is not None else None
    expected = _align_ffill(
        ref_points,
        view.timestamps,
        view.values,
        cut,
        FfillPolicy(max_age, case.fill_interior, delta if case.one_period else None),
    )
    _assert_float_lists_identical(actual, expected)

    # Mutating the returned list must not corrupt cached SeriesView values
    actual[0] = -999999.0
    actual_again = store.read_aligned(inst, "close", case.lookback, grid, asof)
    _assert_float_lists_identical(actual_again, expected)

    # BarGrid.points_ending_at returns fresh lists matching exact step arithmetic
    pts1 = grid.points_ending_at(asof, case.lookback)
    pts2 = grid.points_ending_at(asof, case.lookback)
    assert pts1 == [asof - delta * i for i in range(case.lookback - 1, -1, -1)]
    pts1.clear()
    assert pts2 == [asof - delta * i for i in range(case.lookback - 1, -1, -1)]


def test_live_bar_views_incremental_append_and_trim_preserves_alignment(tmp_path: Path) -> None:
    inst = "okx_perp:BTC-USDT-SWAP"
    live_bars: Dict[str, Dict[str, List[Bar]]] = {inst: {"1m": []}}
    store = FieldStore(
        _bar_field_defs(max_gap_bars=2),
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(live_bars=live_bars, carry_route=CarryRoute.ENGINE),
    )
    grid = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)

    # Append 15 bars incrementally, introduce a gap at bar 15, then trim list
    for i in range(15):
        live_bars[inst]["1m"].append(_bar(inst, _T0 + timedelta(minutes=i), float(100 + i)))
        asof = _T0 + timedelta(minutes=i + 1)
        got = store.read_aligned(inst, "close", 5, grid, asof)
        expected_tail = [float(100 + j) for j in range(max(0, i - 4), i + 1)]
        expected = [math.nan] * (5 - len(expected_tail)) + expected_tail
        _assert_float_lists_identical(got, expected)

    # Gap of 2 missing minutes (skip 15, 16; add 17)
    live_bars[inst]["1m"].append(_bar(inst, _T0 + timedelta(minutes=17), 200.0))
    got_gap = store.read_aligned(inst, "close", 5, grid, _T0 + timedelta(minutes=18))
    _assert_float_lists_identical(got_gap, [113.0, 114.0, 114.0, 114.0, 200.0])

    # Trim list (replaces list object, simulating engine max_historical_bars trim)
    live_bars[inst]["1m"] = [
        _bar(inst, _T0 + timedelta(minutes=20 + k), float(300 + k)) for k in range(8)
    ]
    got_trimmed = store.read_aligned(inst, "close", 4, grid, _T0 + timedelta(minutes=28))
    _assert_float_lists_identical(got_trimmed, [304.0, 305.0, 306.0, 307.0])


# ---------------------------------------------------------------------------
# (e) Full end-to-end multi-instrument simulation Decimal parity
# ---------------------------------------------------------------------------


class _DeterministicMomentumStrategy:
    """Multi-instrument DataContext strategy with market + limit orders and exits."""

    def __init__(self, lookback: int = 8) -> None:
        self._lookback = lookback
        self._step = 0

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        self._step += 1
        if self._step % 2 != 0:
            return []
        scored: list[tuple[float, str]] = []
        for inst in ctx.universe.active():
            closes = ctx.get_field(inst, "close", self._lookback)
            vols = ctx.get_field(inst, "volume", self._lookback)
            if any(math.isnan(c) for c in closes) or closes[0] <= 0.0:
                continue
            ret = (closes[-1] - closes[0]) / closes[0]
            vol_avg = sum(vols) / len(vols)
            scored.append((ret * (1.0 + vol_avg / 10000.0), inst))
        if len(scored) < 4:
            return []
        scored.sort()
        shorts = [inst for _, inst in scored[:2]]
        longs = [inst for _, inst in scored[-2:]]
        keep = set(longs) | set(shorts)
        intents: list[TradingIntent] = []
        for inst in longs:
            intents.append(
                TradingIntent(inst, Side.LONG, Decimal("0.22"), "long", order_type=OrderType.MARKET)
            )
        for inst in shorts:
            intents.append(
                TradingIntent(
                    inst, Side.SHORT, Decimal("-0.22"), "short", order_type=OrderType.MARKET
                )
            )
        for inst in sorted(portfolio.positions):
            if portfolio.positions[inst].quantity != 0 and inst not in keep:
                intents.append(
                    TradingIntent(
                        inst, Side.FLAT, Decimal("0"), "exit", order_type=OrderType.MARKET
                    )
                )
        return intents


def _run_multi_inst_simulation(
    step_series: list[list[Bar]],
    *,
    force_slow_paths: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[tuple[object, ...]], Decimal, Decimal, list[tuple[object, ...]]]:
    if force_slow_paths:
        monkeypatch.setattr(
            EngineSignalSizing,
            "_other_book_exposure",
            EngineSignalSizing._other_book_exposure_full_scan,
        )
        monkeypatch.setattr(
            "rivus.core.market_data.fields.field.store._aligned_bar_ffill_fast_path",
            lambda *_args, **_kwargs: None,
        )
    engine = TradingEngine(
        strategy=_DeterministicMomentumStrategy(lookback=8),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_taker_bps=4.0, fees_maker_bps=2.0, slippage_bps=1.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("50000"),
            primary_frequency="1m",
            frequencies=["1m"],
            max_historical_bars=15,
            limit_order_ttl_bars=3,
            record_timeline=True,
            limits=pre_trade_limits_for_leverage(Decimal("1.0")),
        ),
    )
    for step_bars in step_series:
        engine.process_step(step_bars)
    result = engine.get_result()
    trades_sig: list[tuple[object, ...]] = [
        (
            t.instrument_id,
            t.timestamp,
            t.quantity,
            t.price,
            t.fees,
            t.fill_type,
            t.requested_price,
            t.slippage_bps,
            t.reason,
        )
        for t in result.trades
    ]
    timeline_rows = list(result.timeline) if result.timeline is not None else []
    timeline_sig: list[tuple[object, ...]] = [
        (
            row.timestamp,
            row.bar_index,
            row.equity,
            row.portfolio.cash,
            len(row.trades_filled),
            len(row.signals_generated),
            tuple(row.suppression_reasons),
        )
        for row in timeline_rows
    ]
    return (
        trades_sig,
        result.final_portfolio.cash,
        result.final_portfolio.total_equity,
        timeline_sig,
    )


def test_end_to_end_multi_instrument_simulation_exact_decimal_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    insts = [f"okx_perp:SYM{k:02d}-USDT-SWAP" for k in range(8)]
    step_series: list[list[Bar]] = []
    for step in range(80):
        ts = _T0 + timedelta(minutes=step)
        step_bars: list[Bar] = []
        for k, inst in enumerate(insts):
            # Include a listing gap for SYM03 at steps 25..27 to exercise fallback too
            if k == 3 and 25 <= step <= 27:
                continue
            price = 100.0 + 3.0 * math.sin(0.17 * step + k * 0.9) + 0.05 * step * ((k % 3) - 1)
            prev = (
                100.0
                + 3.0 * math.sin(0.17 * max(step - 1, 0) + k * 0.9)
                + 0.05 * max(step - 1, 0) * ((k % 3) - 1)
            )
            step_bars.append(
                Bar(
                    instrument_id=inst,
                    timestamp=ts,
                    frequency=Frequency.M_1,
                    open=prev,
                    high=max(prev, price) * 1.001,
                    low=min(prev, price) * 0.999,
                    close=price,
                    volume=1000.0 + 150.0 * ((step + k) % 7),
                    is_sealed=True,
                )
            )
        step_series.append(step_bars)

    fast_out = _run_multi_inst_simulation(
        step_series, force_slow_paths=False, monkeypatch=monkeypatch
    )
    slow_out = _run_multi_inst_simulation(
        step_series, force_slow_paths=True, monkeypatch=monkeypatch
    )

    assert len(fast_out[0]) > 20  # Non-trivial trade count exercised
    assert fast_out == slow_out
