"""Regression tests for sparse-tape MARKET fill_timeout_seconds event-time expiry."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from rivus.adapters.local.state_manager import StateManager
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.contracts.venue.live_execution_venue import EXCHANGE_ADAPTER, LiveExecutionVenue
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.prediction_markets.order_lifetime_policy import resolve_order_lifetime_policy
from rivus.core.research.analysis.constant import FILL_RULES
from rivus.core.trading.engine.attachments import NO_ATTACHMENTS, EngineAttachments
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import (
    FillResult,
    SimulatedAdapter,
    SimulatedFillSettings,
)
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter, LiveAdapterPacing
from rivus.core.trading.engine.orders.admission import AllAdmissionGates
from rivus.core.trading.engine.orders.pending_order_queue import PendingOrderQueue
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.orders.types import PartialRemainderPolicy, SubmitOrder
from rivus.core.trading.engine.simulation_exchange import SimulationExchange
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.live.execution_engine import (
    ExecutionEngine,
    OrderStatusUpdate,
    OrderSubmission,
    VenuePosition,
)

_T0 = datetime(2026, 3, 15, 18, 0, 0, tzinfo=timezone.utc)
_SPARSE_SPORTS = "polymarket_sports:cbb-duke-unc-spread-yes"
_OTHER_SPORTS = "polymarket_sports:cbb-kansas-baylor-spread-yes"
_POLY_CLOB = "polymarket:0xabc:YES"
_POLY_NBA = "polymarket_nba:nba-lal-bos-yes"
_POLY_US = "polymarket_us:us-event-1-yes"
_EQUITY = "alpaca:AAPL"
_CRYPTO = "okx_spot:BTC-USDT"

_FREQUENCY_BY_NAME: Dict[str, Frequency] = {
    "15s": Frequency.S_15,
    "1m": Frequency.M_1,
    "5m": Frequency.M_5,
    "1h": Frequency.H_1,
}


def _bar(
    instrument_id: str,
    ts: datetime,
    *,
    frequency: str = "1m",
    price: float = 0.50,
    volume: float = 1000.0,
) -> Bar:
    px = Decimal(str(price))
    return Bar(
        instrument_id=instrument_id,
        timestamp=ts,
        frequency=_FREQUENCY_BY_NAME[frequency],
        open=px,
        high=px + Decimal("0.01"),
        low=px - Decimal("0.01"),
        close=px,
        volume=Decimal(str(volume)),
        trade_count=10 if volume > 0 else 0,
        vwap=px,
        is_sealed=True,
    )


class _ScriptedStrategy(StrategyBase):
    """Emits pre-scripted signals on specific step timestamps."""

    def __init__(self, script: Dict[datetime, List[Signal]]) -> None:
        self._script = script

    def generate_signals(self, context: MarketContext) -> List[Signal]:
        return list(self._script.get(context.timestamp, ()))


def _target_signal(
    instrument_id: str,
    ts: datetime,
    target_qty: Decimal,
    *,
    valid_for: Optional[timedelta] = None,
    signal_id: str = "sig-1",
) -> Signal:
    return Signal(
        signal_id=signal_id,
        strategy_id="sparse-timeout-test",
        instrument_id=instrument_id,
        timestamp=ts,
        signal_type=SignalType.TARGET_QUANTITY,
        value=target_qty,
        confidence=1.0,
        order_type=SignalOrderType.MARKET,
        valid_for=valid_for,
    )


def _limit_signal(
    instrument_id: str,
    ts: datetime,
    target_qty: Decimal,
    limit_price: Decimal,
) -> Signal:
    return Signal(
        signal_id="sig-limit",
        strategy_id="sparse-timeout-test",
        instrument_id=instrument_id,
        timestamp=ts,
        signal_type=SignalType.TARGET_QUANTITY,
        value=target_qty,
        confidence=1.0,
        order_type=SignalOrderType.LIMIT,
        limit_price=limit_price,
    )


def _engine(
    script: Dict[datetime, List[Signal]],
    *,
    primary_frequency: str = "1m",
    fill_timeout_seconds: float = 180.0,
    partial_remainder: PartialRemainderPolicy = PartialRemainderPolicy.DROP,
    state_manager: Optional[StateManager] = None,
) -> TradingEngine:
    config = EngineConfig(
        initial_capital=Decimal("10000"),
        primary_frequency=primary_frequency,
        frequencies=[primary_frequency],
        fill_timeout_seconds=fill_timeout_seconds,
        slippage_bps=0.0,
        fees_bps=0.0,
        partial_remainder_policy=partial_remainder,
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
    )
    attachments = (
        EngineAttachments(state_persistence=state_manager)
        if state_manager is not None
        else NO_ATTACHMENTS
    )
    return TradingEngine(
        _ScriptedStrategy(script),
        adapter,
        config,
        exchange=SimulationExchange.for_config(config),
        attachments=attachments,
    )


def _paper_engine(
    script: Dict[datetime, List[Signal]],
    placement_clock: Callable[[], datetime],
    *,
    primary_frequency: str = "1m",
    fill_timeout_seconds: float = 5.0,
) -> TradingEngine:
    config = EngineConfig(
        initial_capital=Decimal("10000"),
        primary_frequency=primary_frequency,
        frequencies=[primary_frequency],
        fill_timeout_seconds=fill_timeout_seconds,
        slippage_bps=0.0,
        fees_bps=0.0,
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
    )
    return TradingEngine(
        _ScriptedStrategy(script),
        adapter,
        config,
        exchange=SimulationExchange.for_config(config, placement_clock=placement_clock),
        attachments=NO_ATTACHMENTS,
    )


def test_order_lifetime_policy_market_ttl_duration() -> None:
    """LIVE_FILL_TIMEOUT families return ttl_bars * bar_seconds; GTC families return None."""
    for inst in (_POLY_CLOB, _POLY_NBA, _SPARSE_SPORTS):
        policy = resolve_order_lifetime_policy(inst)
        assert policy.market_ttl_bars(fill_timeout_seconds=5.0, bar_seconds=60.0) == 1
        assert policy.market_ttl_duration(fill_timeout_seconds=5.0, bar_seconds=60.0) == timedelta(
            seconds=60
        )
        assert policy.market_ttl_bars(fill_timeout_seconds=180.0, bar_seconds=15.0) == 12
        assert policy.market_ttl_duration(
            fill_timeout_seconds=180.0, bar_seconds=15.0
        ) == timedelta(seconds=180)
        assert policy.market_ttl_bars(fill_timeout_seconds=180.0, bar_seconds=60.0) == 3
        assert policy.market_ttl_duration(
            fill_timeout_seconds=180.0, bar_seconds=60.0
        ) == timedelta(seconds=180)
        assert policy.market_ttl_bars(fill_timeout_seconds=180.0, bar_seconds=300.0) == 1
        assert policy.market_ttl_duration(
            fill_timeout_seconds=180.0, bar_seconds=300.0
        ) == timedelta(seconds=300)

    for gtc_inst in (_POLY_US, _EQUITY, _CRYPTO):
        policy = resolve_order_lifetime_policy(gtc_inst)
        assert policy.market_ttl_bars(fill_timeout_seconds=180.0, bar_seconds=60.0) == 0
        assert policy.market_ttl_duration(fill_timeout_seconds=180.0, bar_seconds=60.0) is None


@pytest.mark.parametrize("instrument_id", [_SPARSE_SPORTS, _POLY_NBA, _POLY_CLOB])
def test_sparse_1m_contract_expires_when_other_instrument_steps_past_timeout(
    instrument_id: str,
) -> None:
    """A 1m sparse contract with fill_timeout_seconds=180 expires when another instrument steps
    past T+3m even with bars_elapsed == 0, and never fills 2.5 hours later."""
    decision_end = _T0 + timedelta(minutes=1)
    engine = _engine(
        {decision_end: [_target_signal(instrument_id, decision_end, Decimal("10"))]},
        primary_frequency="1m",
        fill_timeout_seconds=180.0,
    )

    engine.process_step([_bar(instrument_id, _T0), _bar(_OTHER_SPORTS, _T0)])
    assert len(engine.pending_orders) == 1
    order = engine.pending_orders[0]
    assert order.ttl_bars == 3
    assert order.bars_elapsed == 0
    assert order.expires_at == decision_end + timedelta(seconds=180)

    # Another instrument steps at T+3m (step_cut == expires_at): still alive.
    engine.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=3))])
    assert len(engine.pending_orders) == 1
    assert engine.pending_orders[0].bars_elapsed == 0

    # Another instrument steps at T+4m (step_cut > expires_at): expires with bars_elapsed == 0.
    engine.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=4))])
    assert engine.pending_orders == ()
    assert engine.trades == []

    # Contract prints a bar 2.5 hours later: must not fill.
    engine.process_step([_bar(instrument_id, _T0 + timedelta(minutes=150))])
    assert engine.trades == []
    assert engine.portfolio.get_position(instrument_id) is None


def test_sparse_1m_contract_without_other_instruments_does_not_fill_hours_later() -> None:
    """Even when no other instrument prints in between, a late own bar 2.5h later expires the
    stale MARKET order before any fill attempt."""
    decision_end = _T0 + timedelta(minutes=1)
    engine = _engine(
        {decision_end: [_target_signal(_SPARSE_SPORTS, decision_end, Decimal("10"))]},
        primary_frequency="1m",
        fill_timeout_seconds=180.0,
    )

    engine.process_step([_bar(_SPARSE_SPORTS, _T0)])
    assert len(engine.pending_orders) == 1

    engine.process_step([_bar(_SPARSE_SPORTS, _T0 + timedelta(minutes=150))])
    assert engine.pending_orders == ()
    assert engine.trades == []


@pytest.mark.parametrize(
    ("frequency", "fill_timeout_seconds", "expected_ttl_bars", "bar_seconds"),
    [
        ("1m", 5.0, 1, 60),
        ("15s", 180.0, 12, 15),
        ("1m", 180.0, 3, 60),
        ("5m", 180.0, 1, 300),
    ],
)
def test_dense_bars_preserve_exact_fill_and_expiry_horizon(
    frequency: str,
    fill_timeout_seconds: float,
    expected_ttl_bars: int,
    bar_seconds: int,
) -> None:
    """Dense 1m/15s/5m contracts keep exact bar-count fill attempts, including 5s on 1m
    not expiring before its first next-bar open attempt."""
    delta = timedelta(seconds=bar_seconds)
    decision_end = _T0 + delta

    # Case A: fills on the exact last eligible bar (step_cut == expires_at).
    engine_fill = _engine(
        {decision_end: [_target_signal(_SPARSE_SPORTS, decision_end, Decimal("10"))]},
        primary_frequency=frequency,
        fill_timeout_seconds=fill_timeout_seconds,
    )
    engine_fill.process_step([_bar(_SPARSE_SPORTS, _T0, frequency=frequency)])
    assert len(engine_fill.pending_orders) == 1
    assert engine_fill.pending_orders[0].ttl_bars == expected_ttl_bars
    assert engine_fill.pending_orders[0].expires_at == decision_end + timedelta(
        seconds=expected_ttl_bars * bar_seconds
    )

    # Zero-volume bars for the first (ttl_bars - 1) attempts keep the order resting.
    for step_idx in range(1, expected_ttl_bars):
        engine_fill.process_step(
            [_bar(_SPARSE_SPORTS, _T0 + step_idx * delta, frequency=frequency, volume=0.0)]
        )
        assert len(engine_fill.pending_orders) == 1
        assert engine_fill.trades == []

    # Final eligible bar (step_cut == expires_at) has volume and fills.
    engine_fill.process_step(
        [_bar(_SPARSE_SPORTS, _T0 + expected_ttl_bars * delta, frequency=frequency, volume=100.0)]
    )
    assert engine_fill.pending_orders == ()
    assert len(engine_fill.trades) == 1
    assert engine_fill.trades[0].quantity == Decimal("10")

    # Case B: zero volume through all ttl_bars expires after the last attempt and never fills next.
    engine_expire = _engine(
        {decision_end: [_target_signal(_SPARSE_SPORTS, decision_end, Decimal("10"))]},
        primary_frequency=frequency,
        fill_timeout_seconds=fill_timeout_seconds,
    )
    engine_expire.process_step([_bar(_SPARSE_SPORTS, _T0, frequency=frequency)])
    for step_idx in range(1, expected_ttl_bars + 1):
        engine_expire.process_step(
            [_bar(_SPARSE_SPORTS, _T0 + step_idx * delta, frequency=frequency, volume=0.0)]
        )
    assert engine_expire.pending_orders == ()
    engine_expire.process_step(
        [
            _bar(
                _SPARSE_SPORTS,
                _T0 + (expected_ttl_bars + 1) * delta,
                frequency=frequency,
                volume=100.0,
            )
        ]
    )
    assert engine_expire.trades == []


def test_sparse_exact_boundary_at_expires_at_fills_and_strictly_after_expires() -> None:
    """Exact boundary on sparse tape: step_cut == expires_at fills; step_cut > expires_at lapses."""
    decision_end = _T0 + timedelta(minutes=1)
    deadline = decision_end + timedelta(seconds=180)

    # Sparse bar arrives right at step_cut == expires_at (no bars at T+1m or T+2m): fills.
    engine_eq = _engine(
        {decision_end: [_target_signal(_SPARSE_SPORTS, decision_end, Decimal("10"))]},
        primary_frequency="1m",
        fill_timeout_seconds=180.0,
    )
    engine_eq.process_step([_bar(_SPARSE_SPORTS, _T0)])
    assert engine_eq.pending_orders[0].expires_at == deadline
    engine_eq.process_step([_bar(_SPARSE_SPORTS, _T0 + timedelta(minutes=3))])
    assert len(engine_eq.trades) == 1
    assert engine_eq.trades[0].quantity == Decimal("10")

    # Sparse bar arrives 1 bar after expires_at (step_cut > expires_at): expires without filling.
    engine_gt = _engine(
        {decision_end: [_target_signal(_SPARSE_SPORTS, decision_end, Decimal("10"))]},
        primary_frequency="1m",
        fill_timeout_seconds=180.0,
    )
    engine_gt.process_step([_bar(_SPARSE_SPORTS, _T0)])
    engine_gt.process_step([_bar(_SPARSE_SPORTS, _T0 + timedelta(minutes=4))])
    assert engine_gt.pending_orders == ()
    assert engine_gt.trades == []


def test_valid_for_intersection_on_entries_and_exits_and_limit_isolation() -> None:
    """Shorter valid_for wins on entry; longer valid_for is capped by fill_timeout_seconds;
    exits are never time-expired (neither valid_for nor fill_timeout_seconds); LIMIT ignores
    fill_timeout_seconds."""
    t0_end = _T0 + timedelta(minutes=1)

    # 1) Shorter valid_for (60s) wins over fill_timeout_seconds (180s).
    e_short = _engine(
        {
            t0_end: [
                _target_signal(
                    _SPARSE_SPORTS, t0_end, Decimal("10"), valid_for=timedelta(seconds=60)
                )
            ]
        },
        fill_timeout_seconds=180.0,
    )
    e_short.process_step([_bar(_SPARSE_SPORTS, _T0)])
    assert e_short.pending_orders[0].expires_at == t0_end + timedelta(seconds=60)
    e_short.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=2))])
    assert e_short.pending_orders == ()

    # 2) Longer valid_for (600s) is capped by fill_timeout_seconds (180s).
    e_long = _engine(
        {
            t0_end: [
                _target_signal(
                    _SPARSE_SPORTS, t0_end, Decimal("10"), valid_for=timedelta(seconds=600)
                )
            ]
        },
        fill_timeout_seconds=180.0,
    )
    e_long.process_step([_bar(_SPARSE_SPORTS, _T0)])
    assert e_long.pending_orders[0].expires_at == t0_end + timedelta(seconds=180)
    e_long.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=4))])
    assert e_long.pending_orders == ()

    # 3) Exit is never time-expired even with valid_for set and sparse OTHER steps past timeout.
    t1_end = _T0 + timedelta(minutes=2)
    e_exit = _engine(
        {
            t0_end: [_target_signal(_SPARSE_SPORTS, t0_end, Decimal("10"), signal_id="entry")],
            t1_end: [
                _target_signal(
                    _SPARSE_SPORTS,
                    t1_end,
                    Decimal("0"),
                    valid_for=timedelta(seconds=60),
                    signal_id="exit",
                )
            ],
        },
        fill_timeout_seconds=180.0,
    )
    e_exit.process_step([_bar(_SPARSE_SPORTS, _T0)])
    e_exit.process_step([_bar(_SPARSE_SPORTS, _T0 + timedelta(minutes=1))])
    assert len(e_exit.pending_orders) == 1
    assert e_exit.pending_orders[0].quantity == Decimal("-10")
    assert e_exit.pending_orders[0].expires_at is None

    # Past both valid_for (60s) and fill_timeout_seconds (180s) on OTHER, exit survives.
    e_exit.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=10))])
    assert len(e_exit.pending_orders) == 1
    e_exit.process_step([_bar(_SPARSE_SPORTS, _T0 + timedelta(minutes=11))])
    assert e_exit.pending_orders == ()
    assert e_exit.portfolio.get_position(_SPARSE_SPORTS) is None

    # 4) Exit with default fill_timeout_seconds (5s on 1m) survives sparse gaps and fills next.
    e_exit_fast = _engine(
        {
            t0_end: [_target_signal(_SPARSE_SPORTS, t0_end, Decimal("10"), signal_id="entry")],
            t1_end: [_target_signal(_SPARSE_SPORTS, t1_end, Decimal("0"), signal_id="exit")],
        },
        fill_timeout_seconds=5.0,
    )
    e_exit_fast.process_step([_bar(_SPARSE_SPORTS, _T0)])
    e_exit_fast.process_step([_bar(_SPARSE_SPORTS, _T0 + timedelta(minutes=1))])
    assert e_exit_fast.pending_orders[0].expires_at is None
    e_exit_fast.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=5))])
    assert len(e_exit_fast.pending_orders) == 1
    e_exit_fast.process_step([_bar(_SPARSE_SPORTS, _T0 + timedelta(minutes=6))])
    assert e_exit_fast.pending_orders == ()
    assert e_exit_fast.portfolio.get_position(_SPARSE_SPORTS) is None

    # 5) LIMIT orders on LIVE_FILL_TIMEOUT instruments do not get a fill_timeout expires_at.
    e_limit = _engine(
        {t0_end: [_limit_signal(_SPARSE_SPORTS, t0_end, Decimal("10"), Decimal("0.45"))]},
        fill_timeout_seconds=180.0,
    )
    e_limit.process_step([_bar(_SPARSE_SPORTS, _T0)])
    assert len(e_limit.pending_orders) == 1
    assert e_limit.pending_orders[0].expires_at is None


def test_partial_remainder_closing_order_survives_sparse_gaps_and_uses_own_bar_ttl(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A simulated closing order's resting partial remainder is never time-expired across sparse
    OTHER bars; it keeps waiting for own bars and expires only if own-bar ttl_bars is exhausted."""
    t0_end = _T0 + timedelta(minutes=1)
    t1_end = _T0 + timedelta(minutes=2)
    engine = _engine(
        {
            t0_end: [_target_signal(_SPARSE_SPORTS, t0_end, Decimal("100"), signal_id="entry")],
            t1_end: [_target_signal(_SPARSE_SPORTS, t1_end, Decimal("0"), signal_id="exit")],
        },
        primary_frequency="1m",
        fill_timeout_seconds=180.0,
        partial_remainder=PartialRemainderPolicy.DROP,
    )

    # Bar 0: queue entry; Bar 1: fill 100 and queue exit (-100, ttl_bars=3, expires_at=None).
    engine.process_step([_bar(_SPARSE_SPORTS, _T0, volume=1000.0)])
    engine.process_step([_bar(_SPARSE_SPORTS, _T0 + timedelta(minutes=1), volume=1000.0)])
    assert len(engine.pending_orders) == 1
    assert engine.pending_orders[0].quantity == Decimal("-100")
    assert engine.pending_orders[0].ttl_bars == 3
    assert engine.pending_orders[0].expires_at is None

    # Bar 2: thin volume (40) partially fills -40; remainder -60 rests with expires_at=None.
    engine.process_step([_bar(_SPARSE_SPORTS, _T0 + timedelta(minutes=2), volume=40.0)])
    assert len(engine.pending_orders) == 1
    assert engine.pending_orders[0].quantity == Decimal("-60")
    assert engine.pending_orders[0].bars_elapsed == 1
    assert engine.pending_orders[0].expires_at is None

    # Contract goes silent; another instrument prints past 180s at T+10m: exit remainder survives.
    engine.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=10))])
    assert len(engine.pending_orders) == 1
    assert engine.pending_orders[0].quantity == Decimal("-60")

    # Two more zero-volume own bars exhaust ttl_bars=3 and log closing_order_expired_unfilled.
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        engine.process_step([_bar(_SPARSE_SPORTS, _T0 + timedelta(minutes=11), volume=0.0)])
        assert len(engine.pending_orders) == 1
        engine.process_step([_bar(_SPARSE_SPORTS, _T0 + timedelta(minutes=12), volume=0.0)])
    assert engine.pending_orders == ()
    expired_errors = [
        rec
        for rec in caplog.records
        if rec.levelno == logging.ERROR and rec.getMessage() == "closing_order_expired_unfilled"
    ]
    assert len(expired_errors) == 1
    assert Decimal(str(getattr(expired_errors[0], "unfilled_quantity", "0"))) == Decimal("-60")
    pos = engine.portfolio.get_position(_SPARSE_SPORTS)
    assert pos is not None and pos.quantity == Decimal("60")


@pytest.mark.parametrize(
    ("instrument_id", "price"),
    [(_POLY_US, 0.50), (_EQUITY, 10.0), (_CRYPTO, 10.0)],
)
def test_gtc_instruments_remain_untouched_across_sparse_gaps(
    instrument_id: str, price: float
) -> None:
    """GTC families (polymarket_us, equities, crypto) keep ttl_bars=0 and expires_at=None when
    valid_for is None, and survive multi-hour sparse gaps."""
    decision_end = _T0 + timedelta(minutes=1)
    engine = _engine(
        {decision_end: [_target_signal(instrument_id, decision_end, Decimal("10"))]},
        primary_frequency="1m",
        fill_timeout_seconds=180.0,
    )

    engine.process_step([_bar(instrument_id, _T0, price=price), _bar(_OTHER_SPORTS, _T0)])
    assert len(engine.pending_orders) == 1
    order = engine.pending_orders[0]
    assert order.ttl_bars == 0
    assert order.expires_at is None

    # Another instrument steps 10 minutes later: GTC order must not expire.
    engine.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=10))])
    assert len(engine.pending_orders) == 1

    # Own bar arrives 2.5 hours later: GTC order fills.
    engine.process_step([_bar(instrument_id, _T0 + timedelta(minutes=150), price=price)])
    assert engine.pending_orders == ()
    assert len(engine.trades) == 1
    assert engine.trades[0].quantity == Decimal("10")


def test_open_exits_owned_live_close_is_not_evicted_by_expire_due_or_try_fill_all() -> None:
    """A live whole-position close owned by open_exits is protected from expires_at eviction
    in both expire_due and try_fill_all, matching tick()."""
    queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    decision_end = _T0 + timedelta(minutes=1)
    deadline = decision_end + timedelta(seconds=180)
    close_order = PendingOrder(
        order_id="live-open-exit-1",
        signal=_target_signal(_POLY_CLOB, decision_end, Decimal("0")),
        instrument_id=_POLY_CLOB,
        quantity=Decimal("-10"),
        order_type=SignalOrderType.MARKET,
        trigger_price=None,
        limit_price=None,
        created_bar_timestamp=decision_end,
        ttl_bars=3,
        expires_at=deadline,
    )
    queue.add(close_order)
    queue.open_exits.note(
        StopFillRequest(
            instrument_id=_POLY_CLOB,
            order_id=close_order.order_id,
            quantity=close_order.quantity,
            stop_price=Decimal("0.50"),
            limit_price=None,
        ),
        FillResult(filled=False, trade=None, declined=OrderDeclineReason.STOP_NOT_FILLED),
        decision_end,
    )

    late_step = deadline + timedelta(minutes=10)
    disp = queue.expire_due(late_step)
    assert disp.released == []
    assert [o.order_id for o in queue.orders] == [close_order.order_id]

    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
    )
    portfolio = Portfolio(
        cash=Decimal("1000"),
        positions={},
        timestamp=late_step,
    )
    bar_late = _bar(_POLY_CLOB, late_step - timedelta(minutes=1))
    fill_disp = queue.try_fill_all(bar_late, late_step, adapter, portfolio)
    assert close_order.order_id not in fill_disp.expired_ids


def test_fill_rules_bumped_and_pending_orders_checkpoint_roundtrips_expires_at(
    tmp_path: Path,
) -> None:
    """FILL_RULES is bumped to 3 and live/paper pending_orders.json preserves expires_at under
    schema_version=2 without introducing new checkpoint fields."""
    assert FILL_RULES == 3

    state_manager = StateManager(tmp_path)
    decision_end = _T0 + timedelta(minutes=1)
    engine = _engine(
        {decision_end: [_target_signal(_SPARSE_SPORTS, decision_end, Decimal("10"))]},
        primary_frequency="1m",
        fill_timeout_seconds=180.0,
        state_manager=state_manager,
    )
    engine.process_step([_bar(_SPARSE_SPORTS, _T0)])
    assert len(engine.pending_orders) == 1
    expected_expires_at = decision_end + timedelta(seconds=180)
    assert engine.pending_orders[0].expires_at == expected_expires_at

    recovered = state_manager.recover_pending_orders()
    assert recovered is not None
    assert recovered["schema_version"] == 2
    assert "fill_rules" not in recovered
    assert "signal_bar_price" not in json.dumps(recovered)

    reloaded_queue = PendingOrderQueue(
        default_limit_ttl=1, partial_remainder=PartialRemainderPolicy.DROP
    )
    reloaded_queue.restore_checkpoint_state(recovered)
    assert len(reloaded_queue.orders) == 1
    assert reloaded_queue.orders[0].expires_at == expected_expires_at


def test_live_unfilled_market_order_expires_on_sparse_tape_without_retrying_hours_later() -> None:
    """When a live LIVE_FILL_TIMEOUT MARKET order goes unfilled on its first venue offer and
    returns to PendingOrderQueue, expires_at is stamped from that offer so later sparse bars
    evict it via expire_due rather than retrying hours later."""

    class _RefusingLiveAdapter(SimulatedAdapter):
        def __init__(self) -> None:
            super().__init__(
                SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
            )
            self.attempts = 0

        @property
        def is_simulated(self) -> bool:
            return False

        def try_fill_market_order(
            self, request: object, bar: Bar, timestamp: datetime
        ) -> FillResult:
            self.attempts += 1
            return FillResult(filled=False)

    adapter = _RefusingLiveAdapter()
    queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    decision_end = _T0 + timedelta(minutes=1)
    order = PendingOrder(
        order_id="live-sparse-entry-1",
        signal=_target_signal(_POLY_CLOB, decision_end, Decimal("10")),
        instrument_id=_POLY_CLOB,
        quantity=Decimal("10"),
        order_type=SignalOrderType.MARKET,
        trigger_price=None,
        limit_price=None,
        created_bar_timestamp=decision_end,
        ttl_bars=3,
        expires_at=None,
    )
    queue.add(order)
    queue.wait_for_step_end(order)
    portfolio = Portfolio(cash=Decimal("1000"), positions={}, timestamp=decision_end)

    # First venue offer at decision_end goes unfilled (e.g. LiveAdapter timed out and cancelled).
    disp = queue.send(order, _bar(_POLY_CLOB, _T0), decision_end, adapter, portfolio)
    assert adapter.attempts == 1
    assert disp.released == []
    assert len(queue.orders) == 1
    assert queue.orders[0].expires_at == decision_end + timedelta(seconds=180)
    assert queue.orders[0].bars_elapsed == 0

    # Within horizon: still retained.
    assert queue.expire_due(decision_end + timedelta(seconds=180)).released == []
    assert len(queue.orders) == 1

    # Another instrument steps past T+3m while _POLY_CLOB stays silent: evicted with zero bars.
    evicted = queue.expire_due(decision_end + timedelta(seconds=240))
    assert [o.order_id for o in evicted.released] == [order.order_id]
    assert queue.orders == []
    assert adapter.attempts == 1


class _InMemoryLiveVenue:
    """Minimal live exchange adapter for E2E LiveAdapter + TradingEngine sparse-expiry tests."""

    execution_venue: LiveExecutionVenue = EXCHANGE_ADAPTER

    def __init__(
        self,
        *,
        price: Decimal = Decimal("0.50"),
        partial_sell_qty: Optional[Decimal] = None,
        never_fill: bool = False,
    ) -> None:
        self.price = price
        self.partial_sell_qty = partial_sell_qty
        self.never_fill = never_fill
        self.held: Dict[str, Decimal] = {}
        self.orders: List[Order] = []
        self.fills: Dict[str, Fill] = {}
        self.cancelled: set[str] = set()

    def submit_order(self, order: Order) -> OrderSubmission:
        self.orders.append(order)
        if not self.never_fill:
            if order.side == "sell" and self.partial_sell_qty is not None:
                qty = min(order.quantity, self.partial_sell_qty)
            else:
                qty = order.quantity
            signed = qty if order.side == "buy" else -qty
            self.held[order.instrument_id] = self.held.get(order.instrument_id, Decimal("0")) + (
                signed
            )
            self.fills[order.order_id] = Fill(
                order.order_id,
                order.order_id,
                order.instrument_id,
                _T0,
                qty,
                self.price,
                Decimal("0"),
            )
        return OrderSubmission(order.order_id, True, exchange_order_id=order.order_id)

    def cancel_order(self, order_id: str) -> bool:
        self.cancelled.add(order_id)
        return True

    def get_order_status(self, order_id: str) -> OrderStatusUpdate:
        fill = self.fills.get(order_id)
        order = next(o for o in self.orders if o.order_id == order_id)
        if order_id in self.cancelled:
            status = OrderStatus.CANCELLED
        elif fill is not None and fill.quantity >= order.quantity:
            status = OrderStatus.FILLED
        else:
            status = OrderStatus.OPEN
        filled = Decimal("0") if fill is None else fill.quantity
        fill_px = None if fill is None else fill.price
        return OrderStatusUpdate(order_id, order_id, status, filled, fill_px)

    def get_fills(self, order_id: str) -> List[Fill]:
        return [self.fills[order_id]] if order_id in self.fills else []

    def get_positions(self) -> Dict[str, VenuePosition]:
        return {i: VenuePosition(i, q, None, None) for i, q in self.held.items() if q}

    def total_position(self, instrument_id: str) -> Optional[Decimal]:
        return None

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def position_quantum(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        return ProposalTimeInForce.GTC


def _live_engine(
    venue: _InMemoryLiveVenue,
    script: Dict[datetime, List[Signal]],
    *,
    fill_timeout_seconds: float = 180.0,
    state_manager: Optional[StateManager] = None,
) -> TradingEngine:
    waited = [0.0]

    def sleep(seconds: float) -> None:
        waited[0] += seconds

    adapter = LiveAdapter(
        ExecutionEngine(venue),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(fill_timeout_seconds=0.0, sleeper=sleep, clock=lambda: waited[0]),
    )
    config = EngineConfig(
        initial_capital=Decimal("10000"),
        primary_frequency="1m",
        frequencies=["1m"],
        fill_timeout_seconds=fill_timeout_seconds,
        slippage_bps=0.0,
        fees_bps=0.0,
    )
    attachments = (
        EngineAttachments(state_persistence=state_manager)
        if state_manager is not None
        else NO_ATTACHMENTS
    )
    return TradingEngine(
        _ScriptedStrategy(script),
        adapter,
        config,
        exchange=SimulationExchange.for_config(config),
        attachments=attachments,
    )


def test_live_partial_close_remainder_is_not_time_expired_on_sparse_tape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live partial close (100 -> trim -50) that partially fills -20 on its first venue offer
    keeps expires_at=None on its <order_id>-rest remainder and survives sparse OTHER bars."""
    monkeypatch.setenv("RIVUS_ENV", "prod")
    t0_end = _T0 + timedelta(minutes=1)
    t1_end = _T0 + timedelta(minutes=2)
    venue = _InMemoryLiveVenue(partial_sell_qty=Decimal("20"))
    engine = _live_engine(
        venue,
        {
            t0_end: [_target_signal(_POLY_CLOB, t0_end, Decimal("100"), signal_id="entry")],
            t1_end: [_target_signal(_POLY_CLOB, t1_end, Decimal("50"), signal_id="trim")],
        },
        fill_timeout_seconds=180.0,
    )

    # Step 0: buy 100 fills immediately on venue.
    engine.process_step([_bar(_POLY_CLOB, _T0)])
    assert len(venue.orders) == 1
    assert engine.portfolio.get_position(_POLY_CLOB) is not None
    assert engine.pending_orders == ()

    # Step 1: partial close (-50) fills -20 on first offer, leaving -30 as <id>-rest with no expiry.
    engine.process_step([_bar(_POLY_CLOB, _T0 + timedelta(minutes=1))])
    assert len(venue.orders) == 2
    assert len(engine.pending_orders) == 1
    rest = engine.pending_orders[0]
    assert rest.order_id.endswith("-rest")
    assert rest.quantity == Decimal("-30")
    assert rest.ttl_bars == 3
    assert rest.expires_at is None
    assert engine._exchange.open_exits.get(_POLY_CLOB) is None

    # Sparse OTHER bars past 180s do not time-expire the closing remainder.
    engine.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=6))])
    assert len(engine.pending_orders) == 1
    assert engine.pending_orders[0].order_id == rest.order_id


def test_live_flip_market_order_is_not_time_expired_on_sparse_tape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unfilled live flipping MARKET order (held +10 -> target -10, qty -20) must not get
    expires_at stamped at venue offer and must survive sparse OTHER steps without stranding the
    held position."""
    monkeypatch.setenv("RIVUS_ENV", "prod")
    t0_end = _T0 + timedelta(minutes=1)
    t1_end = _T0 + timedelta(minutes=2)
    venue = _InMemoryLiveVenue(never_fill=False)
    engine = _live_engine(
        venue,
        {
            t0_end: [_target_signal(_POLY_CLOB, t0_end, Decimal("10"), signal_id="entry")],
            t1_end: [_target_signal(_POLY_CLOB, t1_end, Decimal("-10"), signal_id="flip")],
        },
        fill_timeout_seconds=180.0,
    )

    # Step 0: buy +10 fills on venue.
    engine.process_step([_bar(_POLY_CLOB, _T0)])
    assert len(venue.orders) == 1
    pos = engine.portfolio.get_position(_POLY_CLOB)
    assert pos is not None and pos.quantity == Decimal("10")
    assert engine.pending_orders == ()

    # Step 1: flip to -10 (qty -20) goes unfilled on venue offer; must stay expires_at=None.
    venue.never_fill = True
    engine.process_step([_bar(_POLY_CLOB, _T0 + timedelta(minutes=1))])
    assert len(venue.orders) == 2
    assert len(engine.pending_orders) == 1
    flip = engine.pending_orders[0]
    assert flip.quantity == Decimal("-20")
    assert flip.expires_at is None

    # Sparse OTHER bar 10 minutes later must not evict the unfilled flip order.
    engine.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=11))])
    assert len(engine.pending_orders) == 1
    assert engine.pending_orders[0].order_id == flip.order_id


def test_live_order_restarted_before_first_offer_stamps_deadline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A live order queued during newest=False catch-up and restored after restart still stamps
    expires_at on its first real venue offer and expires across sparse bars."""
    monkeypatch.setenv("RIVUS_ENV", "prod")
    t0_end = _T0 + timedelta(minutes=1)
    t1_end = _T0 + timedelta(minutes=2)

    state_a = tmp_path / "case_a"
    sm_a1 = StateManager(state_a)
    venue_a = _InMemoryLiveVenue(never_fill=True)
    eng_a1 = _live_engine(
        venue_a,
        {t0_end: [_target_signal(_POLY_CLOB, t0_end, Decimal("10"), signal_id="catchup")]},
        fill_timeout_seconds=180.0,
        state_manager=sm_a1,
    )
    eng_a1.process_step([_bar(_POLY_CLOB, _T0)], newest=False)
    assert len(venue_a.orders) == 0
    assert len(eng_a1.pending_orders) == 1
    assert eng_a1.pending_orders[0].expires_at is None
    sm_a1.close()

    sm_a2 = StateManager(state_a)
    try:
        recovered_a = sm_a2.recover_pending_orders()
        assert recovered_a is not None
        eng_a2 = _live_engine(venue_a, {}, fill_timeout_seconds=180.0, state_manager=sm_a2)
        eng_a2._exchange.restore(recovered_a)
        assert len(eng_a2.pending_orders) == 1
        assert eng_a2.pending_orders[0].expires_at is None

        # First real venue offer at T0+1m (step_cut=t1_end) times out and stamps expires_at.
        eng_a2.process_step([_bar(_POLY_CLOB, _T0 + timedelta(minutes=1))], newest=True)
        assert len(venue_a.orders) == 1
        assert len(eng_a2.pending_orders) == 1
        assert eng_a2.pending_orders[0].expires_at == t1_end + timedelta(seconds=180)

        # Sparse OTHER bar past t1_end + 180s evicts it.
        eng_a2.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=6))], newest=True)
        assert eng_a2.pending_orders == ()

        # Own bar 2.5h later must not retry.
        eng_a2.process_step([_bar(_POLY_CLOB, _T0 + timedelta(minutes=150))], newest=True)
        assert len(venue_a.orders) == 1
    finally:
        sm_a2.close()


def test_live_order_restarted_after_first_offer_keeps_earlier_deadline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A restarted live order that already has expires_at never extends its earlier deadline on a
    later venue offer."""
    monkeypatch.setenv("RIVUS_ENV", "prod")
    t0_end = _T0 + timedelta(minutes=1)

    state_b = tmp_path / "case_b"
    sm_b1 = StateManager(state_b)
    venue_b = _InMemoryLiveVenue(never_fill=True)
    eng_b1 = _live_engine(
        venue_b,
        {t0_end: [_target_signal(_POLY_CLOB, t0_end, Decimal("10"), signal_id="offered")]},
        fill_timeout_seconds=180.0,
        state_manager=sm_b1,
    )
    eng_b1.process_step([_bar(_POLY_CLOB, _T0)], newest=True)
    original_deadline = t0_end + timedelta(seconds=180)
    assert len(venue_b.orders) == 1
    assert eng_b1.pending_orders[0].expires_at == original_deadline
    sm_b1.close()

    sm_b2 = StateManager(state_b)
    try:
        recovered_b = sm_b2.recover_pending_orders()
        assert recovered_b is not None
        eng_b2 = _live_engine(venue_b, {}, fill_timeout_seconds=180.0, state_manager=sm_b2)
        eng_b2._exchange.restore(recovered_b)
        assert eng_b2.pending_orders[0].expires_at == original_deadline

        # Re-offered at T0+1m: must keep original_deadline, never extend it.
        eng_b2.process_step([_bar(_POLY_CLOB, _T0 + timedelta(minutes=1))], newest=True)
        assert len(eng_b2.pending_orders) == 1
        assert eng_b2.pending_orders[0].expires_at == original_deadline

        # Sparse OTHER bar at T0+4m (step_cut = t0_end + 240s > original_deadline) evicts it.
        eng_b2.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=4))], newest=True)
        assert eng_b2.pending_orders == ()
    finally:
        sm_b2.close()


def test_live_offer_deadline_uses_primary_frequency_not_bar_frequency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 1h bar passed to send() on a primary_frequency='1m' exchange anchors the live offer
    deadline to primary_frequency (3 * 1m = 180s), not bar.frequency (3 * 1h = 3h)."""
    monkeypatch.setenv("RIVUS_ENV", "prod")
    waited = [0.0]

    def sleep(seconds: float) -> None:
        waited[0] += seconds

    venue = _InMemoryLiveVenue(never_fill=True)
    adapter = LiveAdapter(
        ExecutionEngine(venue),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(fill_timeout_seconds=0.0, sleeper=sleep, clock=lambda: waited[0]),
    )
    config = EngineConfig(
        initial_capital=Decimal("10000"),
        primary_frequency="1m",
        frequencies=["1m", "1h"],
        fill_timeout_seconds=180.0,
    )
    exchange = SimulationExchange.for_config(config)
    decision_end = _T0 + timedelta(minutes=1)
    portfolio = Portfolio(cash=Decimal("1000"), positions={}, timestamp=decision_end)
    exchange.bind(lambda: adapter, lambda: portfolio)
    submit = SubmitOrder(
        order_id="live-multifreq-1",
        signal=_target_signal(_POLY_CLOB, decision_end, Decimal("10")),
        instrument_id=_POLY_CLOB,
        quantity=Decimal("10"),
        order_type=SignalOrderType.MARKET,
        stop_price=None,
        limit_price=None,
        created_bar_end=decision_end,
        ttl_bars=3,
        expires_at=None,
    )
    exchange.submit(submit)
    queued = exchange.open_orders()[0]
    assert queued.expires_at is None

    # Offer using a 1h bar at decision_end: deadline must be 180s (3 * 1m), not 3h (3 * 1h).
    hourly_bar = _bar(_POLY_CLOB, _T0 - timedelta(minutes=59), frequency="1h")
    exchange.send(queued, hourly_bar, decision_end)
    assert len(exchange.open_orders()) == 1
    assert exchange.open_orders()[0].expires_at == decision_end + timedelta(seconds=180)
    assert len(exchange.expire_due(decision_end + timedelta(seconds=240))) == 1
    assert exchange.open_orders() == ()


def test_sparse_market_exit_on_reference_bar_fills_at_open_before_protective_stop() -> None:
    """A MARKET exit queued on a reference bar for a sparse Polymarket contract survives
    intervening reference bars without expiring and fills at the contract's next open before a
    hard stop triggers."""
    t0_end = _T0 + timedelta(minutes=1)
    t1_end = _T0 + timedelta(minutes=2)
    t2_end = _T0 + timedelta(minutes=3)
    t3_end = _T0 + timedelta(minutes=4)

    def _trail_sig(ts: datetime, idx: int) -> Signal:
        return Signal(
            signal_id=f"trail-{idx}",
            strategy_id="sparse-exit-stop-test",
            instrument_id=_POLY_CLOB,
            timestamp=ts,
            signal_type=SignalType.TARGET_QUANTITY,
            value=Decimal("10"),
            confidence=1.0,
            order_type=SignalOrderType.TRAIL,
            trail_distance=Decimal("0.05"),
            arm_distance=Decimal("10"),
            hard_stop_distance=Decimal("0.1"),
            stop_limit_slip_bps=0,
            exit_on_arm=False,
            min_hold_bars=0,
            min_hold_seconds=0,
        )

    engine = _engine(
        {
            t0_end: [_target_signal(_POLY_CLOB, t0_end, Decimal("10"), signal_id="entry")],
            t1_end: [_trail_sig(t1_end, 1)],
            t2_end: [
                _trail_sig(t2_end, 2),
                _target_signal(_POLY_CLOB, t2_end, Decimal("0"), signal_id="exit"),
            ],
            t3_end: [_trail_sig(t3_end, 3)],
        },
        primary_frequency="1m",
        fill_timeout_seconds=5.0,
    )

    engine.process_step([_bar(_POLY_CLOB, _T0, price=0.50)])
    engine.process_step([_bar(_POLY_CLOB, _T0 + timedelta(minutes=1), price=0.50)])
    engine.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=2), price=0.50)])
    assert len(engine.pending_orders) == 1
    assert engine.pending_orders[0].quantity == Decimal("-10")
    assert engine.pending_orders[0].expires_at is None
    assert engine.pending_orders[0].created_bar_timestamp == t2_end

    # Intervening reference bar past 5s/60s timeout must not expire the closing MARKET order.
    engine.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=3), price=0.50)])
    assert len(engine.pending_orders) == 1

    # Contract bar opens at 0.475 and drops to 0.30 (below hard stop 0.40): market exit fills at
    # the open (0.475), leaving nothing for the stop.
    drop_bar = Bar(
        instrument_id=_POLY_CLOB,
        timestamp=_T0 + timedelta(minutes=4),
        frequency=Frequency.M_1,
        open=Decimal("0.475"),
        high=Decimal("0.475"),
        low=Decimal("0.30"),
        close=Decimal("0.30"),
        volume=Decimal("1000"),
        trade_count=5,
        vwap=Decimal("0.40"),
        is_sealed=True,
    )
    engine.process_step([drop_bar])
    closing = [t for t in engine.trades if t.quantity < 0]
    assert len(closing) == 1
    assert closing[0].quantity == Decimal("-10")
    assert closing[0].price == Decimal("0.475")
    assert closing[0].fill_type == SignalOrderType.MARKET.value
    pos = engine.portfolio.get_position(_POLY_CLOB)
    assert pos is None or pos.quantity == 0


def test_reference_bar_entry_anchors_deadline_to_decision_step_cut_not_stale_signal_bar() -> None:
    """An entry decided on another instrument's bar anchors created_bar_timestamp and expires_at
    to the decision step cut rather than the contract's stale prior bar, so it is not born
    expired and fills on the next bar while still expiring past the timeout from decision time."""
    t10_end = _T0 + timedelta(minutes=11)

    # Case A: decided at T0+10m (step_cut=t10_end) when contract's last own bar was at T0.
    # Contract prints on the very next bar (T0+11m): must fill at T0+11m.
    engine_fill = _engine(
        {t10_end: [_target_signal(_POLY_CLOB, t10_end, Decimal("10"), signal_id="ref-entry")]},
        primary_frequency="1m",
        fill_timeout_seconds=5.0,
    )
    engine_fill.process_step([_bar(_POLY_CLOB, _T0, price=0.50)])
    engine_fill.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=10), price=0.50)])
    assert len(engine_fill.pending_orders) == 1
    order = engine_fill.pending_orders[0]
    assert order.created_bar_timestamp == t10_end
    assert order.expires_at == t10_end + timedelta(seconds=60)

    engine_fill.process_step([_bar(_POLY_CLOB, _T0 + timedelta(minutes=11), price=0.50)])
    assert len(engine_fill.trades) == 1
    assert engine_fill.trades[0].quantity == Decimal("10")
    assert engine_fill.pending_orders == ()

    # Case B: contract stays silent past t10_end + 60s -> expires cleanly.
    engine_exp = _engine(
        {t10_end: [_target_signal(_POLY_CLOB, t10_end, Decimal("10"), signal_id="ref-entry")]},
        primary_frequency="1m",
        fill_timeout_seconds=5.0,
    )
    engine_exp.process_step([_bar(_POLY_CLOB, _T0, price=0.50)])
    engine_exp.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=10), price=0.50)])
    engine_exp.process_step([_bar(_OTHER_SPORTS, _T0 + timedelta(minutes=12), price=0.50)])
    assert engine_exp.pending_orders == ()
    assert engine_exp.trades == []


@pytest.mark.parametrize(
    ("instrument_id", "frequency", "bar_seconds", "placement_delay_seconds"),
    [
        (_POLY_NBA, "15s", 15, 45),
        (_SPARSE_SPORTS, "1m", 60, 90),
    ],
    ids=["nba-15s-delay-45s", "sports-1m-delay-90s"],
)
def test_paper_delayed_placement_anchors_fill_timeout_to_placed_at(
    instrument_id: str,
    frequency: str,
    bar_seconds: int,
    placement_delay_seconds: int,
) -> None:
    """In paper mode with placement_clock past signal_bar_ts + ttl_duration, an entry MARKET
    order anchors its fill_timeout deadline to max(created_at, placed_at) so it survives
    expire_due at placed_at, fills on a post-placed_at bar, and still expires past
    placed_at + ttl_duration."""
    bar_delta = timedelta(seconds=bar_seconds)
    decision_end = _T0 + bar_delta
    placed_at = decision_end + timedelta(seconds=placement_delay_seconds)

    # Next bar strictly after placed_at (aligned to the bar grid).
    post_placed_bars = (placement_delay_seconds // bar_seconds) + 1
    post_placed_start = decision_end + (post_placed_bars - 1) * bar_delta
    post_placed_end = post_placed_start + bar_delta
    # Mid-bar placements exclude the partial placement bar from fill_timeout_duration.
    anchor = post_placed_end if placed_at > post_placed_start else placed_at
    expected_deadline = anchor + bar_delta
    assert post_placed_end > placed_at
    assert post_placed_end <= expected_deadline

    # Case A: survives expire_due at placed_at and fills on the first post-placed_at bar.
    engine_fill = _paper_engine(
        {decision_end: [_target_signal(instrument_id, decision_end, Decimal("10"))]},
        lambda: placed_at,
        primary_frequency=frequency,
        fill_timeout_seconds=5.0,
    )
    engine_fill.process_step([_bar(instrument_id, _T0, frequency=frequency)])
    assert len(engine_fill.pending_orders) == 1
    assert engine_fill.pending_orders[0].expires_at == expected_deadline

    # Expire check at placed_at itself must not evict the order.
    assert engine_fill._exchange.expire_due(placed_at) == []
    assert len(engine_fill.pending_orders) == 1

    # Any bar closed at or before placed_at is skipped without filling or expiring the order.
    pre_placed_start = post_placed_start - bar_delta
    if pre_placed_start > _T0:
        engine_fill.process_step([_bar(instrument_id, pre_placed_start, frequency=frequency)])
        assert engine_fill.trades == []
        assert len(engine_fill.pending_orders) == 1

    # First post-placed_at bar fills cleanly.
    engine_fill.process_step([_bar(instrument_id, post_placed_start, frequency=frequency)])
    assert engine_fill.pending_orders == ()
    assert len(engine_fill.trades) == 1
    assert engine_fill.trades[0].quantity == Decimal("10")

    # Case B: if no post-placed_at bar fills within timeout, expires cleanly past placed_at + ttl.
    engine_exp = _paper_engine(
        {decision_end: [_target_signal(instrument_id, decision_end, Decimal("10"))]},
        lambda: placed_at,
        primary_frequency=frequency,
        fill_timeout_seconds=5.0,
    )
    engine_exp.process_step([_bar(instrument_id, _T0, frequency=frequency)])
    assert engine_exp._exchange.expire_due(placed_at) == []
    assert len(engine_exp.pending_orders) == 1

    after_deadline_start = expected_deadline
    assert after_deadline_start + bar_delta > expected_deadline
    engine_exp.process_step([_bar(_OTHER_SPORTS, after_deadline_start, frequency=frequency)])
    assert engine_exp.pending_orders == ()
    assert engine_exp.trades == []

    # Subsequent own bar never fills an expired order.
    engine_exp.process_step(
        [_bar(instrument_id, after_deadline_start + bar_delta, frequency=frequency)]
    )
    assert engine_exp.trades == []


def test_paper_fill_timeout_respects_valid_for_early_clock_and_limit_orders() -> None:
    """Paper fill-timeout anchoring intersects with valid_for, clamps against early clocks via
    max(created_at, placed_at), and leaves resting LIMIT orders untouched."""
    decision_end = _T0 + timedelta(minutes=1)
    placed_at = decision_end + timedelta(seconds=90)

    # 1) Longer valid_for (240s -> +240s) is capped by partial-bar-adjusted timeout (18:04:00).
    e_long_vf = _paper_engine(
        {
            decision_end: [
                _target_signal(
                    _SPARSE_SPORTS, decision_end, Decimal("10"), valid_for=timedelta(seconds=240)
                )
            ]
        },
        lambda: placed_at,
    )
    e_long_vf.process_step([_bar(_SPARSE_SPORTS, _T0)])
    assert e_long_vf.pending_orders[0].expires_at == decision_end + timedelta(minutes=3)
    e_long_vf.process_step([_bar(_SPARSE_SPORTS, _T0 + timedelta(minutes=2))])
    assert len(e_long_vf.trades) == 1

    # 2) Shorter valid_for (60s -> +60s) still wins over placed_at + 60s (+150s).
    e_short_vf = _paper_engine(
        {
            decision_end: [
                _target_signal(
                    _SPARSE_SPORTS, decision_end, Decimal("10"), valid_for=timedelta(seconds=60)
                )
            ]
        },
        lambda: placed_at,
    )
    e_short_vf.process_step([_bar(_SPARSE_SPORTS, _T0)])
    assert e_short_vf.pending_orders[0].expires_at == decision_end + timedelta(seconds=60)

    # 3) Placement clock earlier than created_at anchors to created_at (never shortens TTL).
    early_clock = decision_end - timedelta(seconds=30)
    e_early = _paper_engine(
        {decision_end: [_target_signal(_SPARSE_SPORTS, decision_end, Decimal("10"))]},
        lambda: early_clock,
    )
    e_early.process_step([_bar(_SPARSE_SPORTS, _T0)])
    assert e_early.pending_orders[0].expires_at == decision_end + timedelta(seconds=60)

    # 4) Resting LIMIT order in paper mode is unaffected by fill_timeout_duration.
    limit_sig = _limit_signal(_SPARSE_SPORTS, decision_end, Decimal("10"), Decimal("0.45"))
    e_limit = _paper_engine({decision_end: [limit_sig]}, lambda: placed_at)
    e_limit.process_step([_bar(_SPARSE_SPORTS, _T0)])
    assert len(e_limit.pending_orders) == 1
    assert e_limit.pending_orders[0].expires_at is None
