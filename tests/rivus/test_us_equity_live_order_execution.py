"""Tests for live US equity order submission, resting, and same-step TTL."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Callable, Optional

import pytest

from rivus.adapters.alpaca.descriptor import ALPACA_EQUITY
from rivus.adapters.alpaca.live_wiring import ALPACA_LIVE_ADAPTER_POLICY
from rivus.adapters.robinhood.live_wiring import VENUE_LIVE_ADAPTER_POLICY
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.constant import PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS
from rivus.core.trading.engine.execution.adapter import (
    LimitFillRequest,
    SimulatedAdapter,
    SimulatedFillSettings,
)
from rivus.core.trading.engine.execution.live_adapter import (
    SHARED_LIVE_ADAPTER_POLICY,
    LiveAdapter,
    LiveAdapterPacing,
    LiveAdapterPolicy,
)
from rivus.core.trading.engine.orders.admission import AllAdmissionGates
from rivus.core.trading.engine.orders.pending_order_queue import PendingOrderQueue
from rivus.core.trading.engine.orders.types import MarketFillRequest, PartialRemainderPolicy
from rivus.core.trading.engine.step_recording import _StepOutcome
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.live.execution_engine import (
    ExecutionEngine,
    OrderStatusUpdate,
    OrderSubmission,
    VenuePosition,
)

INSTRUMENT = "tiingo_iex:AAPL"
SECOND_INSTRUMENT = "tiingo_iex:MSFT"
T0 = datetime(2025, 12, 1, 0, 0, tzinfo=timezone.utc)


def _daily_bar(
    day_offset: int,
    *,
    open_: float,
    close: float,
    low: float | None = None,
    instrument_id: str = INSTRUMENT,
) -> Bar:
    lo = min(open_, close) if low is None else low
    hi = max(open_, close)
    return Bar(
        instrument_id=instrument_id,
        timestamp=T0 + timedelta(days=day_offset),
        frequency=Frequency.D_1,
        open=open_,
        high=hi,
        low=lo,
        close=close,
        volume=100_000.0,
        trade_count=100,
        is_sealed=True,
    )


@dataclass
class _ClosedMarketBroker:
    """In-memory equity broker that queues orders while closed and fills when opened."""

    execution_venue: LiveExecutionVenue = ALPACA_EQUITY
    market_open: bool = False
    fill_price: Decimal = Decimal("105.00")
    decline_sells: Optional[OrderDeclineReason] = None
    submitted: list[Order] = field(default_factory=list)
    cancelled: list[str] = field(default_factory=list)
    statuses: dict[str, OrderStatus] = field(default_factory=dict)
    reported_filled_qty: dict[str, Decimal] = field(default_factory=dict)
    fills_by_order: dict[str, list[Fill]] = field(default_factory=dict)
    fill_polls: dict[str, int] = field(default_factory=dict)
    held: Decimal = Decimal("0")
    held_by_instrument: dict[str, Decimal] = field(default_factory=dict)

    def submit_order(self, order: Order) -> OrderSubmission:
        if order.reduce_only and self.decline_sells is not None:
            return OrderSubmission(
                order_id=order.order_id,
                success=False,
                decline_reason=self.decline_sells,
            )
        self.submitted.append(order)
        self.statuses[order.order_id] = OrderStatus.OPEN
        self.fills_by_order[order.order_id] = []
        if self.market_open:
            self.fill_resting(order.order_id, price=self.fill_price)
        return OrderSubmission(
            order_id=order.order_id,
            success=True,
            exchange_order_id=order.order_id,
        )

    def fill_resting(self, order_id: str, *, price: Decimal) -> None:
        order = next(o for o in self.submitted if o.order_id == order_id)
        signed = order.quantity if order.side == "buy" else -order.quantity
        if order.instrument_id == INSTRUMENT:
            self.held += signed
        self.held_by_instrument[order.instrument_id] = (
            self.held_by_instrument.get(order.instrument_id, Decimal("0")) + signed
        )
        self.statuses[order_id] = OrderStatus.FILLED
        self.fills_by_order[order_id] = [
            Fill(
                fill_id=f"{order_id}:{order.quantity}",
                order_id=order_id,
                instrument_id=order.instrument_id,
                timestamp=T0 + timedelta(days=1, hours=14, minutes=30),
                quantity=order.quantity,
                price=price,
                fees=Decimal("0"),
            )
        ]

    def reject_resting(self, order_id: str) -> None:
        self.statuses[order_id] = OrderStatus.REJECTED

    def end_resting(
        self, order_id: str, status: OrderStatus, *, reported_filled: Decimal = Decimal("0")
    ) -> None:
        self.statuses[order_id] = status
        if reported_filled != 0:
            self.reported_filled_qty[order_id] = reported_filled

    def cancel_order(self, order_id: str) -> bool:
        self.cancelled.append(order_id)
        if self.statuses.get(order_id) == OrderStatus.OPEN:
            self.statuses[order_id] = OrderStatus.CANCELLED
        return True

    def get_order_status(self, order_id: str) -> Optional[OrderStatusUpdate]:
        status = self.statuses.get(order_id)
        if status is None:
            return None
        fills = self.fills_by_order.get(order_id, [])
        filled_qty = self.reported_filled_qty.get(
            order_id, sum((f.quantity for f in fills), Decimal("0"))
        )
        avg_price = fills[0].price if fills else None
        return OrderStatusUpdate(
            order_id=order_id,
            exchange_order_id=order_id,
            status=status,
            filled_quantity=filled_qty,
            average_fill_price=avg_price,
        )

    def get_fills(self, order_id: str) -> list[Fill]:
        self.fill_polls[order_id] = self.fill_polls.get(order_id, 0) + 1
        return list(self.fills_by_order.get(order_id, []))

    def get_positions(self) -> dict[str, VenuePosition]:
        positions: dict[str, VenuePosition] = {}
        for inst, qty in self.held_by_instrument.items():
            if qty != 0:
                positions[inst] = VenuePosition(
                    instrument_id=inst,
                    quantity=qty,
                    entry_price=self.fill_price,
                    mark_price=self.fill_price,
                )
        if not positions and self.held != 0:
            positions[INSTRUMENT] = VenuePosition(
                instrument_id=INSTRUMENT,
                quantity=self.held,
                entry_price=self.fill_price,
                mark_price=self.fill_price,
            )
        return positions

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def position_quantum(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        return Decimal("1")

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        return ProposalTimeInForce.DAY


class _OneShotStrategy(StrategyBase):
    def __init__(self, build_signals: Callable[[int, MarketContext], list[Signal]]) -> None:
        self._build_signals = build_signals
        self._step = -1

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        self._step += 1
        return self._build_signals(self._step, context)


def _advancing_clock(step_seconds: float = 1.0) -> Callable[[], float]:
    state = {"now": 0.0}

    def _tick() -> float:
        current = state["now"]
        state["now"] += step_seconds
        return current

    return _tick


def _engine(
    broker: _ClosedMarketBroker,
    policy: LiveAdapterPolicy,
    strategy: StrategyBase,
    *,
    limit_order_ttl_bars: int = 1,
    record_timeline: bool = False,
) -> TradingEngine:
    live = LiveAdapter(
        ExecutionEngine(broker),
        None,
        policy,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(
            fill_timeout_seconds=5.0,
            poll_interval_seconds=0.5,
            sleeper=lambda _s: None,
            clock=_advancing_clock(2.0),
        ),
    )
    engine = TradingEngine(
        strategy=strategy,
        execution_adapter=live,
        config=EngineConfig(
            initial_capital=Decimal("10000"),
            primary_frequency="1d",
            frequencies=["1d"],
            limit_order_ttl_bars=limit_order_ttl_bars,
            rebalance_band_pct=Decimal("0"),
            min_trade_notional=Decimal("0"),
            fees_bps=0.0,
            slippage_bps=0.0,
            record_timeline=record_timeline,
        ),
    )
    engine.enable_realtime_resolution_handling()
    return engine


@pytest.mark.parametrize(
    "policy",
    [ALPACA_LIVE_ADAPTER_POLICY, VENUE_LIVE_ADAPTER_POLICY],
    ids=["alpaca", "robinhood"],
)
@pytest.mark.parametrize(
    ("order_type", "limit_price"),
    [
        (SignalOrderType.MARKET, None),
        (SignalOrderType.LIMIT, Decimal("98.50")),
    ],
    ids=["market", "limit"],
)
def test_closed_market_order_submits_on_decision_step_and_rests_without_5s_cancel(
    monkeypatch: pytest.MonkeyPatch,
    policy: LiveAdapterPolicy,
    order_type: SignalOrderType,
    limit_price: Optional[Decimal],
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    broker = _ClosedMarketBroker(market_open=False)

    def _signals(step: int, context: MarketContext) -> list[Signal]:
        if step != 0:
            return []
        return [
            Signal(
                signal_id="entry-0",
                strategy_id="s",
                instrument_id=INSTRUMENT,
                timestamp=context.timestamp,
                signal_type=SignalType.TARGET_QUANTITY,
                value=Decimal("10"),
                confidence=1.0,
                order_type=order_type,
                limit_price=limit_price,
            )
        ]

    engine = _engine(broker, policy, _OneShotStrategy(_signals), limit_order_ttl_bars=1)

    engine.process_step([_daily_bar(0, open_=100.0, close=100.0)])

    assert len(broker.submitted) == 1
    assert broker.submitted[0].order_type is order_type
    assert broker.submitted[0].limit_price == limit_price
    assert broker.submitted[0].quantity == Decimal("10")
    assert broker.cancelled == []
    open_orders = engine._exchange.open_orders()
    assert len(open_orders) == 1
    assert open_orders[0].bars_elapsed == 0
    assert engine.portfolio.get_position(INSTRUMENT) is None

    fill_price = Decimal("102.00") if limit_price is None else limit_price
    broker.fill_resting(broker.submitted[0].order_id, price=fill_price)

    engine.process_step([_daily_bar(1, open_=102.0, close=104.0)])

    assert len(broker.submitted) == 1
    assert broker.cancelled == []
    assert len(engine._exchange.open_orders()) == 0
    assert len(engine.trades) == 1
    assert engine.trades[0].quantity == Decimal("10")
    assert engine.trades[0].price == fill_price
    pos = engine.portfolio.get_position(INSTRUMENT)
    assert pos is not None and pos.quantity == Decimal("10")


@pytest.mark.parametrize(
    "policy",
    [ALPACA_LIVE_ADAPTER_POLICY, VENUE_LIVE_ADAPTER_POLICY],
    ids=["alpaca", "robinhood"],
)
def test_unfilled_limit_with_ttl_1_survives_decision_step_and_expires_after_one_session(
    monkeypatch: pytest.MonkeyPatch,
    policy: LiveAdapterPolicy,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    broker = _ClosedMarketBroker(market_open=False)

    def _signals(step: int, context: MarketContext) -> list[Signal]:
        if step != 0:
            return []
        return [
            Signal(
                signal_id="lim-0",
                strategy_id="s",
                instrument_id=INSTRUMENT,
                timestamp=context.timestamp,
                signal_type=SignalType.TARGET_QUANTITY,
                value=Decimal("5"),
                confidence=1.0,
                order_type=SignalOrderType.LIMIT,
                limit_price=Decimal("90.00"),
            )
        ]

    engine = _engine(
        broker,
        policy,
        _OneShotStrategy(_signals),
        limit_order_ttl_bars=1,
        record_timeline=True,
    )

    engine.process_step([_daily_bar(0, open_=100.0, close=100.0)])

    assert len(broker.submitted) == 1
    assert broker.cancelled == []
    open_orders = engine._exchange.open_orders()
    assert len(open_orders) == 1
    assert open_orders[0].bars_elapsed == 0
    assert engine._last_timeline_snapshot is not None
    assert engine._last_timeline_snapshot.orders_expired == []

    engine.process_step([_daily_bar(1, open_=100.0, close=101.0)])

    assert len(broker.submitted) == 1
    assert broker.cancelled == [broker.submitted[0].order_id]
    assert engine._exchange.open_orders() == ()
    assert engine.trades == []


def test_pending_order_queue_tick_never_ages_order_on_creation_timestamp() -> None:
    queue = PendingOrderQueue(
        default_limit_ttl=1,
        partial_remainder=PartialRemainderPolicy.DROP,
    )
    created_at = T0 + timedelta(days=1)
    signal = Signal(
        signal_id="s-1",
        strategy_id="s",
        instrument_id=INSTRUMENT,
        timestamp=created_at,
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("5"),
        confidence=1.0,
        order_type=SignalOrderType.LIMIT,
        limit_price=Decimal("95.00"),
    )
    queue.add(
        PendingOrder(
            order_id="o-1",
            signal=signal,
            instrument_id=INSTRUMENT,
            quantity=Decimal("5"),
            order_type=SignalOrderType.LIMIT,
            trigger_price=None,
            limit_price=Decimal("95.00"),
            created_bar_timestamp=created_at,
            ttl_bars=1,
            bars_elapsed=0,
        )
    )

    same_step = queue.tick(instrument_id=INSTRUMENT, at=created_at)
    assert same_step.released == []
    assert len(queue.orders) == 1
    assert queue.orders[0].bars_elapsed == 0

    next_step = queue.tick(instrument_id=INSTRUMENT, at=created_at + timedelta(days=1))
    assert [o.order_id for o in next_step.released] == ["o-1"]
    assert queue.orders == []


def test_stop_order_is_not_submitted_on_decision_step(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    broker = _ClosedMarketBroker(market_open=True, fill_price=Decimal("100.00"))

    def _signals(step: int, context: MarketContext) -> list[Signal]:
        if step == 0:
            return [
                Signal(
                    signal_id="buy-0",
                    strategy_id="s",
                    instrument_id=INSTRUMENT,
                    timestamp=context.timestamp,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=Decimal("5"),
                    confidence=1.0,
                    order_type=SignalOrderType.MARKET,
                ),
                Signal(
                    signal_id="stop-0",
                    strategy_id="s",
                    instrument_id=INSTRUMENT,
                    timestamp=context.timestamp,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=Decimal("0"),
                    confidence=1.0,
                    order_type=SignalOrderType.STOP,
                    stop_price=Decimal("101.00"),
                ),
            ]
        return []

    engine = _engine(broker, ALPACA_LIVE_ADAPTER_POLICY, _OneShotStrategy(_signals))
    engine.process_step([_daily_bar(0, open_=100.0, close=100.0, low=95.0)])

    assert [(o.side, o.order_type, o.quantity) for o in broker.submitted] == [
        ("buy", SignalOrderType.MARKET, Decimal("5"))
    ]
    open_orders = engine._exchange.open_orders()
    assert len(open_orders) == 1
    assert open_orders[0].order_type is SignalOrderType.STOP


def test_backtest_preserves_next_bar_fill_semantics_and_live_sends_on_deciding_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")

    def _signals(step: int, context: MarketContext) -> list[Signal]:
        if step != 0:
            return []
        return [
            Signal(
                signal_id="buy-0",
                strategy_id="s",
                instrument_id=INSTRUMENT,
                timestamp=context.timestamp,
                signal_type=SignalType.TARGET_QUANTITY,
                value=Decimal("5"),
                confidence=1.0,
                order_type=SignalOrderType.MARKET,
            )
        ]

    sim_engine = TradingEngine(
        strategy=_OneShotStrategy(_signals),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("10000"),
            primary_frequency="1d",
            frequencies=["1d"],
            rebalance_band_pct=Decimal("0"),
            min_trade_notional=Decimal("0"),
        ),
    )
    sim_engine.process_step([_daily_bar(0, open_=100.0, close=100.0)])
    assert sim_engine.trades == []
    assert len(sim_engine._exchange.open_orders()) == 1

    sim_engine.process_step([_daily_bar(1, open_=104.0, close=105.0)])
    assert len(sim_engine.trades) == 1
    assert sim_engine.trades[0].price == Decimal("104")

    broker = _ClosedMarketBroker(market_open=True, fill_price=Decimal("100.00"))
    shared_engine = _engine(broker, SHARED_LIVE_ADAPTER_POLICY, _OneShotStrategy(_signals))
    shared_engine.process_step([_daily_bar(0, open_=100.0, close=100.0)])
    assert len(broker.submitted) == 1
    assert broker.submitted[0].quantity == Decimal("5")


def test_resting_market_order_rejected_after_acceptance_declines_and_forgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    broker = _ClosedMarketBroker(market_open=False)
    live = LiveAdapter(
        ExecutionEngine(broker),
        None,
        ALPACA_LIVE_ADAPTER_POLICY,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(
            fill_timeout_seconds=0.0,
            sleeper=lambda _s: None,
            clock=lambda: 0.0,
        ),
    )
    bar = _daily_bar(0, open_=100.0, close=100.0)
    req = MarketFillRequest(INSTRUMENT, "engine-rej-1", Decimal("3"), reduce_only=False)

    first = live.try_fill_market_order(req, bar, T0 + timedelta(days=1))
    assert not first.filled
    assert first.declined is None
    assert len(broker.submitted) == 1
    assert broker.cancelled == []

    broker.reject_resting(broker.submitted[0].order_id)
    second = live.try_fill_market_order(req, bar, T0 + timedelta(days=2))
    assert not second.filled
    assert second.declined is OrderDeclineReason.VENUE_REJECTED
    assert len(broker.submitted) == 1
    assert broker.cancelled == []


@pytest.mark.parametrize(
    ("order_type", "limit_price"),
    [
        (SignalOrderType.MARKET, None),
        (SignalOrderType.LIMIT, Decimal("98.50")),
    ],
    ids=["market", "limit"],
)
@pytest.mark.parametrize(
    "terminal_status",
    [OrderStatus.EXPIRED, OrderStatus.CANCELLED],
    ids=["expired", "cancelled"],
)
def test_resting_order_expired_or_cancelled_at_venue_clears_and_stops_polling(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    order_type: SignalOrderType,
    limit_price: Optional[Decimal],
    terminal_status: OrderStatus,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    broker = _ClosedMarketBroker(market_open=False)
    live = LiveAdapter(
        ExecutionEngine(broker),
        None,
        ALPACA_LIVE_ADAPTER_POLICY,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(
            fill_timeout_seconds=0.0,
            sleeper=lambda _s: None,
            clock=lambda: 0.0,
        ),
    )
    bar = _daily_bar(0, open_=100.0, close=100.0)
    engine_order_id = f"engine-{order_type.value}-{terminal_status.value}"

    def _try_fill(ts: datetime):
        if limit_price is None:
            return live.try_fill_market_order(
                MarketFillRequest(INSTRUMENT, engine_order_id, Decimal("3"), reduce_only=False),
                bar,
                ts,
            )
        return live.try_fill_limit_order(
            LimitFillRequest(
                INSTRUMENT, engine_order_id, Decimal("3"), limit_price, reduce_only=False
            ),
            bar,
            ts,
        )

    first = _try_fill(T0 + timedelta(days=1))
    assert not first.filled
    assert first.declined is None
    assert live.has_tracked_order(engine_order_id)
    assert len(broker.submitted) == 1
    dead_venue_id = broker.submitted[0].order_id

    broker.end_resting(dead_venue_id, terminal_status)
    with caplog.at_level("WARNING"):
        second = _try_fill(T0 + timedelta(days=2))
    assert not second.filled
    assert second.declined is None
    assert second.fill_proportion == Decimal("0")
    assert not live.has_tracked_order(engine_order_id)
    assert len(broker.submitted) == 1
    assert broker.cancelled == []
    assert any(
        record.message == "live_order_ended_unfilled"
        and getattr(record, "status", None) == terminal_status.value
        for record in caplog.records
    )

    third = _try_fill(T0 + timedelta(days=3))
    assert not third.filled
    assert len(broker.submitted) == 2
    assert broker.submitted[1].order_id != dead_venue_id
    assert live.has_tracked_order(engine_order_id)


def test_resting_order_terminal_status_with_lagging_fills_stays_tracked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    broker = _ClosedMarketBroker(market_open=False)
    live = LiveAdapter(
        ExecutionEngine(broker),
        None,
        ALPACA_LIVE_ADAPTER_POLICY,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(
            fill_timeout_seconds=0.0,
            sleeper=lambda _s: None,
            clock=lambda: 0.0,
        ),
    )
    bar = _daily_bar(0, open_=100.0, close=100.0)
    req = MarketFillRequest(INSTRUMENT, "engine-lag-fill", Decimal("3"), reduce_only=False)

    live.try_fill_market_order(req, bar, T0 + timedelta(days=1))
    venue_id = broker.submitted[0].order_id
    broker.end_resting(venue_id, OrderStatus.EXPIRED, reported_filled=Decimal("2"))

    polled = live.try_fill_market_order(req, bar, T0 + timedelta(days=2))
    assert not polled.filled
    assert live.has_tracked_order("engine-lag-fill")
    assert len(broker.submitted) == 1


def test_stored_bar_instrument_submits_on_decision_step_when_submit_bar_end_precedes_step_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    broker = _ClosedMarketBroker(market_open=False)

    def _signals(step: int, context: MarketContext) -> list[Signal]:
        if step != 1:
            return []
        return [
            Signal(
                signal_id="stored-msft-1",
                strategy_id="s",
                instrument_id=SECOND_INSTRUMENT,
                timestamp=context.timestamp,
                signal_type=SignalType.TARGET_QUANTITY,
                value=Decimal("4"),
                confidence=1.0,
                order_type=SignalOrderType.MARKET,
            )
        ]

    engine = _engine(broker, ALPACA_LIVE_ADAPTER_POLICY, _OneShotStrategy(_signals))
    engine.process_step(
        [
            _daily_bar(0, open_=100.0, close=100.0, instrument_id=INSTRUMENT),
            _daily_bar(0, open_=200.0, close=200.0, instrument_id=SECOND_INSTRUMENT),
        ]
    )
    assert broker.submitted == []

    engine.process_step([_daily_bar(1, open_=101.0, close=101.0, instrument_id=INSTRUMENT)])

    assert [(o.instrument_id, o.side, o.quantity) for o in broker.submitted] == [
        (SECOND_INSTRUMENT, "buy", Decimal("4"))
    ]


def test_stored_bar_order_stamped_with_step_cut_submits_on_decision_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    broker = _ClosedMarketBroker(market_open=False)

    engine = _engine(broker, ALPACA_LIVE_ADAPTER_POLICY, _OneShotStrategy(lambda _s, _c: []))
    engine.process_step(
        [
            _daily_bar(0, open_=100.0, close=100.0, instrument_id=INSTRUMENT),
            _daily_bar(0, open_=200.0, close=200.0, instrument_id=SECOND_INSTRUMENT),
        ]
    )
    step1_bar = _daily_bar(1, open_=101.0, close=101.0, instrument_id=INSTRUMENT)
    step1_cut = T0 + timedelta(days=2)
    step1_signal = Signal(
        signal_id="stored-step-cut-1",
        strategy_id="s",
        instrument_id=SECOND_INSTRUMENT,
        timestamp=step1_cut,
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("4"),
        confidence=1.0,
        order_type=SignalOrderType.MARKET,
    )
    engine._queue_market_order(step1_signal, Decimal("4"), step1_cut, engine_owned=True)

    engine._route_decision_step_orders(step1_bar, [step1_bar], step1_cut, _StepOutcome())

    assert [(o.instrument_id, o.side, o.quantity) for o in broker.submitted] == [
        (SECOND_INSTRUMENT, "buy", Decimal("4"))
    ]


def test_stored_bar_prior_step_order_is_not_repolled_on_later_decision_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    broker = _ClosedMarketBroker(market_open=False)

    def _signals(step: int, context: MarketContext) -> list[Signal]:
        if step != 0:
            return []
        return [
            Signal(
                signal_id="msft-day0",
                strategy_id="s",
                instrument_id=SECOND_INSTRUMENT,
                timestamp=context.timestamp,
                signal_type=SignalType.TARGET_QUANTITY,
                value=Decimal("4"),
                confidence=1.0,
                order_type=SignalOrderType.MARKET,
            )
        ]

    engine = _engine(broker, ALPACA_LIVE_ADAPTER_POLICY, _OneShotStrategy(_signals))
    engine.process_step(
        [
            _daily_bar(0, open_=100.0, close=100.0, instrument_id=INSTRUMENT),
            _daily_bar(0, open_=200.0, close=200.0, instrument_id=SECOND_INSTRUMENT),
        ]
    )
    assert len(broker.submitted) == 1
    msft_order_id = broker.submitted[0].order_id
    polls_after_step0 = broker.fill_polls[msft_order_id]

    engine.process_step([_daily_bar(1, open_=101.0, close=101.0, instrument_id=INSTRUMENT)])
    assert broker.fill_polls[msft_order_id] == polls_after_step0


def test_decision_step_declined_closing_sell_surfaces_protective_exits_not_submitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    broker = _ClosedMarketBroker(market_open=True, fill_price=Decimal("100.00"))

    def _signals(step: int, context: MarketContext) -> list[Signal]:
        target = Decimal("10") if step == 0 else Decimal("0")
        return [
            Signal(
                signal_id=f"sig-{step}",
                strategy_id="s",
                instrument_id=INSTRUMENT,
                timestamp=context.timestamp,
                signal_type=SignalType.TARGET_QUANTITY,
                value=target,
                confidence=1.0,
                order_type=SignalOrderType.MARKET,
            )
        ]

    engine = _engine(broker, ALPACA_LIVE_ADAPTER_POLICY, _OneShotStrategy(_signals))
    engine.process_step([_daily_bar(0, open_=100.0, close=100.0)])
    pos = engine.portfolio.get_position(INSTRUMENT)
    assert pos is not None and pos.quantity == Decimal("10")
    assert engine.protective_exits_not_submitted == ()

    broker.decline_sells = OrderDeclineReason.VENUE_UNREACHABLE
    for expected_bars in range(1, PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS + 1):
        engine.process_step([_daily_bar(expected_bars, open_=100.0, close=100.0)])
        assert len(engine.protective_exits_not_submitted) == 1
        blocked = engine.protective_exits_not_submitted[0]
        assert blocked.instrument_id == INSTRUMENT
        assert blocked.position_quantity == Decimal("10")
        assert blocked.decline_reason is OrderDeclineReason.VENUE_UNREACHABLE
        assert blocked.consecutive_bars == expected_bars

    broker.decline_sells = None
    engine.process_step(
        [_daily_bar(PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS + 1, open_=100.0, close=100.0)]
    )
    assert engine.protective_exits_not_submitted == ()
    assert engine.portfolio.get_position(INSTRUMENT) is None


def test_stored_bar_declined_closing_sell_on_decision_step_alerts_and_clears_on_fill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    broker = _ClosedMarketBroker(market_open=True, fill_price=Decimal("200.00"))

    def _signals(step: int, context: MarketContext) -> list[Signal]:
        target = Decimal("5") if step == 0 else Decimal("0")
        return [
            Signal(
                signal_id=f"msft-sig-{step}",
                strategy_id="s",
                instrument_id=SECOND_INSTRUMENT,
                timestamp=context.timestamp,
                signal_type=SignalType.TARGET_QUANTITY,
                value=target,
                confidence=1.0,
                order_type=SignalOrderType.MARKET,
            )
        ]

    engine = _engine(broker, ALPACA_LIVE_ADAPTER_POLICY, _OneShotStrategy(_signals))
    engine.process_step(
        [
            _daily_bar(0, open_=100.0, close=100.0, instrument_id=INSTRUMENT),
            _daily_bar(0, open_=200.0, close=200.0, instrument_id=SECOND_INSTRUMENT),
        ]
    )
    pos = engine.portfolio.get_position(SECOND_INSTRUMENT)
    assert pos is not None and pos.quantity == Decimal("5")

    broker.decline_sells = OrderDeclineReason.VENUE_UNREACHABLE
    engine.process_step([_daily_bar(1, open_=101.0, close=101.0, instrument_id=INSTRUMENT)])
    assert len(engine.protective_exits_not_submitted) == 1
    blocked = engine.protective_exits_not_submitted[0]
    assert blocked.instrument_id == SECOND_INSTRUMENT
    assert blocked.position_quantity == Decimal("5")
    assert blocked.decline_reason is OrderDeclineReason.VENUE_UNREACHABLE
    assert blocked.consecutive_bars == 1

    broker.decline_sells = None
    engine.process_step([_daily_bar(2, open_=102.0, close=102.0, instrument_id=INSTRUMENT)])
    assert engine.protective_exits_not_submitted == ()
    assert engine.portfolio.get_position(SECOND_INSTRUMENT) is None
