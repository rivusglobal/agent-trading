"""Rare order cases across backtest, paper and live."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rivus.adapters.local.state_manager import StateManager
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.trading.engine.attachments import EngineAttachments
from rivus.core.trading.engine.collateral_mode import CollateralMode
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.execution.live_adapter import OrderState, _RestingVenueOrder
from rivus.core.trading.engine.orders.stop_types import StopFillModel
from rivus.core.trading.engine.risk.pre_trade_limits import default_pre_trade_limits
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.live.execution_engine import (
    OrderStatusUpdate,
    OrderSubmission,
    VenuePosition,
)
from tests.v3.engine.test_protective_exit_live_send import Process, Venue
from tests.v3.engine.test_protective_exit_timing import (
    FLAT,
    INST,
    T0,
    Ohlc,
    make_bar,
    mirrored,
    run_engine,
    step_of,
)

D = Decimal
OTHER = "coinbase_spot:ETH-USD"
MARKET, LIMIT, STOP = SignalOrderType.MARKET, SignalOrderType.LIMIT, SignalOrderType.STOP


@dataclass(frozen=True)
class Send:
    """A target position; ``price`` is the limit or the stop price."""

    target: int
    order_type: SignalOrderType = MARKET
    price: float | None = None


ENGINE_STOP = Send(0, SignalOrderType.TRAIL)
OWN_STOP = Send(0, STOP, 95.0)
Plan = Mapping[int, Sequence[Send]]


def signals_of(sends: Sequence[Send], context: MarketContext, inst: str, side: int) -> list[Signal]:
    """``side`` -1 mirrors every target and price around 100."""
    signals = []
    for number, send in enumerate(sends):
        price = None if send.price is None else D(str(round(100 + side * (send.price - 100), 1)))
        trails = send.order_type is SignalOrderType.TRAIL
        signals.append(
            Signal(
                signal_id=f"{inst}-{context.timestamp}-{number}",
                strategy_id="open-first",
                instrument_id=inst,
                timestamp=context.timestamp,
                confidence=1.0,
                signal_type=SignalType.TARGET_QUANTITY,
                value=D(side * send.target),
                order_type=send.order_type,
                limit_price=price if send.order_type is LIMIT else None,
                stop_price=price if send.order_type is STOP else None,
                trail_distance=D(1000) if trails else None,
                arm_distance=D(1000) if trails else None,
                hard_stop_distance=D(5) if trails else None,
            )
        )
    return signals


class Planned(StrategyBase):
    """Sends ``plan[n]`` for every instrument at the close of bar n."""

    def __init__(self, plan: Plan, side: int = 1, instruments: Sequence[str] = (INST,)) -> None:
        self._plan, self._side, self._instruments = plan, side, instruments
        self._step = -1

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        self._step += 1
        sends = self._plan.get(self._step, ())
        return [
            s for inst in self._instruments for s in signals_of(sends, context, inst, self._side)
        ]


def turned(ohlc: Ohlc, side: int) -> Ohlc:
    return ohlc if side == 1 else mirrored(ohlc)


def held(engine: TradingEngine, side: int = 1, instrument: str = INST) -> Decimal:
    return side * engine._tracker.get_position_quantity(instrument)


both_sides = pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
both_books = pytest.mark.parametrize("paper", [False, True], ids=["backtest", "paper"])


class Changed(Planned):
    """``Planned`` with ``changes`` made to its signals of one order type."""

    def __init__(
        self, plan: Plan, changed: SignalOrderType, side: int = 1, **changes: object
    ) -> None:
        super().__init__(plan, side)
        self._changed = changed
        self._changes: dict[str, Any] = changes

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        return [
            replace(s, **self._changes) if s.order_type is self._changed else s
            for s in super().generate_signals(context)
        ]


def trails_from_entry(side: int, *, exit_on_arm: bool = False, first: int = 10) -> Changed:
    """Buys ``first``, if any, then only sends the settings of the trail."""
    kept = {step: [ENGINE_STOP] for step in range(9)}
    return Changed(
        {**kept, 0: [Send(first)]} if first else kept,
        SignalOrderType.TRAIL,
        side,
        trail_distance=D(5),
        arm_distance=D(0),
        hard_stop_distance=D(1000),
        exit_on_arm=exit_on_arm,
        min_hold_bars=0,
        min_hold_seconds=0,
    )


class PerInstrument(StrategyBase):
    """A plan of its own for each instrument."""

    def __init__(self, plans: Mapping[str, Plan], side: int = 1) -> None:
        self._parts = [Planned(plan, side, (inst,)) for inst, plan in plans.items()]

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        return [signal for part in self._parts for signal in part.generate_signals(context)]


class QuietVenue(Venue):
    """Takes a limit order without filling it."""

    cancels = 0

    def submit_order(self, order: Order) -> OrderSubmission:
        if order.limit_price is None:
            return super().submit_order(order)
        self.sent.append(order)
        return OrderSubmission(order.order_id, True, exchange_order_id=order.order_id)

    def cancel_order(self, order_id: str) -> bool:
        self.cancels += 1
        return True


class LiveRun(Process):
    limit_ttl_bars = 4


class Paper:
    """Standalone paper engine with durable StateManager persistence across restarts."""

    def __init__(self, folder: Path, strategy: StrategyBase, limit_ttl_bars: int = 1) -> None:
        self.state = StateManager(folder, min_disk_space_mb=0)
        engine = TradingEngine(
            strategy=strategy,
            execution_adapter=SimulatedAdapter(
                SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
            ),
            config=EngineConfig(
                initial_capital=D("10000"),
                primary_frequency="1m",
                frequencies=["1m"],
                max_position_pct=None,
                max_historical_bars=50,
                limit_order_ttl_bars=limit_ttl_bars,
            ),
            attachments=EngineAttachments(state_persistence=self.state),
        )
        pending = self.state.recover_pending_orders()
        if pending is not None:
            engine._exchange.restore(pending)
        _, trades = self.state.recover()
        for trade in trades:
            engine._tracker.apply_trade(trade)
        engine._trades.extend(trades)
        self.unified = SimpleNamespace(engine=engine)

    def seal(self, step: int, ohlc: Ohlc, volume: float = 1e6, instrument: str = INST) -> None:
        self.unified.engine.process_step([make_bar(step, ohlc, volume, instrument)])

    @property
    def held(self) -> Decimal:
        return self.unified.engine._tracker.get_position_quantity(INST)


ZERO = D(0)


class _MultiInstrumentVenue(QuietVenue):
    """Recording live venue tracking per-instrument positions and refusal toggle."""

    def __init__(self) -> None:
        super().__init__()
        self.positions_by_inst: dict[str, Decimal] = {}
        self.cancelled: set[str] = set()
        self.refuse_next_market: bool = False
        self.fill_limits: bool = False

    def submit_order(self, order: Order) -> OrderSubmission:
        if order.limit_price is None and self.refuse_next_market:
            self.sent.append(order)
            return OrderSubmission(
                order.order_id, False, decline_reason=OrderDeclineReason.VENUE_REJECTED
            )
        if order.limit_price is not None and not self.fill_limits:
            self.sent.append(order)
            return OrderSubmission(order.order_id, True, exchange_order_id=order.order_id)
        self.sent.append(order)
        fill_price = order.limit_price if order.limit_price is not None else self.price
        delta = order.quantity if order.side == "buy" else -order.quantity
        self.positions_by_inst[order.instrument_id] = (
            self.positions_by_inst.get(order.instrument_id, ZERO) + delta
        )
        self.held = self.positions_by_inst.get(INST, ZERO)
        self.fills[order.order_id] = Fill(
            fill_id=f"f-{len(self.sent)}",
            order_id=order.order_id,
            instrument_id=order.instrument_id,
            timestamp=T0,
            quantity=order.quantity,
            price=fill_price,
        )
        return OrderSubmission(order.order_id, True, exchange_order_id=order.order_id)

    def fill_resting_limits(self, max_fill: Decimal | None = None) -> None:
        for order in self.sent:
            if order.limit_price is None or order.order_id in self.fills:
                continue
            qty = order.quantity if max_fill is None else min(order.quantity, max_fill)
            delta = qty if order.side == "buy" else -qty
            self.positions_by_inst[order.instrument_id] = (
                self.positions_by_inst.get(order.instrument_id, ZERO) + delta
            )
            self.held = self.positions_by_inst.get(INST, ZERO)
            self.fills[order.order_id] = Fill(
                fill_id=f"f-rest-{len(self.fills) + 1}",
                order_id=order.order_id,
                instrument_id=order.instrument_id,
                timestamp=T0,
                quantity=qty,
                price=order.limit_price,
            )

    def cancel_order(self, order_id: str) -> bool:
        self.cancelled.add(order_id)
        return super().cancel_order(order_id)

    def get_order_status(self, order_id: str) -> OrderStatusUpdate | None:
        fill = self.fills.get(order_id)
        order = next((o for o in self.sent if o.order_id == order_id), None)
        if order_id in self.cancelled:
            qty = ZERO if fill is None else fill.quantity
            price = None if fill is None else fill.price
            return OrderStatusUpdate(order_id, order_id, OrderStatus.CANCELLED, qty, price)
        if fill is not None and order is not None and fill.quantity < order.quantity:
            return OrderStatusUpdate(
                order_id, order_id, OrderStatus.PARTIALLY_FILLED, fill.quantity, fill.price
            )
        return super().get_order_status(order_id)

    def get_positions(self) -> dict[str, VenuePosition]:
        return {
            inst: VenuePosition(inst, qty, entry_price=self.price, mark_price=self.price)
            for inst, qty in self.positions_by_inst.items()
            if qty != 0
        }


def _trades_of(
    engine: TradingEngine, side: int, instrument: str = INST
) -> list[tuple[int, int, Decimal]]:
    return [
        (step_of(t), int(side * t.quantity), D(100) + side * (t.price - D(100)))
        for t in engine.trades
        if t.instrument_id == instrument
    ]


# --- Case 4: A sale that must come first beside a far buy limit -------------------------------


@both_sides
@both_books
def test_case4_sale_precedes_other_opening_despite_far_opposite_limit(
    paper: bool, side: int
) -> None:
    """Long: B sells 50 (freeing $5k cash) beside a far buy limit at 50; A buys 45 at 130.
    Short mirror (margin, 1x gross): B covers -50 (freeing $5k gross) beside a far sell limit
    at 150; A shorts -45 at 130.
    """
    far_limit = Send(4, LIMIT, 50.0)
    plans: dict[str, Plan] = {
        OTHER: {2: [Send(45)]},
        INST: {0: [Send(50)], 2: [Send(0), far_limit]},
    }
    high_open: Ohlc = (130.0, 130.0, 130.0, 130.0)
    steps = [
        [make_bar(n, FLAT, instrument=OTHER), make_bar(n, FLAT, instrument=INST)] for n in range(3)
    ]
    steps.append([make_bar(3, high_open, instrument=OTHER), make_bar(3, FLAT, instrument=INST)])
    limits = replace(
        default_pre_trade_limits(),
        collateral=CollateralMode.FULLY_COLLATERALIZED if side > 0 else CollateralMode.MARGIN,
        max_gross_leverage=D(1),
    )

    engine = run_engine(PerInstrument(plans, side), steps, paper=paper, limits=limits)

    assert held(engine, side, INST) == 0
    assert held(engine, side, OTHER) == 45


@both_sides
def test_case4_live_sale_is_sent_before_other_opening_despite_far_limit(
    side: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    venue = _MultiInstrumentVenue()
    far_limit = Send(4, LIMIT, 50.0)
    plans: dict[str, Plan] = {
        OTHER: {2: [Send(45)]},
        INST: {0: [Send(50)], 2: [Send(0), far_limit]},
    }
    process = LiveRun(venue, tmp_path, strategy=PerInstrument(plans, side))
    for step in range(4):
        process._clock += 3600.0
        process.engine.process_step(
            [make_bar(step, FLAT, instrument=OTHER), make_bar(step, FLAT, instrument=INST)]
        )
        process.adapter.reconcile(threading.Lock())

    step3_market = [
        (o.instrument_id, o.side, o.quantity) for o in venue.sent[1:] if o.limit_price is None
    ]
    close_side = "sell" if side > 0 else "buy"
    open_side = "buy" if side > 0 else "sell"
    assert step3_market == [(INST, close_side, D(50)), (OTHER, open_side, D(45))]


# --- Case 5: Flat; market buy + plain stop to flat, zero-volume bar beyond stop ---------------


@both_sides
@both_books
@pytest.mark.parametrize("empty_bars", [1, 2], ids=["one-empty-bar", "two-empty-bars"])
def test_case5_flat_market_entry_and_stop_survive_empty_bar_beyond_stop(
    empty_bars: int, paper: bool, side: int
) -> None:
    """Bar 0 sends MARKET +10 and plain STOP to flat at 95; empty bar(s) have volume 0 at 93;
    next bar trades at 93 -> buys 10 at 93 and sells 10 at 93 on its open."""
    plan: Plan = {0: [Send(10), OWN_STOP]}
    beyond = turned((93.0, 93.0, 93.0, 93.0), side)
    bars = [make_bar(0, FLAT)]
    bars.extend(make_bar(n, beyond, volume=0.0) for n in range(1, 1 + empty_bars))
    entry_step = 1 + empty_bars
    bars.append(make_bar(entry_step, beyond))

    engine = run_engine(Planned(plan, side), bars, paper=paper)

    assert _trades_of(engine, side) == [(entry_step, 10, D(93)), (entry_step, -10, D(93))]
    assert held(engine, side) == 0
    assert engine._exchange.open_orders() == ()


@both_sides
@both_books
@pytest.mark.parametrize("withdrawal", ["flat-market", "cancel-entries"])
def test_case5_stop_ends_when_its_purchase_is_withdrawn(
    withdrawal: str, paper: bool, side: int
) -> None:
    """If the purchase is withdrawn at bar 1 close, its stop must end with it and never exit
    a later buy on bar 2."""
    if withdrawal == "flat-market":
        withdraw_send = Send(0, MARKET)
    else:
        withdraw_send = Send(0, SignalOrderType.CANCEL)

    class _WithdrawStrategy(Planned):
        def generate_signals(self, context):
            signals = super().generate_signals(context)
            if withdrawal == "cancel-entries" and self._step == 1:
                return [replace(s, entries_only=True, cancel_side=None) for s in signals]
            return signals

    plan: Plan = {
        0: [Send(10), OWN_STOP],
        1: [withdraw_send],
        2: [Send(10)],
    }
    beyond = turned((93.0, 93.0, 93.0, 93.0), side)
    bars = [
        make_bar(0, FLAT),
        make_bar(1, beyond, volume=0.0),
        make_bar(2, beyond),
        make_bar(3, beyond),
    ]

    engine = run_engine(_WithdrawStrategy(plan, side), bars, paper=paper)

    # Bar 2 fills nothing (bar 0 purchase was withdrawn); bar 3 fills the fresh bar-2 purchase
    # without being stopped out by bar 0's old stop.
    assert _trades_of(engine, side) == [(3, 10, D(93))]
    assert held(engine, side) == 10


@both_sides
@both_books
def test_case5_stop_ends_when_flat_entry_reverses_to_opposite_side(paper: bool, side: int) -> None:
    """Flat: bar 0 sends MARKET +10 and STOP to flat @ 95; bar 1 has volume 0 at 93 and
    replaces the flat entry with MARKET -10 -> old sell stop ends and never sells after -10."""
    plan: Plan = {0: [Send(10), OWN_STOP], 1: [Send(-10)]}
    beyond = turned((93.0, 93.0, 93.0, 93.0), side)
    bars = [
        make_bar(0, FLAT),
        make_bar(1, beyond, volume=0.0),
        make_bar(2, beyond),
    ]

    engine = run_engine(Planned(plan, side), bars, paper=paper)

    assert _trades_of(engine, side) == [(2, -10, D(93))]
    assert held(engine, side) == -10
    assert engine._exchange.open_orders() == ()


@both_sides
def test_case5_live_stop_survives_unfilled_entry_and_ends_on_withdrawal(
    side: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    beyond = turned((93.0, 93.0, 93.0, 93.0), side)

    # Survival: refused market entry keeps resting stop until entry fills, then stop triggers.
    venue = _MultiInstrumentVenue()
    venue.price = D(93 if side > 0 else 107)
    process = LiveRun(
        venue, tmp_path / "survive", strategy=Planned({0: [Send(10), OWN_STOP]}, side)
    )
    process._clock += 3600.0
    process.engine.process_step([make_bar(0, FLAT)], newest=False)
    process.adapter.reconcile(threading.Lock())
    venue.refuse_next_market = True
    process.seal(1, beyond)
    assert process.book == ZERO
    assert [o.order_type for o in process.engine._exchange.open_orders()] == [
        MARKET,
        SignalOrderType.STOP,
    ]
    venue.refuse_next_market = False
    process.seal(2, beyond)
    process.seal(3, beyond)
    assert process.book == ZERO
    assert venue.held == ZERO
    assert len([o for o in venue.sent if o.limit_price is None]) == 3  # refused + entry + stop

    # Withdrawal: withdrawing the unfilled entry at bar 1 close cancels the stop too.
    w_venue = _MultiInstrumentVenue()
    w_venue.price = D(93 if side > 0 else 107)
    w_plan: Plan = {0: [Send(10), OWN_STOP], 1: [Send(0, MARKET)], 2: [Send(10)]}
    w_process = LiveRun(w_venue, tmp_path / "withdraw", strategy=Planned(w_plan, side))
    w_process._clock += 3600.0
    w_process.engine.process_step([make_bar(0, FLAT)], newest=False)
    w_process.adapter.reconcile(threading.Lock())
    w_venue.refuse_next_market = True
    w_process.seal(1, beyond)
    assert w_process.engine._exchange.open_orders() == ()
    w_venue.refuse_next_market = False
    w_process.seal(2, beyond)
    w_process.seal(3, beyond)
    assert w_process.book == D(10 * side)
    assert w_venue.held == D(10 * side)


@both_sides
@both_books
@pytest.mark.parametrize(
    "second_target", [10, 15, 6], ids=["reemitted-same", "resized-up", "resized-down"]
)
def test_case5_stop_survives_reemitted_or_resized_flat_market_entry_after_empty_bars(
    second_target: int, paper: bool, side: int
) -> None:
    """Re-emitting or resizing a flat MARKET entry after an empty bar (without re-emitting STOP)
    must keep the surviving GTC STOP associated after the MARKET entry across empty bars and
    still stop out the filled position on the next active bar."""
    plan: Plan = {0: [Send(10), OWN_STOP], 1: [Send(second_target)]}
    beyond = turned((93.0, 93.0, 93.0, 93.0), side)
    bars = [
        make_bar(0, FLAT),
        make_bar(1, beyond, volume=0.0),
        make_bar(2, beyond, volume=0.0),
        make_bar(3, beyond),
    ]

    engine = run_engine(Planned(plan, side), bars, paper=paper)

    stopped = min(second_target, 10)
    assert _trades_of(engine, side) == [(3, second_target, D(93)), (3, -stopped, D(93))]
    assert held(engine, side) == second_target - stopped
    assert engine._exchange.open_orders() == ()


@both_sides
@pytest.mark.parametrize("second_target", [10, 6], ids=["reemitted-same", "resized-down"])
def test_case5_live_stop_survives_reemitted_or_resized_flat_market_entry(
    second_target: int, side: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Live: re-emitting or resizing a flat MARKET entry after an unfilled bar keeps MARKET
    ahead of the surviving STOP so the entry fills first and the STOP triggers on the same bar."""
    monkeypatch.setenv("RIVUS_ENV", "prod")
    venue = _MultiInstrumentVenue()
    venue.price = D(93 if side > 0 else 107)
    plan: Plan = {0: [Send(10), OWN_STOP], 1: [Send(second_target)]}
    beyond = turned((93.0, 93.0, 93.0, 93.0), side)

    process = LiveRun(venue, tmp_path, strategy=Planned(plan, side))
    process._clock += 3600.0
    process.engine.process_step([make_bar(0, FLAT)], newest=False)
    process.adapter.reconcile(threading.Lock())
    venue.refuse_next_market = True
    process.seal(1, beyond)
    assert process.book == ZERO
    assert [o.order_type for o in process.engine._exchange.open_orders()] == [
        MARKET,
        SignalOrderType.STOP,
    ]
    venue.refuse_next_market = False
    process.seal(2, beyond)
    process.seal(3, beyond)
    assert process.book == ZERO
    assert venue.held == ZERO
    assert [(o.side, o.quantity) for o in venue.sent if o.limit_price is None] == [
        ("buy" if side > 0 else "sell", D(second_target)),
        ("buy" if side > 0 else "sell", D(second_target)),
        ("sell" if side > 0 else "buy", D(second_target)),
    ]


@both_sides
def test_case5_paper_restart_keeps_stop_after_reemitted_flat_market_entry(
    side: int, tmp_path: Path
) -> None:
    """Paper restart after re-emitting a flat MARKET entry across an empty bar preserves the
    [MARKET, STOP] order and stops out at the next active open."""
    beyond = turned((93.0, 93.0, 93.0, 93.0), side)
    before = Paper(tmp_path, Planned({0: [Send(10), OWN_STOP], 1: [Send(10)]}, side))
    before.seal(0, FLAT)
    before.seal(1, beyond, volume=0.0)
    before.state.close()

    restarted = Paper(tmp_path, Planned({}, side))
    restarted.seal(2, beyond)

    assert _trades_of(restarted.unified.engine, side) == [(2, 10, D(93)), (2, -10, D(93))]
    assert restarted.held == 0
    assert restarted.unified.engine._exchange.open_orders() == ()


@both_sides
@both_books
def test_case5_expired_due_entry_cancels_orphaned_flat_stop_on_other_instrument_step(
    paper: bool, side: int
) -> None:
    """When a valid_for flat entry expires via expire_due on another instrument's step, its
    orphaned flat STOP is cancelled immediately on that step rather than lingering until the
    instrument's own next bar."""
    inst_strategy = Changed(
        {0: [Send(10), OWN_STOP]},
        MARKET,
        side,
        valid_for=timedelta(seconds=30),
    )

    class _MixedStep(PerInstrument):
        def __init__(self) -> None:
            self._parts = [inst_strategy, Planned({}, side, (OTHER,))]

    engine = run_engine(
        _MixedStep(), [[make_bar(0, FLAT), make_bar(0, FLAT, instrument=OTHER)]], paper=paper
    )
    assert [o.order_type for o in engine._exchange.open_orders() if o.instrument_id == INST] == [
        MARKET,
        STOP,
    ]

    engine.process_step([make_bar(1, FLAT, instrument=OTHER)])

    assert [o for o in engine._exchange.open_orders() if o.instrument_id == INST] == []


def test_case5_tick_step_orders_suppresses_held_cancel_on_orphaned_flat_stop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """If an entry expires in _tick_step_orders while cancelling its orphaned flat STOP raises
    OrderCancelHeldError, the held stop is parked without crashing the step."""
    monkeypatch.setenv("RIVUS_ENV", "prod")

    class _HeldStopVenue(_MultiInstrumentVenue):
        def cancel_order(self, order_id: str) -> bool:
            return False

    venue = _HeldStopVenue()
    process = LiveRun(venue, tmp_path, strategy=Planned({0: [Send(10), OWN_STOP]}))
    # Force an immediate order expiry in tick() while position stays flat.
    process._clock += 3600.0
    process.engine.process_step([make_bar(0, FLAT)], newest=False)
    process.adapter.reconcile(threading.Lock())
    order = next(o for o in process.engine._exchange.open_orders() if o.order_type is MARKET)
    process.engine._exchange._queue._orders = [
        replace(order, ttl_bars=1, bars_elapsed=0),
        *[o for o in process.engine._exchange.open_orders() if o.order_id != order.order_id],
    ]
    process.engine._exchange._queue._rebuild_order_index()
    process.engine._exchange._queue._never_offered.discard(order.order_id)
    # Trigger a cancel_order attempt on the STOP via LiveAdapter's resting registry.
    stop_order = next(o for o in process.engine._exchange.open_orders() if o.order_type is STOP)
    process.adapter._resting_venue_orders[stop_order.order_id] = _RestingVenueOrder(
        venue_order_id=stop_order.order_id,
        instrument_id=INST,
        side="sell",
        quantity=D(10),
        limit_price=None,
        reduce_only=True,
        state=OrderState.RESTING,
    )
    venue.refuse_next_market = True

    process.seal(1, FLAT)

    assert process.book == ZERO
    assert process.engine._exchange.open_orders() == ()
    assert stop_order.order_id in process.engine._exchange.held_orders


# --- Case 1: Market close sent together with a take-profit ------------------------------------


@both_sides
@both_books
@pytest.mark.parametrize("market_first", [True, False], ids=["market-then-tp", "tp-then-market"])
def test_case1_market_close_wins_over_take_profit_both_orders(
    market_first: bool, paper: bool, side: int
) -> None:
    """Held +10 (short -10); bar 2 emits MARKET close to 0 and LIMIT TP to 0 in either order.
    Market close always wins: bar 3 (100, 101, 99, 100) closes at 100 on both long and short."""
    sends = [Send(0, MARKET), Send(0, LIMIT, 103.0)]
    if not market_first:
        sends = sends[::-1]
    plan: Plan = {0: [Send(10)], 2: sends}
    calm = turned((100.0, 101.0, 99.0, 100.0), side)
    bars = [make_bar(0, FLAT), make_bar(1, FLAT), make_bar(2, FLAT), make_bar(3, calm)]

    engine = run_engine(Planned(plan, side), bars, paper=paper)

    assert _trades_of(engine, side) == [(1, 10, D(100)), (3, -10, D(100))]
    assert held(engine, side) == 0
    assert engine._exchange.open_orders() == ()


@both_sides
@pytest.mark.parametrize("market_first", [True, False], ids=["market-then-tp", "tp-then-market"])
def test_case1_live_market_close_wins_over_take_profit(
    market_first: bool, side: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    venue = _MultiInstrumentVenue()
    sends = [Send(0, MARKET), Send(0, LIMIT, 103.0)]
    if not market_first:
        sends = sends[::-1]
    plan: Plan = {0: [Send(10)], 2: sends}
    process = LiveRun(venue, tmp_path, strategy=Planned(plan, side))
    for step in range(4):
        process.seal(step, FLAT)

    assert process.book == ZERO
    assert venue.held == ZERO
    assert [o.limit_price for o in venue.sent] == [None, None]


@both_sides
@both_books
def test_case1_cross_step_sparse_market_close_replaced_by_limit(paper: bool, side: int) -> None:
    """An unfilled MARKET close from bar 1 stays pending across a sparse step 2 on OTHER and is
    cancelled and replaced by bar 2's LIMIT close (which fills at 105, not MARKET open 98)."""
    plan: Plan = {0: [Send(10)], 1: [Send(0, MARKET)], 2: [Send(0, LIMIT, 105.0)]}
    fill_bar = turned((98.0, 106.0, 97.0, 105.0), side)
    bars = [
        make_bar(0, FLAT),
        make_bar(1, FLAT),
        make_bar(2, FLAT, instrument=OTHER),
        make_bar(3, fill_bar),
    ]

    engine = run_engine(Planned(plan, side), bars[:3], paper=paper)

    assert [o.order_type for o in engine._exchange.open_orders()] == [LIMIT]

    engine.process_step([bars[3]])

    assert _trades_of(engine, side) == [(1, 10, D(100)), (3, -10, D(105))]
    assert held(engine, side) == 0
    assert engine._exchange.open_orders() == ()


# --- Case 2: The trail after a limit entry inside a bar ---------------------------------------


@both_sides
@both_books
def test_case2_trail_after_limit_entry_inside_bar_seeds_from_entry_price(
    paper: bool, side: int
) -> None:
    """Limit buy at 98 fills inside bar 1 (100, 110, 97, 101); trail=5 must seed from 98
    (stop 93), never from bar 1's pre-fill high 110 (which would put stop at 105)."""
    strategy = trails_from_entry(side, first=0)
    strategy._plan = {**strategy._plan, 0: [Send(10, LIMIT, 98.0), ENGINE_STOP]}
    path: list[Ohlc] = [
        FLAT,
        (100.0, 110.0, 97.0, 98.0),
        (98.0, 98.0, 95.0, 96.0),
        (96.0, 96.0, 92.0, 93.0),
    ]
    bars = [make_bar(n, turned(ohlc, side)) for n, ohlc in enumerate(path)]

    engine = run_engine(strategy, bars, paper=paper, model=StopFillModel.MARKET_WORST_OF_BAR)

    assert _trades_of(engine, side) == [(1, 10, D(98)), (3, -10, D(92))]
    assert held(engine, side) == 0


@both_sides
@both_books
def test_case2_trail_after_limit_entry_at_open_still_uses_bar_extreme(
    paper: bool, side: int
) -> None:
    """Limit buy at 100 fills AT THE OPEN of bar 1 (99, 110, 99, 108); trail=5 seeds from
    bar 1 high 110 (stop 105), exiting on bar 2 (108, 108, 104, 106)."""
    strategy = trails_from_entry(side, first=0)
    strategy._plan = {**strategy._plan, 0: [Send(10, LIMIT, 100.0), ENGINE_STOP]}
    path: list[Ohlc] = [
        FLAT,
        (99.0, 110.0, 99.0, 108.0),
        (108.0, 108.0, 104.0, 106.0),
    ]
    bars = [make_bar(n, turned(ohlc, side)) for n, ohlc in enumerate(path)]

    engine = run_engine(strategy, bars, paper=paper)

    assert _trades_of(engine, side) == [(1, 10, D(100)), (2, -10, D(105))]
    assert held(engine, side) == 0


@both_sides
def test_case2_live_trail_after_limit_entry_seeds_from_entry_price(
    side: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    venue = _MultiInstrumentVenue()
    venue.fill_limits = True
    strategy = trails_from_entry(side, first=0)
    strategy._plan = {**strategy._plan, 0: [Send(10, LIMIT, 98.0), ENGINE_STOP]}
    process = LiveRun(venue, tmp_path, strategy=strategy)

    process._clock += 3600.0
    process.engine.process_step([make_bar(0, FLAT)], newest=False)
    process.adapter.reconcile(threading.Lock())
    process.seal(1, turned((100.0, 110.0, 97.0, 98.0), side))
    state = process.engine._protective_exit.get_state(INST)
    assert state is not None
    expected_entry = D(98) if side > 0 else D(102)
    assert state.highest_since_entry == expected_entry
    assert state.lowest_since_entry == expected_entry

    # Bar 2 stays above 93 (short: below 107) -> must NOT exit.
    process.seal(2, turned((98.0, 98.0, 95.0, 96.0), side))
    assert process.book == D(10 * side)

    # Bar 3 crosses 93 (short: 107) -> exits.
    process.seal(3, turned((96.0, 96.0, 92.0, 93.0), side))
    assert process.book == ZERO


# --- Case 3: Stop sent beside a limit turn or partial turn ------------------------------------


@both_sides
@both_books
@pytest.mark.parametrize("target", [-10, -4], ids=["whole-turn", "smaller-opposite-turn"])
def test_case3_stop_beside_limit_turn_sizes_and_orients_for_new_side(
    target: int, paper: bool, side: int
) -> None:
    """Held +10; bar 2 sends LIMIT turn to target (-10 or -4) @ 102 and STOP to flat @ 105.
    Bar 3 (101, 106, 101, 105) turns at 102 and covers at 105; calm bar 3 stays +10."""
    plan: Plan = {0: [Send(10)], 2: [Send(target, LIMIT, 102.0), Send(0, STOP, 105.0)]}
    reaches_both = turned((101.0, 106.0, 101.0, 105.0), side)
    calm = turned((101.0, 101.5, 101.0, 101.0), side)

    hit = run_engine(
        Planned(plan, side),
        [make_bar(0, FLAT), make_bar(1, FLAT), make_bar(2, FLAT), make_bar(3, reaches_both)],
        paper=paper,
    )
    assert _trades_of(hit, side) == [
        (1, 10, D(100)),
        (3, target - 10, D(102)),
        (3, -target, D(105)),
    ]
    assert held(hit, side) == 0

    stayed = run_engine(
        Planned(plan, side),
        [make_bar(0, FLAT), make_bar(1, FLAT), make_bar(2, FLAT), make_bar(3, calm)],
        paper=paper,
    )
    assert _trades_of(stayed, side) == [(1, 10, D(100))]
    assert held(stayed, side) == 10


@both_sides
@both_books
@pytest.mark.parametrize("turn_order", [MARKET, LIMIT], ids=["market-turn", "limit-turn"])
def test_case3_partial_fill_of_turn_on_thin_bar_never_over_closes(
    turn_order: SignalOrderType, paper: bool, side: int
) -> None:
    """Held +10; bar 2 sends turn to -10 and STOP to flat @ 105.
    Thin bar 3 (volume 14) turns only to -4; bar 4 stop covers exactly +4 (never +10).
    Thinner bar 3 (volume 6) leaves +4 on old side; stop does not fill."""
    price = 102.0 if turn_order is LIMIT else None
    fill_price = D(102) if turn_order is LIMIT else D(101)
    plan: Plan = {0: [Send(10)], 2: [Send(-10, turn_order, price), Send(0, STOP, 105.0)]}
    bar3_ohlc = turned((101.0, 106.0, 101.0, 105.0), side)
    bar4_ohlc = turned((105.0, 106.0, 104.0, 105.0), side)

    turned_part = run_engine(
        Planned(plan, side),
        [
            make_bar(0, FLAT),
            make_bar(1, FLAT),
            make_bar(2, FLAT),
            make_bar(3, bar3_ohlc, volume=14.0),
            make_bar(4, bar4_ohlc),
        ],
        paper=paper,
    )
    assert _trades_of(turned_part, side) == [
        (1, 10, D(100)),
        (3, -14, fill_price),
        (4, 4, D(105)),
    ]
    assert held(turned_part, side) == 0

    unturned = run_engine(
        Planned(plan, side),
        [
            make_bar(0, FLAT),
            make_bar(1, FLAT),
            make_bar(2, FLAT),
            make_bar(3, bar3_ohlc, volume=6.0),
            make_bar(4, bar4_ohlc),
        ],
        paper=paper,
    )
    assert _trades_of(unturned, side) == [(1, 10, D(100)), (3, -6, fill_price)]
    assert held(unturned, side) == 4


@both_sides
@both_books
def test_case3_non_zero_target_stops_beside_a_turn_keep_right_side_and_size(
    paper: bool, side: int
) -> None:
    """Non-zero target stops beside a turn:
    - Old-side partial stop (target +4 @ 95) beside MARKET turn to -10 queues SELL -6 (not BUY +14).
    - New-side partial stop (target -4 @ 105) beside LIMIT turn to -10 @ 102 queues BUY +6 and
      leaves -4 after turning at 102 and stopping at 105."""
    old_side_plan: Plan = {0: [Send(10)], 2: [Send(-10, MARKET), Send(4, STOP, 95.0)]}
    old_engine = run_engine(
        Planned(old_side_plan, side),
        [make_bar(0, FLAT), make_bar(1, FLAT), make_bar(2, FLAT)],
        paper=paper,
    )
    old_stops = [
        o.quantity * side for o in old_engine._exchange.open_orders() if o.order_type is STOP
    ]
    assert old_stops == [D(-6)]

    new_side_plan: Plan = {
        0: [Send(10)],
        2: [Send(-10, LIMIT, 102.0), Send(-4, STOP, 105.0)],
    }
    reaches_both = turned((101.0, 106.0, 101.0, 105.0), side)
    new_engine = run_engine(
        Planned(new_side_plan, side),
        [make_bar(0, FLAT), make_bar(1, FLAT), make_bar(2, FLAT), make_bar(3, reaches_both)],
        paper=paper,
    )
    assert _trades_of(new_engine, side) == [
        (1, 10, D(100)),
        (3, -20, D(102)),
        (3, 6, D(105)),
    ]
    assert held(new_engine, side) == -4


@both_sides
def test_case3_live_limit_turn_defers_new_side_stop_until_position_turns(
    side: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Live: held +10, sends LIMIT turn to -10 @ 102 and STOP to flat @ 105.
    While still +10, no wrong-side sell stop and no premature buy stop is queued or sent.
    Once the limit turn fills (position becomes -10), re-emitted STOP activates BUY +10 @ 105."""
    monkeypatch.setenv("RIVUS_ENV", "prod")
    venue = _MultiInstrumentVenue()
    plan: Plan = {
        0: [Send(10)],
        2: [Send(-10, LIMIT, 102.0), Send(0, STOP, 105.0)],
        4: [Send(0, STOP, 105.0)],
    }
    process = LiveRun(venue, tmp_path, strategy=Planned(plan, side))
    process.seal(0, FLAT)
    process.seal(1, FLAT)
    process.seal(2, FLAT)

    # Bar 2 close: only LIMIT turn is open; no wrong-side SELL stop and no premature BUY stop.
    assert [o.order_type for o in process.engine._exchange.open_orders()] == [LIMIT]

    # Bar 3: calm, limit does not fill -> position stays +10, no stop sent.
    process.seal(3, turned((101.0, 101.5, 101.0, 101.0), side))
    assert process.book == D(10 * side)
    assert venue.held == D(10 * side)

    # Bar 4: limit fills on venue -> position turns to -10, bar 4 close queues BUY stop +10 @ 105.
    venue.fill_resting_limits()
    process.seal(4, turned((101.0, 103.0, 101.0, 102.0), side))
    assert process.book == D(-10 * side)
    stops = [o for o in process.engine._exchange.open_orders() if o.order_type is STOP]
    assert [(o.quantity * side, o.trigger_price) for o in stops] == [
        (D(10), D(105 if side > 0 else 95))
    ]

    # Bar 5: crosses stop 105 -> live stop closes -10 to 0.
    process.seal(5, turned((102.0, 106.0, 102.0, 105.0), side))
    assert process.book == ZERO
    assert venue.held == ZERO


@both_sides
def test_case3_live_partial_limit_turn_sizes_stop_to_actual_filled_quantity(
    side: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Live: held +10, LIMIT turn -20 @ 102 fills only -14 (leaving -4 short).
    Re-emitted STOP sizes +4 @ 105 (never +10)."""
    monkeypatch.setenv("RIVUS_ENV", "prod")
    venue = _MultiInstrumentVenue()
    plan: Plan = {
        0: [Send(10)],
        2: [Send(-10, LIMIT, 102.0), Send(0, STOP, 105.0)],
        4: [Send(0, STOP, 105.0)],
    }
    process = LiveRun(venue, tmp_path, strategy=Planned(plan, side))
    process.seal(0, FLAT)
    process.seal(1, FLAT)
    process.seal(2, FLAT)
    assert [o.order_type for o in process.engine._exchange.open_orders()] == [LIMIT]

    process.seal(3, turned((101.0, 101.5, 101.0, 101.0), side))
    assert process.book == D(10 * side)

    venue.fill_resting_limits(max_fill=D(14))
    process.seal(4, turned((101.0, 103.0, 101.0, 102.0), side))
    assert process.book == D(-4 * side)
    stops = [o for o in process.engine._exchange.open_orders() if o.order_type is STOP]
    assert [(o.quantity * side, o.trigger_price) for o in stops] == [
        (D(4), D(105 if side > 0 else 95))
    ]

    process.seal(5, turned((102.0, 106.0, 102.0, 105.0), side))
    assert process.book == ZERO
    assert venue.held == ZERO
