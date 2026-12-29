"""A live exit ends our own waiting limits first, never sells what they already sold, and stays
active until the position is flat."""

from __future__ import annotations

import contextlib
import itertools
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import StrEnum
from types import SimpleNamespace
from typing import Any, cast
from urllib.parse import urlsplit

import pytest
import requests

from rivus.adapters.alpaca.trading.exchange import AlpacaExchangeAdapter, AlpacaOwnerAccount
from rivus.adapters.alpaca.types import AlpacaEnv
from rivus.adapters.coinbase.exchange import CoinbaseExchangeAdapter, CoinbaseIncrements
from rivus.adapters.okx.market_data.exchange import OKXExchangeAdapter
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.contracts.venue.live_execution_venue import EXCHANGE_ADAPTER
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Bar, Frequency
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter, LiveAdapterPacing
from rivus.core.trading.engine.orders.admission import AllAdmissionGates
from rivus.core.trading.engine.orders.errors import OrderCancelHeldError
from rivus.core.trading.engine.orders.limit_request import LimitFillRequest
from rivus.core.trading.engine.orders.stop_quote import StopQuote
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.execution.call_abandonment import CallAbandonment
from rivus.core.trading.live.execution_engine import (
    ExecutionEngine,
    OrderStateUnknownError,
    OrderStatusUpdate,
    OrderSubmission,
    RecoveredVenueOrder,
    VenuePosition,
)
from rivus.core.trading.realtime.runtime_components import RealtimeRuntimeComponents

D = Decimal
_INST = "coinbase_spot:BTC-USD"
_OTHER = "coinbase_spot:ETH-USD"
_T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
_MARKET, _LIMIT, _STOP = SignalOrderType.MARKET, SignalOrderType.LIMIT, SignalOrderType.STOP


class _Kind(StrEnum):
    LOCKS = "a waiting sell locks its units, positions show only the free ones"
    REDUCE_ONLY = "nothing is locked, an exit is cut to the position"
    ONE_SIDE = "a waiting sell locks its units and an open buy refuses every sell"


class _Cancel(StrEnum):
    WORKS = "works"
    REFUSED = "refused"
    LOST = "the answer is lost, the order still works"
    LOST_DONE = "the answer is lost, the order is gone"
    PENDING = "accepted, the order still works"
    FILLED = "the order filled completely first"
    HALF = "the order filled half first"
    HANGS = "no answer"


_ENDS_THE_LIMIT = {_Cancel.WORKS, _Cancel.LOST_DONE, _Cancel.FILLED, _Cancel.HALF}


class _Exit(StrEnum):
    STOP = "strategy stop"
    STOP_LIMIT = "strategy stop-limit"
    ENGINE = "hard stop of the engine"
    CLOSE = "market close"


class _Venue:
    """An exchange in memory, with ``customer`` units that are not the engine's."""

    execution_venue = EXCHANGE_ADAPTER

    def __init__(self, kind: _Kind, customer: int = 0) -> None:
        self.kind = kind
        self.total = {_INST: D(customer), _OTHER: D(0)}
        self.price = D(100)
        self.orders: dict[str, Order] = {}
        self.fills: dict[str, Fill] = {}
        self.gone: set[str] = set()
        self.trouble = _Cancel.WORKS
        self.fills_in_the_gap = False
        self.loses_limits = False
        self.refuses_exits: set[str] = set()
        self.loses_exits = False
        self.may_short = False
        self.blocks_exits: Order | None = None
        self.block_reason: OrderDeclineReason | None = None
        self.tries: list[Order] = []
        self.now = 0.0
        self.reads_hang = False
        self.sent_at: dict[str, float] = {}
        self.answers = threading.Event()
        self.cancels: Counter[str] = Counter()
        self.running: Counter[str] = Counter()
        self.most_running = 0
        self.lowest = D(customer)
        self.reads: Counter[str] = Counter()
        self.statuses: Counter[str] = Counter()
        self._lock = threading.RLock()

    def recover(self) -> None:
        self.trouble = _Cancel.WORKS
        self.reads_hang = False
        self.answers.set()
        for thread in threading.enumerate():
            if thread.name in {"live-end-order", "live-exit-read"}:
                thread.join(5)

    def open_orders(self, instrument: str = _INST) -> list[Order]:
        ended = self.gone | {i for i, f in self.fills.items() if f.quantity == self._size(i)}
        return [
            order
            for order_id, order in self.orders.items()
            if order_id not in ended and order.instrument_id == instrument
        ]

    def _size(self, order_id: str) -> Decimal:
        return self.orders[order_id].quantity

    def fill(self, order: Order, quantity: Decimal) -> None:
        signed = quantity if order.side == "buy" else -quantity
        self.total[order.instrument_id] += signed
        self.lowest = min(self.lowest, self.total[_INST])
        price = order.limit_price or self.price
        self.fills[order.order_id] = Fill(
            order.order_id, order.order_id, order.instrument_id, _T0, quantity, price, D(0)
        )

    def _free(self, instrument: str) -> Decimal:
        locked = sum((o.quantity for o in self.open_orders(instrument) if o.side == "sell"), D(0))
        return self.total[instrument] - locked

    def submit_order(self, order: Order) -> OrderSubmission:
        with self._lock:
            return self._submit(order)

    def _submit(self, order: Order) -> OrderSubmission:
        instrument, quantity = order.instrument_id, order.quantity
        self.sent_at[instrument] = time.monotonic()
        if order.reduce_only and order.order_type is _MARKET and self.fills_in_the_gap:
            for waiting in self.open_orders(instrument):
                self.fill(waiting, waiting.quantity)
        if self._exits(order):
            self.tries.append(order)
        if order in self.tries and self.blocks_exits is not None:
            taken = self.block_reason is None
            if taken:
                self.orders[order.order_id] = replace(order, limit_price=D(1_000))
            return OrderSubmission(
                order.order_id,
                taken,
                exchange_order_id=order.order_id if taken else None,
                decline_reason=self.block_reason,
                blocked_by=self.blocks_exits,
            )
        if order.side == "sell":
            buys = any(o.side == "buy" for o in self.open_orders(instrument))
            if self.kind is _Kind.REDUCE_ONLY and not (self.may_short and not order.reduce_only):
                quantity = min(quantity, self.total[instrument])
            refused = (
                (instrument in self.refuses_exits and order in self.tries)
                or quantity <= 0
                or (self.kind is not _Kind.REDUCE_ONLY and quantity > self._free(instrument))
            )
            if refused or (self.kind is _Kind.ONE_SIDE and buys):
                return OrderSubmission(
                    order.order_id, False, decline_reason=OrderDeclineReason.VENUE_REJECTED
                )
        self.orders[order.order_id] = replace(order, quantity=quantity)
        self._match(order.order_id)
        if (self.loses_limits and order.order_type is _LIMIT) or (
            self.loses_exits and order in self.tries
        ):
            raise OrderStateUnknownError("the answer was lost")
        return OrderSubmission(order.order_id, True, exchange_order_id=order.order_id)

    def _exits(self, order: Order) -> bool:
        return order.side == "sell" and (
            order.limit_price is None or order.limit_price <= self.price
        )

    def _match(self, order_id: str) -> None:
        order = self.orders[order_id]
        limit = order.limit_price
        reached = limit is None or (
            self.price <= limit if order.side == "buy" else self.price >= limit
        )
        if reached and order_id not in self.gone and order_id not in self.fills:
            self.fill(order, order.quantity)

    def cancel_order(self, order_id: str) -> bool:
        with self._lock:
            self.cancels[order_id] += 1
            self.running[order_id] += 1
            self.most_running = max(self.most_running, self.running[order_id])
            trouble = self.trouble
        if trouble is _Cancel.HANGS:
            self.answers.wait(20)
        with self._lock:
            self.running[order_id] -= 1
            return self._cancel(order_id, trouble)

    def _cancel(self, order_id: str, trouble: _Cancel) -> bool:
        order = self.orders[order_id]
        if order not in self.open_orders(order.instrument_id):
            return False
        if trouble is _Cancel.REFUSED:
            return False
        if trouble is _Cancel.LOST:
            raise TimeoutError
        if trouble is _Cancel.PENDING:
            return True
        if trouble is _Cancel.FILLED:
            self.fill(order, order.quantity)
            return False
        if trouble is _Cancel.HALF:
            self.fill(order, order.quantity / 2)
        self.gone.add(order_id)
        if trouble is _Cancel.LOST_DONE:
            raise TimeoutError
        return True

    def get_order_status(self, order_id: str) -> OrderStatusUpdate:
        with self._lock:
            self.statuses[order_id] += 1
            fill = self.fills.get(order_id)
            filled = D(0) if fill is None else fill.quantity
            status = OrderStatus.OPEN
            if order_id in self.gone:
                status = OrderStatus.CANCELLED
            elif fill is not None:
                status = OrderStatus.FILLED
            price = None if fill is None else fill.price
            return OrderStatusUpdate(order_id, order_id, status, filled, price)

    def get_fills(self, order_id: str) -> list[Fill]:
        with self._lock:
            self.reads[order_id] += 1
            self._match(order_id)
            return [self.fills[order_id]] if order_id in self.fills else []

    def _hang(self) -> None:
        if self.reads_hang:
            self.answers.wait(20)

    def get_positions(self) -> dict[str, VenuePosition]:
        self._hang()
        with self._lock:
            shown = {
                i: self._free(i) if self.kind is _Kind.LOCKS else total
                for i, total in self.total.items()
            }
            return {i: VenuePosition(i, q, None, None) for i, q in shown.items() if q}

    def total_position(self, instrument_id: str) -> Decimal | None:
        self._hang()
        return self.total[instrument_id] if self.kind is _Kind.LOCKS else None

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        return D(0)

    def position_quantum(self, instrument_id: str) -> Decimal:
        return D(0)

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        self._hang()
        return D(0)

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        return ProposalTimeInForce.GTC


class _Strategy(StrategyBase):
    """Buys two, then keeps a take-profit at 110 (one higher each bar when it ``moves``) and an
    exit that is due once the price is 94."""

    cap = D(90)

    def __init__(self, exit_kind: _Exit, moves: bool = False, once: bool = False) -> None:
        self._exit, self._moves, self._once = exit_kind, moves, once
        self._step = 0
        self._closed = False

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        self._step += 1
        signal = Signal(
            signal_id=context.timestamp.isoformat(),
            strategy_id="s",
            instrument_id=_INST,
            timestamp=context.timestamp,
            confidence=1.0,
            signal_type=SignalType.TARGET_QUANTITY,
            value=D(0),
            order_type=_MARKET,
        )
        if self._step == 1:
            return [replace(signal, value=D(2))]
        if context.portfolio.get_position(_INST) is None:
            return []
        target = D(110 + self._step) if self._moves else D(110)
        takes_profit = replace(signal, order_type=_LIMIT, limit_price=target)
        if self._exit is _Exit.CLOSE:
            (bars,) = context.bars[_INST].values()
            if float(bars[-1].close) > 94:
                return [takes_profit]
            if self._once and self._closed:
                return []
            self._closed = True
            return [signal]
        if self._exit is _Exit.ENGINE:
            trail = replace(
                signal,
                order_type=SignalOrderType.TRAIL,
                trail_distance=D(1000),
                arm_distance=D(1000),
                hard_stop_distance=D(5),
            )
            return [takes_profit, trail]
        cap = self.cap if self._exit is _Exit.STOP_LIMIT else None
        return [
            takes_profit,
            replace(signal, order_type=_STOP, stop_price=D(95), limit_price=cap),
        ]


def _adapter(venue: _Venue, fill_timeout: float = 0.0) -> LiveAdapter:
    def sleep(seconds: float) -> None:
        venue.now += seconds

    return LiveAdapter(
        ExecutionEngine(venue),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(
            fill_timeout_seconds=fill_timeout, sleeper=sleep, clock=lambda: venue.now
        ),
    )


def _bar(
    price: Decimal, step: int, instrument: str = _INST, frequency: Frequency = Frequency.M_1
) -> Bar:
    level = float(price)
    return Bar(
        instrument_id=instrument,
        timestamp=_T0 + step * FREQUENCY_DELTAS[frequency],
        frequency=frequency,
        open=level,
        high=level,
        low=level,
        close=level,
        volume=1_000.0,
        trade_count=1,
        is_sealed=True,
    )


class _Run:
    """The live engine on ``venue``, one flat bar at a time."""

    def __init__(
        self,
        venue: _Venue,
        strategy: StrategyBase,
        frequency: Frequency = Frequency.M_1,
        adapter: LiveAdapter | None = None,
    ) -> None:
        self.venue = venue
        self.step = 0
        self.frequency = frequency
        self.adapter = adapter or _adapter(venue)
        self.engine = TradingEngine(
            strategy=strategy,
            execution_adapter=self.adapter,
            config=EngineConfig(
                initial_capital=D(10_000),
                primary_frequency=frequency.value,
                frequencies=[frequency.value],
                limit_order_ttl_bars=4,
            ),
        )

    def bars(self, *prices: int, newest: bool = True) -> None:
        for price in prices:
            self.venue.price = D(price)
            bar = _bar(self.venue.price, self.step, frequency=self.frequency)
            self.engine.process_step([bar], newest=newest)
            self.step += 1

    def quote(self, price: int, after: float = 0.0) -> None:
        """A price ``after`` seconds inside the running bar."""
        self.venue.price = D(price)
        at = _T0 + self.step * FREQUENCY_DELTAS[self.frequency] + timedelta(seconds=30 + after)
        self.engine.trigger_stops_on_quote(
            _INST, quote=StopQuote(self.venue.price, self.venue.price), timestamp=at
        )

    def check(self, lock: AbstractContextManager[object]) -> None:
        """What the runner's timer calls."""
        components = cast(Any, SimpleNamespace(_live_adapter=lambda: self.adapter))
        RealtimeRuntimeComponents.check_unclear_exits(components, self.engine, lock)

    @property
    def book(self) -> Decimal:
        return self.engine._tracker.get_position_quantity(_INST)


@pytest.fixture(autouse=True)
def _in_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The execution engine refuses to submit outside prod; a hanging venue is not waited for."""
    monkeypatch.setenv("RIVUS_ENV", "prod")
    monkeypatch.setattr(LiveAdapter, "_END_ORDERS_WAIT_SECONDS", 0.05, raising=False)


@pytest.fixture
def venues() -> Iterator[list[_Venue]]:
    made: list[_Venue] = []
    yield made
    for venue in made:
        venue.recover()


_CASES = list(itertools.product(_Kind, itertools.product(_Cancel, [False, True]), _Exit, [0, 3]))


def _name(value: object) -> str:
    if isinstance(value, tuple):
        return "-".join(map(_name, value))
    return value.name.lower() if isinstance(value, _Kind | _Cancel | _Exit) else str(value)


@pytest.mark.parametrize(("kind", "cancel_and_moves", "exit_kind", "customer"), _CASES, ids=_name)
def test_an_exit_sells_the_position_once_whatever_the_cancel_does(
    kind: _Kind,
    cancel_and_moves: tuple[_Cancel, bool],
    exit_kind: _Exit,
    customer: int,
    venues: list[_Venue],
) -> None:
    cancel, moves = cancel_and_moves
    venue = _Venue(kind, customer)
    venues.append(venue)
    run = _Run(venue, _Strategy(exit_kind, moves))
    run.bars(100, 100)
    assert [o.order_type for o in venue.orders.values()] == [_MARKET, _LIMIT]
    # A take-profit that moves is cancelled at the end of the bar before the exit.
    venue.trouble = cancel if moves else _Cancel.WORKS
    run.bars(100)

    venue.trouble = cancel
    run.bars(94)
    if kind is _Kind.REDUCE_ONLY or cancel in _ENDS_THE_LIMIT:
        assert venue.total[_INST] == customer
    assert venue.lowest >= customer
    venue.recover()
    run.bars(94, 94, 94)

    assert venue.total[_INST] == customer
    assert run.book == 0
    assert venue.lowest >= customer
    assert venue.open_orders() == []
    assert venue.most_running == 1


@pytest.mark.parametrize("exit_kind", _Exit)
@pytest.mark.parametrize("kind", _Kind)
def test_a_limit_that_fills_just_before_the_exit_arrives_opens_no_short(
    kind: _Kind, exit_kind: _Exit, venues: list[_Venue]
) -> None:
    """The cancel is lost, the holding is read, and only then the take-profit fills."""
    venue = _Venue(kind)
    venues.append(venue)
    run = _Run(venue, _Strategy(exit_kind))
    run.bars(100, 100, 100, 100)

    venue.trouble = _Cancel.LOST
    venue.fills_in_the_gap = True
    run.bars(94, 94)
    venue.recover()
    run.bars(94, 94)

    assert venue.lowest == venue.total[_INST] == run.book == 0


@pytest.mark.parametrize("cancel", [c for c in _Cancel if c is not _Cancel.WORKS], ids=_name)
@pytest.mark.parametrize("kind", _Kind, ids=_name)
def test_one_market_close_is_enough_when_the_cancel_fails(
    kind: _Kind, cancel: _Cancel, venues: list[_Venue]
) -> None:
    venue = _Venue(kind)
    venues.append(venue)
    run = _Run(venue, _Strategy(_Exit.CLOSE, once=True))
    run.bars(100, 100, 100, 100)

    venue.trouble = cancel
    run.bars(94)
    if kind is not _Kind.REDUCE_ONLY:
        venue.recover()  # Locked units cannot be sold before the limit is gone.
    run.bars(94, 94)

    assert venue.total[_INST] == run.book == 0


def _limit(adapter: LiveAdapter, name: str, quantity: int, price: int, instrument: str) -> None:
    adapter.try_fill_limit_order(
        LimitFillRequest(instrument, name, D(quantity), D(price), reduce_only=quantity < 0),
        _bar(D(100), 0, instrument),
        _T0,
    )


def _stop(adapter: LiveAdapter, quantity: int, minute: int = 1, instrument: str = _INST) -> Decimal:
    result = adapter.try_fill_stop_order(
        StopFillRequest(instrument, f"stop {instrument}", D(quantity), D(95), None),
        _bar(D(94), minute, instrument),
        _T0 + timedelta(minutes=minute),
    )
    return D(0) if result.trade is None else result.trade.quantity


def _holding(kind: _Kind, venues: list[_Venue], held: int = 10) -> tuple[_Venue, LiveAdapter]:
    venue = _Venue(kind)
    venue.total = {_INST: D(held), _OTHER: D(held)}
    venues.append(venue)
    adapter = _adapter(venue)
    adapter.settle_held_orders(lambda _instrument: D(held))
    return venue, adapter


def test_five_hanging_cancels_hold_the_exit_back_three_seconds_together(
    venues: list[_Venue], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.undo()
    monkeypatch.setenv("RIVUS_ENV", "prod")
    venue, adapter = _holding(_Kind.REDUCE_ONLY, venues)
    for index in range(5):
        _limit(adapter, f"limit {index}", -2, 110 + index, _INST)
    venue.trouble = _Cancel.HANGS

    started = time.monotonic()
    sold = _stop(adapter, -10)
    took = time.monotonic() - started
    assert sold == -10
    assert 2.9 < took < 4

    started = time.monotonic()
    adapter.settle_held_orders(lambda _instrument: D(0))
    _stop(adapter, -10, minute=2)
    assert time.monotonic() - started < 1, "a cancel that still runs is not waited for again"
    assert sorted(venue.cancels.values()) == [1] * 5


@pytest.mark.parametrize("cancels_hang", [True, False])
@pytest.mark.parametrize("kind", [_Kind.REDUCE_ONLY, _Kind.LOCKS], ids=_name)
def test_an_exchange_that_answers_nothing_gets_each_exit_within_five_seconds(
    kind: _Kind, cancels_hang: bool, venues: list[_Venue], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two instruments, one after the other: the reads that hang are not started again."""
    monkeypatch.undo()
    monkeypatch.setenv("RIVUS_ENV", "prod")
    venue, adapter = _holding(kind, venues)
    if cancels_hang:
        venue.trouble = _Cancel.HANGS
        # Buys: they lock nothing, so the exchange takes the exit.
        _limit(adapter, "one", 2, 80, _INST)
        _limit(adapter, "two", 2, 80, _OTHER)
    venue.reads_hang = True

    for instrument in (_INST, _OTHER):
        triggered = time.monotonic()
        assert _stop(adapter, -10, instrument=instrument) == -10
        assert venue.sent_at[instrument] - triggered < 5
    # The reads of the first exit still hang, so the second waits for its own cancel only.
    assert venue.sent_at[_OTHER] - triggered < (3.5 if cancels_hang else 0.5)
    assert venue.total == {_INST: 0, _OTHER: 0}


def test_an_exit_after_the_exchange_recovered_reads_again(
    venues: list[_Venue], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(LiveAdapter, "_EXIT_READS_WITHIN_SECONDS", 0.05, raising=False)
    venue, adapter = _holding(_Kind.LOCKS, venues)
    venue.reads_hang = True
    assert _stop(adapter, -4) == -4
    venue.recover()
    monkeypatch.setattr(LiveAdapter, "_EXIT_READS_WITHIN_SECONDS", 4.5, raising=False)
    adapter.settle_held_orders(lambda _instrument: D(6))
    _limit(adapter, "limit", -2, 110, _INST)
    venue.trouble = _Cancel.PENDING
    venue.kind = _Kind.REDUCE_ONLY
    (limit,) = venue.open_orders()
    monkeypatch.setattr(venue, "get_order_status", lambda _order_id: None)
    venue.fill(limit, D(2))

    assert _stop(adapter, -6, minute=2) == -4, "the total was read, two units are sold already"


@pytest.mark.parametrize("side", [-2, 2])
def test_only_the_limits_of_the_instrument_that_exits_are_cancelled(
    side: int, venues: list[_Venue]
) -> None:
    venue, adapter = _holding(_Kind.ONE_SIDE, venues)
    price = 110 if side < 0 else 80
    _limit(adapter, "ours", side, price, _INST)
    _limit(adapter, "other", side, price, _OTHER)

    assert _stop(adapter, -10) == -10
    assert venue.open_orders(_INST) == []
    assert len(venue.open_orders(_OTHER)) == 1


def test_an_order_not_proven_ours_is_left_alone(venues: list[_Venue]) -> None:
    """The customer's own order, and a limit whose answer was lost where no lookup exists."""
    venue, adapter = _holding(_Kind.REDUCE_ONLY, venues)
    customers = Order("theirs", _INST, _LIMIT, "sell", D(1), limit_price=D(120))
    venue.orders["theirs"] = customers
    venue.loses_limits = True
    _limit(adapter, "lost", -2, 110, _INST)

    assert _stop(adapter, -10) == -10
    assert venue.cancels == {}
    assert customers in venue.open_orders()


@pytest.mark.parametrize(("instrument", "told"), [(_INST, True), (_OTHER, False)])
def test_the_venue_is_told_of_an_unproven_order_on_the_instrument_of_the_exit(
    instrument: str, told: bool, venues: list[_Venue]
) -> None:
    venue, adapter = _holding(_Kind.REDUCE_ONLY, venues)
    venue.loses_limits = True
    _limit(adapter, "lost", -2, 110, instrument)

    _stop(adapter, -10)

    assert [order.beside_unproven for order in venue.tries] == [told]


@pytest.mark.parametrize("kind", [_Kind.REDUCE_ONLY, _Kind.LOCKS], ids=_name)
@pytest.mark.parametrize(("filled", "exit_sells"), [(2, -8), (1, -9), (0, -10)])
def test_units_that_an_unclear_limit_already_sold_are_not_sold_again(
    filled: int,
    exit_sells: int,
    kind: _Kind,
    venues: list[_Venue],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The order cannot be read, but the account's total has dropped. Three units are the
    customer's."""
    venue, adapter = _holding(kind, venues)
    venue.total[_INST] += 3
    _limit(adapter, "limit", -2, 110, _INST)
    (limit,) = venue.orders.values()

    def unread(order_id: str) -> OrderStatusUpdate:
        raise TimeoutError

    monkeypatch.setattr(venue, "get_order_status", unread)
    venue.trouble = _Cancel.LOST_DONE
    if filled:
        venue.fill(limit, D(filled))

    assert _stop(adapter, -10) == exit_sells
    assert venue.total[_INST] == 3


def test_a_holding_that_cannot_be_read_does_not_stop_the_exit(
    venues: list[_Venue], monkeypatch: pytest.MonkeyPatch
) -> None:
    venue, adapter = _holding(_Kind.REDUCE_ONLY, venues)
    _limit(adapter, "limit", -2, 110, _INST)
    venue.trouble = _Cancel.LOST
    with pytest.raises(OrderCancelHeldError):
        adapter.cancel_order("limit")

    def unread() -> dict[str, VenuePosition]:
        raise TimeoutError

    monkeypatch.setattr(venue, "get_positions", unread)

    assert _stop(adapter, -10) == -10


def test_no_limit_goes_out_in_the_step_of_an_unfinished_exit(venues: list[_Venue]) -> None:
    venue, adapter = _holding(_Kind.LOCKS, venues)
    _limit(adapter, "waits", -2, 110, _INST)
    venue.trouble = _Cancel.REFUSED
    assert _stop(adapter, -10) == -8, "the limit still locks two"
    sent = len(venue.orders)

    request = LimitFillRequest(_INST, "entry", D(1), D(80), reduce_only=False)
    adapter.try_fill_limit_order(request, _bar(D(94), 1), _T0 + timedelta(minutes=1))

    assert len(venue.orders) == sent


def test_a_limit_from_an_earlier_bar_is_read_once(venues: list[_Venue]) -> None:
    venue = _Venue(_Kind.LOCKS, 10)
    venues.append(venue)
    adapter = _adapter(venue, fill_timeout=5.0)
    _limit(adapter, "limit", -2, 110, _INST)
    (order_id,) = venue.orders
    polled = venue.reads[order_id]
    assert polled > 1, "a limit just sent is polled until the timeout"

    _limit(adapter, "limit", -2, 110, _INST)

    assert venue.reads[order_id] == polled + 1


@pytest.mark.parametrize("exit_kind", [_Exit.STOP, _Exit.ENGINE], ids=_name)
def test_a_limit_not_sent_yet_does_not_go_out_before_the_exit(
    exit_kind: _Exit, venues: list[_Venue]
) -> None:
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    run = _Run(venue, _Strategy(exit_kind, moves=True))
    run.bars(100, 100, 100, 100)
    before = len(venue.orders)

    run.bars(94)

    assert [o.order_type for o in list(venue.orders.values())[before:]] == [_MARKET]


def test_no_take_profit_goes_out_while_a_triggered_stop_limit_waits(venues: list[_Venue]) -> None:
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    strategy = _Strategy(_Exit.STOP_LIMIT)
    strategy.cap = D(97)
    run = _Run(venue, strategy)
    run.bars(100, 100, 100, 100)

    for _ in range(3):
        run.bars(94)
        assert [o.limit_price for o in venue.open_orders()] == [97]


def test_no_limit_goes_out_after_a_stop_was_refused_on_a_quote(venues: list[_Venue]) -> None:
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    run = _Run(venue, _Strategy(_Exit.STOP, moves=True))
    run.bars(100, 100, 100, 100)
    venue.refuses_exits = {_INST}
    at = _T0 + timedelta(minutes=run.step, seconds=30)
    run.engine.trigger_stops_on_quote(_INST, quote=StopQuote(D(94), D(94)), timestamp=at)
    before = len(venue.orders)

    run.bars(94)

    assert len(venue.orders) == before


_SOLD_AT_94 = [_Exit.STOP, _Exit.STOP_LIMIT, _Exit.ENGINE, _Exit.CLOSE]


@pytest.fixture
def later(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """Moves the wall clock forward."""
    real, moved = time.monotonic, [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: real() + moved[0])

    def move(seconds: float) -> None:
        moved[0] += seconds

    return move


def _due(run: _Run, exit_kind: _Exit) -> None:
    """Runs until the exit has been tried once."""
    run.bars(100, 100, 100, 100, 94)
    assert len(run.venue.tries) == 1


@pytest.mark.parametrize("exit_kind", _SOLD_AT_94, ids=_name)
@pytest.mark.parametrize("kind", _Kind, ids=_name)
def test_a_refused_exit_is_sent_again_until_the_position_is_flat(
    kind: _Kind, exit_kind: _Exit, venues: list[_Venue], later: Callable[[float], None]
) -> None:
    """On a price once five seconds have passed, after the third try once a minute has, and at every
    bar end."""
    venue = _Venue(kind, 3)
    venues.append(venue)
    run = _Run(venue, _Strategy(exit_kind))
    venue.refuses_exits = {_INST}
    _due(run, exit_kind)

    run.quote(94)
    later(4.5)
    run.quote(94, 4.5)
    assert len(venue.tries) == 1
    later(0.5)
    run.quote(94, 5)
    assert len(venue.tries) == 2
    run.bars(94)
    assert len(venue.tries) == 3

    venue.refuses_exits = set()
    later(59.5)
    run.quote(94)
    assert len(venue.tries) == 3
    later(0.5)
    run.quote(94)
    assert (run.book, venue.total[_INST], len(venue.tries)) == (0, 3, 4)
    run.bars(94, 94)
    assert (run.book, venue.total[_INST], len(venue.tries)) == (0, 3, 4)


@pytest.mark.parametrize("exit_kind", _SOLD_AT_94, ids=_name)
def test_a_price_that_recovers_does_not_call_a_refused_exit_off(
    exit_kind: _Exit, venues: list[_Venue]
) -> None:
    """The strategy sends its stop again on every bar, and none of them is reached any more."""
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    run = _Run(venue, _Strategy(exit_kind))
    venue.refuses_exits = {_INST}
    _due(run, exit_kind)

    run.bars(99, 99)
    assert len(venue.tries) == 3
    venue.refuses_exits = set()
    run.bars(99)

    assert (run.book, venue.total[_INST]) == (0, 0)


def test_one_market_close_is_enough_when_it_is_refused(
    venues: list[_Venue], later: Callable[[float], None]
) -> None:
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    run = _Run(venue, _Strategy(_Exit.CLOSE, once=True))
    venue.refuses_exits = {_INST}
    _due(run, _Exit.CLOSE)
    run.bars(*[94] * 12)

    venue.refuses_exits = set()
    later(60)
    run.quote(94)

    assert (run.book, venue.total[_INST]) == (0, 0)


class _Lists(_Venue):
    """Finds an order by our id. ``lands`` says whether a lost exit reached it at all."""

    lands = True

    def __init__(self, kind: _Kind, lock: threading.Lock) -> None:
        super().__init__(kind)
        self.lock = lock
        self.lookups = 0
        self.asked_under_the_lock = False

    def _submit(self, order: Order) -> OrderSubmission:
        if self.loses_exits and not self.lands and self._exits(order):
            self.tries.append(order)
            raise OrderStateUnknownError("the answer was lost")
        return super()._submit(order)

    def get_order_by_client_id(
        self, instrument_id: str, client_order_id: str
    ) -> RecoveredVenueOrder | None:
        self.lookups += 1
        self.asked_under_the_lock |= self.lock.locked()
        order = self.orders.get(client_order_id)
        if order is None:
            return None
        status = self.get_order_status(client_order_id)
        return RecoveredVenueOrder(
            client_order_id,
            instrument_id,
            order.side,
            order.quantity,
            order.limit_price,
            status.status,
            status.filled_quantity,
        )


@pytest.mark.parametrize("frequency", [Frequency.M_1, Frequency.H_1])
@pytest.mark.parametrize("exit_kind", _SOLD_AT_94, ids=_name)
@pytest.mark.parametrize("lands", [True, False])
def test_an_exit_without_an_answer_is_settled_by_the_timer_and_never_sent_twice(
    lands: bool,
    exit_kind: _Exit,
    frequency: Frequency,
    venues: list[_Venue],
    later: Callable[[float], None],
) -> None:
    lock = threading.Lock()
    venue = _Lists(_Kind.REDUCE_ONLY, lock)
    venue.lands = lands
    venues.append(venue)
    run = _Run(venue, _Strategy(exit_kind), frequency)
    venue.loses_exits = True
    _due(run, exit_kind)
    venue.loses_exits = False
    assert run.engine.exit_unclear

    for _ in range(3):
        later(5)
        run.quote(94)
    assert len(venue.tries) == 1, "nothing is sent while the first may still fill"

    for _ in range(3):
        venue.now += 200
        run.check(lock)
    assert not run.engine.exit_unclear
    if not lands:
        assert run.book == 2
        run.quote(94)

    assert (run.book, venue.total[_INST]) == (0, 0)
    assert len(venue.tries) == (1 if lands else 2)
    assert not venue.asked_under_the_lock


def test_an_exit_that_cannot_be_looked_up_is_never_sent_twice(
    venues: list[_Venue], later: Callable[[float], None]
) -> None:
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    run = _Run(venue, _Strategy(_Exit.STOP))
    venue.loses_exits = True
    _due(run, _Exit.STOP)

    for _ in range(4):
        later(60)
        venue.now += 200
        run.check(contextlib.nullcontext())
        run.quote(94)
        run.bars(94)

    assert len(venue.tries) == 1
    assert run.engine.exit_unclear


def test_the_timer_asks_nothing_and_waits_for_nobody_when_every_exit_is_clear(
    venues: list[_Venue],
) -> None:
    lock = threading.Lock()
    venue = _Lists(_Kind.REDUCE_ONLY, lock)
    venues.append(venue)
    run = _Run(venue, _Strategy(_Exit.STOP))
    venue.refuses_exits = {_INST}
    _due(run, _Exit.STOP)
    reads = venue.reads.total()

    run.check(lock)
    with lock:
        timer = threading.Thread(target=run.check, args=(lock,), daemon=True)
        timer.start()
        timer.join(5)
        assert not timer.is_alive()
    assert (venue.lookups, venue.reads.total()) == (0, reads)


def test_the_timer_books_nothing_while_a_bar_is_being_handled(venues: list[_Venue]) -> None:
    lock = threading.Lock()
    venue = _Lists(_Kind.REDUCE_ONLY, lock)
    venues.append(venue)
    run = _Run(venue, _Strategy(_Exit.STOP))
    venue.loses_exits = True
    _due(run, _Exit.STOP)
    venue.now += 200

    timer = threading.Thread(target=run.check, args=(lock,), daemon=True)
    with lock:
        timer.start()
        timer.join(0.2)
        assert (run.book, timer.is_alive()) == (2, True)
    timer.join(5)

    assert (run.book, timer.is_alive()) == (0, False)


class _TurnsShort(_Strategy):
    """Buys two with a stop at 95 and wants to be short two from ``turns_at`` down."""

    turns_at = 94

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        signals = super().generate_signals(context)
        (bars,) = context.bars[_INST].values()
        if self._step == 1 or float(bars[-1].close) > self.turns_at:
            return [signal for signal in signals if signal.order_type is not _LIMIT]
        turn = Signal(
            signal_id=f"turn {context.timestamp.isoformat()}",
            strategy_id="s",
            instrument_id=_INST,
            timestamp=context.timestamp,
            confidence=1.0,
            signal_type=SignalType.TARGET_QUANTITY,
            value=D(-2),
            order_type=_MARKET,
        )
        return [*(signal for signal in signals if signal.order_type is _STOP), turn]


def _queued_at_market(run: _Run) -> list[Decimal]:
    return [o.quantity for o in run.engine._exchange.open_orders() if o.order_type is _MARKET]


def _sells(venue: _Venue) -> list[Decimal]:
    return [order.quantity for order in venue.orders.values() if order.side == "sell"]


@pytest.mark.parametrize("settled_by", ["timer", "price", "bar"])
def test_a_market_order_sized_before_a_late_exit_is_withdrawn_whoever_books_the_exit(
    settled_by: str, venues: list[_Venue], later: Callable[[float], None]
) -> None:
    lock = threading.Lock()
    venue = _Lists(_Kind.REDUCE_ONLY, lock)
    venues.append(venue)
    venue.lands = settled_by != "price"
    run = _Run(venue, _TurnsShort(_Exit.STOP))
    venue.may_short = True
    venue.loses_exits = True
    run.bars(100, 100, 100, 94)
    assert (len(venue.tries), _queued_at_market(run)) == (1, [-4])
    venue.loses_exits = False

    if settled_by != "bar":
        for _ in range(3):
            venue.now += 200
            run.check(lock)
    if settled_by == "price":
        later(5)
        run.quote(94)
    for _ in range(4):
        venue.now += 200
        run.adapter.reconcile(lock)
        run.bars(94)

    assert (_sells(venue), run.book, venue.total[_INST]) == ([2, 2], -2, -2)


def test_a_market_order_sized_before_a_stop_that_a_price_fills_is_withdrawn(
    venues: list[_Venue],
) -> None:
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    strategy = _TurnsShort(_Exit.STOP)
    strategy.turns_at = 96
    run = _Run(venue, strategy)
    venue.may_short = True
    run.bars(100, 100, 100)
    run.bars(96, newest=False)
    assert _queued_at_market(run) == [-4]
    run.quote(94)
    run.bars(94, 94, 94, 94)

    assert (_sells(venue), run.book, venue.total[_INST]) == ([2, 2], -2, -2)


class _StopsHalf(_Strategy):
    """Its stop is for one of the two units."""

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        signals = super().generate_signals(context)
        return [
            replace(signal, value=D(1)) if signal.order_type is _STOP else signal
            for signal in signals
            if signal.order_type is not _LIMIT
        ]


@pytest.mark.parametrize("sold_by", ["bar", "price", "timer"])
@pytest.mark.parametrize("refused", [1, 3])
def test_a_report_ends_with_its_exit_although_units_are_still_held(
    refused: int, sold_by: str, venues: list[_Venue], later: Callable[[float], None]
) -> None:
    lock = threading.Lock()
    venue = _Lists(_Kind.REDUCE_ONLY, lock)
    venues.append(venue)
    run = _Run(venue, _StopsHalf(_Exit.STOP))
    venue.refuses_exits = {_INST}
    run.bars(100, 100, 100, *[94] * refused)
    (report,) = run.engine.protective_exits_not_submitted
    assert (report.refusals, report.unprotected) == (refused, refused == 3)

    venue.refuses_exits = set()
    venue.loses_exits = sold_by == "timer"
    later(60)
    if sold_by == "bar":
        run.bars(94)
    else:
        run.quote(94)
    for _ in range(3 * (sold_by == "timer")):
        venue.now += 200
        run.check(lock)

    assert (run.book, run.engine.exit_open) == (1, False)
    assert run.engine.protective_exits_not_submitted == ()
    run.bars(94, 94)
    assert (run.book, run.engine.protective_exits_not_submitted) == (1, ())


def test_a_stop_without_a_price_stays_reported_until_a_price_comes(venues: list[_Venue]) -> None:
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    run = _Run(venue, _StopsHalf(_Exit.STOP))
    run.bars(100, 100, 100)
    for silent in range(1, 4):
        run.engine.process_bar(replace(_bar(D(100), run.step), volume=0.0))
        run.step += 1
        (report,) = run.engine.protective_exits_not_submitted
        assert report.decline_reason is OrderDeclineReason.PRICE_UNAVAILABLE
        assert report.consecutive_bars == silent
        run.check(contextlib.nullcontext())
        run.engine.book_exit_answers()
        assert run.engine.protective_exits_not_submitted == (report,)

    run.bars(100)

    assert run.engine.protective_exits_not_submitted == ()


@pytest.mark.parametrize("frequency", [Frequency.M_1, Frequency.H_1])
def test_the_owner_hears_after_a_minute_of_an_exit_without_an_answer(
    frequency: Frequency, venues: list[_Venue], later: Callable[[float], None]
) -> None:
    """Also when bars end meanwhile: they send nothing, so the wait goes on."""
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    run = _Run(venue, _Strategy(_Exit.STOP), frequency)
    venue.loses_exits = True
    _due(run, _Exit.STOP)

    later(30)
    if frequency is Frequency.M_1:
        run.bars(94)
    later(29)
    assert [r.unprotected for r in run.engine.protective_exits_not_submitted] == [False]
    later(1.5)
    assert [r.unprotected for r in run.engine.protective_exits_not_submitted] == [True]


def test_one_tick_of_the_timer_asks_about_an_order_once_and_later_once_a_minute(
    venues: list[_Venue], later: Callable[[float], None]
) -> None:
    """The exchange takes the exit, does not trade it and refuses the cancel."""
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    run = _Run(venue, _Strategy(_Exit.STOP))
    venue.blocks_exits = Order("theirs", _INST, _LIMIT, "buy", D(7), limit_price=D(99))
    venue.trouble = _Cancel.REFUSED
    _due(run, _Exit.STOP)
    assert run.engine.exit_unclear
    (exit_order,) = venue.tries
    cancels, statuses = venue.cancels[exit_order.order_id], venue.statuses[exit_order.order_id]

    asked = []
    for seconds in (0, 5, 5, 54.5, 0.5, 5):
        later(seconds)
        run.check(contextlib.nullcontext())
        asked.append(venue.cancels[exit_order.order_id] - cancels)
        assert venue.statuses[exit_order.order_id] - statuses == 2 * asked[-1]
    assert asked == [1, 2, 2, 2, 3, 3]


@pytest.mark.parametrize("exit_kind", _SOLD_AT_94, ids=_name)
def test_the_owner_is_told_once_from_the_third_refusal_on(
    exit_kind: _Exit, venues: list[_Venue], later: Callable[[float], None]
) -> None:
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    run = _Run(venue, _Strategy(exit_kind))
    venue.refuses_exits = {_INST}
    _due(run, exit_kind)
    told: list[tuple[int, set[datetime]]] = []
    for _ in range(6):
        (report,) = run.engine.protective_exits_not_submitted
        assert report.refusals == len(venue.tries)
        assert report.position_quantity == 2
        assert report.refused_since is not None
        told.append((report.refusals, {report.refused_since} if report.unprotected else set()))
        later(5)
        run.quote(94)

    assert [bool(keys) for _, keys in told] == [False, False, True, True, True, True]
    assert len(set().union(*(keys for _, keys in told))) == 1, "one key, so one message"

    venue.refuses_exits = set()
    run.bars(94)
    assert run.engine.protective_exits_not_submitted == ()


@pytest.mark.parametrize("exit_kind", _SOLD_AT_94, ids=_name)
def test_an_exit_that_a_customers_order_blocks_is_reported_after_a_minute_with_that_order(
    exit_kind: _Exit, venues: list[_Venue], later: Callable[[float], None]
) -> None:
    """The exchange takes every try and none of them trades."""
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    run = _Run(venue, _Strategy(exit_kind))
    theirs = Order("theirs", _INST, _LIMIT, "buy", D(7), limit_price=D(99))
    venue.blocks_exits = theirs
    _due(run, exit_kind)
    assert run.engine.exit_open
    (first,) = run.engine.protective_exits_not_submitted
    assert (first.blocked_by, first.unsold_quantity, first.unprotected) == (theirs, 2, False)

    later(59)
    assert not run.engine.protective_exits_not_submitted[0].unprotected
    later(1.5)
    (report,) = run.engine.protective_exits_not_submitted

    assert report.unprotected and report.refusals < 3
    assert report.refused_since == first.refused_since
    blocked_by = report.to_record()["blocked_by"]
    assert isinstance(blocked_by, dict) and blocked_by["order_id"] == "theirs"


@pytest.mark.parametrize("exit_kind", _SOLD_AT_94, ids=_name)
def test_an_exit_that_nothing_can_get_past_is_reported_at_once(
    exit_kind: _Exit, venues: list[_Venue]
) -> None:
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    run = _Run(venue, _Strategy(exit_kind))
    venue.blocks_exits = Order("theirs", _INST, _MARKET, "buy", D(7))
    venue.block_reason = OrderDeclineReason.OPPOSITE_ORDER_OPEN
    _due(run, exit_kind)

    (report,) = run.engine.protective_exits_not_submitted

    assert (report.unprotected, report.refusals) == (True, 1)
    assert report.blocked_by == venue.blocks_exits
    venue.blocks_exits = None
    run.bars(94)
    assert (run.book, run.engine.exit_open) == (0, False)


class _AddsOnTheWayDown(_Strategy):
    """Keeps a limit that buys two more at 90 in place of the take-profit."""

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        return [
            replace(signal, value=D(4), limit_price=D(90))
            if signal.order_type is _LIMIT
            else signal
            for signal in super().generate_signals(context)
        ]


@pytest.mark.parametrize("exit_kind", _SOLD_AT_94, ids=_name)
@pytest.mark.parametrize("cancel", [_Cancel.FILLED, _Cancel.HALF], ids=_name)
@pytest.mark.parametrize("kind", _Kind, ids=_name)
def test_an_exit_also_sells_what_a_buy_limit_added_on_the_way_down(
    kind: _Kind, cancel: _Cancel, exit_kind: _Exit, venues: list[_Venue]
) -> None:
    venue = _Venue(kind, 3)
    venues.append(venue)
    run = _Run(venue, _AddsOnTheWayDown(exit_kind))
    run.bars(100, 100, 100, 100)
    assert [o.side for o in venue.open_orders()] == ["buy"]
    venue.trouble = cancel

    run.bars(*[94, 94][: 2 if exit_kind is _Exit.CLOSE else 1])

    assert (run.book, venue.total[_INST], venue.lowest) == (0, 3, 3)


class _FallsAfterTheExit(_Venue):
    """The price is one lower as soon as an exit has filled, and every cancel works from then on."""

    def _submit(self, order: Order) -> OrderSubmission:
        answer = super()._submit(order)
        if order.order_id in self.fills and order in self.tries:
            self.price = D(93)
            self.trouble = _Cancel.WORKS
        return answer


def test_a_stop_limit_for_added_units_does_not_wait_where_nobody_watches_it(
    venues: list[_Venue], later: Callable[[float], None]
) -> None:
    """The stop itself is done and gone, and its cap is above the price by now."""
    venue = _FallsAfterTheExit(_Kind.REDUCE_ONLY)
    venues.append(venue)
    strategy = _AddsOnTheWayDown(_Exit.STOP_LIMIT)
    strategy.cap = D(94)
    run = _Run(venue, strategy)
    run.bars(100, 100, 100, 100)
    venue.trouble = _Cancel.FILLED

    run.bars(94)

    assert (run.book, venue.open_orders(), run.engine.exit_open) == (2, [], True)
    later(5)
    run.quote(94)
    assert (run.book, venue.total[_INST]) == (0, 0)


@pytest.mark.parametrize("exit_kind", _SOLD_AT_94, ids=_name)
def test_an_exit_sells_around_a_customers_order_and_says_what_it_holds(
    exit_kind: _Exit, venues: list[_Venue], later: Callable[[float], None]
) -> None:
    venue = _Venue(_Kind.LOCKS)
    venues.append(venue)
    run = _Run(venue, _Strategy(exit_kind))
    run.bars(100, 100)
    customers = Order("theirs", _INST, _LIMIT, "sell", D("0.5"), limit_price=D(120))
    venue.orders["theirs"] = customers

    run.bars(100, 94, 94)
    assert (run.book, venue.total[_INST]) == (D("0.5"), D("0.5"))
    run.bars(94)

    (report,) = run.engine.protective_exits_not_submitted
    assert (report.decline_reason, report.unsold_quantity) == (
        OrderDeclineReason.UNITS_ON_HOLD,
        D("0.5"),
    )
    assert customers in venue.open_orders()
    assert venue.cancels["theirs"] == 0

    venue.gone.add("theirs")
    later(5)
    run.quote(94)
    assert (run.book, venue.total[_INST]) == (0, 0)


class _RaisesItsStop(_Strategy):
    """Sends its stop one cent higher on every bar."""

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        return [
            replace(signal, stop_price=signal.stop_price + D(self._step) / 100)
            if signal.stop_price is not None
            else signal
            for signal in super().generate_signals(context)
        ]


@pytest.mark.parametrize("strategy_type", [_Strategy, _RaisesItsStop])
def test_a_retried_stop_limit_waits_at_its_limit_however_long_it_was_refused(
    strategy_type: type[_Strategy], venues: list[_Venue], later: Callable[[float], None]
) -> None:
    """The strategy sends its stop again on every bar, and the refusals outlast its lifetime."""
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    strategy = strategy_type(_Exit.STOP_LIMIT)
    strategy.cap = D(94)
    run = _Run(venue, strategy)
    venue.refuses_exits = {_INST}
    _due(run, _Exit.STOP_LIMIT)
    run.bars(*[94] * 12)

    venue.refuses_exits = set()
    later(60)
    run.quote(93)
    (waiting,) = venue.open_orders()
    assert (waiting.side, waiting.limit_price) == ("sell", D(94))
    if strategy_type is _Strategy:
        run.bars(93, 93)
        assert venue.open_orders() == [waiting]
    run.bars(94)

    assert (run.book, venue.total[_INST]) == (0, 0)


@pytest.mark.parametrize(
    ("accepted", "exit_kind"),
    [(False, _Exit.STOP_LIMIT), *itertools.product([True, False], [_Exit.STOP, _Exit.CLOSE])],
    ids=_name,
)
def test_a_price_costs_no_request_while_an_exit_is_unclear(
    accepted: bool, exit_kind: _Exit, venues: list[_Venue], later: Callable[[float], None]
) -> None:
    """The timer asks, so that a price never waits for the exchange."""
    venue = _Lists(_Kind.REDUCE_ONLY, threading.Lock())
    venues.append(venue)
    run = _Run(venue, _Strategy(exit_kind))
    venue.loses_exits = not accepted
    if accepted:
        venue.blocks_exits = Order("theirs", _INST, _LIMIT, "buy", D(7), limit_price=D(99))
        venue.trouble = _Cancel.LOST
    _due(run, exit_kind)
    assert run.engine.exit_unclear
    asked = (venue.lookups, venue.reads.total(), venue.cancels.total())
    venue.now += 200

    for _ in range(3):
        later(60)
        run.quote(94)

    assert (venue.lookups, venue.reads.total(), venue.cancels.total()) == asked


class _Two(_Strategy):
    """The same trades on both instruments."""

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        signals = super().generate_signals(context)
        return [*signals, *(replace(signal, instrument_id=_OTHER) for signal in signals)]


def test_a_refused_exit_does_not_hold_up_another_instrument(
    venues: list[_Venue], later: Callable[[float], None]
) -> None:
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    run = _Run(venue, _Two(_Exit.STOP))
    venue.refuses_exits = {_INST}

    def step(price: int) -> None:
        venue.price = D(price)
        run.engine.process_step([_bar(venue.price, run.step, name) for name in (_INST, _OTHER)])
        run.step += 1

    for price in (100, 100, 100, 94):
        step(price)
    assert venue.total == {_INST: 2, _OTHER: 0}
    venue.refuses_exits = set()
    later(5)
    run.quote(99)

    assert venue.total == {_INST: 0, _OTHER: 0}


class _Json(requests.Response):
    def __init__(self, body: object, status: int = 200) -> None:
        super().__init__()
        self.status_code = status
        self._body = body

    def json(self, **_kwargs: object) -> object:
        return self._body


def test_the_coinbase_total_holds_the_units_that_open_orders_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accounts = [
        {"currency": "BTC", "available_balance": {"value": "1.5"}, "hold": {"value": "2"}},
        {"currency": "ETH", "available_balance": {"value": "7"}, "hold": {"value": "7"}},
    ]
    adapter = CoinbaseExchangeAdapter(api_key="k", api_secret="s")
    body = {"accounts": accounts, "has_next": False, "cursor": ""}
    monkeypatch.setattr(adapter, "_get", lambda *_a, **_k: _Json(body))

    assert adapter.total_position("coinbase_spot:BTC-USD") == D("3.5")
    assert adapter.total_position("coinbase_spot:SOL-USD") == 0


def test_the_okx_total_holds_the_units_that_open_orders_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    details = [
        {"ccy": "BTC", "availBal": "1.5", "frozenBal": "2"},
        {"ccy": "ETH", "availBal": "7", "frozenBal": "7"},
    ]
    adapter = OKXExchangeAdapter(api_key="k", api_secret="s", passphrase="p")
    monkeypatch.setattr(
        adapter, "_get", lambda *_a, **_k: _Json({"code": "0", "data": [{"details": details}]})
    )

    assert adapter.total_position("okx_spot:BTC-USDT") == D("3.5")
    assert adapter.total_position("okx_spot:SOL-USDT") == 0
    assert adapter.total_position("okx_perp:BTC-USDT-SWAP") is None


@pytest.mark.parametrize(
    ("adapter", "instrument", "answer"),
    [
        (
            OKXExchangeAdapter(api_key="k", api_secret="s", passphrase="p"),
            "okx_spot:BTC-USDT",
            {"code": "0", "data": [{"sCode": "0", "ordId": "venue"}]},
        ),
        (
            CoinbaseExchangeAdapter(api_key="k", api_secret="s"),
            "coinbase_spot:BTC-USD",
            {"success": True, "success_response": {"order_id": "venue"}},
        ),
    ],
    ids=["okx", "coinbase"],
)
def test_calls_that_hang_do_not_take_the_place_of_the_send(
    adapter: OKXExchangeAdapter | CoinbaseExchangeAdapter,
    instrument: str,
    answer: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released, blocked = threading.Event(), threading.Semaphore(0)
    posted: list[str] = []

    def post(url: str, **_kwargs: object) -> _Json:
        posted.append(url)
        return _Json(answer)

    monkeypatch.setattr(adapter._session, "post", post)
    step = D("0.001")
    if isinstance(adapter, OKXExchangeAdapter):
        sizes = {"lotSz": step, "minSz": step, "tickSz": step}
        monkeypatch.setitem(adapter._instrument_info_cache, "BTC-USDT", sizes)
    else:
        increments = CoinbaseIncrements(base=step, price=step)
        monkeypatch.setitem(adapter._increments_by_product, "BTC-USD", increments)
        monkeypatch.setattr(adapter, "_auth_headers", lambda *_args: {})

    def wait_for_release(_abandonment: CallAbandonment) -> None:
        blocked.release()
        released.wait(20)

    def hang() -> None:
        with contextlib.suppress(requests.exceptions.RequestException):
            adapter._reads.call(wait_for_release, 20)

    hanging = [threading.Thread(target=hang) for _ in range(8)]
    for thread in hanging:
        thread.start()
    assert all(blocked.acquire(timeout=5) for _ in hanging)
    try:
        with pytest.raises(requests.exceptions.ConnectionError):
            adapter._reads.call(lambda _abandonment: None, 1)
        sent = adapter.submit_order(
            Order("exit", instrument, _MARKET, "sell", D(1), reduce_only=True)
        )
    finally:
        released.set()
        for thread in hanging:
            thread.join(5)
    assert sent.success
    assert len(posted) == 1


class _AlpacaAccount(requests.Session):
    """An Alpaca account that may short, over HTTP. While ``silent`` the answer to an order is
    lost and the order shows nowhere yet, not in the shares it will hold either."""

    def __init__(self, customer_buys_at: int | None) -> None:
        super().__init__()
        self.held = self.lowest = D(0)
        self.price = D(100)
        self.silent = False
        self.rows: list[dict[str, Any]] = []
        if customer_buys_at is not None:
            self._add("theirs", "buy", D(7), D(customer_buys_at))

    @property
    def exits(self) -> int:
        return sum(row["side"] == "sell" and row["limit_price"] != "110" for row in self.rows)

    def _add(
        self, client_id: str, side: str, quantity: Decimal, limit: Decimal | None
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        row = {
            "id": f"v{len(self.rows)}",
            "client_order_id": client_id,
            "symbol": "BTC-USD",
            "side": side,
            "qty": str(quantity),
            "type": "market" if limit is None else "limit",
            "limit_price": None if limit is None else str(limit),
            "status": "new",
            "filled_qty": "0",
            "filled_avg_price": None,
            **dict.fromkeys(["created_at", "filled_at", "canceled_at"], now),
        }
        self.rows.append(row)
        if limit is None or (side == "sell" and limit <= self.price):
            self.held += quantity if side == "buy" else -quantity
            self.lowest = min(self.lowest, self.held)
            row |= {"status": "filled", "filled_qty": row["qty"]}
            row["filled_avg_price"] = str(self.price)
        return row

    def _open(self, side: str) -> list[dict[str, Any]]:
        return [row for row in self.rows if (row["side"], row["status"]) == (side, "new")]

    def _position(self) -> dict[str, str]:
        locked = 0 if self.silent else sum(D(r["qty"]) for r in self._open("sell"))
        side = "short" if self.held < 0 else "long"
        prices = dict.fromkeys(["avg_entry_price", "current_price"], str(self.price))
        free = str(self.held - locked)
        return {
            "symbol": "BTC-USD",
            "side": side,
            "qty": str(self.held),
            "qty_available": free,
            **prices,
        }

    def _get(self, path: str, client_id: str | None) -> _Json:
        if path == "/v2/account":
            return _Json({"shorting_enabled": True})
        if path.startswith("/v2/positions"):
            row = self._position()
            return _Json([row] if path.endswith("positions") else row, 200 if self.held else 404)
        if path == "/v2/orders":
            return _Json(self._open("buy"))
        if client_id is not None and self.silent:
            return _Json({}, 500)
        named = [
            r for r in self.rows if client_id == r["client_order_id"] or path.endswith(r["id"])
        ]
        return _Json(named[0]) if named else _Json({}, 404)

    def request(self, method, url, *args, **kwargs):
        path = urlsplit(url).path
        params = kwargs.get("params") or {}
        if method == "GET":
            return self._get(path, params.get("client_order_id"))
        if method == "DELETE" and path.startswith("/v2/orders"):
            (row,) = [r for r in self.rows if path.endswith(r["id"])]
            row["status"] = "canceled"
            return _Json({}, 204)
        sent = kwargs.get("json") or {"side": "sell", "client_order_id": "closed", **params}
        limit = D(sent["limit_price"]) if "limit_price" in sent else None
        buys = self._open("buy")
        if sent["side"] == "sell" and any(
            limit is None or limit <= D(b["limit_price"]) for b in buys
        ):
            return _Json({}, 403)
        row = self._add(sent["client_order_id"], sent["side"], D(sent["qty"]), limit)
        if self.silent:
            raise requests.exceptions.ReadTimeout
        return _Json(row)


class _Alpaca(AlpacaExchangeAdapter):
    """With the clock and the price that ``_Run`` sets on its venue."""

    now = 0.0
    price = D(100)


@pytest.mark.parametrize(
    ("exit_kind", "customer_buys_at"),
    [(_Exit.STOP_LIMIT, None), (_Exit.STOP, 90), (_Exit.ENGINE, 90), (_Exit.CLOSE, 90)],
    ids=_name,
)
def test_no_plain_sell_goes_out_beside_an_unproven_order_of_ours_while_alpaca_may_short(
    exit_kind: _Exit, customer_buys_at: int | None, later: Callable[[float], None]
) -> None:
    """Two sells could then open a short. The owner hears of it once; when the order is proven the
    exit goes out."""
    account = _AlpacaAccount(customer_buys_at)
    clock = SimpleNamespace(monotonic=time.monotonic, sleep=lambda _seconds: None)
    alpaca = _Alpaca(
        account=AlpacaOwnerAccount(AlpacaEnv.PAPER, "t", "n", (_INST,), ()),
        http_client=account,
        clock=clock,
    )
    run = _Run(cast(Any, alpaca), _Strategy(exit_kind))
    run.bars(100)
    account.silent = True
    run.bars(100, 100)
    assert (account.held, account.rows[-1]["limit_price"]) == (2, "110")

    account.price = D(94)
    told: set[datetime | None] = set()
    run.bars(94)
    for _ in range(5):
        (report,) = run.engine.protective_exits_not_submitted
        told |= {report.refused_since} if report.unprotected else set()
        later(5)
        run.quote(94)
    assert (account.exits, account.held, len(told)) == (0, 2, 1)

    account.silent = False
    later(5)
    run.quote(94)
    run.bars(94)

    assert (account.exits, account.held, account.lowest) == (1, 0, 0)
    assert (run.book, run.engine.protective_exits_not_submitted) == (0, ())
