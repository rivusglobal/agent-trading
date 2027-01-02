"""A live exit goes on after everything that can end, block or hide its order, and it leaves the
other instruments their share of the exchange's request limit."""

from __future__ import annotations

import contextlib
import itertools
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from rivus.adapters.alpaca import live_wiring
from rivus.adapters.alpaca.trading.exchange import AlpacaOwnerAccount
from rivus.adapters.alpaca.types import AlpacaEnv
from rivus.adapters.local.state_manager import StateManager
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.portfolio import Trade
from rivus.core.contracts.signal import Signal, SignalType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.contracts.venue.descriptor import VenueDescriptorRegistry
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.trading.engine.attachments import EngineAttachments
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import FillResult
from rivus.core.trading.engine.execution.live_adapter import (
    LiveAdapter,
    LiveAdapterPacing,
    LiveAdapterPolicy,
)
from rivus.core.trading.engine.orders.admission import AllAdmissionGates
from rivus.core.trading.engine.orders.open_exits import OpenExits
from rivus.core.trading.engine.orders.stop_quote import StopQuote
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.orders.types import MarketFillRequest, SettledOrder
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.live.execution_engine import (
    ExecutionEngine,
    OrderStateUnknownError,
    OrderStatusUpdate,
    OrderSubmission,
    RecoveredVenueOrder,
    VenuePosition,
)
from rivus.core.trading.live.state_records import InFlightOrder
from rivus.core.trading.realtime.runtime_components import (
    LiveVenueSettings,
    RealtimeRuntimeComponents,
)
from tests.v3.engine.test_exits_before_waiting_limits import (
    _INST,
    _LIMIT,
    _MARKET,
    _STOP,
    _T0,
    _Alpaca,
    _AlpacaAccount,
    _bar,
    _Cancel,
    _Exit,
    _holding,
    _Json,
    _Kind,
    _limit,
    _Lists,
    _Run,
    _stop,
    _Strategy,
    _Venue,
)

D = Decimal


@pytest.fixture(autouse=True)
def _in_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The execution engine sends nothing outside prod; a hanging venue is not waited for."""
    monkeypatch.setenv("RIVUS_ENV", "prod")
    monkeypatch.setattr(LiveAdapter, "_END_ORDERS_WAIT_SECONDS", 0.05)


@pytest.fixture
def venues() -> Iterator[list[_Venue]]:
    made: list[_Venue] = []
    yield made
    for venue in made:
        venue.recover()


@pytest.fixture
def later(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """Moves the wall clock forward."""
    real, moved = time.monotonic, [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: real() + moved[0])

    def move(seconds: float) -> None:
        moved[0] += seconds

    return move


class _SellsAtMarketBesideItsStop(_Strategy):
    """Buys two, then keeps a stop-limit at 95 and 97, and decides once to hold only ``keeps``."""

    cap = D(97)

    def __init__(self, keeps: int, sells_in_step: int) -> None:
        super().__init__(_Exit.STOP_LIMIT)
        self._keeps, self._sells_in_step = D(keeps), sells_in_step

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        signals = [s for s in super().generate_signals(context) if s.order_type is not _LIMIT]
        if self._step != self._sells_in_step:
            return signals
        (stop,) = signals
        return [
            replace(stop, order_type=_MARKET, value=self._keeps, stop_price=None, limit_price=None),
            stop,
        ]


@pytest.mark.parametrize("keeps", [0, 1])
@pytest.mark.parametrize("kind", _Kind)
def test_a_waiting_stop_limit_goes_back_for_what_a_market_sale_left_and_nothing_is_sold_twice(
    kind: _Kind, keeps: int, venues: list[_Venue]
) -> None:
    """The market sale ends the stop-limit first. In the same bar the stop-limit is back."""
    venue = _Venue(kind)
    venues.append(venue)
    run = _Run(venue, _SellsAtMarketBesideItsStop(keeps, sells_in_step=4))

    run.bars(100, 100, 100, 94, 94)

    waiting = [(o.quantity, o.limit_price) for o in venue.open_orders()]
    assert waiting == [(D(1), D(97))] * keeps
    assert run.book == venue.total[_INST] == keeps
    assert any(o.limit_price == 97 for o in venue.orders.values()), "the stop-limit went out first"
    run.bars(98)
    assert run.book == venue.total[_INST] == venue.lowest == 0


class _BuysWithItsStop(_Strategy):
    """Sends its stop once, together with the buy."""

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        signals = super().generate_signals(context)
        if self._step != 1:
            return []
        (buy,) = signals
        return [buy, replace(buy, value=D(0), order_type=_STOP, stop_price=D(95))]


def test_a_stop_sent_with_its_buy_sells_once_the_buy_is_filled(venues: list[_Venue]) -> None:
    """Its price is already reached while nothing is held yet."""
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    run = _Run(venue, _BuysWithItsStop(_Exit.STOP))

    run.bars(100, 94, 94, 94)

    assert run.book == venue.total[_INST] == venue.lowest == 0
    assert sorted(order.side for order in venue.orders.values()) == ["buy", "sell"]


@pytest.mark.parametrize("noticed_by", ["bar", "price"])
@pytest.mark.parametrize("status", [OrderStatus.CANCELLED, OrderStatus.EXPIRED])
def test_a_waiting_stop_limit_that_ended_outside_the_bot_is_sent_again(
    status: OrderStatus, noticed_by: str, venues: list[_Venue], later: Callable[[float], None]
) -> None:
    class _Ends(_Venue):
        def get_order_status(self, order_id: str) -> OrderStatusUpdate:
            update = super().get_order_status(order_id)
            return replace(update, status=status) if order_id in self.gone else update

    venue = _Ends(_Kind.REDUCE_ONLY)
    venues.append(venue)
    strategy = _Strategy(_Exit.STOP_LIMIT)
    strategy.cap = D(97)
    run = _Run(venue, strategy)
    run.bars(100, 100, 100, 100, 94)
    (first,) = venue.open_orders()
    assert first.limit_price == 97

    venue.gone.add(first.order_id)
    run.bars(94)
    later(5)
    run.bars(94) if noticed_by == "bar" else run.quote(94)

    (second,) = venue.open_orders()
    assert second.order_id != first.order_id
    assert (second.side, second.quantity, second.limit_price) == ("sell", 2, 97)
    run.bars(98)
    assert run.book == venue.total[_INST] == venue.lowest == 0


def test_a_waiting_stop_limit_that_sold_a_part_before_it_ended_outside_sells_only_the_rest(
    venues: list[_Venue], later: Callable[[float], None]
) -> None:
    """The exchange shows the cancel before the part sale."""

    class _ShowsFillsLate(_Venue):
        late = True

        def get_fills(self, order_id: str) -> list[Fill]:
            fills = super().get_fills(order_id)
            return [] if self.late and order_id in self.gone else fills

    venue = _ShowsFillsLate(_Kind.ONE_SIDE, customer=3)
    venues.append(venue)
    strategy = _Strategy(_Exit.STOP_LIMIT)
    strategy.cap = D(97)
    run = _Run(venue, strategy)
    run.bars(100, 100, 100, 100, 94)
    (first,) = venue.open_orders()

    venue.fill(first, D(1))
    venue.gone.add(first.order_id)
    run.bars(94)
    venue.late = False
    for price in (94, 94, 98, 98):
        later(5)
        run.bars(price)

    assert (run.book, venue.total[_INST], venue.lowest) == (0, 3, 3)


def test_a_moving_limit_whose_cancel_is_only_accepted_never_stands_twice(
    venues: list[_Venue],
) -> None:
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    run = _Run(venue, _Strategy(_Exit.STOP, moves=True))
    run.bars(100, 100, 100)
    venue.trouble = _Cancel.PENDING

    for _ in range(5):
        run.bars(100)
        assert len(venue.open_orders()) == 1

    stuck = venue.open_orders()
    venue.trouble = _Cancel.WORKS
    run.bars(100)
    (moved,) = venue.open_orders()
    assert moved not in stuck
    assert run.adapter.halt is None


def test_the_timer_also_settles_an_order_that_is_no_exit(
    venues: list[_Venue],
) -> None:
    """Without it a lost take-profit answer would block new entries until the next bar."""

    class _Silent(_Lists):
        def get_order_by_client_id(
            self, instrument_id: str, client_order_id: str
        ) -> RecoveredVenueOrder | None:
            if self.loses_limits:
                raise TimeoutError
            return super().get_order_by_client_id(instrument_id, client_order_id)

    lock = threading.Lock()
    venue = _Silent(_Kind.REDUCE_ONLY, lock)
    venues.append(venue)
    run = _Run(venue, _Strategy(_Exit.STOP))
    components = cast(Any, SimpleNamespace(_live_adapter=lambda: run.adapter))

    def waits() -> bool:
        return RealtimeRuntimeComponents.awaits_venue(components, run.engine)

    run.bars(100)
    assert not waits()
    venue.loses_limits = True
    run.bars(100)
    venue.loses_limits = False
    assert (waits(), run.engine.exit_open) == (True, False)

    for _ in range(3):
        venue.now += 200
        run.check(lock)

    assert not waits()
    assert not venue.asked_under_the_lock


def test_an_order_nobody_can_cancel_is_asked_about_less_and_less(
    venues: list[_Venue], later: Callable[[float], None]
) -> None:
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    run = _Run(venue, _Strategy(_Exit.STOP, moves=True))
    run.bars(100, 100, 100)
    venue.trouble = _Cancel.REFUSED
    run.bars(100)
    assert run.adapter.halt is not None
    asked = venue.cancels.total()

    for _ in range(36):
        later(5)
        run.check(contextlib.nullcontext())

    assert 3 <= venue.cancels.total() - asked <= 6, "in three minutes"


def test_one_exit_asks_twice_at_most_for_a_cancel_that_is_refused(venues: list[_Venue]) -> None:
    venue, adapter = _holding(_Kind.REDUCE_ONLY, venues)
    _limit(adapter, "take-profit", -10, 110, _INST)
    venue.trouble = _Cancel.REFUSED

    assert _stop(adapter, -10) == -10

    for thread in threading.enumerate():
        if thread.name == "live-end-order":
            thread.join(5)
    assert venue.cancels.total() == 2


def test_paper_never_waits_for_a_venue() -> None:
    components = cast(Any, SimpleNamespace(_live_adapter=lambda: None))
    engine = cast(Any, SimpleNamespace(exit_open=True))
    assert not RealtimeRuntimeComponents.awaits_venue(components, engine)


def test_an_exit_sells_what_our_own_uncancelled_limit_leaves_free(venues: list[_Venue]) -> None:
    """The exchange locks the units of an open sell and reports only the whole holding."""
    venue, adapter = _holding(_Kind.ONE_SIDE, venues)
    _limit(adapter, "take-profit", -4, 110, _INST)
    venue.trouble = _Cancel.REFUSED

    assert _stop(adapter, -10) == -6

    assert (venue.total[_INST], len(venue.open_orders())) == (4, 1)
    venue.trouble = _Cancel.WORKS
    adapter.settle_held_orders(lambda _instrument: D(4))
    assert _stop(adapter, -4, minute=2) == -4
    assert (venue.total[_INST], venue.lowest, venue.open_orders()) == (0, 0, [])


@pytest.mark.parametrize(("quantity", "price", "beside"), [(2, 80, False), (-2, 110, True)])
def test_only_our_own_unproven_sell_can_sell_the_units_of_an_exit(
    quantity: int, price: int, beside: bool, venues: list[_Venue]
) -> None:
    venue, adapter = _holding(_Kind.REDUCE_ONLY, venues)
    _limit(adapter, "limit", quantity, price, _INST)
    venue.trouble = _Cancel.REFUSED

    assert _stop(adapter, -10) == -10

    assert venue.tries[-1].beside_unproven == beside


def test_a_retried_exit_sells_only_what_the_take_profit_left(
    venues: list[_Venue], later: Callable[[float], None]
) -> None:
    venue = _Venue(_Kind.REDUCE_ONLY, customer=3)
    venues.append(venue)
    run = _Run(venue, _Strategy(_Exit.STOP))
    run.bars(100, 100, 100, 100)
    venue.trouble = _Cancel.HALF
    venue.refuses_exits = {_INST}
    run.bars(94)
    assert run.book == 1

    venue.refuses_exits = set()
    later(5)
    run.quote(94)

    assert venue.tries[-1].quantity == 1
    assert (run.book, venue.total[_INST], venue.lowest) == (0, 3, 3)


class _StopsOnly(_Strategy):
    def generate_signals(self, context: MarketContext) -> list[Signal]:
        return [s for s in super().generate_signals(context) if s.order_type is not _LIMIT]


_EXIT = StopFillRequest(_INST, "stop", D(-2), D(95), None)


def _refused(by: OrderDeclineReason) -> FillResult:
    return FillResult(filled=False, declined=by)


@pytest.mark.parametrize("held", [-2, 0])
def test_an_open_exit_ends_when_the_position_has_turned_or_is_gone(held: int) -> None:
    exits = OpenExits()
    exits.note(_EXIT, _refused(OrderDeclineReason.VENUE_REJECTED), _T0)
    later = _T0 + timedelta(minutes=1)
    request = exits.due(_INST, D(1), later, finished_bar=True)
    assert request is not None and request.quantity == -1, "never more than is held"

    assert exits.due(_INST, D(held), later, finished_bar=True) is None
    assert _INST not in exits


@pytest.mark.parametrize(
    ("declined", "kept"),
    [
        (OrderDeclineReason.VENUE_REJECTED, True),
        (OrderDeclineReason.ORDER_KIND_UNSUPPORTED, False),
        (OrderDeclineReason.BELOW_VENUE_MINIMUM, False),
        (OrderDeclineReason.ZERO_QUANTITY, False),
    ],
)
def test_an_exit_that_no_second_try_can_help_is_not_kept(
    declined: OrderDeclineReason, kept: bool
) -> None:
    exits = OpenExits()
    exits.note(_EXIT, _refused(declined), _T0)
    assert exits.any == kept


def test_an_exit_whose_order_traded_before_a_restart_owes_only_the_rest() -> None:
    exits = OpenExits()
    result = replace(_refused(OrderDeclineReason.STOP_NOT_FILLED), exit_left=D(-1))

    exits.note(_EXIT, result, _T0)

    request = exits.due(_INST, D(5), _T0 + timedelta(minutes=1), finished_bar=True)
    assert request is not None and request.quantity == -1


class _WorksItsCloseWithLimits(LiveAdapter):
    """What an execution policy does: its limits filled ``part`` of the close, and no market order
    went out."""

    part = D(0)

    def try_fill_market_order(
        self, request: MarketFillRequest, bar: Bar, timestamp: datetime
    ) -> FillResult:
        if not request.reduce_only:
            return super().try_fill_market_order(request, bar, timestamp)
        if not self.part:
            return FillResult(filled=False, remaining_quantity=request.quantity)
        sold = super().try_fill_market_order(replace(request, quantity=-self.part), bar, timestamp)
        return replace(sold, market_exit=False)


@pytest.mark.parametrize("part", [0, 1])
def test_a_close_that_a_policy_works_with_limits_never_goes_on_as_a_market_order(
    part: int, venues: list[_Venue], later: Callable[[float], None]
) -> None:
    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    adapter = _WorksItsCloseWithLimits(
        ExecutionEngine(venue),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(
            fill_timeout_seconds=0.0, sleeper=lambda _s: None, clock=lambda: venue.now
        ),
    )
    adapter.part = D(part)
    run = _Run(venue, _Strategy(_Exit.CLOSE, once=True), adapter=adapter)

    run.bars(100, 100, 100, 94, 94, 94)
    later(60)
    run.quote(94)

    assert not run.engine.exit_open
    assert (run.book, venue.total[_INST]) == (2 - part, 2 - part)


@pytest.mark.parametrize("exit_kind", [_Exit.STOP, _Exit.ENGINE])
def test_a_stop_that_the_approval_gate_does_not_take_is_not_tried_on_a_timer(
    exit_kind: _Exit, venues: list[_Venue]
) -> None:
    class _AsksTheOwner(LiveAdapter):
        def try_fill_stop_order(
            self, request: StopFillRequest, bar: Bar, timestamp: datetime
        ) -> FillResult:
            return _refused(OrderDeclineReason.ORDER_KIND_UNSUPPORTED)

    venue = _Venue(_Kind.REDUCE_ONLY)
    venues.append(venue)
    adapter = _AsksTheOwner(
        ExecutionEngine(venue),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(
            fill_timeout_seconds=0.0, sleeper=lambda _s: None, clock=lambda: venue.now
        ),
    )
    run = _Run(venue, _Strategy(exit_kind), adapter=adapter)

    run.bars(100, 100, 100, 94, 94)

    assert run.book == 2
    assert not run.engine.exit_open
    assert [r.instrument_id for r in run.engine.protective_exits_not_submitted] == [_INST]


class _BusyAccount(_AlpacaAccount):
    """Counts its requests. Refuses every sell, or takes it and never fills it."""

    def __init__(self, *, takes_sells: bool) -> None:
        super().__init__(None)
        self.takes_sells = takes_sells
        self.requests = 0

    def _add(
        self, client_id: str, side: str, quantity: Decimal, limit: Decimal | None
    ) -> dict[str, Any]:
        if side == "buy":
            return super()._add(client_id, side, quantity, limit)
        row = super()._add(client_id, side, quantity, limit or D(1_000))
        return row | {"type": "market", "limit_price": None} if limit is None else row

    def request(self, method, url, *args, **kwargs):
        self.requests += 1
        sells = (method, "/positions/" in url) == ("DELETE", True) or (
            method == "POST" and kwargs["json"]["side"] == "sell"
        )
        if sells and not self.takes_sells:
            return _Json({}, 403)
        return super().request(method, url, *args, **kwargs)


def _alpaca_settings(monkeypatch: pytest.MonkeyPatch) -> LiveVenueSettings:
    """What the bot really runs an Alpaca account with."""
    monkeypatch.setattr(RealtimeRuntimeComponents, "live", lambda **wired: wired["venue"])
    monkeypatch.setattr(live_wiring, "account_equity_gate", lambda *_args: AllAdmissionGates(()))
    config = SimpleNamespace(
        exchange="alpaca_paper",
        user_id="owner",
        instruments=[_INST],
        execution_account_id=None,
        fill_timeout_seconds=5.0,
    )
    return cast(
        LiveVenueSettings,
        live_wiring.alpaca_components(cast(Any, config), MagicMock(), None, MagicMock()),
    )


# Alpaca allows 200 a minute for the whole account. Five blocked exits still leave room in it.
_MOST_REQUESTS_A_MINUTE = 40


@pytest.mark.parametrize("takes_sells", [False, True], ids=["refused", "accepted, never fills"])
@pytest.mark.parametrize("exit_kind", [_Exit.STOP, _Exit.CLOSE])
def test_an_exit_that_does_not_get_through_leaves_the_request_limit_to_the_others(
    exit_kind: _Exit,
    takes_sells: bool,
    later: Callable[[float], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _alpaca_settings(monkeypatch)
    account = _BusyAccount(takes_sells=takes_sells)
    alpaca = _Alpaca(
        account=AlpacaOwnerAccount(AlpacaEnv.PAPER, "t", "n", (_INST,), ()),
        http_client=account,
        clock=SimpleNamespace(monotonic=lambda: time.monotonic(), sleep=later),
    )
    adapter = LiveAdapter(
        ExecutionEngine(cast(Any, alpaca)),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(
            sleeper=later,
            clock=lambda: time.monotonic(),
            fill_timeout_seconds=settings.fill_timeout_seconds,
            poll_interval_seconds=settings.order_poll_interval_seconds,
        ),
        policy=settings.policy,
    )
    run = _Run(cast(Any, alpaca), _StopsOnly(exit_kind), adapter=adapter)
    run.bars(100, 100, 100)
    account.price = D(94)

    counts: list[int] = []
    for _ in range(3):
        before, started = account.requests, time.monotonic()
        run.bars(94)
        checked = started
        while time.monotonic() - started < 60:
            run.quote(94)
            if time.monotonic() - checked >= 5:
                checked = time.monotonic()
                run.check(contextlib.nullcontext())
            later(1)
        counts.append(account.requests - before)

    assert run.engine.exit_open and account.held == 2
    assert max(counts) <= _MOST_REQUESTS_A_MINUTE


class _Remembers(_Lists):
    """Knows every order it ever took by our id, and refuses an id it has seen, as OKX does."""

    def __init__(self, kind: _Kind = _Kind.REDUCE_ONLY) -> None:
        super().__init__(kind, threading.Lock())
        self.parks_exits = False
        self.sells_before_the_cancel = 0

    def _cancel(self, order_id: str, trouble: _Cancel) -> bool:
        if self.sells_before_the_cancel:
            self.ends(self.orders[order_id], filled=self.sells_before_the_cancel)
        return super()._cancel(order_id, trouble)

    def _submit(self, order: Order) -> OrderSubmission:
        if order.order_id in self.orders:
            raise OrderStateUnknownError("duplicate id")
        if self.parks_exits and self._exits(order):
            self.tries.append(order)
            self.orders[order.order_id] = replace(order, limit_price=D(1_000))
            return OrderSubmission(order.order_id, True, exchange_order_id=order.order_id)
        return super()._submit(order)

    def get_order_status(self, order_id: str) -> OrderStatusUpdate:
        update = super().get_order_status(order_id)
        part = update.status is OrderStatus.FILLED and update.filled_quantity < self._size(order_id)
        return replace(update, status=OrderStatus.PARTIALLY_FILLED) if part else update

    def ends(self, order: Order, *, filled: int) -> None:
        self.fills.pop(order.order_id, None)
        if filled:
            self.fill(order, D(filled))
        self.gone.add(order.order_id)

    @property
    def sold(self) -> list[Decimal]:
        return [f.quantity for i, f in self.fills.items() if self.orders[i].side == "sell"]


class _Process(_Run):
    """The live engine with its files. ``restart`` is a new process that reads them."""

    def __init__(self, venue: _Remembers, strategy: StrategyBase, folder: Path) -> None:
        self._folder, self._strategy, self.remembering = folder, strategy, venue
        super().__init__(venue, strategy)
        self._start(())

    def _start(self, held: Iterable[Trade], *, trade_log: Iterable[Trade] = ()) -> None:
        venue = self.remembering
        self.state = StateManager(self._folder)
        self.adapter = LiveAdapter(
            ExecutionEngine(venue),
            state_manager=self.state,
            order_admission=AllAdmissionGates(()),
            pacing=LiveAdapterPacing(
                fill_timeout_seconds=0.0, sleeper=lambda _s: None, clock=lambda: venue.now
            ),
        )
        self.engine = TradingEngine(
            strategy=self._strategy,
            execution_adapter=self.adapter,
            config=EngineConfig(
                initial_capital=D(10_000),
                primary_frequency="1m",
                frequencies=["1m"],
                limit_order_ttl_bars=4,
            ),
            attachments=EngineAttachments(state_persistence=self.state),
        )
        saved = self.state.recover_pending_orders()
        if saved is not None:
            self.engine._exchange.restore(saved)
        for trade in trade_log:
            self.engine._tracker.apply_trade(trade)
        self.engine._trades.extend(trade_log)
        self.adapter.reconcile_at_startup(self.engine)
        for trade in held:
            self.engine._tracker.apply_trade(trade)

    def restart(self) -> None:
        """The book starts with the exchange's position."""
        _, trades = self.state.recover()
        self.state.close()
        held = self.venue.total[_INST]
        book = sum((trade.quantity for trade in trades), D(0))
        delta = held - book
        adjust = [Trade("held", _INST, _T0, delta, D(100))] if delta else ()
        self._start(adjust, trade_log=trades)

    def restart_from_saved_trades(self) -> None:
        _, trades = self.state.recover()
        self.state.close()
        self._start((), trade_log=trades)

    def bars(self, *prices: int, newest: bool = True) -> None:
        for price in prices:
            super().bars(price, newest=newest)
            self.venue.now += 200
            self.adapter.reconcile(contextlib.nullcontext())


class _Once(_Strategy):
    """Buys ``buys`` and says once, in step ``leaves_in``, that ``keeps`` stay."""

    def __init__(self, exit_kind: _Exit, buys: int = 2, keeps: int = 0) -> None:
        super().__init__(exit_kind)
        self._buys, self._keeps = D(buys), D(keeps)

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        signals = super().generate_signals(context)
        if self._step == 1:
            return [replace(signals[0], value=self._buys)]
        if self._step != 3 or not signals:
            return []
        leaves = replace(signals[-1], value=self._keeps)
        if self._exit is _Exit.CLOSE:
            return [replace(leaves, order_type=_MARKET, limit_price=None)]
        return [leaves]


@pytest.mark.parametrize("ended", ["refused", "accepted, not filled and cancelled"])
def test_a_stop_sent_once_that_sold_nothing_sells_on_the_next_bar_after_a_restart(
    ended: str, venues: list[_Venue], tmp_path: Path
) -> None:
    venue = _Remembers()
    venues.append(venue)
    run = _Process(venue, _Once(_Exit.STOP), tmp_path)
    run.bars(100, 100, 100)
    venue.refuses_exits = {_INST} if ended == "refused" else set()
    venue.parks_exits = ended != "refused"
    run.bars(94)
    assert (len(venue.tries), run.book) == (1, 2)
    venue.refuses_exits, venue.parks_exits = set(), False

    run.restart()
    run.bars(94)

    assert (run.book, venue.total[_INST], venue.sold) == (0, 0, [2])


_Restart = Callable[[_Process], None]


class _Died(BaseException):
    """The process is gone."""


@pytest.fixture(params=["exchange", "saved trades"])
def restart(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> _Restart:
    """A new process whose book starts with the exchange's position, as on OKX, or with the saved
    trades, as on Coinbase, whose coins can be the customer's."""
    if request.param == "saved trades":
        return _Process.restart_from_saved_trades
    monkeypatch.setattr(VenueDescriptorRegistry, "shared_coin_prefixes", lambda _: frozenset())
    return _Process.restart


@pytest.mark.parametrize("arrived", ["no", "filled nothing", "filled half", "filled"])
def test_a_stop_whose_answer_was_lost_waits_for_it_after_a_restart_and_then_sells_the_rest(
    arrived: str, venues: list[_Venue], tmp_path: Path, restart: _Restart
) -> None:
    venue = _Remembers()
    venues.append(venue)
    run = _Process(venue, _Once(_Exit.STOP), tmp_path)
    run.bars(100, 100, 100)
    venue.loses_exits, venue.lands = True, arrived != "no"
    run.bars(94)
    (sent,) = venue.tries
    venue.loses_exits = False
    if arrived.startswith("filled "):
        venue.total[_INST] = D(2)
        venue.ends(sent, filled=1 if arrived == "filled half" else 0)

    restart(run)
    if arrived == "no":
        run.bars(94)
        assert len(venue.tries) == 1, "the exchange does not know it yet"
        assert [r.instrument_id for r in run.engine.protective_exits_not_submitted] == [_INST]
    run.bars(*[94] * 8)

    assert (run.book, venue.total[_INST], sum(venue.sold)) == (0, 0, 2)
    assert venue.lowest == 0


@pytest.mark.parametrize("ends", ["before the restart", "after it"])
@pytest.mark.parametrize(
    ("exit_kind", "restart"),
    [(_Exit.STOP, "exchange"), (_Exit.STOP, "saved trades"), (_Exit.CLOSE, "exchange")],
    indirect=["restart"],
)
def test_an_exit_for_a_part_that_sold_some_before_a_restart_sells_only_its_rest(
    exit_kind: _Exit, ends: str, venues: list[_Venue], tmp_path: Path, restart: _Restart
) -> None:
    venue = _Remembers()
    venues.append(venue)
    run = _Process(venue, _Once(exit_kind, buys=10, keeps=5), tmp_path)
    run.bars(100, 100)
    venue.loses_exits = True
    run.bars(*[100, 94][: 1 if exit_kind is _Exit.CLOSE else 2])
    (sent,) = venue.tries
    venue.loses_exits = False
    venue.total[_INST] = D(10)
    venue.ends(sent, filled=2)
    if ends == "after it":
        venue.gone.clear()

    restart(run)
    run.bars(*[94] * 6)

    assert (run.book, venue.total[_INST], venue.sold) == (5, 5, [2, 3])


@pytest.mark.parametrize("part", [2, 5], ids=["part", "whole"])
def test_a_stop_goes_on_with_its_rest_when_only_the_trade_was_saved_before_a_crash(
    venues: list[_Venue], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, part: int
) -> None:
    """The saved queue still waits for the answer that the saved trades already have."""
    venue = _Remembers()
    venues.append(venue)
    run = _Process(venue, _Once(_Exit.STOP, buys=10, keeps=5), tmp_path)
    run.bars(100, 100, 100)
    venue.loses_exits = True
    run.bars(94)
    venue.loses_exits = False
    venue.total[_INST] = D(10)
    venue.ends(venue.tries[0], filled=part)
    save = run.state.save_trade

    def die_after_the_save(trade: Trade) -> None:
        save(trade)
        raise _Died

    monkeypatch.setattr(run.state, "save_trade", die_after_the_save)
    monkeypatch.setattr(run.state, "save_pending_orders_snapshot", lambda _: None)
    with pytest.raises(_Died):
        run.bars(94)

    run.restart_from_saved_trades()
    assert (run.book, venue.sold) == (10 - part, [part])
    run.bars(*[94] * 3)

    assert (run.book, venue.total[_INST], sum(venue.sold)) == (5, 5, 5)
    assert not run.engine.pending_orders


@pytest.mark.parametrize("restarts", [0, 1, 2])
@pytest.mark.parametrize("keeps", [5, 0])
def test_a_close_whose_lost_answer_was_a_part_sale_sells_exactly_its_rest(
    keeps: int, restarts: int, venues: list[_Venue], tmp_path: Path, restart: _Restart
) -> None:
    """Whichever the book starts from: from the saved trades it lacks the part sale at first."""
    venue = _Remembers()
    venues.append(venue)
    run = _Process(venue, _Once(_Exit.CLOSE, buys=10, keeps=keeps), tmp_path)
    run.bars(100, 100)
    venue.loses_exits = True
    run.bars(94)
    (sent,) = venue.tries
    (close,) = run.engine._exchange.open_orders()
    venue.loses_exits = False
    venue.total[_INST] = D(10)
    venue.ends(sent, filled=2)
    if restarts:
        restart(run)
    if restarts == 2:
        venue.refuses_exits = {_INST}
        run.bars(94)
        assert run.book == 8
        venue.refuses_exits = set()
        restart(run)

    run.bars(*[94] * 6)

    assert (run.book, venue.total[_INST], venue.sold) == (keeps, keeps, [2, 8 - keeps])
    assert not run.engine._exchange.open_orders()
    assert not run.adapter.has_tracked_order(close.order_id)


@pytest.mark.parametrize("keeps", [5, 0])
def test_a_close_that_sold_everything_before_a_restart_leaves_no_order(
    keeps: int, venues: list[_Venue], tmp_path: Path, restart: _Restart
) -> None:
    venue = _Remembers()
    venues.append(venue)
    run = _Process(venue, _Once(_Exit.CLOSE, buys=10, keeps=keeps), tmp_path)
    run.bars(100, 100)
    venue.loses_exits = True
    run.bars(94)
    (sent,) = venue.tries
    venue.loses_exits = False
    venue.total[_INST] = D(10)
    venue.ends(sent, filled=10 - keeps)
    restart(run)

    run.engine._record_late_fills(run.engine._exchange.settle_held())
    assert not run.engine._exchange.open_orders()
    run.bars(94, 94)
    assert (run.book, venue.total[_INST], venue.sold) == (keeps, keeps, [10 - keeps])


@pytest.mark.parametrize(
    "crash",
    list(
        itertools.product(
            (_Exit.CLOSE, _Exit.STOP), ("before the restart", "after it"), (False, True), (1, 4)
        )
    ),
    ids=lambda crash: (
        f"{crash[0]}, ended {crash[1]}, queue {'saved' if crash[2] else 'lost'}, "
        f"{'part' if crash[3] == 1 else 'whole rest'}"
    ),
)
def test_an_exit_whose_fills_are_only_partly_saved_sells_exactly_its_rest(
    crash: tuple[_Exit, str, bool, int],
    venues: list[_Venue],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restart: _Restart,
) -> None:
    """The exchange lists a second fill only after the bot booked the first one and died."""
    exit_kind, ends, queue_saved, second = crash
    venue = _Remembers()
    venues.append(venue)
    run = _Process(venue, _Once(exit_kind, buys=10, keeps=5), tmp_path)
    run.bars(100, 100)
    venue.loses_exits = True
    run.bars(*[100, 94][: 1 if exit_kind is _Exit.CLOSE else 2])
    venue.loses_exits = False
    venue.total[_INST] = D(10)
    (sent,) = venue.tries
    venue.ends(sent, filled=1)
    save = run.state.save_trade

    def die_after_the_save(trade: Trade) -> None:
        save(trade)
        raise _Died

    monkeypatch.setattr(run.state, "save_trade", die_after_the_save)
    if not queue_saved:
        monkeypatch.setattr(run.state, "save_pending_orders_snapshot", lambda _: None)
    with pytest.raises(_Died):
        run.bars(94)
    first = venue.fills[sent.order_id]
    later = replace(
        first,
        fill_id="second",
        quantity=D(second),
        timestamp=first.timestamp + timedelta(seconds=1),
    )
    filled = 1 + second
    venue.total[_INST] = D(10)
    venue.ends(sent, filled=filled)
    own_fills = venue.get_fills
    monkeypatch.setattr(
        venue, "get_fills", lambda i: [first, later] if i == sent.order_id else own_fills(i)
    )
    if ends == "after it":
        venue.gone.clear()

    restart(run)
    run.bars(*[94] * 6)

    sold = [filled] if filled == 5 else [filled, 5 - filled]
    assert (run.book, venue.total[_INST], venue.sold) == (5, 5, sold)
    assert not run.engine.pending_orders


def test_same_timestamp_fills_returned_newest_first_are_booked_once(
    venues: list[_Venue], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later read listing the same two fills newest first must not book the second fill again."""
    venue = _Remembers()
    venues.append(venue)
    run = _Process(venue, _Once(_Exit.CLOSE, buys=10, keeps=5), tmp_path)
    run.bars(100, 100)
    venue.loses_exits = True
    run.bars(94)
    venue.loses_exits = False
    venue.total[_INST] = D(10)
    (sent,) = venue.tries
    venue.ends(sent, filled=3)
    base = venue.fills[sent.order_id]
    first = replace(base, fill_id="fill-1", quantity=D(1))
    second = replace(base, fill_id="fill-2", quantity=D(2))
    newest_first = False
    own_fills = venue.get_fills

    def listed(order_id: str) -> list[Fill]:
        if order_id != sent.order_id:
            return own_fills(order_id)
        return [second, first] if newest_first else [first, second]

    monkeypatch.setattr(venue, "get_fills", listed)
    save = run.state.save_trade

    def die_after_the_save(trade: Trade) -> None:
        save(trade)
        raise _Died

    monkeypatch.setattr(run.state, "save_trade", die_after_the_save)
    with pytest.raises(_Died):
        run.bars(94)

    newest_first = True
    run.restart_from_saved_trades()
    run.bars(*[94] * 4)

    sold = [trade for trade in run.engine.trades if trade.quantity < 0]
    assert (run.book, venue.total[_INST], sum(venue.sold)) == (5, 5, 5)
    assert [trade.trade_id for trade in sold].count("fill-1") == 1
    assert "fill-2" not in {trade.trade_id for trade in sold}
    assert not run.engine.pending_orders


def test_a_whole_close_keeps_its_rest_when_another_fill_settles_with_it(
    venues: list[_Venue], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A take-profit fill in the same settle as the close's part fill must not drop the rest."""
    venue = _Remembers()
    venues.append(venue)
    run = _Process(venue, _Once(_Exit.CLOSE, buys=10, keeps=0), tmp_path)
    run.bars(100, 100)
    venue.loses_exits = True
    run.bars(94)
    (sent,) = venue.tries
    venue.loses_exits = False
    venue.total[_INST] = D(10)
    venue.ends(sent, filled=2)
    run.restart_from_saved_trades()
    settle = run.adapter.settle_held_orders
    injected = False

    def both(position_of: Callable[[str], Decimal]) -> list[SettledOrder]:
        nonlocal injected
        settled = settle(position_of)
        if settled and not injected:
            injected = True
            venue.total[_INST] -= D(3)
            limit = Trade("lim-1", _INST, _T0, D(-3), D(110), fill_type="limit")
            return [SettledOrder("limit-tp", _INST, limit), *settled]
        return settled

    monkeypatch.setattr(run.adapter, "settle_held_orders", both)
    run.bars(94, 94, 94)

    assert (run.book, venue.total[_INST], venue.sold) == (0, 0, [2, 5])
    assert not run.engine._exchange.open_orders()


def test_a_stop_whose_saved_queue_predates_the_trigger_sells_exactly_its_rest(
    venues: list[_Venue], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The saved stop still has no trigger, while the trade log already holds its first fill."""
    venue = _Remembers()
    venues.append(venue)
    run = _Process(venue, _Once(_Exit.STOP, buys=10, keeps=5), tmp_path)
    run.bars(100, 100, 100)
    venue.parks_exits = True
    venue.sells_before_the_cancel = 1
    save = run.state.save_trade

    def die_after_the_save(trade: Trade) -> None:
        save(trade)
        raise _Died

    monkeypatch.setattr(run.state, "save_trade", die_after_the_save)
    monkeypatch.setattr(run.state, "save_pending_orders_snapshot", lambda _: None)
    with pytest.raises(_Died):
        run.bars(94)
    venue.parks_exits = False
    venue.sells_before_the_cancel = 0
    (sent,) = venue.tries
    first = venue.fills[sent.order_id]
    second = replace(first, fill_id="second", timestamp=first.timestamp + timedelta(seconds=1))
    venue.total[_INST] = D(10)
    venue.ends(sent, filled=2)
    own_fills = venue.get_fills
    monkeypatch.setattr(
        venue, "get_fills", lambda i: [first, second] if i == sent.order_id else own_fills(i)
    )

    run.restart_from_saved_trades()
    run.bars(*[94] * 6)

    assert (run.book, venue.total[_INST], venue.sold) == (5, 5, [2, 3])
    assert not run.engine.pending_orders


class _Repeats(_Once):
    """Says on every bar how many stay."""

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        self._step = min(self._step, 2)
        return super().generate_signals(context)


@pytest.mark.parametrize("says", [_Once, _Repeats])
@pytest.mark.parametrize("restarts", [0, 1])
@pytest.mark.parametrize("keeps", [5, 0])
def test_a_close_that_the_exchange_filled_in_part_goes_on_with_its_rest(
    keeps: int, restarts: int, says: type[_Once], venues: list[_Venue], tmp_path: Path
) -> None:
    venue = _Remembers()
    venues.append(venue)
    run = _Process(venue, says(_Exit.CLOSE, buys=10, keeps=keeps), tmp_path)
    run.bars(100, 100)
    venue.parks_exits, venue.sells_before_the_cancel = True, 2
    run.bars(94)
    assert run.book == 8
    venue.parks_exits, venue.sells_before_the_cancel = False, 0
    if restarts:
        run.restart_from_saved_trades()

    run.bars(*[94] * 4)

    assert (run.book, venue.total[_INST], sum(venue.sold)) == (keeps, keeps, 10 - keeps)
    assert not run.engine._exchange.open_orders()


def _part_sold(venue: _Remembers, keeps: int, folder: Path) -> _Process:
    """Holds 8 of 10 after a close to ``keeps`` sold 2, and the exchange refuses the rest."""
    run = _Process(venue, _Once(_Exit.CLOSE, buys=10, keeps=keeps), folder)
    run.bars(100, 100)
    venue.loses_exits = True
    run.bars(94)
    (sent,) = venue.tries
    venue.loses_exits = False
    venue.total[_INST] = D(10)
    venue.ends(sent, filled=2)
    run.restart_from_saved_trades()
    venue.refuses_exits = {_INST}
    run.bars(94)
    assert run.book == 8
    return run


@pytest.mark.parametrize(("keeps", "sold"), [(5, 1), (0, 8)], ids=["part", "whole position"])
def test_another_sale_withdraws_the_rest_of_a_close_that_it_makes_outdated(
    keeps: int, sold: int, venues: list[_Venue], tmp_path: Path
) -> None:
    venue = _Remembers()
    venues.append(venue)
    run = _part_sold(venue, keeps, tmp_path)
    assert [o.quantity for o in run.engine._exchange.open_orders()] == [keeps - 8]

    other = Trade("other", _INST, _T0, D(-sold), D(94), fill_type="limit")
    run.engine._record_late_fills([other])

    assert not run.engine._exchange.open_orders()


def test_the_rest_of_a_whole_close_sells_what_other_sales_leave(
    venues: list[_Venue], tmp_path: Path
) -> None:
    venue = _Remembers()
    venues.append(venue)
    run = _part_sold(venue, 0, tmp_path)
    run.restart_from_saved_trades()
    for number, size in enumerate((3, 2)):
        other = Trade(f"other-{number}", _INST, _T0, D(-size), D(94), fill_type="limit")
        run.engine._record_late_fills([other])
        venue.total[_INST] -= size
    venue.refuses_exits = set()

    run.bars(94, 94)

    assert (run.book, venue.total[_INST], venue.sold) == (0, 0, [2, 3])


def test_a_close_that_went_out_for_less_than_its_quantity_still_sells_all(
    venues: list[_Venue], tmp_path: Path, restart: _Restart
) -> None:
    """Its order was for the 6 units nothing else held, and filled."""
    venue = _Remembers()
    venues.append(venue)
    run = _Process(venue, _Once(_Exit.CLOSE, buys=10), tmp_path)
    run.bars(100, 100)
    venue.loses_exits = True
    run.bars(94)
    (sent,) = venue.tries
    saved = run.state.recover_inflight_orders()
    ((engine_id, record),) = saved.items()
    run.state.record_inflight_order(engine_id, replace(record, quantity=D(6)))
    venue.loses_exits = False
    venue.orders[sent.order_id] = replace(sent, quantity=D(6))
    venue.total[_INST] = D(10)
    venue.ends(sent, filled=6)

    restart(run)
    run.bars(94, 94)

    assert (run.book, venue.total[_INST], venue.sold) == (0, 0, [6, 4])


def test_a_rest_below_the_minimum_is_not_offered_for_ever(
    monkeypatch: pytest.MonkeyPatch, venues: list[_Venue], tmp_path: Path
) -> None:
    venue = _Remembers()
    venues.append(venue)
    run = _part_sold(venue, 5, tmp_path)
    monkeypatch.setattr(_Remembers, "unplaceable_below", lambda *_args: D(4))
    venue.refuses_exits = set()
    tries = len(venue.tries)

    run.bars(94, 94)

    assert (run.book, len(venue.tries)) == (8, tries)
    assert not run.engine._exchange.open_orders()


def test_what_a_whole_close_leaves_below_the_minimum_is_given_up(
    monkeypatch: pytest.MonkeyPatch, venues: list[_Venue], tmp_path: Path
) -> None:
    monkeypatch.setattr(_Remembers, "unplaceable_below", lambda *_args: D(4))
    venue = _Remembers()
    venues.append(venue)
    run = _Process(venue, _Once(_Exit.CLOSE, buys=10), tmp_path)
    run.bars(100, 100)
    venue.parks_exits, venue.sells_before_the_cancel = True, 7
    run.bars(94)
    venue.parks_exits, venue.sells_before_the_cancel = False, 0

    run.bars(94, 94, 94)

    assert (run.book, venue.total[_INST], venue.sold) == (3, 3, [7])
    assert not run.engine._exchange.open_orders()


@pytest.mark.parametrize("seen", [_Process.bars, _Process.quote])
@pytest.mark.parametrize("known", [False, True], ids=["found after the restart", "booked before"])
def test_the_rest_of_a_part_filled_stop_stays_protected_after_a_restart(
    known: bool, seen: Callable[[_Process, int], None], venues: list[_Venue], tmp_path: Path
) -> None:
    """The bot keeps the book itself, as on a spot exchange."""
    venue = _Remembers()
    venues.append(venue)
    run = _Process(venue, _Once(_Exit.STOP, buys=10), tmp_path)
    run.bars(100, 100, 100)
    if known:
        venue.parks_exits = True
        venue.sells_before_the_cancel = 4
    else:
        venue.loses_exits = True
    seen(run, 94)
    if not known:
        venue.total[_INST] = D(10)
        venue.ends(venue.tries[0], filled=4)
    venue.loses_exits = venue.parks_exits = False
    venue.sells_before_the_cancel = 0
    assert run.book == (6 if known else 10)

    run.restart_from_saved_trades()
    run.bars(94, 94, 94)

    assert (run.book, venue.total[_INST], venue.sold) == (0, 0, [4, 6])


_THREE = ["coinbase_spot:BTC-USD", "coinbase_spot:ETH-USD", "coinbase_spot:SOL-USD"]


class _HoldsThree(StrategyBase):
    """Buys two of each, then keeps a take-profit at 110 and a stop at 95 for each."""

    def __init__(self) -> None:
        self._entered: set[str] = set()

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        signals = []
        for name in _THREE:
            held = context.portfolio.get_position(name) is not None
            if not held and name in self._entered:
                continue
            buy = Signal(
                signal_id=f"{name} {context.timestamp.isoformat()}",
                strategy_id="s",
                instrument_id=name,
                timestamp=context.timestamp,
                confidence=1.0,
                signal_type=SignalType.TARGET_QUANTITY,
                value=D(0) if held else D(2),
                order_type=_MARKET,
            )
            sells = [
                replace(buy, order_type=_LIMIT, limit_price=D(110)),
                replace(buy, order_type=_STOP, stop_price=D(95)),
            ]
            if not held:
                self._entered.add(name)
            signals += sells if held else [buy]
        return signals


def test_three_take_profits_nobody_can_cancel_leave_requests_for_another_stop(
    venues: list[_Venue], later: Callable[[float], None]
) -> None:
    venue = _Venue(_Kind.LOCKS)
    venues.append(venue)
    venue.total = dict.fromkeys(_THREE, D(0))
    run = _Run(venue, _HoldsThree())

    def bars(price: int) -> None:
        venue.price = D(price)
        run.engine.process_step([_bar(venue.price, run.step, name) for name in _THREE])
        run.step += 1

    for _ in range(4):
        bars(100)
    venue.trouble = _Cancel.REFUSED

    counts = []
    for _ in range(3):
        before = venue.cancels.total() + venue.statuses.total()
        bars(94)
        for second in range(60):
            at = _T0 + timedelta(minutes=run.step, seconds=second)
            for name in _THREE:
                run.engine.trigger_stops_on_quote(
                    name, quote=StopQuote(venue.price, venue.price), timestamp=at
                )
            if second % 5 == 4:
                run.check(contextlib.nullcontext())
            later(1)
        counts.append(venue.cancels.total() + venue.statuses.total() - before)

    assert max(counts) <= 90, "questions about the three in one minute"
    venue.recover()
    bars(94)
    assert set(venue.total.values()) == {0}


class _RecoveryCrashError(RuntimeError):
    """Simulated crash injected at a state-persistence seam."""


class _CrashableRecoveryState(StateManager):
    """``StateManager`` that records persistence order and can crash before saving."""

    def __init__(self, storage_path: Path, *, crash_at: str | None = None) -> None:
        super().__init__(storage_path=storage_path)
        self.crash_at = crash_at
        self.events: list[str] = []

    def save_trade(self, trade: Trade) -> None:
        self.events.append("save_trade")
        super().save_trade(trade)

    def save_pending_orders_snapshot(self, snapshot: dict[str, object]) -> None:
        self.events.append("save_pending")
        if self.crash_at == "before_save_pending_after_trade" and "save_trade" in self.events:
            raise _RecoveryCrashError("died after save_trade before save_pending")
        if self.crash_at == "before_save_pending":
            raise _RecoveryCrashError("died before save_pending")
        super().save_pending_orders_snapshot(snapshot)

    def clear_inflight_order(self, engine_order_id: str) -> None:
        self.events.append("clear_inflight")
        super().clear_inflight_order(engine_order_id)


class _QuietAfterRestart(StrategyBase):
    """Emits nothing (or repeats a target) after a process restart."""

    def __init__(self, target: Decimal | None = None) -> None:
        self._target = target

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        if self._target is None:
            return []
        return [
            Signal(
                signal_id=f"target-{context.timestamp.isoformat()}",
                strategy_id="s",
                instrument_id=_INST,
                timestamp=context.timestamp,
                confidence=1.0,
                signal_type=SignalType.TARGET_QUANTITY,
                value=self._target,
                order_type=_MARKET,
            )
        ]


def _recovery_engine(
    venue: _Remembers,
    strategy: StrategyBase,
    state: StateManager,
) -> tuple[TradingEngine, LiveAdapter]:
    adapter = LiveAdapter(
        ExecutionEngine(venue),
        state_manager=state,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(
            fill_timeout_seconds=0.0,
            sleeper=lambda _: None,
            clock=lambda: venue.now,
        ),
    )
    engine = TradingEngine(
        strategy=strategy,
        execution_adapter=adapter,
        config=EngineConfig(
            initial_capital=D(100_000),
            primary_frequency="1m",
            frequencies=["1m"],
            limit_order_ttl_bars=4,
            fill_timeout_seconds=5.0,
        ),
        attachments=EngineAttachments(state_persistence=state),
    )
    _, trades = state.recover()
    for trade in trades:
        engine._tracker.apply_trade(trade)
    engine._trades.extend(trades)
    saved = state.recover_pending_orders()
    if saved is not None:
        engine._exchange.restore(saved)
    adapter.reconcile_at_startup(engine)
    return engine, adapter


@pytest.mark.parametrize("target", [None, D(5)], ids=["says_nothing", "repeats_target"])
def test_two_crash_recovery_retirement_saves_pending_before_clearing_inflight(
    target: Decimal | None, venues: list[_Venue], tmp_path: Path
) -> None:
    """Process 1 crashes after save_trade before save_pending on a close; Process 2 crashes before
    save_pending while retiring the IN_BOOK order; Process 3 must still see the in-flight record,
    persist the queue before clearing it, and never submit a duplicate close."""
    venue = _Remembers()
    venues.append(venue)
    state_dir = tmp_path / "state"

    state1 = _CrashableRecoveryState(state_dir)
    engine1, _ = _recovery_engine(venue, _Once(_Exit.CLOSE, buys=10, keeps=5), state1)
    for step, price in enumerate((100, 100)):
        venue.price = D(price)
        engine1.process_step([_bar(venue.price, step)])

    state1.events.clear()
    state1.crash_at = "before_save_pending_after_trade"
    venue.price = D(94)
    with pytest.raises(_RecoveryCrashError):
        engine1.process_step([_bar(venue.price, 2)])
    assert len(state1.recover_inflight_orders()) == 1
    state1.close()

    state2 = _CrashableRecoveryState(state_dir, crash_at="before_save_pending")
    engine2, _ = _recovery_engine(venue, _QuietAfterRestart(target), state2)
    with pytest.raises(_RecoveryCrashError):
        engine2.process_step([_bar(venue.price, 3)])
    assert len(state2.recover_inflight_orders()) == 1
    assert "clear_inflight" not in state2.events
    state2.close()

    state3 = _CrashableRecoveryState(state_dir)
    engine3, adapter3 = _recovery_engine(venue, _QuietAfterRestart(target), state3)
    engine3.process_step([_bar(venue.price, 3)])
    engine3.process_step([_bar(venue.price, 4)])

    pos = engine3.portfolio.positions.get(_INST)
    book = D(0) if pos is None else pos.quantity
    assert (book, venue.total[_INST], venue.sold) == (5, 5, [5])
    assert adapter3.halt is None
    assert not engine3._exchange.open_orders()
    assert state3.recover_inflight_orders() == {}
    assert state3.events.index("save_pending") < state3.events.index("clear_inflight")
    state3.close()


@pytest.mark.parametrize("via", ["bar", "quote"])
def test_two_crash_partial_stop_saves_shrunk_pending_before_clearing_inflight(
    via: str, venues: list[_Venue], tmp_path: Path
) -> None:
    """Process 1 crashes after save_trade before save_pending on a partial STOP; Process 2 crashes
    before save_pending while shrinking the IN_BOOK STOP via _continue_ended_exit; Process 3 must
    still see the in-flight record, persist the shrunk STOP before clearing it, never HALT on
    duplicate client id, and sell only the remaining units."""
    venue = _Remembers()
    venues.append(venue)
    state_dir = tmp_path / "state"

    state1 = _CrashableRecoveryState(state_dir)
    engine1, _ = _recovery_engine(venue, _Once(_Exit.STOP, buys=10, keeps=5), state1)
    for step, price in enumerate((100, 100, 100)):
        venue.price = D(price)
        engine1.process_step([_bar(venue.price, step)])
    assert len(engine1._exchange.open_orders()) == 1

    state1.events.clear()
    state1.crash_at = "before_save_pending_after_trade"
    venue.parks_exits = True
    venue.sells_before_the_cancel = 2
    venue.price = D(94)
    with pytest.raises(_RecoveryCrashError):
        engine1.process_step([_bar(venue.price, 3)])
    assert len(state1.recover_inflight_orders()) == 1
    assert venue.sold == [D(2)]
    state1.close()

    venue.parks_exits = False
    venue.sells_before_the_cancel = 0

    state2 = _CrashableRecoveryState(state_dir)
    engine2, _ = _recovery_engine(venue, _QuietAfterRestart(), state2)
    if via == "quote":
        engine2.book_exit_answers()
        assert len(state2.recover_inflight_orders()) == 1
    state2.events.clear()
    state2.crash_at = "before_save_pending"
    venue.price = D(94)
    with pytest.raises(_RecoveryCrashError):
        if via == "bar":
            engine2.process_step([_bar(venue.price, 4)])
        else:
            engine2.trigger_stops_on_quote(
                _INST,
                quote=StopQuote(venue.price, venue.price),
                timestamp=_T0 + timedelta(minutes=5),
            )
    assert len(state2.recover_inflight_orders()) == 1
    assert "clear_inflight" not in state2.events
    state2.close()

    state3 = _CrashableRecoveryState(state_dir)
    engine3, adapter3 = _recovery_engine(venue, _QuietAfterRestart(), state3)
    for step in (4, 5, 6):
        engine3.process_step([_bar(venue.price, step)])

    pos = engine3.portfolio.positions.get(_INST)
    book = D(0) if pos is None else pos.quantity
    assert (book, venue.total[_INST], venue.sold) == (5, 5, [2, 3])
    assert adapter3.halt is None
    assert not engine3._exchange.open_orders()
    assert state3.recover_inflight_orders() == {}
    assert state3.events.index("save_pending") < state3.events.index("clear_inflight")
    state3.close()


@pytest.mark.parametrize("trade_id", ["ex-1:100", "opaque-trade-1"], ids=["prefixed", "opaque"])
def test_recover_inflight_orders_does_not_double_count_saved_trades_in_restored_book(
    trade_id: str,
) -> None:
    """An already-saved trade in trades.wal whose in-flight record is still present must not be
    added to ``_restored_book`` a second time and strip ``position_before`` from another order."""
    seen: list[tuple[str, Decimal | None]] = []

    class _FakeExec:
        def position_quantum(self, _inst: str) -> Decimal:
            return D("0")

        def recover_sent_order(self, order: InFlightOrder) -> RecoveredVenueOrder:
            seen.append((order.client_order_id, order.position_before))
            if order.client_order_id == "cid-1":
                return RecoveredVenueOrder(
                    exchange_order_id="ex-1",
                    instrument_id=order.instrument_id,
                    side="buy",
                    quantity=D("100"),
                    limit_price=None,
                    status=OrderStatus.FILLED,
                    filled_quantity=D("100"),
                )
            raise OrderStateUnknownError("unanswered")

        def get_fills(self, client_order_id: str) -> list[Fill]:
            if client_order_id == "cid-1":
                return [Fill(trade_id, "cid-1", _INST, _T0, D("100"), D("0.5"))]
            return []

        def cancel_order(self, _cid: str) -> bool:
            return True

        def report_order_numbers(self, _callback: object) -> None:
            pass

    class _FakeState:
        def recover_inflight_orders(self) -> dict[str, InFlightOrder]:
            return {
                "eng-1": InFlightOrder(
                    "cid-1",
                    _INST,
                    "buy",
                    D("100"),
                    False,
                    exchange_order_id="ex-1",
                    position_before=D("0"),
                ),
                "eng-2": InFlightOrder(
                    "cid-2",
                    _INST,
                    "sell",
                    D("50"),
                    True,
                    exchange_order_id=None,
                    position_before=D("100"),
                ),
            }

        def recover_customer_orders(self) -> frozenset[str]:
            return frozenset()

        def clear_inflight_order(self, _cid: str) -> None:
            pass

        def name_inflight_order(self, _cid: str, _ex: str) -> None:
            pass

    adapter = LiveAdapter(
        cast(ExecutionEngine, _FakeExec()),
        cast(Any, _FakeState()),
        LiveAdapterPolicy(),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _s: None, clock=lambda: 0.0),
    )
    saved_trade = Trade(trade_id, _INST, _T0, D("100"), D("0.5"))
    engine = SimpleNamespace(
        pending_orders=(),
        restored_exit_instruments=frozenset(),
        trades=[saved_trade],
        _tracker=SimpleNamespace(get_position_quantity=lambda _inst: D("100")),
    )

    adapter.reconcile_at_startup(cast(Any, engine))

    assert adapter._restored_book[_INST] == D("100")
    assert seen == [("cid-1", None), ("cid-2", D("100"))]


def test_stop_limit_blocked_by_unproven_waiting_limit_stays_unresolved_in_open_exits(
    venues: list[_Venue],
) -> None:
    """When an unproven waiting limit holds all units, a triggered stop-limit must return
    ORDER_STATE_UNRESOLVED (not stop_triggered=True with declined=None) so OpenExits keeps it."""
    venue = _Venue(_Kind.LOCKS)
    venues.append(venue)
    run = _Run(venue, _Strategy(_Exit.STOP_LIMIT))
    run.bars(100, 100, 100, 100)
    venue.trouble = _Cancel.REFUSED
    venue.total[_INST] = D(0)
    venue.price = D(94)

    request = StopFillRequest(_INST, "stop-limit-1", D("-2"), D("95"), D("93"))
    result = run.adapter.try_fill_stop_order(request, _bar(D(94), run.step), _T0)
    oe = OpenExits()
    oe.note(request, result, _T0)

    assert result.filled is False
    assert result.declined is OrderDeclineReason.ORDER_STATE_UNRESOLVED
    assert result.stop_triggered is False
    assert _INST in oe
    kept = oe.get(_INST)
    assert kept is not None and kept.unclear is True
    venue.recover()


def test_submit_exit_retry_mints_fresh_client_order_id_and_counts_sent_after_accept() -> None:
    """Retrying a VENUE_REJECTED exit for unheld units must mint a fresh client_order_id and
    record ``_sent_this_step`` only after acceptance for the accepted quantity."""
    submitted: list[Order] = []
    polled: list[str] = []

    class _FakeExec:
        def unplaceable_below(self, _inst: str) -> Decimal:
            return D("1")

        def total_position(self, _inst: str) -> Decimal:
            return D("10")

        def get_positions(self) -> dict[str, VenuePosition]:
            return {_INST: VenuePosition(_INST, D("6"), D("100"), D("100"))}

        def submit_order(self, order: Order) -> OrderSubmission:
            submitted.append(order)
            if len(submitted) == 1:
                return OrderSubmission(
                    order_id=order.order_id,
                    success=False,
                    error_message="units on hold",
                    decline_reason=OrderDeclineReason.VENUE_REJECTED,
                )
            return OrderSubmission(
                order_id=order.order_id,
                success=True,
                exchange_order_id="ex-retry",
            )

        def get_fills(self, order_id: str) -> list[Fill]:
            polled.append(order_id)
            return [Fill("ex-retry:6", order_id, _INST, _T0, D("6"), D("100"))]

        def get_order_status(self, order_id: str) -> OrderStatusUpdate:
            return OrderStatusUpdate(order_id, "ex-retry", OrderStatus.FILLED, D("6"), D("100"))

        def record_admission_refusal(
            self,
            *,
            order_id: str | None,
            instrument_id: str,
            reason: OrderDeclineReason,
            reduce_only: bool,
            message: str | None = None,
        ) -> None:
            return None

    adapter = LiveAdapter(
        cast(ExecutionEngine, _FakeExec()),
        None,
        LiveAdapterPolicy(),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _s: None, clock=lambda: 0.0),
    )

    result = adapter.try_fill_stop_order(
        StopFillRequest(_INST, "stop-1", D("-10"), D("95"), None),
        _bar(D(94), 0),
        _T0,
    )

    assert result.filled is True
    assert len(submitted) == 2
    first, retry = submitted
    assert first.quantity == D("10") and retry.quantity == D("6")
    assert retry.order_id != first.order_id
    assert retry.client_order_id is not None and retry.client_order_id != first.client_order_id
    assert polled == [retry.order_id]
    assert adapter._sent_this_step["stop-1"] == D("6")

    too_small = adapter._submit_market_and_resolve(
        MarketFillRequest(_INST, "stop-small", D("-0.5"), reduce_only=True),
        mark_price=D("94"),
    )
    assert too_small.declined is OrderDeclineReason.BELOW_VENUE_MINIMUM
    assert "stop-small" not in adapter._sent_this_step
