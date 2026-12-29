"""A live stop is sent only after the market reached its price, never twice while its answer is
missing, and keeps to its limit."""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import StrEnum
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rivus.adapters.local.state_manager import StateManager
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.portfolio import Portfolio, Position, Trade
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.contracts.venue.live_execution_venue import EXCHANGE_ADAPTER
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.attachments import EngineAttachments
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.constant import PROTECTIVE_STOP_ORDER_ID_PREFIX
from rivus.core.trading.engine.execution.adapter import (
    FillResult,
    SimulatedAdapter,
    SimulatedFillSettings,
)
from rivus.core.trading.engine.execution.live_adapter import (
    LiveAdapter,
    LiveAdapterPacing,
    LiveAdapterPolicy,
)
from rivus.core.trading.engine.market.exchange_event import ExchangeEvent
from rivus.core.trading.engine.orders import open_exits
from rivus.core.trading.engine.orders.admission import AllAdmissionGates
from rivus.core.trading.engine.orders.stop_quote import StopQuote
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.orders.types import PartialRemainderPolicy, SubmitOrder
from rivus.core.trading.engine.risk.protective_exit import (
    EntryBar,
    ProtectiveExitEvaluator,
    ProtectiveExitParams,
)
from rivus.core.trading.engine.simulation_exchange import SimulationExchange
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.live.execution_engine import (
    ExecutionEngine,
    OrderStateUnknownError,
    OrderStatusUpdate,
    OrderSubmission,
    VenuePosition,
)

D = Decimal
_INST = "coinbase_spot:BTC-USD"
_OTHER = "coinbase_spot:ETH-USD"
_T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
_MARKET = SignalOrderType.MARKET
_LIMIT = SignalOrderType.LIMIT
_RESTS = LiveAdapterPolicy()
_CANCELS_AT_TIMEOUT = LiveAdapterPolicy(cancel_unfilled_limit_at_timeout=True)
_NO_TOKEN_HELD = "polymarket:BTC-DIRECTION"


@pytest.fixture(autouse=True)
def _submits_are_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The venue here is in memory; the execution engine refuses to submit outside prod."""
    monkeypatch.setenv("RIVUS_ENV", "prod")


class _Answer(StrEnum):
    FILLS = "fills"
    HALF = "fills half and cancels the rest"
    NOTHING = "accepts, fills nothing and confirms the cancel"
    REFUSED = "refuses"
    UNCLEAR = "the answer is lost"


class _Venue:
    """A venue with one price. A market order fills at it, a limit order once it is good enough,
    unless ``answer`` says otherwise."""

    execution_venue = EXCHANGE_ADAPTER

    def __init__(self, held: Decimal) -> None:
        self.price = D(100)
        self.held = held
        self.orders: dict[str, Order] = {}
        self.submitted: list[Order] = []
        self.fills: dict[str, Fill] = {}
        self.cancelled: set[str] = set()
        self.answer = _Answer.FILLS
        self.takes_limits = True

    def submit_order(self, order: Order) -> OrderSubmission:
        self.orders[order.order_id] = order
        self.cancelled.discard(order.order_id)
        self.submitted.append(order)
        if self.answer is _Answer.UNCLEAR:
            raise OrderStateUnknownError("the answer was lost")
        if self.answer is _Answer.REFUSED:
            self.cancelled.add(order.order_id)
            return OrderSubmission(
                order.order_id, success=False, decline_reason=OrderDeclineReason.VENUE_REJECTED
            )
        return OrderSubmission(order.order_id, success=True, exchange_order_id=order.order_id)

    def _match(self, order_id: str) -> None:
        order = self.orders[order_id]
        if self.answer is _Answer.NOTHING or order_id in self.fills | dict.fromkeys(self.cancelled):
            return
        buys = order.side == "buy"
        if order.limit_price is not None and (
            self.price > order.limit_price if buys else self.price < order.limit_price
        ):
            return
        quantity = order.quantity / (2 if self.answer is _Answer.HALF else 1)
        self.held += quantity if buys else -quantity
        self.fills[order_id] = Fill(
            order_id, order_id, order.instrument_id, _T0, quantity, self.price, D(0)
        )

    def cancel_order(self, order_id: str) -> bool:
        self.cancelled.add(order_id)
        return True

    def get_order_status(self, order_id: str) -> OrderStatusUpdate:
        fill = self.fills.get(order_id)
        status = OrderStatus.CANCELLED if order_id in self.cancelled else OrderStatus.OPEN
        return OrderStatusUpdate(
            order_id,
            order_id,
            status if fill is None or self.answer is _Answer.HALF else OrderStatus.FILLED,
            D(0) if fill is None else fill.quantity,
            None if fill is None else fill.price,
        )

    def get_fills(self, order_id: str) -> list[Fill]:
        self._match(order_id)
        return [self.fills[order_id]] if order_id in self.fills else []

    def get_positions(self) -> dict[str, VenuePosition]:
        return {_INST: VenuePosition(_INST, self.held, None, None)} if self.held else {}

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        return D(0)

    def position_quantum(self, instrument_id: str) -> Decimal:
        return D(0)

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        return D(0)

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        if not self.takes_limits:
            raise ValueError("no limit orders here")
        return ProposalTimeInForce.GTC

    @property
    def sent(self) -> list[tuple[SignalOrderType, str, Decimal, bool]]:
        return [(o.order_type, o.side, o.quantity, o.reduce_only) for o in self.submitted]

    @property
    def limits(self) -> list[Decimal | None]:
        return [o.limit_price for o in self.orders.values()]

    @property
    def working(self) -> set[str]:
        return set(self.orders) - set(self.fills) - self.cancelled


def _live(venue: _Venue, policy: LiveAdapterPolicy = _RESTS) -> LiveAdapter:
    ticks = iter(range(1_000_000))
    return LiveAdapter(
        ExecutionEngine(venue),
        policy=policy,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(
            fill_timeout_seconds=0.0, sleeper=lambda _s: None, clock=lambda: float(next(ticks))
        ),
    )


class _Desk:
    """The engine's order book in front of a live adapter (or ``simulated``), holding ``held``."""

    def __init__(
        self,
        held: int = 2,
        instrument: str = _INST,
        simulated: bool = False,
        policy: LiveAdapterPolicy = _RESTS,
    ) -> None:
        self.instrument = instrument
        self.side = 1 if held > 0 else -1
        self.held = D(held)
        # A binary market trades between 0 and 1.
        self.unit = D("0.005") if instrument == _NO_TOKEN_HELD else D(1)
        self.venue = _Venue(self.held)
        self.simulated = simulated
        self.policy = policy
        self.exchange = self._fresh()
        self.step = 0

    def _fresh(self) -> SimulationExchange:
        adapter = (
            SimulatedAdapter(SimulatedFillSettings())
            if self.simulated
            else _live(self.venue, self.policy)
        )
        exchange = SimulationExchange(
            default_limit_ttl=4,
            reject_overdrawing_fills=False,
            partial_remainder=PartialRemainderPolicy.DROP,
        )
        exchange.bind(lambda: adapter, self._portfolio)
        return exchange

    def _portfolio(self) -> Portfolio:
        held = Position(self.instrument, self.held, 100 * self.unit, 100 * self.unit)
        return Portfolio(_T0, D(100_000), {self.instrument: held} if self.held else {})

    def price(self, distance: float) -> Decimal:
        """100 units moved ``distance`` in the position's favour."""
        return (100 + self.side * D(str(distance))) * self.unit

    def stop(self, distance: float, limit: float | None = None, order_id: str = "stop") -> None:
        limit_price = None if limit is None else self.price(limit)
        self.exchange.submit(
            SubmitOrder(
                order_id=order_id,
                signal=Signal(
                    signal_id="stop",
                    strategy_id="s",
                    instrument_id=self.instrument,
                    timestamp=_T0,
                    confidence=1.0,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=D(0),
                    order_type=SignalOrderType.STOP,
                    stop_price=self.price(distance),
                    limit_price=limit_price,
                ),
                instrument_id=self.instrument,
                quantity=-self.held,
                order_type=SignalOrderType.STOP,
                stop_price=self.price(distance),
                limit_price=limit_price,
                created_bar_end=_T0,
                ttl_bars=9,
                reduce_only=True,
            )
        )

    def bar(self, distance: float, volume: float = 1_000.0) -> None:
        """One flat minute with the market ``distance`` away."""
        self.venue.price = self.price(distance)
        self._finish(_bar(self.venue.price, self.step, volume, self.instrument))

    def _finish(self, bar: Bar) -> None:
        self.step += 1
        self._book(self.exchange.on_bar(bar, bar.end_ts))
        self.exchange.confirm_release(
            [e.order for e in self.exchange.tick(self.instrument, bar.end_ts)]
        )

    def wick(self, distance: float) -> None:
        """One minute that touched ``distance`` and opened and closed two units better."""
        self.venue.price = self.price(distance + 2)
        flat = _bar(self.venue.price, self.step, instrument=self.instrument)
        touched = float(self.price(distance))
        bar = replace(flat, low=min(flat.low, touched), high=max(flat.high, touched))
        self._finish(bar)

    def quote(self, distance: float) -> list[ExchangeEvent]:
        self.venue.price = self.price(distance)
        at = _T0 + timedelta(minutes=self.step, seconds=30)
        quote = StopQuote(self.venue.price, self.venue.price)
        events = self.exchange.on_quote(self.instrument, quote, at)
        self._book(events)
        return events

    def save(self) -> str:
        return json.dumps(self.exchange.checkpoint())

    def restart(self, saved: str) -> None:
        self.exchange = self._fresh()
        self.exchange.restore(json.loads(saved))

    def _book(self, events: list[ExchangeEvent]) -> None:
        self.held += sum((e.trade.quantity for e in events if e.trade), D(0))


def _bar(price: Decimal, step: int = 0, volume: float = 1_000.0, instrument: str = _INST) -> Bar:
    level = float(price)
    return Bar(
        instrument_id=instrument,
        timestamp=_T0 + timedelta(minutes=step),
        frequency=Frequency.M_1,
        open=level,
        high=level,
        low=level,
        close=level,
        volume=volume,
        trade_count=1,
        is_sealed=True,
    )


@pytest.mark.parametrize("seen", [_Desk.bar, _Desk.wick, _Desk.quote])
@pytest.mark.parametrize(("held", "instrument"), [(2, _INST), (-2, _INST), (-2, _NO_TOKEN_HELD)])
def test_a_stop_is_sent_when_the_market_reaches_it_and_not_before(
    seen: Callable[[_Desk, float], None], held: int, instrument: str
) -> None:
    """Selling a long, buying back a short, and leaving a NO position as the YES price rises."""
    desk = _Desk(held, instrument)
    desk.stop(-5)

    seen(desk, 3)
    seen(desk, -4)
    assert desk.venue.sent == []

    seen(desk, -5)
    assert desk.venue.sent == [(_MARKET, "sell" if held > 0 else "buy", D(2), True)]
    assert desk.held == 0


@given(
    held=st.sampled_from([2, -2]),
    limit=st.sampled_from([None, -6, -5, -3]),
    path=st.lists(st.integers(-8, 8), min_size=1, max_size=8),
    seen=st.sampled_from([_Desk.bar, _Desk.wick, _Desk.quote]),
)
def test_live_and_paper_trigger_on_the_same_bar_or_quote(
    held: int, limit: int | None, path: list[int], seen: Callable[[_Desk, float], None]
) -> None:
    live, paper = _Desk(held), _Desk(held, simulated=True)
    for desk in (live, paper):
        desk.stop(-5, limit)

    for distance in path:
        seen(live, distance)
        seen(paper, distance)
        assert live.held == paper.held


@pytest.mark.parametrize("restarts", [False, True])
@pytest.mark.parametrize("seen", [_Desk.bar, _Desk.quote])
@pytest.mark.parametrize(
    ("answer", "limit"),
    [
        (_Answer.NOTHING, None),
        *itertools.product([_Answer.HALF, _Answer.REFUSED, _Answer.UNCLEAR], [None, -7]),
    ],
)
def test_the_order_book_offers_a_triggered_stop_once_and_again_after_a_restart_if_it_was_answered(
    answer: _Answer, seen: Callable[[_Desk, float], None], restarts: bool, limit: int | None
) -> None:
    desk = _Desk()
    desk.stop(-5, limit)
    desk.venue.answer = answer
    seen(desk, -6)
    assert len(desk.venue.sent) == 1
    assert list(desk.exchange.take_stop_declines()) == [_INST]

    if restarts:
        desk.restart(desk.save())
    desk.venue.answer = _Answer.FILLS
    for distance in (-6, -7, -8):
        desk.quote(distance)
        desk.bar(distance)

    again = restarts and limit is None and answer is not _Answer.UNCLEAR
    ids = {order.order_id for order in desk.venue.submitted}
    assert len(desk.venue.sent) == len(ids) == 1 + again
    if again:
        assert desk.held == desk.venue.held == 0


@pytest.mark.parametrize("limit", [None, -7])
def test_the_book_keeps_only_what_an_order_from_before_a_restart_left_open(
    limit: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = _Desk()
    desk.stop(-5, limit)
    rest = FillResult(filled=False, declined=OrderDeclineReason.STOP_NOT_FILLED, exit_left=D(-1))
    monkeypatch.setattr(LiveAdapter, "try_fill_stop_order", lambda *_args: rest)

    desk.bar(-6)

    assert [order.quantity for order in desk.exchange.open_orders()] == [-1]


def test_a_stop_sent_again_after_a_crash_carries_the_same_id() -> None:
    desk = _Desk()
    desk.stop(-5)
    before = desk.save()
    assert "triggered_at" not in before, "an older image must read a stop that was never sent"

    desk.bar(-6)
    desk.held = D(2)
    desk.restart(before)
    desk.bar(-6)

    first, again = desk.venue.submitted
    assert first.client_order_id is not None
    assert first.client_order_id == again.client_order_id


def test_an_exit_the_engine_runs_itself_asks_for_a_new_id_each_time() -> None:
    venue = _Venue(D(2))
    request = StopFillRequest(
        _INST, f"{PROTECTIVE_STOP_ORDER_ID_PREFIX}{_INST}", D(-2), D(95), None
    )

    _live(venue).try_fill_stop_order(request, _bar(D(94)), _T0)

    assert [(o.quantity, o.client_order_id) for o in venue.submitted] == [(D(2), None)]


def test_a_fill_is_reported_for_the_stop_that_filled() -> None:
    desk = _Desk()
    desk.stop(-8, order_id="not reached")
    desk.stop(-5, order_id="reached")

    events = desk.quote(-6)

    assert [e.order.order_id for e in events if e.trade is not None] == ["reached"]


@pytest.mark.parametrize(("now_held", "sold"), [("1", ["1"]), ("0", []), ("-3", [])])
def test_a_stop_only_ever_closes_what_is_still_held(now_held: str, sold: list[str]) -> None:
    desk = _Desk()
    desk.stop(-5)
    desk.held = desk.venue.held = D(now_held)

    desk.quote(-6)
    desk.bar(-6)

    assert [quantity for _, _, quantity, _ in desk.venue.sent] == [D(q) for q in sold]
    assert desk.held == min(D(now_held), D(0))


@pytest.mark.parametrize(("price", "volume"), [(-6, 0.0), ("NaN", 1_000.0)])
def test_a_bar_without_a_new_price_sends_nothing_and_says_so(
    price: float | str, volume: float
) -> None:
    desk = _Desk()
    desk.stop(-5)

    desk.bar(float(price), volume)
    assert desk.venue.sent == []
    assert desk.exchange.take_stop_declines() == {_INST: OrderDeclineReason.PRICE_UNAVAILABLE}

    desk.quote(-4)
    desk.bar(-6, volume=0.0)
    assert (desk.venue.sent, desk.exchange.take_stop_declines()) == ([], {})

    desk.bar(-6, volume=0.0)
    assert desk.venue.sent == []
    assert desk.exchange.take_stop_declines() == {_INST: OrderDeclineReason.PRICE_UNAVAILABLE}


@pytest.mark.parametrize("held", [2, -2])
def test_a_reached_stop_limit_is_one_reduce_only_limit_order_at_its_limit(held: int) -> None:
    desk = _Desk(held)
    desk.stop(-5, limit=-6)

    desk.bar(-8)
    desk.quote(-7)
    desk.bar(-7)
    assert desk.venue.sent == [(_LIMIT, "sell" if held > 0 else "buy", D(2), True)]
    assert desk.venue.limits == [desk.price(-6)]
    assert (len(desk.venue.working), desk.held) == (1, held)
    assert desk.exchange.take_stop_declines() == {_INST: OrderDeclineReason.STOP_NOT_FILLED}

    desk.bar(-6)
    assert (len(desk.venue.sent), desk.held, desk.venue.held) == (1, 0, 0)


def test_a_venue_that_cancels_at_the_timeout_gets_the_limit_order_again_each_bar() -> None:
    desk = _Desk(policy=_CANCELS_AT_TIMEOUT)
    desk.stop(-5, limit=-6)

    desk.bar(-8)
    assert desk.venue.working == set()
    desk.bar(-3)

    assert desk.venue.limits == [desk.price(-6)] * 2
    assert (desk.held, desk.venue.held) == (0, 0)


def test_an_expired_stop_limit_leaves_nothing_at_the_venue() -> None:
    desk = _Desk()
    desk.stop(-5, limit=-6)

    for _ in range(5):
        desk.bar(-8)

    assert (desk.venue.working, desk.exchange.open_orders()) == (set(), ())
    assert desk.held == desk.venue.held == 2


def test_a_stop_limit_stays_in_the_book_of_a_venue_without_limit_orders() -> None:
    desk = _Desk()
    desk.venue.takes_limits = False
    desk.stop(-5, limit=-6)

    desk.quote(-5)

    assert desk.venue.sent == []
    assert [order.triggered_at for order in desk.exchange.open_orders()] == [None]
    assert desk.exchange.take_stop_declines() == {_INST: OrderDeclineReason.ORDER_KIND_UNSUPPORTED}


@pytest.mark.parametrize("side", [1, -1])
def test_an_engine_run_protective_exit_stays_a_market_order(side: int) -> None:
    venue = _Venue(D(2 * side))
    venue.price = D(100 - 10 * side)
    exits = ProtectiveExitEvaluator()
    exits.on_entry(_INST, D(100), side, EntryBar(0, _T0))
    exits.update_params(_INST, ProtectiveExitParams(_INST, D(50), D(1_000), D(5)))
    portfolio = Portfolio(_T0, D(0), {_INST: Position(_INST, venue.held, D(100), D(100))})

    trade = exits.evaluate(_INST, _bar(venue.price, 1), _T0, _live(venue), portfolio)

    assert trade is not None and trade.quantity == -2 * side
    assert venue.sent == [(_MARKET, "sell" if side > 0 else "buy", D(2), True)]


class _StopEveryBar(StrategyBase):
    """Buys two, then sends a stop at 95 on every bar while ``protects``."""

    protects = True
    _reenter = True
    _entered = False

    def __init__(self, *, reenter: bool = True) -> None:
        self._reenter = reenter
        self._entered = False

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        held = context.portfolio.get_position(_INST) is not None
        if held and not self.protects:
            return []
        if not held:
            if self._entered and not self._reenter:
                return []
            self._entered = True
        return [
            Signal(
                signal_id=context.timestamp.isoformat(),
                strategy_id="s",
                instrument_id=_INST,
                timestamp=context.timestamp,
                confidence=1.0,
                signal_type=SignalType.TARGET_QUANTITY,
                value=D(0) if held else D(2),
                order_type=SignalOrderType.STOP if held else _MARKET,
                stop_price=D(95) if held else None,
            )
        ]


def _engine(
    venue: _Venue, state: StateManager | None = None, strategy: _StopEveryBar | None = None
) -> TradingEngine:
    return TradingEngine(
        strategy=strategy or _StopEveryBar(),
        execution_adapter=_live(venue),
        config=EngineConfig(
            initial_capital=D(10_000),
            primary_frequency="1m",
            frequencies=["1m"],
            limit_order_ttl_bars=4,
        ),
        attachments=EngineAttachments(state_persistence=state),
    )


class _StopThenClose(_StopEveryBar):
    """Sends a stop at 95 with a limit at 97, and once the price is 94 only closes."""

    def __init__(self, close_limit: Decimal | None) -> None:
        self._close_limit = close_limit

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        (signal,) = super().generate_signals(context)
        if signal.stop_price is None:
            return [signal]
        if float(context.get_bars(_INST, 1)[-1].close) > 94:
            return [replace(signal, limit_price=D(97))]
        order_type = _MARKET if self._close_limit is None else _LIMIT
        return [
            replace(signal, order_type=order_type, stop_price=None, limit_price=self._close_limit)
        ]


@pytest.mark.parametrize(
    ("close_limit", "prices"),
    [(None, [100, 100, 100, 94]), (D(92), [100, 100, 100, 94, 93])],
    ids=["at market at once", "as a limit in the next step"],
)
def test_a_close_first_withdraws_the_stop_limit_that_waits_at_the_venue(
    close_limit: Decimal | None, prices: list[int]
) -> None:
    venue = _Venue(D(0))
    engine = _engine(venue, strategy=_StopThenClose(close_limit))
    for step, price in enumerate(prices):
        venue.price = D(price)
        engine.process_bar(_bar(venue.price, step))

    _, stop, close = venue.submitted
    assert (stop.limit_price, close.limit_price) == (97, close_limit)
    assert stop.order_id in venue.cancelled
    assert [f.price for f in venue.fills.values()] == [D(100), D(prices[-1])]
    assert venue.held == 0


def test_a_stop_refused_on_a_quote_sells_after_a_restart(tmp_path: Path) -> None:
    venue = _Venue(D(0))
    with StateManager(tmp_path) as state:
        engine = _engine(venue, state)
        for index in range(3):
            engine.process_bar(_bar(D(100), index))
        venue.answer = _Answer.REFUSED
        at = _T0 + timedelta(minutes=3, seconds=30)
        assert (
            engine.trigger_stops_on_quote(_INST, quote=StopQuote(D(94), D(94)), timestamp=at) == []
        )
        assert [side for _, side, _, _ in venue.sent] == ["buy", "sell"]
        saved = state.recover_pending_orders()

    desk = _Desk()
    desk.step = 4
    desk.restart(json.dumps(saved))
    assert [order.trigger_price for order in desk.exchange.open_orders()] == [D(95)]
    desk.quote(-6)
    desk.bar(-6)
    assert desk.venue.sent == [(_MARKET, "sell", D(2), True)]
    assert desk.held == 0


@pytest.mark.parametrize(("answer", "sent"), [(_Answer.REFUSED, 1), (_Answer.UNCLEAR, 0)])
def test_after_a_restart_only_a_stop_without_an_answer_holds_a_take_profit_back(
    answer: _Answer, sent: int
) -> None:
    desk = _Desk()
    desk.stop(-5)
    desk.venue.answer = answer
    desk.bar(-6)
    desk.restart(desk.save())
    desk.venue.answer = _Answer.FILLS
    (stop,) = desk.exchange.open_orders()
    desk.exchange.submit(
        SubmitOrder(
            order_id="take-profit",
            signal=replace(stop.signal, order_type=_LIMIT, stop_price=None, limit_price=D(110)),
            instrument_id=_INST,
            quantity=D(-2),
            order_type=_LIMIT,
            stop_price=None,
            limit_price=D(110),
            created_bar_end=_T0,
            ttl_bars=9,
            reduce_only=False,
        )
    )

    desk.bar(0)
    for order in desk.exchange.unsent_orders(_LIMIT):
        sealed = _bar(desk.price(0), desk.step)
        desk.exchange.send(order, sealed, sealed.end_ts)

    assert desk.venue.limits.count(D(110)) == sent


def test_a_stop_for_an_amount_the_venue_does_not_take_leaves_the_book(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another try cannot help, and while it stayed it would hold every limit back."""
    monkeypatch.setattr(_Venue, "unplaceable_below", lambda *_args: D(5))
    desk = _Desk()
    desk.stop(-5)

    desk.bar(-6)

    assert (desk.venue.sent, desk.exchange.open_orders()) == ([], ())
    assert desk.exchange.take_stop_declines() == {_INST: OrderDeclineReason.BELOW_VENUE_MINIMUM}


def test_a_late_fill_that_closes_the_position_leaves_no_stop_for_the_next_one() -> None:
    desk = _Desk()
    desk.stop(-5)
    desk.held = D(1)

    late = Trade("late", _INST, _T0, D(-1), D(94))
    desk.exchange._queue.book_settled("stop", late, None, desk._portfolio())

    assert desk.exchange.open_orders() == ()


def test_the_engine_reports_a_position_its_stop_did_not_protect() -> None:
    venue = _Venue(D(0))
    engine = _engine(venue, strategy=_StopEveryBar(reenter=False))

    def step(index: int, price: int, volume: float = 1_000.0) -> list[tuple[str, int]]:
        venue.price = D(price)
        engine.process_bar(_bar(venue.price, index, volume))
        return [
            (r.decline_reason.value, r.consecutive_bars)
            for r in engine.protective_exits_not_submitted
        ]

    assert [step(0, 100), step(1, 100), step(2, 100)] == [[], [], []]
    assert [step(3, 100, 0.0), step(4, 100, 0.0)] == [
        [("price_unavailable", 1)],
        [("price_unavailable", 2)],
    ]
    venue.answer = _Answer.REFUSED
    assert step(5, 90) == [("venue_rejected", 3)]
    venue.answer = _Answer.FILLS
    assert step(6, 90) == []
    assert (venue.held, engine.portfolio.get_position(_INST)) == (0, None)


class _Refused:
    """A running engine whose only stop the venue refused on a quote, during bar 3."""

    def __init__(self, *, reenter: bool = True) -> None:
        self.venue = _Venue(D(0))
        self.strategy = _StopEveryBar(reenter=reenter)
        self.engine = _engine(self.venue, strategy=self.strategy)
        self.bar(0, 100)
        self.bar(1, 100)
        self.bar(2, 100)
        self.strategy.protects = False
        self.venue.answer = _Answer.REFUSED
        self.quote(3, 94)

    def bar(self, index: int, price: int, instrument: str = _INST) -> list[tuple[str, int]]:
        self.venue.price = D(price)
        self.engine.process_bar(_bar(D(price), index, instrument=instrument))
        return self.reported

    def quote(self, index: int, price: int) -> list[tuple[str, int]]:
        self.venue.price = D(price)
        self.engine.trigger_stops_on_quote(
            _INST,
            quote=StopQuote(D(price), D(price)),
            timestamp=_T0 + timedelta(minutes=index, seconds=30),
        )
        return self.reported

    @property
    def reported(self) -> list[tuple[str, int]]:
        return [
            (r.decline_reason.value, r.consecutive_bars)
            for r in self.engine.protective_exits_not_submitted
        ]


def test_a_stop_refused_on_a_quote_is_reported_at_once_and_until_the_position_is_closed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    run = _Refused(reenter=False)
    assert run.reported == [("venue_rejected", 1)]
    assert [r.message for r in caplog.records].count("protective_exit_not_submitted") == 1

    assert run.quote(3, 93) == [("venue_rejected", 1)]
    assert [run.bar(index, 100) for index in (3, 4, 5)] == [
        [("venue_rejected", 1)],
        [("venue_rejected", 2)],
        [("venue_rejected", 3)],
    ]
    assert [r.message for r in caplog.records].count("protective_exit_not_submitted") == 2

    assert run.bar(6, 100, _OTHER) == [("venue_rejected", 3)]

    run.venue.answer = _Answer.FILLS
    assert run.bar(7, 100) == []
    assert run.venue.held == 0


def test_every_refused_quote_stop_counts_its_bar_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(open_exits, "EXIT_RETRY_SECONDS", 0.0)
    monkeypatch.setattr(open_exits, "SLOW_EXIT_RETRY_SECONDS", 0.0)
    run = _Refused()
    run.strategy.protects = True
    run.bar(3, 100)

    assert run.quote(4, 94) == [("venue_rejected", 2)]
    assert run.bar(4, 100) == [("venue_rejected", 2)]


def test_a_closed_position_is_not_reported_when_only_another_instrument_trades(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(open_exits, "EXIT_RETRY_SECONDS", 0.0)
    monkeypatch.setattr(open_exits, "SLOW_EXIT_RETRY_SECONDS", 0.0)
    run = _Refused()
    run.strategy.protects = True
    run.bar(3, 100)
    assert run.reported == [("venue_rejected", 1)]

    run.venue.answer = _Answer.FILLS
    assert run.quote(4, 94) == []
    assert run.engine.portfolio.get_position(_INST) is None
    assert run.bar(4, 100, _OTHER) == []

    assert [run.bar(index, 100) for index in (5, 6)] == [[], []]
    assert run.engine.portfolio.get_position(_INST) is not None, "a new position starts clean"


def test_a_position_closed_between_bars_is_no_longer_reported() -> None:
    """An expired market is settled on the clock and never sends another bar."""
    run = _Refused()
    assert run.reported == [("venue_rejected", 1)]

    settled = Trade("settled", _INST, _T0, D(-2), D(100), fill_type="settlement")
    run.engine._record_trade(settled)

    assert run.reported == []
