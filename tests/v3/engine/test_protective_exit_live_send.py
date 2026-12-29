"""One exit decided at a bar's close is one live order, sent when that bar seals."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from rivus.adapters.local.state_manager import StateManager
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.portfolio import Trade
from rivus.core.contracts.protective_exit import ProtectiveExitParams
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.contracts.venue.live_execution_venue import EXCHANGE_ADAPTER, LiveExecutionVenue
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter, LiveAdapterPacing
from rivus.core.trading.engine.risk.protective_exit import EntryBar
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
from tests.v3.engine.test_protective_exit_timing import (
    FLAT,
    INST,
    T0,
    Ohlc,
    StopStrategy,
    make_bar,
    settings,
)

D = Decimal
ZERO, TEN = D(0), D(10)
TRAIL_5 = settings(trail=5)
# Raises the trailing stop from 95 to 102 and closes under it.
REVERSAL: Ohlc = (100.0, 107.0, 99.0, 101.0)
RECOVERED: Ohlc = (103.0, 104.0, 102.5, 103.0)
STILL_UNDER: Ohlc = (101.0, 101.5, 100.0, 101.0)


@dataclass
class Venue:
    """Fills every order it takes, at ``price``. ``answer`` is what the sender gets to see."""

    answer: str = "filled"
    price: Decimal = D(100)
    held: Decimal = ZERO
    sent: list[Order] = field(default_factory=list)
    fills: dict[str, Fill] = field(default_factory=dict)
    execution_venue: LiveExecutionVenue = EXCHANGE_ADAPTER

    def submit_order(self, order: Order) -> OrderSubmission:
        self.sent.append(order)
        if self.answer == "refused":
            return OrderSubmission(
                order.order_id, False, decline_reason=OrderDeclineReason.VENUE_REJECTED
            )
        self.held += order.quantity if order.side == "buy" else -order.quantity
        self.fills[order.order_id] = Fill(
            fill_id=f"f-{len(self.sent)}",
            order_id=order.order_id,
            instrument_id=INST,
            timestamp=T0,
            quantity=order.quantity,
            price=self.price,
        )
        if self.answer == "lost":
            raise OrderStateUnknownError("answer lost")
        return OrderSubmission(order.order_id, True, exchange_order_id=order.order_id)

    def cancel_order(self, order_id: str) -> bool:
        return False

    def get_order_status(self, order_id: str) -> OrderStatusUpdate | None:
        fill = self.fills.get(order_id)
        if fill is None:
            return None
        return OrderStatusUpdate(order_id, order_id, OrderStatus.FILLED, fill.quantity, fill.price)

    def get_order_by_client_id(
        self, instrument_id: str, client_order_id: str
    ) -> RecoveredVenueOrder | None:
        fill = self.fills.get(client_order_id)
        order = next((o for o in self.sent if o.order_id == client_order_id), None)
        if fill is None or order is None:
            return None
        return RecoveredVenueOrder(
            client_order_id,
            instrument_id,
            order.side,
            order.quantity,
            None,
            OrderStatus.FILLED,
            fill.quantity,
        )

    def get_positions(self) -> dict[str, VenuePosition]:
        if not self.held:
            return {}
        return {INST: VenuePosition(INST, self.held, entry_price=self.price, mark_price=self.price)}

    def get_fills(self, order_id: str) -> list[Fill]:
        return [self.fills[order_id]] if order_id in self.fills else []

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        return ZERO

    def position_quantum(self, instrument_id: str) -> Decimal:
        return ZERO

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        return ZERO

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        return ProposalTimeInForce.GTC

    @property
    def exits(self) -> list[Decimal]:
        assert all(order.reduce_only for order in self.sent if order.side == "sell")
        return [order.quantity for order in self.sent if order.side == "sell"]


class Process:
    """One live engine process over ``venue`` and the state an earlier one left."""

    limit_ttl_bars = 1

    def __init__(
        self,
        venue: Venue,
        state_dir: Path,
        *,
        quantity: Decimal = TEN,
        sent: ProtectiveExitParams = TRAIL_5,
        strategy: StrategyBase | None = None,
    ) -> None:
        self._clock = 1000.0
        self.state = StateManager(storage_path=state_dir)
        self.adapter = LiveAdapter(
            execution_engine=ExecutionEngine(exchange_adapter=venue),
            state_manager=self.state,
            pacing=LiveAdapterPacing(
                fill_timeout_seconds=0.0,
                sleeper=lambda _: None,
                clock=lambda: self._clock,
            ),
            order_admission=SimpleNamespace(admit=lambda _request: None),
        )
        self.engine = TradingEngine(
            strategy=strategy or StopStrategy(lambda *_: sent, quantity),
            execution_adapter=self.adapter,
            config=EngineConfig(
                initial_capital=D("10000"),
                primary_frequency="1m",
                frequencies=["1m"],
                max_position_pct=None,
                max_historical_bars=50,
                limit_order_ttl_bars=self.limit_ttl_bars,
            ),
        )

    def seal(self, step: int, ohlc: Ohlc) -> None:
        self._clock += 3600.0
        self.engine.process_step([make_bar(step, ohlc)])
        self.adapter.reconcile(threading.Lock())

    @property
    def book(self) -> Decimal:
        position = self.engine.portfolio.get_position(INST)
        return ZERO if position is None else position.quantity


@pytest.fixture(autouse=True)
def _deployed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")


@pytest.fixture
def venue() -> Venue:
    return Venue()


@pytest.fixture
def live(venue: Venue, tmp_path: Path) -> Process:
    process = Process(venue, tmp_path)
    for step in range(3):
        process.seal(step, FLAT)
    assert (process.book, venue.exits) == (TEN, [])
    return process


@pytest.mark.parametrize("later", [RECOVERED, STILL_UNDER])
def test_a_close_through_the_new_stop_is_sent_at_that_seal_and_only_once(
    live: Process, venue: Venue, later: Ohlc
) -> None:
    live.seal(3, REVERSAL)
    assert (venue.exits, live.book) == ([TEN], ZERO)

    for step in (4, 5, 6):
        live.seal(step, later)

    assert (venue.exits, live.book, venue.held) == ([TEN], ZERO, ZERO)


def test_a_low_under_only_the_new_stop_sends_nothing(live: Process, venue: Venue) -> None:
    live.seal(3, (100.0, 107.0, 99.0, 106.0))

    assert (venue.exits, live.book) == ([], TEN)


@pytest.mark.parametrize(
    "later", [RECOVERED, STILL_UNDER], ids=["price-came-back", "through-the-stop-again"]
)
def test_a_refused_exit_goes_out_once_a_bar_until_the_position_is_flat(
    live: Process, venue: Venue, later: Ohlc
) -> None:
    venue.answer = "refused"
    live.seal(3, REVERSAL)
    assert (venue.exits, live.book) == ([TEN], TEN)
    (blocked,) = live.engine.protective_exits_not_submitted
    assert (blocked.instrument_id, blocked.decline_reason) == (
        INST,
        OrderDeclineReason.VENUE_REJECTED,
    )
    live.seal(4, later)
    assert (venue.exits, live.book) == ([TEN] * 2, TEN)

    venue.answer = "filled"
    for step in (5, 6):
        live.seal(step, later)

    assert (venue.exits, live.book, venue.held) == ([TEN] * 3, ZERO, ZERO)


@pytest.mark.parametrize(
    ("price", "hard", "bars"),
    [
        (D(100), D(5), [(100.0, 100.0, 90.0, 91.0), FLAT, FLAT]),
        (D("100.6"), D("0.5"), [FLAT, (100.6, 105.0, 100.6, 105.0), (105.0, 106.0, 104.8, 106.0)]),
    ],
    ids=["closed-under-the-stop-before-the-buy", "bought-above-the-last-close"],
)
def test_a_close_from_before_the_buy_never_sells_the_new_position(
    venue: Venue, tmp_path: Path, price: Decimal, hard: Decimal, bars: list[Ohlc]
) -> None:
    venue.price = price
    live = Process(venue, tmp_path, sent=settings(hard=hard))
    for step, bar in enumerate(bars):
        live.seal(step, bar)

    assert (venue.exits, live.book) == ([], TEN)


def test_the_first_bar_after_a_restart_still_obeys_the_hard_stop(
    venue: Venue, tmp_path: Path
) -> None:
    venue.held = TEN
    restarted = Process(venue, tmp_path, quantity=ZERO, sent=settings(hard=5))
    _recover_position(restarted, TEN)

    restarted.seal(1, (97.0, 98.0, 93.0, 97.0))

    assert (venue.exits, restarted.book) == ([TEN], ZERO)


def test_the_restart_rule_reaches_the_first_bar_with_settings_and_no_other_position(
    venue: Venue, tmp_path: Path
) -> None:
    """Only a restart loses settings; without one, a first stop counts from the next bar."""
    dip: Ohlc = (97.0, 98.0, 93.0, 97.0)

    def held_after_the_first_settings(process: Process) -> Decimal:
        for step in range(1, 4):
            process.seal(step, FLAT)
        process.seal(4, dip)
        return process.book

    late = StopStrategy(lambda step, _: settings(hard=5) if step >= 3 else None, ZERO)
    venue.held = TEN
    restarted = Process(venue, tmp_path / "restarted", quantity=ZERO, strategy=late)
    _recover_position(restarted, TEN)
    assert held_after_the_first_settings(restarted) == ZERO

    fresh = StopStrategy(lambda step, _: settings(hard=5) if step >= 4 else None, TEN)
    never_restarted = Process(Venue(), tmp_path / "fresh", strategy=fresh)
    never_restarted.seal(0, FLAT)
    assert held_after_the_first_settings(never_restarted) == TEN


def test_an_exit_whose_answer_was_lost_is_never_sent_again(live: Process, venue: Venue) -> None:
    venue.answer = "lost"
    live.seal(3, REVERSAL)
    venue.answer = "filled"

    for step in range(4, 10):
        live.seal(step, STILL_UNDER)

    assert (venue.exits, live.book, venue.held) == ([TEN], ZERO, ZERO)


@pytest.mark.parametrize("answer", ["filled", "lost"])
def test_a_restart_after_the_exit_sends_no_second_one(
    live: Process, venue: Venue, tmp_path: Path, answer: str
) -> None:
    venue.answer = answer
    live.seal(3, REVERSAL)
    venue.answer = "filled"

    live.state.close()
    restarted = Process(venue, tmp_path, quantity=ZERO)
    restarted.adapter.reconcile_at_startup(restarted.engine)
    if live.book:
        _recover_position(restarted, live.book)
    for step in range(4, 10):
        restarted.seal(step, STILL_UNDER)

    assert (venue.exits, restarted.book, venue.held) == ([TEN], ZERO, ZERO)


def _recover_position(process: Process, quantity: Decimal) -> None:
    process.engine._record_trade(
        Trade(
            trade_id="recovered",
            instrument_id=INST,
            timestamp=T0,
            quantity=quantity,
            price=D(100),
            fees=ZERO,
            fill_type="market",
        )
    )
    process.engine._protective_exit.on_entry(
        INST, D(100), 1, EntryBar(0, T0 - timedelta(hours=1)), armed_at_recovery=True
    )
