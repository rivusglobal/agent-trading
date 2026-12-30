"""A live engine sends what the strategy decides at the end of the step that decided it."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch
from urllib.parse import urlsplit

import httpx
import pytest
import requests

from rivus.adapters.alpaca.trading.exchange import AlpacaExchangeAdapter, AlpacaOwnerAccount
from rivus.adapters.alpaca.types import AlpacaEnv
from rivus.adapters.coinbase.exchange import CoinbaseExchangeAdapter
from rivus.adapters.local.brokers.trading_authorization import TradingAuthorizationStore
from rivus.adapters.local.state_manager import StateManager
from rivus.adapters.okx.market_data.exchange import OkxConnection, OKXExchangeAdapter
from rivus.adapters.polymarket.trading.exchange_adapter import (
    PolymarketExchangeAdapter,
    VenueHolding,
)
from rivus.adapters.polymarket.trading.gateway_port import (
    GatewayCancelOrderRequest,
    GatewayMutationOutcome,
    GatewayMutationStatus,
    GatewayReadPayload,
    GatewaySubmitOrderRequest,
)
from rivus.adapters.robinhood.market_data_exchange import RobinhoodExchangeAdapter
from rivus.adapters.robinhood.trading.mcp_adapter import RobinhoodMCPAdapter
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.portfolio import Trade
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.contracts.venue.live_execution_venue import EXCHANGE_ADAPTER, LiveExecutionVenue
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Bar, Frequency
from rivus.core.trading.confirmations.trade_proposal import TradeProposal
from rivus.core.trading.confirmations.transition_outcome import TransitionOutcome
from rivus.core.trading.confirmations.types import ProposalStatus
from rivus.core.trading.engine.attachments import EngineAttachments
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.confirm.gate_adapter import ConfirmGateAdapter
from rivus.core.trading.engine.execution.adapter import (
    ExecutionAdapter,
    FillResult,
    SimulatedAdapter,
)
from rivus.core.trading.engine.execution.live_adapter import (
    LiveAdapter,
    LiveAdapterPacing,
    LiveAdapterPolicy,
)
from rivus.core.trading.engine.orders.admission import AllAdmissionGates
from rivus.core.trading.engine.orders.limit_request import LimitFillRequest
from rivus.core.trading.engine.orders.stop_quote import StopQuote
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.orders.types import MarketFillRequest
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.live.execution_engine import (
    ExchangeAdapter,
    ExecutionEngine,
    OrderStateUnknownError,
    OrderStatusUpdate,
    OrderSubmission,
    RecoveredVenueOrder,
    VenuePosition,
)
from tests.v3.engine.test_exits_before_waiting_limits import _AlpacaAccount, _Json

D = Decimal
_MARKET, _LIMIT, _STOP = SignalOrderType.MARKET, SignalOrderType.LIMIT, SignalOrderType.STOP
_SWAP, _OTHER = "okx_perp:BTC-USDT-SWAP", "okx_perp:ETH-USDT-SWAP"
_THIN = "polymarket:0xc0ffee:YES"
_SHARE = "alpaca_equity:AAPL"
_COIN = "coinbase_spot:BTC-USD"
_T0 = datetime(2026, 12, 1, 15, tzinfo=timezone.utc)
_Price = float | tuple[float, float, float, float]


@pytest.fixture(autouse=True)
def _in_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The execution engine refuses to submit outside prod."""
    monkeypatch.setenv("RIVUS_ENV", "prod")


class _Swap:
    """A swap exchange in memory: it fills what the price reaches and lets a position go short."""

    execution_venue: LiveExecutionVenue = EXCHANGE_ADAPTER

    def __init__(self) -> None:
        self.price = D(100)
        self.held: dict[str, Decimal] = {}
        self.lowest = D(0)
        self.orders: list[Order] = []
        self.fills: dict[str, Fill] = {}
        self.gone: set[str] = set()
        self.refuses: Callable[[Order], bool] = lambda _order: False
        self.loses: Callable[[Order], bool] = lambda _order: False
        self.fills_half = False

    def submit_order(self, order: Order) -> OrderSubmission:
        self.orders.append(order)
        self.gone.discard(order.order_id)
        if self.refuses(order):
            self.gone.add(order.order_id)
            return OrderSubmission(
                order.order_id, False, decline_reason=OrderDeclineReason.VENUE_REJECTED
            )
        self._match(order)
        if self.loses(order):
            raise OrderStateUnknownError("the answer was lost")
        return OrderSubmission(order.order_id, True, exchange_order_id=order.order_id)

    def _match(self, order: Order) -> None:
        limit, buys = order.limit_price, order.side == "buy"
        reached = limit is None or (self.price <= limit if buys else self.price >= limit)
        if not reached or order.order_id in self.gone | self.fills.keys():
            return
        quantity = order.quantity / 2 if self.fills_half and limit is None else order.quantity
        name = order.instrument_id
        self.held[name] = self.held.get(name, D(0)) + (quantity if buys else -quantity)
        self.lowest = min(self.lowest, self.held[name])
        self.fills[order.order_id] = Fill(
            order.order_id, order.order_id, name, _T0, quantity, limit or self.price, D(0)
        )

    @property
    def open(self) -> list[Order]:
        ended = self.gone | self.fills.keys()
        return [order for order in self.orders if order.order_id not in ended]

    def cancel_order(self, order_id: str) -> bool:
        self.gone.add(order_id)
        return True

    def get_order_status(self, order_id: str) -> OrderStatusUpdate:
        fill = self.fills.get(order_id)
        status = OrderStatus.CANCELLED if order_id in self.gone else OrderStatus.OPEN
        if fill is not None and order_id not in self.gone:
            status = OrderStatus.FILLED
        filled, price = (D(0), None) if fill is None else (fill.quantity, fill.price)
        return OrderStatusUpdate(order_id, order_id, status, filled, price)

    def get_fills(self, order_id: str) -> list[Fill]:
        for order in self.open:
            self._match(order)
        return [self.fills[order_id]] if order_id in self.fills else []

    def get_positions(self) -> dict[str, VenuePosition]:
        return {i: VenuePosition(i, q, None, None) for i, q in self.held.items() if q}

    def total_position(self, instrument_id: str) -> Decimal | None:
        return None

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        return D(0)

    def position_quantum(self, instrument_id: str) -> Decimal:
        return D(0)

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        return D(0)

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        return ProposalTimeInForce.GTC


class _Lists(_Swap):
    """Finds an order by our id."""

    def get_order_by_client_id(
        self, instrument_id: str, client_order_id: str
    ) -> RecoveredVenueOrder | None:
        for order in self.open:
            if order.order_id == client_order_id:
                return RecoveredVenueOrder(
                    exchange_order_id=order.order_id,
                    instrument_id=instrument_id,
                    side=order.side,
                    quantity=order.quantity,
                    limit_price=order.limit_price,
                    status=OrderStatus.OPEN,
                    filled_quantity=D(0),
                )
        return None


def _market(target: int, instrument: str = _SWAP) -> Signal:
    return Signal(
        signal_id=f"{instrument}{target}",
        strategy_id="s",
        instrument_id=instrument,
        timestamp=_T0,
        confidence=1.0,
        signal_type=SignalType.TARGET_QUANTITY,
        value=D(target),
        order_type=_MARKET,
    )


def _limit(target: int, price: int, instrument: str = _SWAP) -> Signal:
    return replace(_market(target, instrument), order_type=_LIMIT, limit_price=D(price))


def _stop(price: int) -> Signal:
    return replace(_market(0), order_type=_STOP, stop_price=D(price))


class _Script(StrategyBase):
    """Decides ``decisions[n]`` in step n and nothing afterwards. ``then`` runs right after."""

    def __init__(self, *decisions: list[Signal]) -> None:
        self._decisions = list(decisions)
        self.then: Callable[[], object] = lambda: None

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        decided = self._decisions.pop(0) if self._decisions else []
        if decided:
            self.then()
        return [replace(signal, timestamp=context.timestamp) for signal in decided]


@pytest.fixture
def later(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """Moves the wall clock, which spaces the tries of a refused exit."""
    real, moved = time.monotonic, [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: real() + moved[0])

    def move(seconds: float) -> None:
        moved[0] += seconds

    return move


def _live(venue: ExchangeAdapter) -> LiveAdapter:
    waited = [0.0]

    def sleep(seconds: float) -> None:
        waited[0] += seconds

    return LiveAdapter(
        ExecutionEngine(venue),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(fill_timeout_seconds=0.0, sleeper=sleep, clock=lambda: waited[0]),
    )


class _Run:
    def __init__(
        self,
        venue: _Swap,
        *decisions: list[Signal],
        adapter: ExecutionAdapter | None = None,
        frequency: Frequency = Frequency.M_1,
        policy: str = "market",
    ) -> None:
        self.venue = venue
        self.strategy = _Script(*decisions)
        self.adapter = _live(venue) if adapter is None else adapter
        self.frequency = frequency
        self.step_number = 0
        self.engine = TradingEngine(
            strategy=self.strategy,
            execution_adapter=self.adapter,
            config=EngineConfig(
                initial_capital=D(100_000),
                primary_frequency=frequency.value,
                frequencies=[frequency.value],
                limit_order_ttl_bars=4,
                fill_timeout_seconds=5.0,
                execution_policy=policy,
            ),
        )

    def _bar(self, instrument: str, price: _Price) -> Bar:
        prices = price if isinstance(price, tuple) else (price,) * 4
        return Bar(
            instrument,
            _T0 + self.step_number * FREQUENCY_DELTAS[self.frequency],
            self.frequency,
            *prices,
            volume=1_000.0,
            trade_count=1,
            is_sealed=True,
        )

    def step(self, prices: dict[str, _Price], *, newest: bool = True) -> None:
        bars = [self._bar(instrument, price) for instrument, price in prices.items()]
        self.venue.price = D(str(bars[0].close))
        self.engine.process_step(bars, **({} if newest else {"newest": False}))
        self.step_number += 1

    def bars(self, *prices: _Price) -> None:
        for price in prices:
            self.step({_SWAP: price})

    def quote(self, price: int | float | Decimal, instrument: str = _SWAP) -> None:
        self.venue.price = D(str(price))
        at = _T0 + self.step_number * FREQUENCY_DELTAS[self.frequency] + timedelta(seconds=30)
        q = StopQuote(D(str(price)), D(str(price)))
        self.engine.trigger_stops_on_quote(instrument, quote=q, timestamp=at)

    def book(self, instrument: str = _SWAP) -> Decimal:
        return (
            self.engine.portfolio.positions[instrument].quantity
            if (instrument in self.engine.portfolio.positions)
            else D(0)
        )

    @property
    def sent(self) -> list[tuple[str, Decimal, Decimal | None]]:
        return [(o.side, o.quantity, o.limit_price) for o in self.venue.orders]


@pytest.mark.parametrize("frequency", [Frequency.M_1, Frequency.H_1])
def test_market_and_limit_entries_leave_in_the_step_that_decided_them(
    frequency: Frequency,
) -> None:
    run = _Run(_Swap(), [_market(2)], [_limit(5, 90)], frequency=frequency)

    run.bars(100)
    assert run.sent == [("buy", 2, None)]
    assert run.book() == 2
    run.bars(100)
    assert run.sent[1:] == [("buy", 3, 90)]
    run.bars(100, 100)
    assert len(run.sent) == 2
    run.bars(90)
    assert (run.book(), len(run.sent)) == (5, 2)


def test_market_orders_go_before_limits_and_sales_before_purchases() -> None:
    venue = _Swap()
    run = _Run(
        venue,
        [_market(2, _OTHER)],
        [_limit(5, 90), _market(3, _THIN), _market(0, _OTHER)],
    )
    everything: dict[str, _Price] = {_SWAP: 100, _OTHER: 100, _THIN: 0.5}
    run.step(everything)
    run.step(everything)

    sent = [(o.instrument_id, o.side) for o in venue.orders[1:]]
    assert sent == [(_OTHER, "sell"), (_THIN, "buy"), (_SWAP, "buy")]


def test_a_stop_sells_before_the_decision_of_the_same_step_is_sent() -> None:
    run = _Run(_Swap(), [_market(2)], [_stop(95)], [_limit(1, 80)])
    run.bars(100, 100, 94)

    assert run.sent == [("buy", 2, None), ("sell", 2, None), ("buy", 1, 80)]
    assert run.book() == 0


def test_no_limit_goes_out_beside_a_refused_stop_and_an_entry_limit_comes_back(
    later: Callable[[float], None],
) -> None:
    venue = _Swap()
    run = _Run(venue, [_market(2), _stop(95)], [_limit(3, 80)])
    run.bars(100)
    assert run.sent == [("buy", 2, None)]
    venue.refuses = lambda order: order.side == "sell"
    run.bars(94, 94)
    assert {side for side, _, _ in run.sent[1:]} == {"sell"}

    venue.refuses = lambda _order: False
    later(60)
    run.bars(94)
    assert run.book() == 0
    assert run.sent[-1] == ("buy", 1, 80)


def test_the_take_profit_of_a_refused_entry_waits_for_the_entry() -> None:
    venue = _Swap()
    venue.refuses = lambda order: order.side == "buy"
    run = _Run(venue, [_market(2), _limit(0, 100)])
    run.bars(100, 100)
    assert [side for side, _, _ in run.sent] == ["buy", "buy"]

    venue.refuses = lambda _order: False
    run.bars(99)
    assert run.sent[2:] == [("buy", 2, None), ("sell", 2, 100)]
    run.bars(100)
    assert (run.book(), venue.lowest) == (0, 0)


def test_the_take_profit_of_an_entry_that_lapsed_opens_no_short() -> None:
    venue = _Swap()
    venue.refuses = lambda order: order.side == "buy"
    entry = replace(_market(2), valid_for=timedelta(minutes=1))
    run = _Run(venue, [entry, _limit(0, 100)])
    run.bars(100, 100, 100, 100)

    assert run.sent == [("buy", 2, None)]
    assert venue.lowest == 0


def test_the_take_profit_of_a_half_filled_entry_sells_only_that_half() -> None:
    venue = _Swap()
    venue.fills_half = True
    run = _Run(venue, [_market(2), _limit(0, 105)])
    run.bars(100, 105, 105)

    assert run.sent == [("buy", 2, None), ("sell", 1, 105)]
    assert (run.book(), venue.lowest) == (0, 0)


def test_a_refused_addition_leaves_the_take_profit_of_the_held_units_in_place() -> None:
    venue = _Swap()
    run = _Run(venue, [_market(2)], [_market(4), _limit(0, 105)])
    run.bars(100)
    venue.refuses = lambda order: order.side == "buy"
    run.bars(100)

    assert run.sent[1:] == [("buy", 2, None), ("sell", 2, 105)]


def test_an_entry_without_an_answer_is_sent_once_and_its_take_profit_waits() -> None:
    venue = _Swap()
    venue.loses = lambda order: order.side == "buy"
    run = _Run(venue, *[[_market(2), _limit(0, 110)]] * 4)
    for _ in range(4):
        run.bars(100)
        assert run.sent == [("buy", 2, None)]


@pytest.mark.parametrize("again", [True, False], ids=["repeated", "decided once"])
def test_a_refused_order_is_tried_once_a_bar(again: bool) -> None:
    venue = _Swap()
    venue.refuses = lambda _order: True
    run = _Run(venue, *[[_market(2)]] * (4 if again else 1))
    run.bars(100, 100, 100, 100)

    assert len(run.sent) == 4


def test_a_refused_target_that_the_strategy_took_back_is_not_sent() -> None:
    venue = _Swap()
    run = _Run(venue, [_market(5)], [_market(10)], [_market(5)])
    run.bars(100)
    venue.refuses = lambda _order: True
    run.bars(100)
    venue.refuses = lambda _order: False
    run.bars(100, 100)

    assert run.sent == [("buy", 5, None), ("buy", 5, None)]
    assert run.book() == 5


def test_of_five_replayed_bars_only_the_newest_sends() -> None:
    run = _Run(_Swap(), *[[_market(n)] for n in range(1, 6)])
    for number in range(5):
        run.step({_SWAP: 100}, newest=number == 4)

    assert run.sent == [("buy", 5, None)]


def test_a_close_decided_once_in_an_older_replayed_bar_goes_out_with_the_newest() -> None:
    run = _Run(_Swap(), [_market(2, _THIN)], [_market(0, _THIN)])
    run.step({_THIN: 0.5})
    for number in range(3):
        run.step({_THIN: 0.5}, newest=number == 2)

    assert [side for side, _, _ in run.sent] == ["buy", "sell"]
    assert run.book(_THIN) == 0


@pytest.mark.parametrize("instrument", [_OTHER, _THIN])
@pytest.mark.parametrize("closes", [False, True], ids=["entry", "close"])
def test_an_order_waits_for_a_bar_of_its_own_instrument(instrument: str, closes: bool) -> None:
    """A Polymarket market order lives one bar, counted from when the exchange was asked."""
    both: dict[str, _Price] = {_SWAP: 0.5, instrument: 0.5}
    run = _Run(_Swap(), [_market(2, instrument)], [_market(0 if closes else 4, instrument)])
    run.step(both)
    for _ in range(6):
        run.step({_SWAP: 0.5})
        assert run.sent == [("buy", 2, None)]
    run.step(both)

    assert run.sent[1:] == [("sell" if closes else "buy", 2, None)]


def test_a_refused_polymarket_order_gets_one_try() -> None:
    venue = _Swap()
    venue.refuses = lambda _order: True
    run = _Run(venue, [_market(2, _THIN)])
    for _ in range(3):
        run.step({_THIN: 0.5})
        assert len(run.sent) == 1


def test_a_limit_valid_for_one_bar_rests_one_bar() -> None:
    venue = _Swap()
    limit = replace(_limit(2, 90), valid_for=timedelta(minutes=1))
    run = _Run(venue, [limit])
    run.bars(100)
    assert len(venue.open) == 1
    run.bars(100)

    assert venue.open == []
    assert len(run.sent) == 1


@pytest.mark.parametrize("closes", [False, True], ids=["entry", "close"])
@pytest.mark.parametrize("event", ["kill switch", "pause", "halt"])
def test_what_happens_between_the_decision_and_the_sending_counts(event: str, closes: bool) -> None:
    """The kill switch stops everything. A pause and a halt stop what opens a position."""
    venue = _Swap()
    decision = [_market(2, _OTHER)] if event == "halt" else []
    run = _Run(venue, [_market(2)], [*decision, _market(0 if closes else 4)])
    run.step({_SWAP: 100, _OTHER: 100})
    assert run.sent == [("buy", 2, None)]
    venue.loses = lambda order: order.instrument_id == _OTHER
    adapter = run.adapter
    assert isinstance(adapter, LiveAdapter)
    run.strategy.then = {
        "kill switch": adapter.cancel_all_resting,
        "pause": run.engine.pause_signal_generation,
        "halt": lambda: None,
    }[event]
    run.step({_SWAP: 100, _OTHER: 100})

    sent = [o.side for o in venue.orders[1:] if o.instrument_id == _SWAP]
    assert sent == (["sell"] if closes and event != "kill switch" else [])


@pytest.mark.parametrize("answered", [True, False], ids=["accepted", "answer lost"])
def test_a_limit_on_its_way_when_the_kill_switch_comes_does_not_stay_open(answered: bool) -> None:
    """The stop runs on another thread and takes no lock."""
    venue = _Lists()
    run = _Run(venue, [_limit(2, 90)])
    adapter = run.adapter
    assert isinstance(adapter, LiveAdapter)

    def stop_comes(_order: Order) -> bool:
        adapter.cancel_all_resting()
        return not answered

    venue.loses = stop_comes
    run.bars(100)

    assert run.sent == [("buy", 2, 90)]
    assert venue.open == []
    assert adapter.halt is None


def test_a_stop_protects_the_position_from_the_first_quote_on() -> None:
    run = _Run(_Swap(), [_market(2), _stop(95)])
    run.bars(100)
    run.quote(94)

    assert run.sent == [("buy", 2, None), ("sell", 2, None)]
    assert run.book() == 0


def _trail(distance: int, hard: int) -> Signal:
    return replace(
        _market(0),
        order_type=SignalOrderType.TRAIL,
        trail_distance=D(distance),
        arm_distance=D(0),
        hard_stop_distance=D(hard),
    )


def test_a_trailing_stop_starts_from_the_entry_not_from_the_bar_before_it() -> None:
    run = _Run(_Swap(), [_market(2), _trail(10, 30)], frequency=Frequency.H_1)
    run.bars((100, 150, 90, 100))
    assert run.book() == 2
    run.bars((100, 101, 99, 100))
    assert run.book() == 2
    run.bars((100, 100, 88, 89))
    assert run.book() == 0


def test_the_hard_stop_sent_with_an_entry_covers_its_first_bar() -> None:
    run = _Run(_Swap(), [_market(2), _trail(1000, 5)])
    run.bars(100, (100, 100, 94, 94))

    assert run.sent == [("buy", 2, None), ("sell", 2, None)]
    assert run.book() == 0


def test_twap_is_refused_live_and_allowed_in_a_simulated_run() -> None:
    with pytest.raises(ValueError, match="twap"):
        _Run(_Swap(), policy="twap")
    _Run(_Swap(), adapter=SimulatedAdapter(), policy="twap")


@dataclass
class _Port:
    """The proposal store, and the owner who approves."""

    rows: dict[str, TradeProposal] = field(default_factory=dict)

    def create(self, proposal: TradeProposal) -> TransitionOutcome:
        self.rows[proposal.engine_order_id] = proposal
        return TransitionOutcome(proposal=proposal, moved=True)

    def get_by_engine_order(self, _user: str, _engine: str, key: str) -> TradeProposal | None:
        return self.rows.get(key)

    def supersede(
        self, _user: str, _engine: str, proposal_id: str, _reason: str
    ) -> TransitionOutcome:
        return TransitionOutcome(
            proposal=self.move(proposal_id, ProposalStatus.SUPERSEDED), moved=True
        )

    def move(self, proposal_id: str, status: ProposalStatus) -> TradeProposal:
        (key,) = [k for k, row in self.rows.items() if row.proposal_id == proposal_id]
        self.rows[key] = replace(self.rows[key], status=status)
        return self.rows[key]

    def of(self, status: ProposalStatus) -> list[TradeProposal]:
        return [row for row in self.rows.values() if row.status is status]


class _Broker(_Swap):
    execution_venue = LiveExecutionVenue("robinhood_equity")

    def __init__(self, port: _Port) -> None:
        super().__init__()
        self._port = port

    def submit_order(self, order: Order) -> OrderSubmission:
        (approved,) = self._port.of(ProposalStatus.APPROVED)
        self._port.move(approved.proposal_id, ProposalStatus.SUBMITTED)
        return super().submit_order(order)


def _confirmed(*decisions: list[Signal]) -> tuple[_Port, _Run]:
    port = _Port()
    venue = _Broker(port)
    gate = ConfirmGateAdapter(
        _live(venue),
        cast(Any, port),
        user_id="u",
        engine_id="e",
        clock=lambda: _T0,
    )
    return port, _Run(venue, *decisions, adapter=gate)


def test_a_proposal_is_made_once_in_the_step_that_decided() -> None:
    port, run = _confirmed([_limit(2, 100, _SHARE)])
    run.step({_SHARE: 100})
    (proposal,) = port.rows.values()
    assert (proposal.status, proposal.quantity) == (ProposalStatus.PENDING, 2)
    run.step({_SHARE: 100})
    assert list(port.rows.values()) == [proposal]

    port.move(proposal.proposal_id, ProposalStatus.APPROVED)
    run.step({_SHARE: 100})
    assert run.sent == [("buy", 2, 100)]
    assert run.book(_SHARE) == 2


def test_no_second_proposal_while_the_first_is_at_the_broker() -> None:
    port, run = _confirmed([_limit(2, 100, _SHARE)], [], [_limit(-3, 101, _SHARE)])
    run.step({_SHARE: 100.2})
    (first,) = port.rows.values()
    port.move(first.proposal_id, ProposalStatus.APPROVED)
    run.step({_SHARE: 100.2})
    assert run.sent == [("buy", 2, 100)]
    run.step({_SHARE: 100.2})
    assert len(port.rows) == 1

    port.move(first.proposal_id, ProposalStatus.FAILED)
    run.step({_SHARE: 100.2})
    assert len(port.of(ProposalStatus.PENDING)) == 1


@dataclass
class _Placed:
    client_id: str
    side: str
    quantity: Decimal
    limit: Decimal | None

    @property
    def done(self) -> bool:
        return self.limit is None


class _Account:
    """An exchange account over HTTP: a market order fills at 100, a limit rests."""

    def __init__(self) -> None:
        self.placed: list[_Placed] = []

    def place(self, order: _Placed) -> str:
        self.placed.append(order)
        return str(len(self.placed) - 1)

    @property
    def held(self) -> Decimal:
        return sum((o.quantity for o in self.placed if o.done), D(0))

    @property
    def locked(self) -> Decimal:
        return sum((o.quantity for o in self.placed if not o.done and o.side == "sell"), D(0))


class _Okx(_Account):
    def __init__(self, inst_id: str, contract: Decimal) -> None:
        super().__init__()
        self._inst_id = inst_id
        self._contract = contract

    def request(self, method: str, path: str, **sent: object) -> _Json:
        body, params = cast(Any, sent.get("json_body")), cast(Any, sent.get("params"))
        rows = self._post(body) if method == "POST" else self._get(path, params)
        return _Json({"code": "0", "msg": "", "data": rows})

    def _post(self, body: dict[str, str]) -> list[dict[str, str]]:
        limit = D(body["px"]) if "px" in body else None
        size = D(body["sz"]) * self._contract
        placed = _Placed(body["clOrdId"], body["side"], size, limit)
        return [{"sCode": "0", "sMsg": "", "ordId": self.place(placed)}]

    def _get(self, path: str, params: dict[str, str] | None) -> list[dict[str, object]]:
        swap = self._inst_id.endswith("SWAP")
        same = {"instId": self._inst_id, "instType": "SWAP" if swap else "SPOT"}
        if path == "/api/v5/account/config":
            return [{"posMode": "net_mode"}]
        if path == "/api/v5/public/instruments":
            steps = dict.fromkeys(["lotSz", "minSz", "tickSz"], "0.01")
            return [{**steps, "ctType": "linear", "ctVal": str(self._contract), "ctMult": "1"}]
        if path == "/api/v5/account/balance":
            coins = {"availBal": str(self.held - self.locked), "frozenBal": str(self.locked)}
            detail = {"ccy": "BTC", "cashBal": str(self.held), **coins}
            return [{"details": [] if swap else [detail]}]
        contracts = str(self.held / self._contract)
        if path == "/api/v5/account/positions":
            return [{**same, "pos": contracts, "avgPx": "100", "last": "100"}] if swap else []
        assert params is not None
        order = self.placed[int(params["ordId"])]
        size = str(order.quantity / self._contract) if order.done else "0"
        if path == "/api/v5/trade/fills":
            fill = {"tradeId": "t", "fillPx": "100", "fillSz": size, "fee": "0", "feeCcy": "USDT"}
            return [{**same, **fill, "ts": "1796137200000"}] if order.done else []
        state = "filled" if order.done else "live"
        return [{**same, "state": state, "accFillSz": size, "avgPx": "100" if order.done else ""}]


class _Coinbase(_Account):
    def request(self, method: str, path: str, **sent: object) -> _Json:
        body, params = cast(Any, sent.get("json_body")), cast(Any, sent.get("params"))
        return _Json(self._post(body) if method == "POST" else self._get(path, params))

    def _post(self, body: dict[str, Any]) -> dict[str, object]:
        (terms,) = body["order_configuration"].values()
        limit = D(terms["limit_price"]) if "limit_price" in terms else None
        placed = _Placed(
            body["client_order_id"], body["side"].lower(), D(terms["base_size"]), limit
        )
        return {"success": True, "success_response": {"order_id": self.place(placed)}}

    def _get(self, path: str, params: dict[str, str] | None) -> dict[str, object]:
        if "/products/" in path:
            return {"base_increment": "0.01", "price_increment": "0.01"}
        if path.endswith("/accounts"):
            free = {"value": str(self.held - self.locked)}
            account = {"currency": "BTC", "available_balance": free}
            hold = {"value": str(self.locked)}
            return {"accounts": [{**account, "hold": hold}], "has_next": False, "cursor": ""}
        if path.endswith("/historical/batch"):
            return {"orders": [], "has_next": False}
        if path.endswith("/fills"):
            assert params is not None
            order = self.placed[int(params["order_ids"])]
            fill = {"trade_id": "t", "product_id": "BTC-USD", "size": str(order.quantity)}
            time_and_price = {"trade_time": _T0.isoformat(), "price": "100", "commission": "0"}
            return {"fills": [{**fill, **time_and_price}] if order.done else [], "cursor": ""}
        order = self.placed[int(path.rsplit("/", 1)[1])]
        if order.done:
            size = str(order.quantity)
            row = {"status": "FILLED", "filled_size": size, "average_filled_price": "100"}
        else:
            row = {"status": "OPEN", "filled_size": "0", "average_filled_price": ""}
        return {"order": row}


def _alpaca() -> tuple[ExchangeAdapter, Callable[[], list[tuple[str, Decimal, Decimal | None]]]]:
    account = _AlpacaAccount(None)
    adapter = AlpacaExchangeAdapter(
        account=AlpacaOwnerAccount(AlpacaEnv.PAPER, "t", "n", (_COIN,), ()),
        http_client=account,
        clock=SimpleNamespace(monotonic=time.monotonic, sleep=lambda _seconds: None),
    )
    return adapter, lambda: [
        (r["side"], D(r["qty"]), None if r["limit_price"] is None else D(r["limit_price"]))
        for r in account.rows
    ]


def _over_http(
    adapter: OKXExchangeAdapter | CoinbaseExchangeAdapter, account: _Okx | _Coinbase
) -> tuple[ExchangeAdapter, Callable[[], list[tuple[str, Decimal, Decimal | None]]]]:
    cast(Any, adapter)._request = account.request
    return adapter, lambda: [(o.side, o.quantity, o.limit) for o in account.placed]


def _okx() -> OKXExchangeAdapter:
    return OKXExchangeAdapter(api_key="k", api_secret="s", passphrase="p")


@pytest.mark.parametrize(
    ("instrument", "connect"),
    [
        (_COIN, _alpaca),
        ("okx_spot:BTC-USDT", lambda: _over_http(_okx(), _Okx("BTC-USDT", D(1)))),
        (_SWAP, lambda: _over_http(_okx(), _Okx("BTC-USDT-SWAP", D("0.1")))),
        (
            _COIN,
            lambda: _over_http(CoinbaseExchangeAdapter(api_key="k", api_secret="s"), _Coinbase()),
        ),
    ],
    ids=["alpaca", "okx spot", "okx swap", "coinbase"],
)
def test_entry_and_take_profit_reach_the_exchange_in_the_deciding_step(
    instrument: str,
    connect: Callable[
        [], tuple[ExchangeAdapter, Callable[[], list[tuple[str, Decimal, Decimal | None]]]]
    ],
) -> None:
    exchange, sent = connect()
    decision = [_market(2, instrument), _limit(0, 110, instrument)]
    run = _Run(_Swap(), decision, adapter=_live(exchange))

    run.step({instrument: 100})
    assert sent() == [("buy", 2, None), ("sell", 2, 110)]
    assert run.book(instrument) == 2
    run.step({instrument: 100})
    assert len(sent()) == 2


class _SimulatedCrashError(RuntimeError):
    """Raised by a failing persistence seam to simulate a process crash mid-step."""


class _CrashableState(StateManager):
    """``StateManager`` that can die right before saving a trade, pending snapshot or clear."""

    def __init__(self, storage_path: Path, *, crash_at: str | None = None) -> None:
        super().__init__(storage_path=storage_path)
        self.crash_at = crash_at
        self.events: list[str] = []

    def save_trade(self, trade: Trade) -> None:
        self.events.append("save_trade")
        if self.crash_at == "before_save_trade":
            raise _SimulatedCrashError("died before save_trade")
        super().save_trade(trade)

    def save_pending_orders_snapshot(self, snapshot: dict[str, object]) -> None:
        self.events.append("save_pending")
        if self.crash_at == "before_save_pending_after_trade" and "save_trade" in self.events:
            raise _SimulatedCrashError("died after save_trade, before pending snapshot")
        if self.crash_at == "before_save_pending":
            raise _SimulatedCrashError("died before pending snapshot")
        super().save_pending_orders_snapshot(snapshot)

    def clear_inflight_order(self, engine_order_id: str) -> None:
        self.events.append("clear_inflight")
        if self.crash_at == "before_clear_inflight":
            raise _SimulatedCrashError("died before clear_inflight")
        super().clear_inflight_order(engine_order_id)


class _LookupVenue(_Swap):
    """Venue that resolves filled and open orders by client id, and can hide positions."""

    def __init__(self) -> None:
        super().__init__()
        self.positions_fail = False

    def get_positions(self) -> dict[str, VenuePosition]:
        if self.positions_fail:
            raise RuntimeError("venue positions temporarily unavailable")
        return super().get_positions()

    def get_order_by_client_id(
        self, instrument_id: str, client_order_id: str
    ) -> RecoveredVenueOrder | None:
        for order in reversed(self.orders):
            if order.order_id != client_order_id or order.instrument_id != instrument_id:
                continue
            status = self.get_order_status(order.order_id)
            return RecoveredVenueOrder(
                exchange_order_id=order.order_id,
                instrument_id=instrument_id,
                side=order.side,
                quantity=order.quantity,
                limit_price=order.limit_price,
                status=status.status,
                filled_quantity=status.filled_quantity,
            )
        return None


def _durable_engine(
    venue: _LookupVenue,
    state: StateManager,
    *decisions: list[Signal],
    seed_from_venue: bool = False,
    policy: LiveAdapterPolicy | None = None,
) -> tuple[TradingEngine, LiveAdapter]:
    waited = [0.0]

    def sleep(seconds: float) -> None:
        waited[0] += seconds

    adapter = LiveAdapter(
        ExecutionEngine(venue),
        policy=policy or LiveAdapterPolicy(),
        state_manager=state,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(fill_timeout_seconds=0.0, sleeper=sleep, clock=lambda: waited[0]),
    )
    engine = TradingEngine(
        strategy=_Script(*decisions),
        execution_adapter=adapter,
        config=EngineConfig(
            initial_capital=D(100_000),
            primary_frequency=Frequency.M_1.value,
            frequencies=[Frequency.M_1.value],
            limit_order_ttl_bars=4,
            fill_timeout_seconds=5.0,
        ),
        attachments=EngineAttachments(state_persistence=state),
    )
    _, restored_trades = state.recover()
    for trade in restored_trades:
        engine._tracker.apply_trade(trade)
    engine._trades.extend(restored_trades)
    restored_pending = state.recover_pending_orders()
    if restored_pending is not None:
        engine._exchange.restore(restored_pending)
    adapter.reconcile_at_startup(engine)
    if seed_from_venue:
        for inst, pos in venue.get_positions().items():
            current = engine._tracker.get_position_quantity(inst)
            delta = pos.quantity - current
            if delta != 0:
                engine._tracker.apply_trade(
                    Trade(
                        trade_id="seed",
                        instrument_id=inst,
                        timestamp=_T0,
                        quantity=delta,
                        price=D(100),
                        fees=D(0),
                    )
                )
    return engine, adapter


def _bar_at(step_number: int, price: float = 100.0) -> Bar:
    return Bar(
        _SWAP,
        _T0 + step_number * FREQUENCY_DELTAS[Frequency.M_1],
        Frequency.M_1,
        price,
        price,
        price,
        price,
        volume=1_000.0,
        trade_count=1,
        is_sealed=True,
    )


def _book_qty(engine: TradingEngine) -> Decimal:
    pos = engine.portfolio.positions.get(_SWAP)
    return D(0) if pos is None else pos.quantity


@pytest.mark.parametrize(
    "crash_at",
    ["before_save_trade", "before_save_pending_after_trade", "before_clear_inflight"],
)
@pytest.mark.parametrize("seed_from_venue", [False, True], ids=["ledger_only", "venue_seeded"])
@pytest.mark.parametrize("repeat_signal", [True, False], ids=["repeats_target", "says_nothing"])
@pytest.mark.parametrize("order_kind", ["market", "limit"])
def test_crash_between_send_and_save_never_double_buys_or_double_books(
    tmp_path: Path,
    crash_at: str,
    seed_from_venue: bool,
    repeat_signal: bool,
    order_kind: str,
) -> None:
    venue = _LookupVenue()
    signal = _market(2) if order_kind == "market" else _limit(2, 100)
    state_dir = tmp_path / "state"

    crashed_state = _CrashableState(state_dir, crash_at=crash_at)
    engine1, _ = _durable_engine(venue, crashed_state, [signal])
    with pytest.raises(_SimulatedCrashError):
        engine1.process_step([_bar_at(0)])
    # In-flight record stays durable whenever the process crashes before the clear step.
    assert len(crashed_state.recover_inflight_orders()) == 1
    crashed_state.close()

    recovered_state = _CrashableState(state_dir)
    restart_decisions = [[signal]] if repeat_signal else [[]]
    engine2, adapter2 = _durable_engine(
        venue, recovered_state, *restart_decisions, seed_from_venue=seed_from_venue
    )
    engine2.process_step([_bar_at(1)])
    engine2.process_step([_bar_at(2)])

    assert len(venue.orders) == 1
    assert venue.held[_SWAP] == D(2)
    assert _book_qty(engine2) == D(2)
    assert adapter2.halt is None
    assert recovered_state.recover_inflight_orders() == {}
    assert engine2.pending_order_count == 0
    recovered_state.close()


def test_crash_before_save_trade_with_unreadable_venue_positions_halts_instead_of_double_buying(
    tmp_path: Path,
) -> None:
    venue = _LookupVenue()
    state_dir = tmp_path / "state"

    crashed_state = _CrashableState(state_dir, crash_at="before_save_trade")
    engine1, _ = _durable_engine(venue, crashed_state, [_market(2)])
    with pytest.raises(_SimulatedCrashError):
        engine1.process_step([_bar_at(0)])
    crashed_state.close()

    venue.positions_fail = True
    recovered_state = _CrashableState(state_dir)
    engine2, adapter2 = _durable_engine(venue, recovered_state, [_market(2)], [_market(2)])
    engine2.process_step([_bar_at(1)])
    engine2.process_step([_bar_at(2)])

    assert len(venue.orders) == 1
    assert adapter2.halt is not None
    assert len(recovered_state.recover_inflight_orders()) == 1
    recovered_state.close()


def test_clean_sending_pass_persists_trade_then_queue_then_clears_inflight(
    tmp_path: Path,
) -> None:
    venue = _LookupVenue()
    state = _CrashableState(tmp_path / "state")
    engine, _ = _durable_engine(venue, state, [_market(2)])

    engine.process_step([_bar_at(0)])

    assert len(venue.orders) == 1
    assert _book_qty(engine) == D(2)
    assert state.recover_inflight_orders() == {}
    _, saved_trades = state.recover()
    assert [t.quantity for t in saved_trades] == [D(2)]
    save_trade_idx = state.events.index("save_trade")
    clear_idx = state.events.index("clear_inflight")
    pending_after_trade = [
        i for i, e in enumerate(state.events) if e == "save_pending" and i > save_trade_idx
    ]
    assert pending_after_trade
    assert save_trade_idx < pending_after_trade[0] < clear_idx
    state.close()


@pytest.mark.parametrize("repeat_signal", [True, False], ids=["repeats_target", "says_nothing"])
@pytest.mark.parametrize("order_kind", ["market", "limit"])
def test_two_crash_recovery_retirement_never_double_buys(
    tmp_path: Path,
    repeat_signal: bool,
    order_kind: str,
) -> None:
    """Process 1 crashes after save_trade before save_pending; Process 2 crashes before
    save_pending while retiring the IN_BOOK order in _settle_held_orders; Process 3 must still
    observe the durable in-flight record, persist the queue before clearing it, and never submit
    a duplicate buy."""
    venue = _LookupVenue()
    signal = _market(2) if order_kind == "market" else _limit(2, 100)
    state_dir = tmp_path / "state"

    state1 = _CrashableState(state_dir, crash_at="before_save_pending_after_trade")
    engine1, _ = _durable_engine(venue, state1, [signal])
    with pytest.raises(_SimulatedCrashError):
        engine1.process_step([_bar_at(0)])
    assert len(state1.recover_inflight_orders()) == 1
    state1.close()

    restart_decisions = [[signal]] if repeat_signal else [[]]
    state2 = _CrashableState(state_dir, crash_at="before_save_pending")
    engine2, _ = _durable_engine(venue, state2, *restart_decisions)
    with pytest.raises(_SimulatedCrashError):
        engine2.process_step([_bar_at(1)])
    assert len(state2.recover_inflight_orders()) == 1
    assert "clear_inflight" not in state2.events
    state2.close()

    state3 = _CrashableState(state_dir)
    engine3, adapter3 = _durable_engine(venue, state3, *restart_decisions)
    engine3.process_step([_bar_at(1)])
    engine3.process_step([_bar_at(2)])

    assert len(venue.orders) == 1
    assert venue.held[_SWAP] == D(2)
    assert _book_qty(engine3) == D(2)
    assert adapter3.halt is None
    assert state3.recover_inflight_orders() == {}
    assert engine3.pending_order_count == 0
    assert state3.events.index("save_pending") < state3.events.index("clear_inflight")
    state3.close()


class _UnwrappedLiveAdapter:
    """Live adapter without ``SentOrderTracker`` (fills queued orders on the step)."""

    is_simulated = False
    is_paper = False

    def __init__(self, inner: LiveAdapter) -> None:
        self._inner = inner

    def try_fill_market_order(
        self, request: MarketFillRequest, bar: Bar, timestamp: datetime
    ) -> FillResult:
        return self._inner.try_fill_market_order(request, bar, timestamp)

    def try_fill_market_order_on_close(
        self,
        instrument_id: str,
        order_id: str,
        quantity: Decimal,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        return self._inner.try_fill_market_order_on_close(
            instrument_id, order_id, quantity, bar, timestamp
        )

    def try_fill_limit_order(
        self, request: LimitFillRequest, bar: Bar, timestamp: datetime
    ) -> FillResult:
        return self._inner.try_fill_limit_order(request, bar, timestamp)

    def try_fill_stop_order(
        self, request: StopFillRequest, bar: Bar, timestamp: datetime
    ) -> FillResult:
        return self._inner.try_fill_stop_order(request, bar, timestamp)

    def cancel_order(self, order_id: str) -> bool:
        return self._inner.cancel_order(order_id)

    def settle_held_orders(self, position_of: Callable[[str], Decimal]) -> list[Any]:
        return self._inner.settle_held_orders(position_of)

    def confirm_fills_saved(self) -> None:
        self._inner.confirm_fills_saved()


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
def test_item_2058_trailing_stop_starts_at_entry_not_bar_high_low(side: int) -> None:
    """Example 2058: trail 5, bar 100/106/100/100 (or 100/100/94/100 short), next bar 100: hold."""
    entry_bar = (100, 106, 100, 100) if side > 0 else (100, 100, 94, 100)
    stop_bar = (100, 100, 94, 94) if side > 0 else (100, 106, 100, 100)
    trail = _trail(5, 30)
    run = _Run(_Swap(), [_market(2 * side), trail], [trail], [trail], frequency=Frequency.H_1)

    run.bars(entry_bar)
    state = run.engine._protective_exit.get_state(_SWAP)
    assert run.book() == 2 * side
    assert state is not None
    assert (state.highest_since_entry, state.lowest_since_entry) == (D(100), D(100))

    run.bars(100)
    assert run.book() == 2 * side

    run.bars(stop_bar)
    assert run.book() == 0


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
def test_item_2058_trailing_stop_without_sent_order_tracker_ignores_sending_bar(
    side: int,
) -> None:
    """A live adapter without SentOrderTracker fills at the close of bar 1 in _settle_step_orders;
    bar 1's extreme before that close must not ratchet the trail."""
    venue = _Swap()
    live = _live(venue)
    trail = _trail(5, 30)
    run = _Run(
        venue,
        [_market(2 * side), trail],
        [trail],
        [trail],
        [trail],
        adapter=cast(ExecutionAdapter, _UnwrappedLiveAdapter(live)),
        frequency=Frequency.H_1,
    )
    sending_bar = (100, 106, 100, 100) if side > 0 else (100, 100, 94, 100)
    stop_bar = (100, 100, 94, 94) if side > 0 else (100, 106, 100, 100)

    run.bars(100)
    assert run.book() == 0

    run.bars(sending_bar)
    state = run.engine._protective_exit.get_state(_SWAP)
    assert run.book() == 2 * side
    assert state is not None
    assert (state.highest_since_entry, state.lowest_since_entry) == (D(100), D(100))

    run.bars(100)
    assert run.book() == 2 * side

    run.bars(stop_bar)
    assert run.book() == 0


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
def test_item_2058_book_exit_answers_arms_trailing_stop_from_entry(side: int) -> None:
    """A held entry fill booked via ``book_exit_answers`` starts its trail at entry."""
    venue = _LookupVenue()
    venue.loses = lambda _order: True
    trail = _trail(5, 30)
    run = _Run(venue, [_market(2 * side), trail], [trail], [trail], frequency=Frequency.H_1)

    run.bars(100)
    assert run.book() == 0

    venue.loses = lambda _order: False
    cast(LiveAdapter, run.adapter).reconcile(threading.Lock())
    booked = run.engine.book_exit_answers()
    assert len(booked) == 1
    assert run.book() == 2 * side

    state = run.engine._protective_exit.get_state(_SWAP)
    assert state is not None
    assert (state.highest_since_entry, state.lowest_since_entry) == (D(100), D(100))

    run.bars((100, 101, 99, 100))
    assert run.book() == 2 * side

    stop_bar = (100, 100, 94, 94) if side > 0 else (100, 106, 100, 100)
    run.bars(stop_bar)
    assert run.book() == 0


def _stop_limit(stop_price: int, limit_price: int) -> Signal:
    return replace(_stop(stop_price), limit_price=D(limit_price))


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
@pytest.mark.parametrize("exit_kind", ["stop", "stop_limit", "take_profit"])
@pytest.mark.parametrize("order_first", ["entry_first", "exit_first"])
def test_item_1991_exit_beside_new_entry_after_protective_exit_is_placed_same_bar(
    side: int, exit_kind: str, order_first: str
) -> None:
    """After a protective stop closes a position in live, a stop, stop-limit or take-profit
    emitted beside a new entry on that same bar is placed for the new position on the venue."""
    entry_price = 100
    exit_bar = 94 if side > 0 else 106
    tp_price = exit_bar + 10 * side
    stop_price = exit_bar - 5 * side
    stop_limit_price = exit_bar - 6 * side
    if exit_kind == "stop":
        exit_signal = _stop(stop_price)
        trigger_bar: _Price = stop_limit_price
        expected_stop_sent = ("sell" if side > 0 else "buy", D(2), None)
    elif exit_kind == "stop_limit":
        exit_signal = _stop_limit(stop_price, stop_limit_price)
        trigger_bar = stop_limit_price
        expected_stop_sent = ("sell" if side > 0 else "buy", D(2), D(stop_limit_price))
    else:
        exit_signal = _limit(0, tp_price)
        trigger_bar = tp_price
        expected_stop_sent = None

    reentry = _market(2 * side)
    same_bar_decision = (
        [reentry, exit_signal] if order_first == "entry_first" else [exit_signal, reentry]
    )
    trail = _trail(1000, 5)
    venue = _Swap()
    run = _Run(
        venue,
        [_market(2 * side), trail],
        same_bar_decision + [_trail(1000, 20)],
        frequency=Frequency.H_1,
    )

    run.bars(entry_price)
    assert run.book() == 2 * side

    run.bars(exit_bar)
    assert run.book() == 2 * side
    close_side = "sell" if side > 0 else "buy"
    open_side = "buy" if side > 0 else "sell"
    if exit_kind == "take_profit":
        assert run.sent == [
            (open_side, D(2), None),
            (close_side, D(2), None),
            (open_side, D(2), None),
            (close_side, D(2), D(tp_price)),
        ]
    else:
        assert run.sent == [
            (open_side, D(2), None),
            (close_side, D(2), None),
            (open_side, D(2), None),
        ]
        stops = [o for o in run.engine._exchange.open_orders() if o.order_type is _STOP]
        assert len(stops) == 1
        assert stops[0].quantity == D(-2 * side)
        assert stops[0].trigger_price == D(stop_price)

    run.bars(trigger_bar)
    assert run.book() == 0
    if expected_stop_sent is not None:
        assert run.sent[-1] == expected_stop_sent


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
def test_item_1991_market_close_after_protective_exit_stays_refused(side: int) -> None:
    """A standalone MARKET(0) exit after a protective exit closes on the same bar stays
    suppressed (never opens a duplicate close or flip)."""
    close_bar = 94 if side > 0 else 106
    venue = _Swap()
    run = _Run(
        venue,
        [_market(2 * side), _trail(1000, 5)],
        [_market(0)],
        frequency=Frequency.H_1,
    )
    run.bars(100, close_bar)
    assert run.book() == 0
    close_side = "sell" if side > 0 else "buy"
    open_side = "buy" if side > 0 else "sell"
    assert run.sent == [(open_side, D(2), None), (close_side, D(2), None)]


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
def test_item_1991_exit_beside_new_entry_after_strategy_stop_is_placed_same_bar(
    side: int,
) -> None:
    """After a strategy STOP closes on bar 1, a new entry alongside take-profit and stop on
    bar 1 places both for the new position on the recording venue."""
    close_bar = 94 if side > 0 else 106
    new_tp = close_bar + 10 * side
    new_stop = close_bar - 5 * side
    venue = _Swap()
    run = _Run(
        venue,
        [_market(2 * side), _stop(95 if side > 0 else 105)],
        [_limit(0, new_tp), _stop(new_stop), _market(2 * side)],
        frequency=Frequency.H_1,
    )
    run.bars(100, close_bar)
    assert run.book() == 2 * side
    open_side = "buy" if side > 0 else "sell"
    close_side = "sell" if side > 0 else "buy"
    assert run.sent == [
        (open_side, D(2), None),
        (close_side, D(2), None),
        (open_side, D(2), None),
        (close_side, D(2), D(new_tp)),
    ]
    stops = [o for o in run.engine._exchange.open_orders() if o.order_type is _STOP]
    assert len(stops) == 1
    assert stops[0].quantity == D(-2 * side)


class _DelayedLimitFillVenue(_LookupVenue):
    """Tracks cancels and can have a waiting limit order already fill when cancel is attempted."""

    def __init__(self) -> None:
        super().__init__()
        self.cancelled_ids: list[str] = []
        self.fill_limit_on_cancel = False

    def cancel_order(self, order_id: str) -> bool:
        self.cancelled_ids.append(order_id)
        for order in self.orders:
            if (
                order.order_id == order_id
                and order.limit_price is not None
                and self.fill_limit_on_cancel
                and order.order_id not in self.fills
            ):
                side = order.quantity if order.side == "buy" else -order.quantity
                self.held[order.instrument_id] = self.held.get(order.instrument_id, D(0)) + side
                self.fills[order.order_id] = Fill(
                    order.order_id,
                    order.order_id,
                    order.instrument_id,
                    _T0,
                    order.quantity,
                    order.limit_price,
                    D(0),
                )
                return False
        return super().cancel_order(order_id)


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
@pytest.mark.parametrize("held_before", [0, 2], ids=["from_flat", "from_held"])
def test_item_1969_stop_covers_waiting_limit_without_oversizing_before_fill(
    side: int, held_before: int
) -> None:
    """In live, a STOP order covers held units plus any waiting entry LIMIT; if triggered before
    the limit fills, only what is held goes to the venue; if the limit fills first, all units
    are protected."""
    venue = _DelayedLimitFillVenue()
    limit_entry = _limit(5 * side, 97 if side > 0 else 103)
    stop_exit = _stop(95 if side > 0 else 105)
    decisions = (
        [[_market(held_before * side)], [limit_entry, stop_exit], [stop_exit], [stop_exit]]
        if held_before
        else [[limit_entry, stop_exit], [stop_exit], [stop_exit]]
    )
    run = _Run(venue, *decisions, frequency=Frequency.H_1)

    if held_before:
        run.bars(100)
        assert run.book() == held_before * side
    run.bars(100)
    stops = [o for o in run.engine._exchange.open_orders() if o.order_type is _STOP]
    assert len(stops) == 1
    assert stops[0].quantity == D(-5 * side)

    # Next bar does not reach limit (97/103) or stop (95/105): stop must remain queued for limit.
    run.bars(99 if side > 0 else 101)
    assert len([o for o in run.engine._exchange.open_orders() if o.order_type is _STOP]) == 1

    # Quote hits stop BEFORE limit fills: venue receives ONLY what is held, never 5.
    run.quote(94 if side > 0 else 106)
    exit_side = "sell" if side > 0 else "buy"
    exits = [o for o in venue.orders if o.side == exit_side]
    if held_before == 0:
        assert exits == []
        assert run.book() == 0
    else:
        assert [(o.side, o.quantity) for o in exits] == [(exit_side, D(held_before))]
        assert run.book() == 0

    # When the limit fills BEFORE the stop triggers on a bar, all 5 units are stopped out.
    venue2 = _DelayedLimitFillVenue()
    decisions2 = (
        [[_market(held_before * side)], [limit_entry, stop_exit], [stop_exit], [stop_exit]]
        if held_before
        else [[limit_entry, stop_exit], [stop_exit], [stop_exit]]
    )
    run2 = _Run(venue2, *decisions2, frequency=Frequency.H_1)
    if held_before:
        run2.bars(100)
    run2.bars(100)
    fill_limit = (99, 99, 96, 96) if side > 0 else (101, 104, 101, 104)
    run2.bars(fill_limit)
    assert run2.book() == 5 * side
    trigger_stop = (96, 96, 94, 94) if side > 0 else (104, 106, 104, 104)
    run2.bars(trigger_stop)
    assert run2.book() == 0
    exits2 = sum((o.quantity for o in venue2.orders if o.side == exit_side), D(0))
    assert exits2 == D(5)


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
def test_item_1969_stop_limit_sized_to_held_then_raised_on_limit_fill(side: int) -> None:
    """When a STOP-LIMIT triggers while holding 2 and a waiting LIMIT of 3 fills, the venue
    receives 2 first, then raises by 3 without cancelling the old 2 stop, never selling twice."""
    venue = _DelayedLimitFillVenue()
    entry_limit = _limit(5 * side, 90 if side > 0 else 110)
    stop_trig = 95 if side > 0 else 105
    stop_cap = 96 if side > 0 else 104
    sl = replace(_stop(stop_trig), limit_price=D(stop_cap))
    run = _Run(
        venue,
        [_market(2 * side)],
        [entry_limit, sl],
        [sl],
        frequency=Frequency.H_1,
    )
    run.bars(100)
    assert run.book() == 2 * side

    run.bars(100)
    limit_order = [o for o in venue.orders if o.limit_price == D(90 if side > 0 else 110)][-1]

    # Stop triggers at 95 (long) / 105 (short) before limit price 96 / 104 is reached; meanwhile
    # the waiting limit filled +3 at the venue right before cancel landed.
    venue.fill_limit_on_cancel = True
    run.quote(stop_trig)
    exit_side = "sell" if side > 0 else "buy"
    stop_orders = [o for o in venue.orders if o.side == exit_side and o.limit_price == D(stop_cap)]
    # Initially sized to held (2); raise of 3 comes after limit fill settles; old 2 never cancelled.
    assert [o.quantity for o in stop_orders] == [D(2), D(3)]
    assert stop_orders[0].order_id not in venue.cancelled_ids
    assert limit_order.order_id in venue.fills
    assert run.book() == 5 * side

    # Once limit price 96 / 104 is crossed, both resting pieces fill cleanly (never oversold).
    run.bars(stop_cap)
    assert run.book() == 0
    assert venue.held[_SWAP] == 0
    total_exited = sum((o.quantity for o in stop_orders), D(0))
    assert total_exited == D(5)


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
def test_item_1969_refused_raise_keeps_old_stop_and_never_sells_twice(
    side: int, later: Callable[[float], None]
) -> None:
    """If the exchange refuses the raised portion (3), the old stop (2) stays in place, sells 2
    when reached, and the remaining 3 retries cleanly until flat without double-selling."""
    venue = _DelayedLimitFillVenue()
    entry_limit = _limit(5 * side, 90 if side > 0 else 110)
    stop_trig = 95 if side > 0 else 105
    stop_cap = 96 if side > 0 else 104
    sl = replace(_stop(stop_trig), limit_price=D(stop_cap))
    run = _Run(
        venue,
        [_market(2 * side)],
        [entry_limit, sl],
        [sl],
        [sl],
        frequency=Frequency.H_1,
    )
    run.bars(100, 100)

    venue.fill_limit_on_cancel = True
    venue.refuses = lambda order: order.quantity == D(3)
    run.quote(stop_trig)

    exit_side = "sell" if side > 0 else "buy"
    accepted_old = [
        o
        for o in venue.orders
        if o.side == exit_side and o.limit_price == D(stop_cap) and o.order_id not in venue.gone
    ]
    assert [o.quantity for o in accepted_old] == [D(2)]
    assert accepted_old[0].order_id not in venue.cancelled_ids

    # Price reaches 96 / 104 while raise is still refused: old 2 sells, leaving 3 held.
    run.bars(stop_cap)
    assert run.book() == 3 * side
    assert venue.held[_SWAP] == 3 * side

    # Exchange stops refusing: retry sells remaining 3, total exited = 5, book = 0.
    venue.refuses = lambda _order: False
    later(10)
    run.bars(stop_cap)
    assert run.book() == 0
    assert venue.held[_SWAP] == 0


@dataclass
class _Order1969:
    vid: str
    client_id: str
    side: str
    quantity: Decimal
    limit: Decimal | None
    reduce_only: bool = False
    filled: Decimal = field(default_factory=lambda: D(0))
    fill_price: Decimal = field(default_factory=lambda: D(0))
    canceled: bool = False
    created_at: str = field(default_factory=lambda: _T0.isoformat())


class _ExchangeBook1969:
    """In-memory order book backing the real exchange HTTP/gateway adapters for stop-lift tests."""

    def __init__(self, initial_price: Decimal | None = None) -> None:
        self.price = D(100) if initial_price is None else initial_price
        self.held = D(0)
        self.orders: list[_Order1969] = []
        self.cancelled_vids: set[str] = set()
        self.fill_limit_on_cancel = False
        self.refuse_size: Decimal | None = None

    @property
    def locked_sell(self) -> Decimal:
        return sum(
            (
                o.quantity
                for o in self.orders
                if o.filled == 0 and not o.canceled and o.side == "sell"
            ),
            D(0),
        )

    @property
    def available_sell(self) -> Decimal:
        return self.held - self.locked_sell

    def _fill(self, order: _Order1969, price: Decimal) -> None:
        order.filled = order.quantity
        order.fill_price = price
        self.held += order.quantity if order.side == "buy" else -order.quantity

    def settle_at_price(self) -> None:
        for order in self.orders:
            if order.filled > 0 or order.canceled or order.limit is None:
                continue
            crossed = (
                self.price <= order.limit if order.side == "buy" else self.price >= order.limit
            )
            if crossed:
                self._fill(order, order.limit)

    def submit(
        self,
        client_id: str,
        side: str,
        qty: Decimal,
        limit: Decimal | None,
        *,
        guard: str = "",
    ) -> str | None:
        """Accept or reject an order; ``guard`` is 'reduce' (perp) or 'spot' (balance hold)."""
        self.settle_at_price()
        if self.refuse_size is not None and qty == self.refuse_size:
            return None
        reduce_only = guard == "reduce"
        if reduce_only and qty > abs(self.held):
            return None
        if guard == "spot" and side == "sell" and qty > self.available_sell:
            return None
        vid = str(len(self.orders))
        order = _Order1969(vid, client_id, side, qty, limit, reduce_only=reduce_only)
        self.orders.append(order)
        if limit is None:
            self._fill(order, self.price)
        else:
            crossed = self.price <= limit if side == "buy" else self.price >= limit
            if crossed:
                self._fill(order, limit)
        return vid

    def cancel(self, vid: str) -> str:
        order = self.orders[int(vid)]
        if self.fill_limit_on_cancel and order.filled == 0 and not order.canceled and order.limit:
            self._fill(order, order.limit)
            return "filled"
        order.canceled = True
        self.cancelled_vids.add(vid)
        return "canceled"


class _Okx1969:
    def __init__(self, book: _ExchangeBook1969, inst_id: str, contract: Decimal) -> None:
        self.book = book
        self._inst_id = inst_id
        self._contract = contract

    def request(self, method: str, path: str, **sent: object) -> _Json:
        body, params = cast(Any, sent.get("json_body")), cast(Any, sent.get("params"))
        if method == "POST" and path == "/api/v5/trade/order":
            rows = self._post(path, body)
            if rows and rows[0].get("sCode") not in (None, "0"):
                return _Json({"code": "1", "msg": "refused", "data": rows}, 400)
            return _Json({"code": "0", "msg": "", "data": rows})
        rows = self._post(path, body) if method == "POST" else self._get(path, params)
        return _Json({"code": "0", "msg": "", "data": rows})

    def _post(self, path: str, body: dict[str, Any]) -> list[dict[str, str]]:
        if path == "/api/v5/trade/cancel-order":
            vid = body.get("ordId")
            if vid is None:
                vid = next(o.vid for o in self.book.orders if o.client_id == body.get("clOrdId"))
            res = self.book.cancel(str(vid))
            if res == "canceled":
                return [{"sCode": "0", "sMsg": "", "ordId": str(vid)}]
            return [{"sCode": "51400", "sMsg": "Order filled", "ordId": str(vid)}]
        swap = self._inst_id.endswith("SWAP")
        limit = D(body["px"]) if "px" in body else None
        size = D(body["sz"]) * self._contract
        reduce_only = bool(body.get("reduceOnly"))
        vid = self.book.submit(
            body["clOrdId"],
            body["side"],
            size,
            limit,
            guard="reduce" if reduce_only else ("" if swap else "spot"),
        )
        if vid is None:
            code = "51169" if reduce_only else "51008"
            return [{"sCode": code, "sMsg": "refused", "ordId": ""}]
        return [{"sCode": "0", "sMsg": "", "ordId": vid}]

    def _get(self, path: str, params: dict[str, str] | None) -> list[dict[str, object]]:
        self.book.settle_at_price()
        swap = self._inst_id.endswith("SWAP")
        same = {"instId": self._inst_id, "instType": "SWAP" if swap else "SPOT"}
        if path == "/api/v5/account/config":
            return [{"posMode": "net_mode"}]
        if path == "/api/v5/public/instruments":
            steps = dict.fromkeys(["lotSz", "minSz", "tickSz"], "0.01")
            return [{**steps, "ctType": "linear", "ctVal": str(self._contract), "ctMult": "1"}]
        if path == "/api/v5/account/balance":
            coins = {
                "availBal": str(self.book.available_sell),
                "frozenBal": str(self.book.locked_sell),
            }
            detail = {"ccy": "BTC", "cashBal": str(self.book.held), **coins}
            return [{"details": [] if swap else [detail]}]
        contracts = str(self.book.held / self._contract)
        if path == "/api/v5/account/positions":
            return (
                [{**same, "pos": contracts, "avgPx": "100", "last": str(self.book.price)}]
                if (swap and self.book.held != 0)
                else []
            )
        if path == "/api/v5/trade/order" and params is not None and "ordId" not in params:
            cl_id = params.get("clOrdId")
            order = next(o for o in self.book.orders if o.client_id == cl_id)
        else:
            assert params is not None
            order = self.book.orders[int(params["ordId"])]
        size = str(order.filled / self._contract) if order.filled > 0 else "0"
        if path == "/api/v5/trade/fills":
            fill = {
                "tradeId": f"t-{order.vid}",
                "fillPx": str(order.fill_price),
                "fillSz": size,
                "fee": "0",
                "feeCcy": "USDT",
            }
            return [{**same, **fill, "ts": "1796137200000"}] if order.filled > 0 else []
        state = "filled" if order.filled > 0 else ("canceled" if order.canceled else "live")
        px = str(order.fill_price) if order.filled > 0 else ""
        return [{**same, "state": state, "accFillSz": size, "avgPx": px}]


class _Coinbase1969:
    def __init__(self, book: _ExchangeBook1969) -> None:
        self.book = book

    def request(self, method: str, path: str, **sent: object) -> _Json:
        body, params = cast(Any, sent.get("json_body")), cast(Any, sent.get("params"))
        return _Json(self._post(path, body) if method == "POST" else self._get(path, params))

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, object]:
        if path == "/api/v3/brokerage/orders/batch_cancel":
            vid = str(body["order_ids"][0])
            res = self.book.cancel(vid)
            return {"results": [{"success": res == "canceled", "order_id": vid}]}
        (terms,) = body["order_configuration"].values()
        limit = D(terms["limit_price"]) if "limit_price" in terms else None
        vid = self.book.submit(
            body["client_order_id"],
            body["side"].lower(),
            D(terms["base_size"]),
            limit,
            guard="spot",
        )
        if vid is None:
            return {
                "success": False,
                "error_response": {"error": "INSUFFICIENT_FUND", "message": "refused"},
            }
        return {"success": True, "success_response": {"order_id": vid}}

    def _get(self, path: str, params: dict[str, str] | None) -> dict[str, object]:
        self.book.settle_at_price()
        if "/products/" in path:
            return {"base_increment": "0.01", "price_increment": "0.01"}
        if path.endswith("/accounts"):
            free = {"value": str(self.book.available_sell)}
            account = {"currency": "BTC", "available_balance": free}
            hold = {"value": str(self.book.locked_sell)}
            return {"accounts": [{**account, "hold": hold}], "has_next": False, "cursor": ""}
        if path.endswith("/historical/batch"):
            return {"orders": [], "has_next": False}
        if path.endswith("/fills"):
            assert params is not None
            order = self.book.orders[int(params["order_ids"])]
            fill = {
                "trade_id": f"t-{order.vid}",
                "product_id": "BTC-USD",
                "size": str(order.filled),
            }
            tp = {"trade_time": _T0.isoformat(), "price": str(order.fill_price), "commission": "0"}
            return {"fills": [{**fill, **tp}] if order.filled > 0 else [], "cursor": ""}
        order = self.book.orders[int(path.rsplit("/", 1)[1])]
        if order.filled > 0:
            row = {
                "status": "FILLED",
                "filled_size": str(order.filled),
                "average_filled_price": str(order.fill_price),
            }
        elif order.canceled:
            row = {"status": "CANCELLED", "filled_size": "0", "average_filled_price": ""}
        else:
            row = {"status": "OPEN", "filled_size": "0", "average_filled_price": ""}
        return {"order": row}


class _Alpaca1969(requests.Session):
    def __init__(self, book: _ExchangeBook1969, symbol: str = "AAPL") -> None:
        super().__init__()
        self.book = book
        self._symbol = symbol

    def _row(self, o: _Order1969) -> dict[str, Any]:
        status = "filled" if o.filled > 0 else ("canceled" if o.canceled else "new")
        return {
            "id": o.vid,
            "client_order_id": o.client_id,
            "symbol": self._symbol,
            "side": o.side,
            "qty": str(o.quantity),
            "type": "market" if o.limit is None else "limit",
            "limit_price": None if o.limit is None else str(o.limit),
            "status": status,
            "filled_qty": str(o.filled),
            "filled_avg_price": str(o.fill_price) if o.filled > 0 else None,
            **dict.fromkeys(["created_at", "filled_at", "canceled_at"], o.created_at),
        }

    def request(self, method: str, url: str, *args: object, **kwargs: object) -> _Json:
        self.book.settle_at_price()
        path = urlsplit(url).path
        params = cast(dict[str, str], kwargs.get("params") or {})
        if method == "GET":
            if path == "/v2/account":
                return _Json({"shorting_enabled": True})
            if path.startswith("/v2/positions"):
                pos = {
                    "symbol": self._symbol,
                    "side": "long" if self.book.held >= 0 else "short",
                    "qty": str(self.book.held),
                    "qty_available": str(self.book.available_sell),
                    "avg_entry_price": "100",
                    "current_price": str(self.book.price),
                }
                if path.endswith("positions"):
                    return _Json([pos] if self.book.held != 0 else [])
                return _Json(pos, 200 if self.book.held != 0 else 404)
            if path == "/v2/orders":
                return _Json(
                    [self._row(o) for o in self.book.orders if o.filled == 0 and not o.canceled]
                )
            client_id = params.get("client_order_id")
            matched = [
                o
                for o in self.book.orders
                if client_id == o.client_id or path.endswith(f"/{o.vid}")
            ]
            return _Json(self._row(matched[0])) if matched else _Json({}, 404)
        if method == "DELETE" and path.startswith("/v2/orders/"):
            vid = path.rsplit("/", 1)[1]
            res = self.book.cancel(vid)
            return _Json({}, 204 if res == "canceled" else 422)
        sent = cast(dict[str, Any], kwargs.get("json") or {})
        limit = D(sent["limit_price"]) if "limit_price" in sent else None
        vid = self.book.submit(
            sent["client_order_id"],
            sent["side"],
            D(sent["qty"]),
            limit,
            guard="spot",
        )
        if vid is None:
            return _Json({"message": "refused"}, 403)
        return _Json(self._row(self.book.orders[int(vid)]))


def _robinhood_1969(monkeypatch: pytest.MonkeyPatch, book: _ExchangeBook1969) -> ExchangeAdapter:
    def _row(o: _Order1969) -> dict[str, Any]:
        state = "filled" if o.filled > 0 else ("cancelled" if o.canceled else "queued")
        return {
            "id": o.vid,
            "symbol": "AAPL",
            "side": o.side,
            "quantity": str(o.quantity),
            "type": "market" if o.limit is None else "limit",
            "price": None if o.limit is None else str(o.limit),
            "state": state,
            "cumulative_quantity": str(o.filled),
            "average_price": str(o.fill_price) if o.filled > 0 else None,
            "created_at": o.created_at,
            "updated_at": o.created_at,
        }

    def handle(request: httpx.Request) -> httpx.Response:
        book.settle_at_price()
        params = json.loads(request.content)["params"]
        tool = params["name"]
        args = params.get("arguments") or {}
        if tool == "get_portfolio":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "data": {
                            "account_number": "RH1",
                            "equity": "1000",
                            "cash": "1000",
                            "buying_power": "1000",
                        }
                    }
                },
            )
        if tool == "get_equity_positions":
            pos = [{"symbol": "AAPL", "quantity": str(book.held)}] if book.held != 0 else []
            return httpx.Response(200, json={"result": {"data": pos}})
        if tool == "get_equity_orders":
            rows = [_row(o) for o in book.orders]
            return httpx.Response(200, json={"result": {"data": rows}})
        if tool == "place_equity_order":
            limit = D(str(args["limit_price"])) if args.get("limit_price") is not None else None
            vid = book.submit(
                f"rh-{len(book.orders)}",
                str(args["side"]),
                D(str(args["quantity"])),
                limit,
            )
            if vid is None:
                return httpx.Response(
                    200, json={"result": {"data": {"success": False, "error": "refused"}}}
                )
            return httpx.Response(200, json={"result": {"data": {"id": vid, "state": "queued"}}})
        if tool == "cancel_equity_order":
            book.cancel(str(args["order_id"]))
            return httpx.Response(200, json={"result": {"data": {"accepted": True}}})
        raise AssertionError(f"unexpected MCP tool {tool}")

    monkeypatch.setattr(time, "sleep", lambda _s: None)
    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    return RobinhoodExchangeAdapter(
        broker=RobinhoodMCPAdapter(token="token"),
        account_id="RH1",
        user_id="u1",
        instrument_ids=[_SHARE],
        authorization_store=TradingAuthorizationStore(lambda _u: None),
    )


class _PolyGateway1969:
    def __init__(self, book: _ExchangeBook1969) -> None:
        self.book = book

    def submit_mutation(self, request: GatewaySubmitOrderRequest) -> GatewayMutationOutcome:
        limit = D(str(request.price))
        vid = self.book.submit(
            f"pm-{len(self.book.orders)}",
            request.side.lower(),
            D(str(request.size)),
            limit,
        )
        if vid is None:
            return GatewayMutationOutcome(
                status=GatewayMutationStatus.DECLINED,
                venue_order_id=None,
                http_status=400,
                detail="refused",
            )
        return GatewayMutationOutcome(
            status=GatewayMutationStatus.ACCEPTED,
            venue_order_id=vid,
            http_status=200,
            detail="ok",
        )

    def cancel_mutation(self, request: GatewayCancelOrderRequest) -> GatewayMutationOutcome:
        res = self.book.cancel(request.venue_order_id)
        raw = (
            {"canceled": [request.venue_order_id]}
            if res == "canceled"
            else {"not_canceled": {request.venue_order_id: "order already matched"}}
        )
        return GatewayMutationOutcome(
            status=GatewayMutationStatus.ACCEPTED,
            venue_order_id=request.venue_order_id,
            http_status=200,
            detail=res,
            raw_response=raw,
        )

    def read_open_orders(self) -> GatewayReadPayload:
        self.book.settle_at_price()
        rows = [
            {"id": o.vid, "status": "LIVE", "size_matched": "0"}
            for o in self.book.orders
            if o.filled == 0 and not o.canceled
        ]
        return GatewayReadPayload(payload=rows)

    def read_order(self, venue_order_id: str) -> GatewayReadPayload:
        self.book.settle_at_price()
        o = self.book.orders[int(venue_order_id)]
        status = "MATCHED" if o.filled > 0 else ("CANCELED" if o.canceled else "LIVE")
        return GatewayReadPayload(
            payload={"id": o.vid, "status": status, "size_matched": str(o.filled)}
        )

    def read_trades_paginated(
        self, *, maker_address: str | None, market: str | None, asset_id: str | None, cursor: str
    ) -> GatewayReadPayload:
        self.book.settle_at_price()
        trades = [
            {
                "id": f"t-{o.vid}",
                "taker_order_id": o.vid,
                "asset_id": "tok_yes",
                "side": o.side.upper(),
                "size": str(o.filled),
                "price": str(o.fill_price),
                "status": "MATCHED",
                "match_time": str(int(_T0.timestamp())),
                "fee_rate_bps": "0",
                "maker_orders": [],
            }
            for o in self.book.orders
            if o.filled > 0
        ]
        return GatewayReadPayload(payload={"trades": trades, "next_cursor": "LTE="})

    def read_balance_allowance(
        self, *, asset_type: str, token_id: str | None
    ) -> GatewayReadPayload:
        return GatewayReadPayload(payload={"balance": "1000000"})

    def close(self) -> None:
        return None


def _polymarket_1969(monkeypatch: pytest.MonkeyPatch, book: _ExchangeBook1969) -> ExchangeAdapter:
    class _Spec:
        yes_token_id = "tok_yes"
        no_token_id = "tok_no"
        tick_size = "0.01"
        neg_risk = False

    monkeypatch.setattr(
        "rivus.adapters.polymarket.trading.positions.fetch_open_positions",
        lambda *_args, **_kwargs: (
            [{"asset": "tok_yes", "size": str(book.held), "avgPrice": "0.40"}] if book.held else []
        ),
    )
    gateway = _PolyGateway1969(book)
    mock_client = MagicMock()
    mock_client.condition_id.return_value = "cond-1"
    mock_client.seeded_market.return_value = ("0.01", False)
    with patch(
        "rivus.adapters.polymarket.trading.exchange_adapter.build_read_only_clob_client",
        return_value=mock_client,
    ):
        adapter = PolymarketExchangeAdapter(
            contract_specs=lambda: {_THIN: cast(Any, _Spec())},
            fee_rates=cast(
                Any,
                SimpleNamespace(
                    schedule_for=lambda _inst: SimpleNamespace(fee=lambda *_args, **_kw: D(0))
                ),
            ),
            unpriced_instruments=lambda: frozenset(),
            mutation_gateway=cast(Any, gateway),
        )
    monkeypatch.setattr(adapter, "_pre_populate", lambda _tok, _tick, _neg: None)
    monkeypatch.setattr(
        adapter,
        "_order_book",
        lambda _tok, _to: {
            "asks": [{"price": str(book.price), "size": "100"}],
            "bids": [{"price": str(book.price), "size": "100"}],
            "min_order_size": "5",
        },
    )
    adapter._holdings[_THIN] = VenueHolding(yes_shares=D(0), no_shares=D(0))
    adapter._min_order_size_by_token.update({"tok_yes": D("5"), "tok_no": D("5")})
    return adapter


def _connect_1969(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[_ExchangeBook1969, ExchangeAdapter, str, int, int]:
    book = _ExchangeBook1969(initial_price=D("0.40") if kind == "polymarket" else D(100))
    if kind == "okx_spot":
        ex = OKXExchangeAdapter(
            api_key="k",
            api_secret="s",
            passphrase="p",
            connection=OkxConnection("https://okx.invalid", 1000),
        )
        cast(Any, ex)._request = _Okx1969(book, "BTC-USDT", D(1)).request
        return book, ex, "okx_spot:BTC-USDT", 1, 1
    if kind.startswith("okx_perp"):
        ex = OKXExchangeAdapter(
            api_key="k",
            api_secret="s",
            passphrase="p",
            connection=OkxConnection("https://okx.invalid", 1000),
        )
        cast(Any, ex)._request = _Okx1969(book, "BTC-USDT-SWAP", D("0.1")).request
        return book, ex, _SWAP, 1 if kind.endswith("long") else -1, 1
    if kind == "coinbase":
        ex = CoinbaseExchangeAdapter(api_key="k", api_secret="s")
        cast(Any, ex)._request = _Coinbase1969(book).request
        return book, ex, _COIN, 1, 1
    if kind == "alpaca":
        ex = AlpacaExchangeAdapter(
            account=AlpacaOwnerAccount(AlpacaEnv.PAPER, "t", "n", (), (_SHARE,)),
            http_client=_Alpaca1969(book, "AAPL"),
            clock=SimpleNamespace(monotonic=time.monotonic, sleep=lambda _s: None),
        )
        return book, ex, _SHARE, 1, 1
    if kind == "robinhood":
        return book, _robinhood_1969(monkeypatch, book), _SHARE, 1, 1
    assert kind == "polymarket"
    return book, _polymarket_1969(monkeypatch, book), _THIN, 1, 10


@pytest.mark.parametrize(
    "kind",
    [
        "okx_spot",
        "okx_perp_long",
        "okx_perp_short",
        "coinbase",
        "alpaca",
        "robinhood",
        "polymarket",
    ],
)
def test_item_1969_each_exchange_sizes_stop_to_held_and_raises_on_limit_fill(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every live exchange receives <= |held| initially, then raises by supplemental delta after
    waiting limit fill without cancelling the old resting stop or overselling."""
    book, exchange, instrument, side, unit = _connect_1969(kind, monkeypatch)
    initial_px = D("0.40") if kind == "polymarket" else D(100)
    entry_px = D("0.30") if kind == "polymarket" else D(90 if side > 0 else 110)
    stop_trig = D("0.35") if kind == "polymarket" else D(95 if side > 0 else 105)
    stop_cap = D("0.36") if kind == "polymarket" else D(96 if side > 0 else 104)

    entry_limit = replace(_limit(5 * unit * side, 0, instrument), limit_price=entry_px)
    sl = replace(_stop(0), instrument_id=instrument, stop_price=stop_trig, limit_price=stop_cap)
    run = _Run(
        cast(Any, book),
        [_market(2 * unit * side, instrument)],
        [entry_limit, sl],
        [sl],
        adapter=_live(exchange),
        frequency=Frequency.H_1,
    )

    run.step({instrument: float(initial_px)})
    assert run.book(instrument) == 2 * unit * side

    run.step({instrument: float(initial_px)})
    book.fill_limit_on_cancel = True
    run.quote(stop_trig, instrument)

    exit_side = "sell" if side > 0 else "buy"
    exits = [o for o in book.orders if o.side == exit_side and o.limit == stop_cap]
    assert [o.quantity for o in exits] == [D(2 * unit), D(3 * unit)]
    assert exits[0].vid not in book.cancelled_vids
    assert run.book(instrument) == 5 * unit * side

    run.step({instrument: float(stop_cap)})
    assert run.book(instrument) == 0
    assert book.held == 0
    assert sum((o.filled for o in exits), D(0)) == D(5 * unit)


@pytest.mark.parametrize(
    "kind",
    ["okx_perp_long", "okx_perp_short", "coinbase", "alpaca", "robinhood", "polymarket"],
)
def test_item_1969_exchange_refused_raise_keeps_old_stop_open(
    kind: str, monkeypatch: pytest.MonkeyPatch, later: Callable[[float], None]
) -> None:
    """When any live exchange refuses the supplemental raise, the old resting stop remains live
    and executes held quantity cleanly without double selling."""
    book, exchange, instrument, side, unit = _connect_1969(kind, monkeypatch)
    initial_px = D("0.40") if kind == "polymarket" else D(100)
    entry_px = D("0.30") if kind == "polymarket" else D(90 if side > 0 else 110)
    stop_trig = D("0.35") if kind == "polymarket" else D(95 if side > 0 else 105)
    stop_cap = D("0.36") if kind == "polymarket" else D(96 if side > 0 else 104)

    entry_limit = replace(_limit(5 * unit * side, 0, instrument), limit_price=entry_px)
    sl = replace(_stop(0), instrument_id=instrument, stop_price=stop_trig, limit_price=stop_cap)
    run = _Run(
        cast(Any, book),
        [_market(2 * unit * side, instrument)],
        [entry_limit, sl],
        [sl],
        [sl],
        adapter=_live(exchange),
        frequency=Frequency.H_1,
    )

    run.step({instrument: float(initial_px)})
    run.step({instrument: float(initial_px)})
    book.fill_limit_on_cancel = True
    book.refuse_size = D(3 * unit)
    run.quote(stop_trig, instrument)

    exit_side = "sell" if side > 0 else "buy"
    exits = [o for o in book.orders if o.side == exit_side and o.limit == stop_cap]
    assert [o.quantity for o in exits] == [D(2 * unit)]
    assert exits[0].vid not in book.cancelled_vids

    run.step({instrument: float(stop_cap)})
    assert run.book(instrument) == 3 * unit * side
    assert book.held == 3 * unit * side

    book.refuse_size = None
    later(10)
    run.step({instrument: float(stop_cap)})
    assert run.book(instrument) == 0
    assert book.held == 0


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
def test_item_1969_restart_preserves_is_stop_exit_on_adopted_stop_limit(
    tmp_path: Path, side: int
) -> None:
    """After a crash/restart, an adopted resting STOP-LIMIT keeps ``is_stop_exit=True`` so raising
    with ``<id>-lift`` on limit fill settlement leaves the old stop intact on the venue."""
    venue = _DelayedLimitFillVenue()
    state_dir = tmp_path / "state"
    entry_limit = _limit(5 * side, 90 if side > 0 else 110)
    stop_trig = D(95 if side > 0 else 105)
    stop_cap = D(96 if side > 0 else 104)
    sl = replace(_stop(stop_trig), limit_price=stop_cap)

    state1 = _CrashableState(state_dir)
    engine1, _ = _durable_engine(venue, state1, [_market(2 * side)], [entry_limit, sl], [sl])
    engine1.process_step([_bar_at(0, 100.0)])
    engine1.process_step([_bar_at(1, 100.0)])
    venue.price = stop_trig
    venue.fill_limit_on_cancel = True
    state1.crash_at = "before_save_trade"
    with pytest.raises(_SimulatedCrashError):
        engine1.trigger_stops_on_quote(
            _SWAP,
            quote=StopQuote(stop_trig, stop_trig),
            timestamp=_T0 + 2 * FREQUENCY_DELTAS[Frequency.M_1] + timedelta(seconds=30),
        )
    state1.close()

    exit_side = "sell" if side > 0 else "buy"
    first_stop = next(o for o in venue.orders if o.side == exit_side and o.limit_price == stop_cap)
    assert first_stop.quantity == D(2)

    state2 = _CrashableState(state_dir)
    engine2, _ = _durable_engine(venue, state2, [sl], [sl])
    venue.price = D("95.5") if side > 0 else D("104.5")
    engine2.process_step([_bar_at(2, 95.5 if side > 0 else 104.5)])
    assert first_stop.order_id not in venue.cancelled_ids
    stop_orders = [o for o in venue.orders if o.side == exit_side and o.limit_price == stop_cap]
    assert [o.quantity for o in stop_orders] == [D(2), D(3)]
    assert _book_qty(engine2) == 5 * side

    venue.price = stop_cap
    engine2.process_step([_bar_at(3, float(stop_cap))])
    assert _book_qty(engine2) == 0
    assert venue.held[_SWAP] == 0
    state2.close()


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
def test_item_1969_stale_unplaced_lift_is_retired_on_subsequent_entry(side: int) -> None:
    """When a waiting limit did not fill and a new market entry opens above trigger alongside a
    fresh STOP, any unplaced ``<id>-lift`` remainder is retired instead of staying armed."""
    venue = _DelayedLimitFillVenue()
    entry_limit = _limit(5 * side, 90 if side > 0 else 110)
    stop_trig = 95 if side > 0 else 105
    stop_cap = 96 if side > 0 else 104
    sl = replace(_stop(stop_trig), limit_price=D(stop_cap))
    run = _Run(
        venue,
        [_market(2 * side)],
        [entry_limit, sl],
        [_market(12 * side), sl],
        [sl],
        frequency=Frequency.H_1,
    )
    run.bars(100, 100)
    assert run.book() == 2 * side

    # Quote hits stop before limit fills; limit cancels cleanly (unfilled), leaving 2 resting
    # at the venue and an unplaced -3-lift in the engine queue.
    run.quote(stop_trig)
    assert len(venue.orders) == 3

    # Bar 2 at 95.5 (long) / 104.5 (short): away from trigger 95/105 and unfilled cap 96/104;
    # strategy enters to 12*side with STOP(-12).
    mid_price = 95.5 if side > 0 else 104.5
    run.bars(mid_price)
    assert run.book() == 12 * side

    # Bar 3 also at 95.5 / 104.5 (still away from trigger 95/105): stale -3-lift must be retired
    # so NO premature stop-limit goes to the exchange; only the original 2 remains at the venue.
    run.bars(mid_price)
    exit_side = "sell" if side > 0 else "buy"
    exits = [o for o in venue.orders if o.side == exit_side and o.limit_price == D(stop_cap)]
    assert [o.quantity for o in exits] == [D(2)]
    assert run.book() == 12 * side

    # Once a later bar reaches trigger/cap, both resting 2 and new 10 fill -> flat 0.
    run.bars(
        (mid_price, mid_price, 94.0, 96.0) if side > 0 else (mid_price, 106.0, mid_price, 104.0)
    )
    assert run.book() == 0
    assert venue.held[_SWAP] == 0


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
def test_item_1969_plain_stop_lift_triggers_on_quote_limit_fill_settle(side: int) -> None:
    """A plain STOP (``limit_price=None``) triggered on a quote submits its ``<id>-lift``
    immediately when the waiting entry fill later settles at the venue."""

    class _LateLimitFillVenue(_DelayedLimitFillVenue):
        def __init__(self) -> None:
            super().__init__()
            self.block_cancel = False

        def cancel_order(self, order_id: str) -> bool:
            self.cancelled_ids.append(order_id)
            if self.block_cancel:
                return False
            return super().cancel_order(order_id)

        def fill_open_limit(self) -> None:
            for order in self.orders:
                if order.limit_price is not None and order.order_id not in self.fills:
                    qty_side = order.quantity if order.side == "buy" else -order.quantity
                    self.held[order.instrument_id] = (
                        self.held.get(order.instrument_id, D(0)) + qty_side
                    )
                    self.fills[order.order_id] = Fill(
                        order.order_id,
                        order.order_id,
                        order.instrument_id,
                        _T0,
                        order.quantity,
                        order.limit_price,
                        D(0),
                    )
                    break

    venue = _LateLimitFillVenue()
    entry_limit = _limit(5 * side, 90 if side > 0 else 110)
    stop_trig = 95 if side > 0 else 105
    plain_sl = _stop(stop_trig)
    run = _Run(
        venue,
        [_market(2 * side)],
        [entry_limit, plain_sl],
        [plain_sl],
        frequency=Frequency.H_1,
    )
    run.bars(100, 100)
    assert run.book() == 2 * side

    venue.block_cancel = True
    run.quote(stop_trig)
    exit_side = "sell" if side > 0 else "buy"
    assert [o.quantity for o in venue.orders if o.side == exit_side] == [D(2)]

    # Limit fill settles on the venue before the next bar (at 100, away from trigger 95/105):
    # already-triggered plain STOP <id>-lift must immediately execute for those 3 units.
    venue.fill_open_limit()
    run.bars(100)
    exits = [o for o in venue.orders if o.side == exit_side]
    assert [o.quantity for o in exits] == [D(2), D(3)]
    assert run.book() == 0
    assert venue.held[_SWAP] == 0


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
def test_item_1969_unanswered_plain_stop_not_resubmitted_on_limit_fill_after_restart(
    tmp_path: Path, side: int
) -> None:
    """An unanswered plain STOP on a ``persist_inflight_orders=False`` venue must never be
    re-submitted when a waiting limit fill settles after restart."""

    class _NoCancelLimitVenue(_DelayedLimitFillVenue):
        def cancel_order(self, order_id: str) -> bool:
            self.cancelled_ids.append(order_id)
            return False

        def fill_open_limit(self) -> None:
            for order in self.orders:
                if order.limit_price is not None and order.order_id not in self.fills:
                    qty_side = order.quantity if order.side == "buy" else -order.quantity
                    self.held[order.instrument_id] = (
                        self.held.get(order.instrument_id, D(0)) + qty_side
                    )
                    self.fills[order.order_id] = Fill(
                        order.order_id,
                        order.order_id,
                        order.instrument_id,
                        _T0,
                        order.quantity,
                        order.limit_price,
                        D(0),
                    )
                    break

    venue = _NoCancelLimitVenue()
    state_dir = tmp_path / "state"
    policy = LiveAdapterPolicy(persist_inflight_orders=False)
    entry_limit = _limit(5 * side, 90 if side > 0 else 110)
    stop_trig = D(95 if side > 0 else 105)
    plain_sl = _stop(stop_trig)
    exit_side = "sell" if side > 0 else "buy"

    state1 = StateManager(state_dir)
    engine1, _ = _durable_engine(
        venue, state1, [_market(2 * side)], [entry_limit, plain_sl], [plain_sl], policy=policy
    )
    engine1.process_step([_bar_at(0, 100.0)])
    engine1.process_step([_bar_at(1, 100.0)])

    venue.loses = lambda order: order.side == exit_side and order.limit_price is None
    venue.price = stop_trig
    engine1.process_step([_bar_at(2, float(stop_trig - side))])
    state1.close()

    exit_orders_before = [o for o in venue.orders if o.side == exit_side]
    assert [o.quantity for o in exit_orders_before] == [D(2)]

    # Limit fills at the venue AFTER restart while engine2 runs (open_exits is empty on
    # persist_inflight_orders=False, while the plain STOP sits in _unanswered_stops):
    # settling the limit must NEVER re-submit the unanswered STOP or any lift while unresolved.
    venue.loses = lambda _order: False
    state2 = StateManager(state_dir)
    engine2, _ = _durable_engine(venue, state2, [plain_sl], [plain_sl], policy=policy)
    venue.fill_open_limit()
    venue.price = D(100)
    bar3 = _bar_at(3, 100.0)
    # _settle_held_orders calls offer_triggered_stops at the top of the next step when a limit
    # fill settles: neither the unanswered plain STOP nor any split lift may be re-submitted.
    engine2._exchange.offer_triggered_stops({_SWAP}, lambda _inst: _bar_at(2, 100.0), bar3.end_ts)
    engine2.process_step([bar3])
    state2.close()

    exit_orders_after = [o for o in venue.orders if o.side == exit_side]
    assert [o.quantity for o in exit_orders_after] == [D(2)]
