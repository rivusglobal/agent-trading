"""Simulated exits rest until flat; live/confirm drop; unfilled close expiries log ERROR."""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Callable, Optional, cast

import pytest

from rivus.core.contracts.execution_mode import ExecutionMode
from rivus.core.contracts.portfolio import Portfolio, Position, Trade
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.execution.adapter import (
    FillResult,
    SimulatedAdapter,
    SimulatedFillSettings,
)
from rivus.core.trading.engine.market.exchange_event import ExchangeEventKind
from rivus.core.trading.engine.orders.lifecycle_counts import OrderLifecycleCounts
from rivus.core.trading.engine.orders.limit_request import LimitFillRequest
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.orders.types import (
    MarketFillRequest,
    PartialRemainderPolicy,
    SettledOrder,
    SubmitOrder,
)
from rivus.core.trading.engine.simulation_exchange import SimulationExchange
from rivus.core.trading.execution.venue_resolver import VenueResolver
from rivus.core.trading.realtime.intent_emitting_adapter import (
    IntentEmissionConfig,
    IntentEmittingAdapter,
    TradeIntentRouting,
)
from rivus.core.trading.realtime.trade_intent_outbox import TradeIntentOutbox

D = Decimal
_T0 = datetime(2026, 12, 1, 14, 30, tzinfo=timezone.utc)
_INST = "us_equity:MU"


def _bar(minute: int, volume: float) -> Bar:
    return Bar(
        instrument_id=_INST,
        frequency=Frequency.M_1,
        timestamp=_T0 + timedelta(minutes=minute),
        open=100.0,
        high=100.0,
        low=100.0,
        close=100.0,
        volume=volume,
        trade_count=10,
        vwap=100.0,
        is_sealed=True,
    )


def _submit_market(
    order_id: str,
    quantity: Decimal,
    *,
    ttl_bars: int = 4,
    expires_at: Optional[datetime] = None,
) -> SubmitOrder:
    return SubmitOrder(
        order_id=order_id,
        instrument_id=_INST,
        order_type=SignalOrderType.MARKET,
        quantity=quantity,
        limit_price=None,
        stop_price=None,
        signal=Signal(
            signal_id=f"sig-{order_id}",
            strategy_id="strat-1",
            instrument_id=_INST,
            timestamp=_T0,
            signal_type=SignalType.TARGET_QUANTITY,
            value=D("0") if quantity < 0 else quantity,
            confidence=1.0,
            order_type=SignalOrderType.MARKET,
        ),
        created_bar_end=_T0,
        ttl_bars=ttl_bars,
        expires_at=expires_at,
    )


def _portfolio(qty: Decimal) -> Portfolio:
    positions = {_INST: Position(_INST, qty, D("100"), D("100"))} if qty else {}
    return Portfolio(timestamp=_T0, cash=D("100000"), positions=positions)


class _PartialStubAdapter:
    """Minimal adapter returning a fixed partial fill quantity to test simulated vs live policy."""

    def __init__(self, *, is_simulated: bool, fill_quantity: Decimal) -> None:
        self._is_simulated = is_simulated
        self._fill_quantity = fill_quantity
        self.requests: list[MarketFillRequest] = []
        self._settled: list[SettledOrder] = []

    @property
    def is_simulated(self) -> bool:
        return self._is_simulated

    def try_fill_market_order(
        self, request: MarketFillRequest, bar: Bar, timestamp: datetime
    ) -> FillResult:
        self.requests.append(request)
        filled_qty = (
            self._fill_quantity
            if abs(self._fill_quantity) <= abs(request.quantity)
            else request.quantity
        )
        remaining = request.quantity - filled_qty
        return FillResult(
            filled=True,
            trade=Trade(
                trade_id=f"t-{len(self.requests)}",
                instrument_id=request.instrument_id,
                timestamp=timestamp,
                quantity=filled_qty,
                price=D("100"),
                fees=D("0"),
            ),
            partial=remaining != 0,
            remaining_quantity=remaining,
        )

    def try_fill_market_order_on_close(
        self,
        instrument_id: str,
        order_id: str,
        quantity: Decimal,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        return FillResult(filled=False, fill_proportion=D("0"))

    def try_fill_limit_order(
        self, request: LimitFillRequest, bar: Bar, timestamp: datetime
    ) -> FillResult:
        return FillResult(filled=False, fill_proportion=D("0"))

    def try_fill_stop_order(
        self, request: StopFillRequest, bar: Bar, timestamp: datetime
    ) -> FillResult:
        return FillResult(filled=False, fill_proportion=D("0"))

    def cancel_order(self, order_id: str) -> bool:
        return True

    def settle_held_orders(self, position_of: Callable[[str], Decimal]) -> list[SettledOrder]:
        settled = list(self._settled)
        self._settled.clear()
        return settled

    def reconcile_at_startup(self, engine: object) -> None:
        return None


class _UnusedOutbox:
    def get(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("non-target instrument must not touch outbox")

    def list_pending(self, *args: object, **kwargs: object) -> list[object]:
        raise AssertionError("non-target instrument must not touch outbox")

    def create_intent(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("non-target instrument must not touch outbox")

    def supersede_intent(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("non-target instrument must not touch outbox")


class _UnusedResolver:
    def resolve(self, *args: object, **kwargs: object) -> object:
        raise AssertionError("non-target instrument must not touch resolver")


@pytest.mark.parametrize("policy", list(PartialRemainderPolicy))
def test_thin_book_exit_remainder_fills_on_later_bar(policy: PartialRemainderPolicy) -> None:
    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
    )
    held = {"qty": D("100")}

    exchange = SimulationExchange(
        default_limit_ttl=4, reject_overdrawing_fills=True, partial_remainder=policy
    )
    exchange.bind(lambda: adapter, lambda: _portfolio(held["qty"]))
    exchange.submit(_submit_market("exit-1", D("-100"), ttl_bars=4))

    first = exchange.on_bar(_bar(1, volume=40.0), _T0 + timedelta(minutes=1))
    assert [e.kind for e in first] == [ExchangeEventKind.PARTIAL_FILL]
    assert first[0].trade is not None
    sold = -first[0].trade.quantity
    assert sold == D("40")
    assert first[0].remaining_quantity == D("-60")
    held["qty"] -= sold
    assert [o.order_id for o in exchange.open_orders()] == ["exit-1"]

    second = exchange.on_bar(_bar(2, volume=1_000_000.0), _T0 + timedelta(minutes=2))
    assert [e.kind for e in second] == [ExchangeEventKind.FILL]
    assert second[0].trade is not None
    assert -second[0].trade.quantity == held["qty"]
    assert second[0].remaining_quantity == D("0")
    assert exchange.open_orders() == ()


def test_non_simulated_partial_close_drops_under_drop_policy() -> None:
    """Live/confirm venues own their order lifecycle: under DROP a non-simulated partial close
    must never rest a residual in PendingOrderQueue or re-submit on later bars."""
    adapter = _PartialStubAdapter(is_simulated=False, fill_quantity=D("-99.98"))
    held = {"qty": D("100")}

    exchange = SimulationExchange(
        default_limit_ttl=4,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.DROP,
    )
    exchange.bind(lambda: adapter, lambda: _portfolio(held["qty"]))
    exchange.submit(_submit_market("live-exit-1", D("-100"), ttl_bars=0))

    events = exchange.on_bar(_bar(1, volume=100.0), _T0 + timedelta(minutes=1))
    assert [e.kind for e in events] == [ExchangeEventKind.PARTIAL_FILL]
    assert events[0].remaining_quantity == D("-0.02")
    assert exchange.open_orders() == ()
    assert exchange.order_lifecycle == OrderLifecycleCounts(submitted=1, partially_filled=1)

    held["qty"] = D("0.02")
    second = exchange.on_bar(_bar(2, volume=100.0), _T0 + timedelta(minutes=2))
    assert second == []
    assert len(adapter.requests) == 1


def test_the_rest_of_a_close_settled_late_is_an_order_of_its_own() -> None:
    """The settled order has ended on the venue: its rest never goes out under the same id."""
    adapter = _PartialStubAdapter(is_simulated=False, fill_quantity=D("-50"))
    exchange = SimulationExchange(
        default_limit_ttl=4,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.DROP,
    )
    exchange.bind(lambda: adapter, lambda: _portfolio(D("100")))
    exchange.submit(_submit_market("held-exit-1", D("-100"), ttl_bars=0))

    adapter._settled.append(
        SettledOrder(
            order_id="held-exit-1",
            instrument_id=_INST,
            trade=Trade(
                trade_id="late-1",
                instrument_id=_INST,
                timestamp=_T0 + timedelta(minutes=1),
                quantity=D("-50"),
                price=D("100"),
                fees=D("0"),
            ),
        )
    )
    trades = exchange.settle_held()
    assert [t.quantity for t in trades] == [D("-50")]
    (rest,) = exchange.open_orders()
    assert rest.quantity == D("-50")
    assert rest.order_id != "held-exit-1"


def test_sub_epsilon_dust_close_remainder_completes_without_resting() -> None:
    """A simulated close leaving < FLAT_QUANTITY_EPSILON dust completes cleanly as FILL."""
    adapter = _PartialStubAdapter(is_simulated=True, fill_quantity=D("-99.9999999999"))
    exchange = SimulationExchange(
        default_limit_ttl=4,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.DROP,
    )
    exchange.bind(lambda: adapter, lambda: _portfolio(D("100")))
    exchange.submit(_submit_market("dust-exit-1", D("-100"), ttl_bars=0))

    events = exchange.on_bar(_bar(1, volume=100.0), _T0 + timedelta(minutes=1))
    assert [e.kind for e in events] == [ExchangeEventKind.FILL]
    assert events[0].remaining_quantity == D("0")
    assert exchange.open_orders() == ()
    assert exchange.order_lifecycle == OrderLifecycleCounts(submitted=1, fully_filled=1)


def test_capped_close_filling_shrunk_position_emits_fill_not_partial_fill() -> None:
    """When a closing order under DROP is capped by _fillable to a smaller held position and
    fills completely to flat, SimulationExchange emits FILL (remaining 0), never PARTIAL_FILL."""
    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
    )
    held = {"qty": D("100")}

    exchange = SimulationExchange(
        default_limit_ttl=4,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.DROP,
    )
    exchange.bind(lambda: adapter, lambda: _portfolio(held["qty"]))
    exchange.submit(_submit_market("exit-capped", D("-100"), ttl_bars=4))

    first = exchange.on_bar(_bar(1, volume=40.0), _T0 + timedelta(minutes=1))
    assert [e.kind for e in first] == [ExchangeEventKind.PARTIAL_FILL]
    assert first[0].remaining_quantity == D("-60")

    # Position shrank externally to 20 before the next bar; the resting -60 is capped to -20.
    held["qty"] = D("20")
    second = exchange.on_bar(_bar(2, volume=100.0), _T0 + timedelta(minutes=2))
    assert [e.kind for e in second] == [ExchangeEventKind.FILL]
    assert second[0].trade is not None
    assert second[0].trade.quantity == D("-20")
    assert second[0].remaining_quantity == D("0")
    assert exchange.open_orders() == ()
    assert exchange.order_lifecycle == OrderLifecycleCounts(submitted=1, fully_filled=1)


def test_intent_emitting_adapter_preserves_mapping_across_resting_partial_close() -> None:
    """A non-target simulated partial close rests under the same order_id; IntentEmittingAdapter
    must keep its order_id -> instrument_id entry until the remainder completes or cancels."""
    sim = SimulatedAdapter(
        SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
    )
    intent_adapter = IntentEmittingAdapter(
        sim,
        routing=TradeIntentRouting(
            store=cast(TradeIntentOutbox, _UnusedOutbox()),
            resolver=cast(VenueResolver, _UnusedResolver()),
            config=IntentEmissionConfig(
                user_id="u-1",
                strategy_id="strat-1",
                mode=ExecutionMode.PAPER,
                engine_id="eng-1",
            ),
            target_instrument_ids=frozenset({"polymarket:target-only"}),
        ),
    )
    held = {"qty": D("100")}
    exchange = SimulationExchange(
        default_limit_ttl=4,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.DROP,
    )
    exchange.bind(lambda: intent_adapter, lambda: _portfolio(held["qty"]))
    submit = _submit_market("non-target-exit", D("-100"), ttl_bars=4)
    exchange.submit(submit)
    intent_adapter.observe_order_queued(submit.to_pending())

    first = exchange.on_bar(_bar(1, volume=40.0), _T0 + timedelta(minutes=1))
    assert [e.kind for e in first] == [ExchangeEventKind.PARTIAL_FILL]
    assert intent_adapter._instrument_by_order_id.get("non-target-exit") == _INST

    held["qty"] = D("60")
    second = exchange.on_bar(_bar(2, volume=100.0), _T0 + timedelta(minutes=2))
    assert [e.kind for e in second] == [ExchangeEventKind.FILL]
    assert "non-target-exit" not in intent_adapter._instrument_by_order_id


def test_closing_order_expired_unfilled_logs_error(caplog: pytest.LogCaptureFixture) -> None:
    """Expiring a closing order (TTL tick or valid_for deadline) must emit
    ``closing_order_expired_unfilled`` at ERROR; expiring a non-closing entry must not."""
    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
    )
    held = {"qty": D("100")}
    exchange = SimulationExchange(
        default_limit_ttl=1,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.DROP,
    )
    exchange.bind(lambda: adapter, lambda: _portfolio(held["qty"]))

    # 1) Partially filled close expires on TTL tick.
    exchange.submit(_submit_market("exit-ttl", D("-100"), ttl_bars=1))
    first = exchange.on_bar(_bar(1, volume=40.0), _T0 + timedelta(minutes=1))
    assert [e.kind for e in first] == [ExchangeEventKind.PARTIAL_FILL]
    held["qty"] = D("60")

    caplog.clear()
    with caplog.at_level(logging.ERROR):
        expired_ttl = exchange.tick(_INST, _T0 + timedelta(minutes=1))
    assert [e.kind for e in expired_ttl] == [ExchangeEventKind.EXPIRED]
    ttl_errors = [
        r
        for r in caplog.records
        if r.levelno == logging.ERROR and r.getMessage() == "closing_order_expired_unfilled"
    ]
    assert len(ttl_errors) == 1
    assert getattr(ttl_errors[0], "order_id", None) == "exit-ttl"
    assert getattr(ttl_errors[0], "instrument_id", None) == _INST
    assert D(str(getattr(ttl_errors[0], "unfilled_quantity", "0"))) == D("-60")

    # 2) Never-filled close expires on valid_for deadline.
    deadline = _T0 + timedelta(seconds=30)
    exchange.submit(_submit_market("exit-valid-for", D("-60"), ttl_bars=0, expires_at=deadline))
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        expired_due = exchange.expire_due(_T0 + timedelta(minutes=1))
    assert [e.kind for e in expired_due] == [ExchangeEventKind.EXPIRED]
    due_errors = [
        r
        for r in caplog.records
        if r.levelno == logging.ERROR and r.getMessage() == "closing_order_expired_unfilled"
    ]
    assert len(due_errors) == 1
    assert getattr(due_errors[0], "order_id", None) == "exit-valid-for"
    assert D(str(getattr(due_errors[0], "unfilled_quantity", "0"))) == D("-60")

    # 3) Negative control: a non-closing entry expiring does not log closing_order_expired_unfilled.
    held["qty"] = D("0")
    exchange.submit(_submit_market("entry-ttl", D("10"), ttl_bars=1))
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        expired_entry = exchange.tick(_INST, _T0 + timedelta(minutes=2))
    assert [e.kind for e in expired_entry] == [ExchangeEventKind.EXPIRED]
    assert [r for r in caplog.records if r.getMessage() == "closing_order_expired_unfilled"] == []


def test_paper_order_never_fills_from_a_bar_that_closed_before_it_was_placed() -> None:
    """A late feed hands paper old bars after the order exists: they neither fill nor age it."""
    adapter = _PartialStubAdapter(is_simulated=True, fill_quantity=D("100"))
    exchange = SimulationExchange(
        default_limit_ttl=4,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.DROP,
        placement_clock=lambda: _T0 + timedelta(minutes=10),
    )
    exchange.bind(lambda: adapter, lambda: _portfolio(D("0")))
    exchange.submit(_submit_market("late-1", D("100"), ttl_bars=2))

    for minute in range(1, 10):
        end = _T0 + timedelta(minutes=minute + 1)
        assert exchange.on_bar(_bar(minute, volume=1000.0), end) == []
        assert exchange.tick(_INST, end) == []

    fresh = exchange.on_bar(_bar(10, volume=1000.0), _T0 + timedelta(minutes=11))
    assert [e.kind for e in fresh] == [ExchangeEventKind.FILL]
    assert fresh[0].trade is not None
    assert (fresh[0].trade.quantity, fresh[0].trade.price) == (D("100"), D("100"))


def test_a_flip_after_a_partial_close_matches_a_late_bar_against_what_still_rested() -> None:
    """A late bar sees the superseded order as it rested: 60 unfilled, not the original 100."""
    wall = [_T0]
    held = {"qty": D("100")}
    adapter = _PartialStubAdapter(is_simulated=True, fill_quantity=D("-40"))
    exchange = SimulationExchange(
        default_limit_ttl=4,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.DROP,
        placement_clock=lambda: wall[0],
    )
    exchange.bind(lambda: adapter, lambda: _portfolio(held["qty"]))
    exchange.submit(_submit_market("exit-1", D("-100")))
    exchange.on_bar(_bar(1, volume=40.0), _T0 + timedelta(minutes=2))
    held["qty"] = D("60")

    adapter._fill_quantity = D("-1000")
    wall[0] = _T0 + timedelta(minutes=10)
    exchange.cancel_matching(_INST)
    exchange.submit(replace(_submit_market("flip-1", D("-110")), supersedes_order_id="exit-1"))
    late = exchange.on_bar(_bar(2, volume=1000.0), _T0 + timedelta(minutes=3))

    assert [e.trade.quantity for e in late if e.trade is not None] == [D("-60")]
