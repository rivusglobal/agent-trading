"""``SimulationExchange``: the simulated venue behind the ``Exchange`` protocol.

``PartialRemainderPolicy`` decides what a partially filled order's remainder does. DROP: the order
leaves the book and the remainder is reported on the event, not re-queued. REST keeps the
remainder in the book under the same order id (a PARTIAL_FILL event whose ``remaining_quantity``
is what rests; FILL only when nothing is left).
The adapter and portfolio are bound as callables because the engine swaps its adapter after
construction.
The exchange owns the order book and decides every fill, expiry, release and cancel through its
bound ``ExecutionAdapter``; calls return ``ExchangeEvent`` lists (no internal buffer).
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from typing import Callable, Mapping, Optional, Sequence

from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Portfolio, Trade
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Bar, Frequency
from rivus.core.trading.engine.collateral_mode import CollateralMode
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.exchange_snapshot import ExchangeSnapshot
from rivus.core.trading.engine.execution.adapter import (
    ExecutionAdapter,
    FillResult,
    confirm_fills_saved_for,
    is_unsent,
    sends_after_decision,
)
from rivus.core.trading.engine.market.exchange_event import ExchangeEvent, ExchangeEventKind
from rivus.core.trading.engine.orders.errors import OrderCancelHeldError
from rivus.core.trading.engine.orders.lifecycle_counts import OrderLifecycleCounts
from rivus.core.trading.engine.orders.open_exits import OpenExits
from rivus.core.trading.engine.orders.pending_order_queue import (
    DecisionStepContext,
    PendingOrderQueue,
    QueueDisposition,
    judged_when_sent,
)
from rivus.core.trading.engine.orders.stop_quote import StopQuote
from rivus.core.trading.engine.orders.stop_types import StopFillRequest, StopSize
from rivus.core.trading.engine.orders.types import (
    BarTrade,
    BarTurn,
    CancelOrder,
    PartialRemainderPolicy,
    SubmitOrder,
    TurnOffer,
)

logger = logging.getLogger(__name__)


def _scale_price(value: float | Decimal, ratio: Decimal, ratio_float: float) -> float | Decimal:
    if type(value) is Decimal:
        return value if value.is_nan() else value / ratio
    raw = float(value)
    return raw if math.isnan(raw) else raw / ratio_float


def _scale_volume(value: float | Decimal, ratio: Decimal, ratio_float: float) -> float | Decimal:
    if type(value) is Decimal:
        return value if value.is_nan() else value * ratio
    raw = float(value)
    return raw if math.isnan(raw) else raw * ratio_float


def scale_bar_for_split(bar: Bar, ratio: Decimal) -> Bar:
    """Re-basis a pre-split ``Bar`` onto post-split prices and share volume."""
    if ratio == Decimal("1"):
        return bar
    ratio_float = float(ratio)
    return replace(
        bar,
        open=_scale_price(bar.open, ratio, ratio_float),
        high=_scale_price(bar.high, ratio, ratio_float),
        low=_scale_price(bar.low, ratio, ratio_float),
        close=_scale_price(bar.close, ratio, ratio_float),
        volume=_scale_volume(bar.volume, ratio, ratio_float),
        vwap=_scale_price(bar.vwap, ratio, ratio_float),
        base_volume=_scale_volume(bar.base_volume, ratio, ratio_float),
    )


class SimulationExchange:
    def __init__(
        self,
        *,
        default_limit_ttl: int,
        reject_overdrawing_fills: bool,
        partial_remainder: PartialRemainderPolicy,
        allow_short: bool = True,
        placement_clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        """``placement_clock`` is the paper engine's wall clock: an order then never fills from
        a bar that had closed when it was placed. Backtest and live pass none."""
        self._placement_clock = placement_clock
        self._partial_remainder = partial_remainder
        self._queue = PendingOrderQueue(
            default_limit_ttl=default_limit_ttl,
            reject_overdrawing_fills=reject_overdrawing_fills,
            partial_remainder=partial_remainder,
            allow_short=allow_short,
        )
        self._adapter_source: Optional[Callable[[], ExecutionAdapter]] = None
        self._portfolio_source: Optional[Callable[[], Portfolio]] = None
        # Orders whose venue cancel is HELD. Never back in the fill queue;
        # re-cancelled every bar until the venue resolves them.
        self.held_orders: dict[str, PendingOrder] = {}
        self.restored_exits: dict[str, str] = {}
        self._last_declined_closes: dict[str, OrderDeclineReason] = {}
        self._clock: Optional[datetime] = None
        self._prior_bars: dict[str, Bar] = {}
        self._placed_at_by_id: dict[str, datetime] = {}

    @classmethod
    def for_config(
        cls, config: EngineConfig, placement_clock: Optional[Callable[[], datetime]] = None
    ) -> "SimulationExchange":
        """The simulated exchange an engine with this config trades on (backtest and paper)."""
        exchange = cls(
            default_limit_ttl=config.limit_order_ttl_bars,
            reject_overdrawing_fills=config.limits.collateral
            is CollateralMode.FULLY_COLLATERALIZED,
            partial_remainder=config.partial_remainder_policy,
            allow_short=config.limits.allow_short,
            placement_clock=placement_clock,
        )
        exchange._queue.max_gross_leverage = config.limits.max_gross_leverage
        exchange._queue.limit_fill_policy = config.limit_fill_policy
        exchange._queue.primary_bar_delta = FREQUENCY_DELTAS[Frequency(config.primary_frequency)]
        if config.monthly_contribution is not None:
            exchange.set_cash_budgeted_buys(True)
        return exchange

    def set_cash_budgeted_buys(self, enabled: bool) -> None:
        """Enable fill-time cash-budgeted sizing for recurring-contribution TARGET_WEIGHT buys."""
        self._queue.cash_budgeted_buys = enabled

    def bind(
        self, adapter: Callable[[], ExecutionAdapter], portfolio: Callable[[], Portfolio]
    ) -> None:
        """Attach the execution adapter and the account whose positions fills are checked
        against."""
        self._adapter_source = adapter
        self._portfolio_source = portfolio

    def _adapter(self) -> ExecutionAdapter:
        if self._adapter_source is None:
            raise RuntimeError("SimulationExchange used before bind()")
        return self._adapter_source()

    def _portfolio(self) -> Portfolio:
        if self._portfolio_source is None:
            raise RuntimeError("SimulationExchange used before bind()")
        return self._portfolio_source()

    def submit(
        self, cmd: SubmitOrder, *, engine_owned: bool = False, last_bar: Optional[Bar] = None
    ) -> list[ExchangeEvent]:
        placed_at = None if self._placement_clock is None else self._placement_clock()
        order = cmd.to_pending(placed_at=placed_at, bar_delta=self._queue.primary_bar_delta)
        if last_bar is not None:
            order = judged_when_sent(order, last_bar)
        if placed_at is not None:
            self._placed_at_by_id[order.order_id] = placed_at
            if len(self._placed_at_by_id) > 4096:
                self._placed_at_by_id.pop(next(iter(self._placed_at_by_id)))
        self._queue.add(
            order,
            placed_at=placed_at,
            supersedes_order_id=cmd.supersedes_order_id,
        )
        waits = sends_after_decision(self._adapter())
        if waits:
            self._queue.wait_for_step_end(order)
        if not cmd.after_decided_exit:
            self._queue.remember_if_closing(order, self._portfolio(), in_flight=waits)
        if engine_owned:
            self._queue.mark_engine_owned(order.order_id)
        return [self._event(ExchangeEventKind.ACCEPTED, order, order.created_bar_timestamp)]

    def cancel(self, cmd: CancelOrder) -> list[ExchangeEvent]:
        matches = [o for o in self._queue.orders if o.order_id == cmd.order_id]
        if not matches:
            raise ValueError(f"cannot cancel {cmd.order_id}: no such open order")
        (order,) = matches
        return self.cancel_matching(
            order.instrument_id, order_filter=lambda o: o.order_id == cmd.order_id
        )

    @property
    def last_declined_closes(self) -> Mapping[str, OrderDeclineReason]:
        """Closing orders declined on the most recent ``on_bar`` or ``on_decision_step`` call."""
        return self._last_declined_closes

    def on_bar(
        self,
        bar: Bar,
        end_ts: datetime,
        *,
        reference_bar: Optional[Bar] = None,
        turn: Optional[BarTurn] = None,
        engine_stop: Optional[Decimal] = None,
    ) -> list[ExchangeEvent]:
        self._last_declined_closes = {}
        effective_ref = (
            reference_bar if reference_bar is not None else self._prior_bars.get(bar.instrument_id)
        )
        if turn is None:
            self._prior_bars[bar.instrument_id] = bar
        if not self._queue.has_orders_for(bar.instrument_id) and not self._queue.has_stop_orders():
            return []
        before = self._queue.orders
        if turn is not None:
            offer = TurnOffer(turn, bar, end_ts, effective_ref, engine_stop)
            disposition = self._queue.fill_turn(offer, self._adapter(), self._portfolio())
        else:
            disposition = self._queue.try_fill_all(
                bar, end_ts, self._adapter(), self._portfolio(), reference_bar=effective_ref
            )
        self._last_declined_closes = dict(disposition.declined_closes)
        return self._events_from(before, disposition, end_ts)

    def on_decision_step(
        self,
        bar: Bar,
        end_ts: datetime,
        *,
        reference_bar: Optional[Bar] = None,
        order_ids: Optional[frozenset[str]] = None,
    ) -> list[ExchangeEvent]:
        """Submit newly queued MARKET/LIMIT orders on their decision step for live venues."""
        self._last_declined_closes = {}
        if self._adapter().is_simulated or not self._queue.has_orders_for(bar.instrument_id):
            return []
        effective_ref = (
            reference_bar if reference_bar is not None else self._prior_bars.get(bar.instrument_id)
        )
        before = self._queue.orders
        disposition = self._queue.try_submit_same_step_live(
            DecisionStepContext(
                bar=bar,
                timestamp=end_ts,
                reference_bar=effective_ref,
                order_ids=order_ids,
            ),
            self._adapter(),
            self._portfolio(),
        )
        self._last_declined_closes = dict(disposition.declined_closes)
        return self._events_from(before, disposition, end_ts)

    def judge_waiting(self, bar: Bar, end_ts: datetime) -> None:
        self._queue.judge_waiting(bar, end_ts)

    def unsent_orders(self, order_type: SignalOrderType) -> tuple[PendingOrder, ...]:
        adapter = self._adapter()
        return tuple(
            order
            for order in self._queue.orders
            if order.order_type is order_type and is_unsent(adapter, order.order_id)
        )

    def send(self, order: PendingOrder, bar: Bar, at: datetime) -> list[ExchangeEvent]:
        before = self._queue.orders
        disposition = self._queue.send(order, bar, at, self._adapter(), self._portfolio())
        self._last_declined_closes = dict(disposition.declined_closes)
        return self._events_from(before, disposition, at)

    def confirm_fills_saved(self) -> None:
        confirm_fills_saved_for(self._adapter())

    def offer_triggered_stops(
        self,
        instrument_ids: set[str],
        bar_for: Callable[[str], Optional[Bar]],
        timestamp: datetime,
    ) -> list[Trade]:
        disposition = self._queue.offer_triggered_stops(
            instrument_ids, bar_for, timestamp, self._adapter(), self._portfolio()
        )
        return disposition.filled

    def settle_held(self) -> list[Trade]:
        """Late fills of venue orders that were held, ready to book. An order the venue ended
        unfilled leaves ``held_orders``; one still queued is retried as usual."""
        trades: list[Trade] = []
        orders = self._adapter().settle_held_orders(self._position_quantity)
        self._queue.open_exits.settle(orders)
        for settled in orders:
            parked = self.held_orders.pop(settled.order_id, None)
            self._queue.take_booked(settled)
            self._queue.note_answered(settled.order_id)
            if self._queue.go_on_with_rest(settled) or (
                settled.booked is not None
                and all(o.order_id != settled.order_id for o in self._queue.orders)
            ):
                self._adapter().cancel_order(settled.order_id)
            if settled.trade is not None:
                trades.append(
                    self._queue.book_settled(
                        settled.order_id, settled.trade, parked, self._portfolio()
                    )
                )
        return trades

    def is_rest_due(self, order: PendingOrder, fills: Sequence[Trade], held: Decimal) -> bool:
        return self._queue.is_rest_due(order, fills, held)

    @property
    def open_exits(self) -> OpenExits:
        return self._queue.open_exits

    def note_exit(self, request: StopFillRequest, result: FillResult, at: datetime) -> None:
        self._queue.note_exit(request, result, at)

    def retry_exit(self, bar: Bar, at: datetime) -> list[Trade]:
        """Try the open exit of the bar's instrument again if it is due; what it traded, ready to
        book. A bar that is not sealed stands for one price."""
        instrument_id = bar.instrument_id
        request = self._queue.open_exits.due(
            instrument_id, self._position_quantity(instrument_id), at, finished_bar=bar.is_sealed
        )
        if request is None:
            return []
        result = self._adapter().try_fill_stop_order(request, bar, at)
        if result.stop_triggered and not any(
            order.order_id == request.order_id
            for order in self._queue.orders_for_instrument(instrument_id)
        ):
            # Only a queued stop-limit is watched at its limit, and this one is no longer queued.
            result = replace(result, stop_triggered=False, declined=self._withdraw(request))
        self._queue.note_exit(request, result, at)
        if result.trade is None:
            return []
        return [self._queue.book_settled(request.order_id, result.trade, None, self._portfolio())]

    def _withdraw(self, request: StopFillRequest) -> OrderDeclineReason:
        try:
            self._adapter().cancel_order(request.order_id)
        except OrderCancelHeldError:
            return OrderDeclineReason.ORDER_STATE_UNRESOLVED
        return OrderDeclineReason.STOP_NOT_FILLED

    def _position_quantity(self, instrument_id: str) -> Decimal:
        position = self._portfolio().get_position(instrument_id)
        return Decimal("0") if position is None else position.quantity

    def set_close_only(self, close_only: bool) -> None:
        """Enforce close-only capping on every non-engine-owned fill."""
        self._queue.close_only = close_only

    def set_market_fill_gate(
        self, gate: Optional[Callable[[PendingOrder, Bar], Optional[str]]]
    ) -> None:
        """A venue rule a MARKET order must pass before it fills (A-share limit-lock)."""
        self._queue.market_fill_gate = gate

    def set_bar_trades_source(
        self, source: Optional[Callable[[Bar], Optional[Sequence[BarTrade]]]]
    ) -> None:
        """Optional source of sub-bar trade prints used for post-order market fills."""
        self._queue.bar_trades_source = source

    def set_stop_size(self, size: StopSize) -> None:
        self._queue.stop_size = size

    def set_cut_buy_size(self, size: Callable[[str, Decimal], Decimal]) -> None:
        self._queue.cut_buy_size = size

    def opening_buys_last(self, bars: Sequence[Bar], portfolio: Portfolio) -> list[Bar]:
        return self._queue.opening_buys_last(bars, portfolio)

    def open_orders(self) -> tuple[PendingOrder, ...]:
        return tuple(self._queue.orders)

    def has_any_orders(self) -> bool:
        return self._queue.has_any_orders()

    def open_order_instruments(self) -> tuple[str, ...]:
        return self._queue.instrument_ids_with_orders()

    @property
    def orders_version(self) -> int:
        return self._queue.orders_version

    def take_stop_declines(self) -> dict[str, OrderDeclineReason]:
        declines, self._queue.stop_declines = self._queue.stop_declines, {}
        return declines

    def orders_for_instrument(self, instrument_id: str) -> tuple[PendingOrder, ...]:
        return self._queue.orders_for_instrument(instrument_id)

    def is_closing_order(self, order_id: str) -> bool:
        return self._queue.is_closing_order(order_id)

    def is_engine_owned(self, order_id: str) -> bool:
        return self._queue.is_engine_owned(order_id)

    def changed_instruments_since(self, since_version: int) -> Optional[frozenset[str]]:
        return self._queue.changed_instruments_since(since_version)

    def snapshot(self) -> ExchangeSnapshot:
        queue = self._queue
        return ExchangeSnapshot(
            orders=self.open_orders(),
            order_lifecycle=queue.order_lifecycle,
            limit_order_fills=queue.limit_order_fills,
            skipped_limit_orders=queue.skipped_limit_orders,
            stop_order_fills=queue.stop_order_fills,
            skipped_stop_orders=queue.skipped_stop_orders,
            market_order_fills=queue.market_order_fills,
            market_order_retries=queue.market_order_retries,
            cash_refusals=queue.cash_refusals(),
        )

    @property
    def order_lifecycle(self) -> OrderLifecycleCounts:
        return self._queue.order_lifecycle

    def restore_order_lifecycle(self, counts: OrderLifecycleCounts) -> None:
        self._queue.order_lifecycle = counts

    def record_unsubmitted(self, order_type: SignalOrderType) -> None:
        """The engine refused a LIMIT or STOP signal before any order existed (no price)."""
        if order_type is SignalOrderType.LIMIT:
            self._queue.skipped_limit_orders += 1
        elif order_type is SignalOrderType.STOP:
            self._queue.skipped_stop_orders += 1
        else:
            raise ValueError(f"only LIMIT and STOP signals are counted as skipped: {order_type}")

    def note_cash_refusal(self, instrument_id: str, decided_at: datetime) -> None:
        """A simulated purchase that cash left no room to send, counted like one refused at
        its fill."""
        self._queue.refuse_unsent_for_cash(instrument_id, decided_at)

    def note_stop_limit_submitted(self, count: int = 1) -> None:
        """Count protective stop-limit orders armed outside the pending queue."""
        self._queue.note_stop_limit_submitted(count)

    def checkpoint(self, decided_exits: Sequence[PendingOrder] = ()) -> dict[str, object]:
        return self._queue.export_checkpoint_state(decided_exits)

    def restore(self, state: Mapping[str, object]) -> None:
        self._queue.restore_checkpoint_state(state)
        for order in self._queue.take_decided_exits():
            if order.signal.reason is None:
                raise ValueError(f"saved protective exit {order.order_id} has no reason")
            self.restored_exits[order.instrument_id] = order.signal.reason

    def apply_split(
        self, instrument_id: str, ratio: Decimal, *, adjust_history: bool = True
    ) -> None:
        """Adjust open orders (and prior bar when ``adjust_history``) across a stock split."""
        self._queue.apply_split(instrument_id, ratio)
        if not adjust_history:
            return
        prior = self._prior_bars.get(instrument_id)
        if prior is not None and ratio != Decimal("1"):
            self._prior_bars[instrument_id] = scale_bar_for_split(prior, ratio)

    def expire_due(self, step_end: datetime) -> list[ExchangeEvent]:
        """Lapse every time-bounded order whose ``expires_at`` deadline this step end has passed."""
        if not self._queue.has_any_orders():
            return []
        released = self._queue.expire_due(step_end).released
        return self._released(released, ExchangeEventKind.EXPIRED, step_end)

    def tick(self, instrument_id: str, at: datetime) -> list[ExchangeEvent]:
        """Age one instrument's orders a bar; those past their TTL lapse."""
        if not self._queue.has_orders_for(instrument_id):
            return []
        released = self._queue.tick(instrument_id=instrument_id, at=at).released
        return self._released(released, ExchangeEventKind.EXPIRED, at)

    def expire_all(self) -> list[ExchangeEvent]:
        """End of run: every order still queued lapses."""
        released = self._queue.expire_all().released
        return [self._event(ExchangeEventKind.EXPIRED, o, self._flush_time(o)) for o in released]

    def on_quote(
        self,
        instrument_id: str,
        quote: StopQuote,
        timestamp: datetime,
    ) -> list[ExchangeEvent]:
        """Paper/live: fill resting stops a quote has crossed."""
        before = self._queue.orders
        disposition = self._queue.try_fill_stops_on_quote(
            instrument_id, quote, timestamp, self._adapter(), self._portfolio()
        )
        return self._events_from(before, disposition, timestamp)

    def cancel_matching(
        self,
        instrument_id: str,
        order_type: Optional[SignalOrderType] = None,
        direction_positive: Optional[bool] = None,
        order_filter: Optional[Callable[[PendingOrder], bool]] = None,
    ) -> list[ExchangeEvent]:
        """Cancel matching orders through the adapter first, then drop them from the book.

        The adapter must confirm every cancel before local state changes, so a live venue order
        is never dropped locally while still resting. A HELD cancel (``OrderCancelHeldError``) parks
        the order in ``held_orders`` and yields a CANCEL_HELD event after the confirmed cancels
        are applied; any other unconfirmed cancel raises.

        One event per order examined, never two for the same order: CANCELLED for an order the
        adapter confirmed and the book dropped, CANCEL_HELD (carrying the adapter's own error)
        for one whose cancel is held, including an already-parked order that is still held.
        A held order that was in the book is also dropped from it: the caller counts those from the
        events whose order was not already parked. A parked order whose cancel is now confirmed was
        already reported when it left the book, so it yields no event.
        """
        matching = self._queue.find_for_cancel(
            instrument_id,
            order_type=order_type,
            direction_positive=direction_positive,
            order_filter=order_filter,
        )
        parked = [o for o in self.held_orders.values() if o.instrument_id == instrument_id]
        held: list[tuple[PendingOrder, OrderCancelHeldError]] = []
        for order in [*parked, *matching]:
            try:
                cancelled = self._adapter().cancel_order(order.order_id)
            except OrderCancelHeldError as error:
                self.held_orders[order.order_id] = order
                held.append((order, error))
                continue
            self.held_orders.pop(order.order_id, None)
            if not cancelled:
                logger.error(
                    "pending_order_cancel_unconfirmed",
                    extra={
                        "order_id": order.order_id,
                        "instrument_id": order.instrument_id,
                        "order_type": order.order_type.value,
                        "quantity": str(order.quantity),
                    },
                )
                raise RuntimeError(
                    "Execution adapter could not confirm cancellation for "
                    f"pending order {order.order_id}"
                )

        disposition = self._queue.cancel_for_instrument(
            instrument_id,
            order_type=order_type,
            direction_positive=direction_positive,
            order_filter=order_filter,
        )
        if len(disposition.released) != len(matching):
            raise RuntimeError(
                "Pending order cancellation race: adapter-confirmed "
                f"{len(matching)} orders but local queue removed {len(disposition.released)}"
            )
        held_ids = {o.order_id for o, _ in held}
        events = [
            self._event(ExchangeEventKind.CANCELLED, o, self._flush_time(o))
            for o in disposition.released
            if o.order_id not in held_ids
        ]
        events += [self._held_event(o, error) for o, error in held]
        return events

    def confirm_release(self, orders: list[PendingOrder]) -> list[ExchangeEvent]:
        """Notify the adapter of orders the queue already evicted.

        A HELD cancel parks the order (never back in the fill queue) and yields CANCEL_HELD;
        every other unconfirmed cancel raises, since local state and the venue have diverged.
        """
        held: list[ExchangeEvent] = []
        for order in orders:
            try:
                cancelled = self._adapter().cancel_order(order.order_id)
            except OrderCancelHeldError as error:
                self.held_orders[order.order_id] = order
                held.append(self._held_event(order, error))
                continue
            self.held_orders.pop(order.order_id, None)
            if not cancelled:
                logger.error(
                    "expired_pending_order_cancel_unconfirmed",
                    extra={
                        "order_id": order.order_id,
                        "instrument_id": order.instrument_id,
                        "order_type": order.order_type.value,
                        "quantity": str(order.quantity),
                    },
                )
                raise RuntimeError(
                    "Execution adapter could not confirm cancellation for "
                    f"expired pending order {order.order_id}"
                )
        return held

    def _events_from(
        self, before: list[PendingOrder], disposition: QueueDisposition, at: datetime
    ) -> list[ExchangeEvent]:
        """One FILL/PARTIAL_FILL per trade (in fill order), then one event per released order."""
        by_id = {o.order_id: o for o in before}
        filled_orders = [by_id[order_id] for order_id in disposition.filled_ids]
        resting = {o.order_id: o for o in disposition.retained}
        events = [
            self._fill_event(
                order,
                trade,
                resting.get(order.order_id),
                disposition.dropped_remainders.get(order.order_id),
                at,
            )
            for order, trade in zip(filled_orders, disposition.filled, strict=True)
        ]
        for order in disposition.released:
            events.append(
                self._event(
                    self._release_kind(order, at, expired_ids=disposition.expired_ids),
                    order,
                    at,
                )
            )
        return events

    def _fill_event(
        self,
        order: PendingOrder,
        trade: Trade,
        remainder: Optional[PendingOrder],
        dropped_remainder: Optional[Decimal],
        at: datetime,
    ) -> ExchangeEvent:
        """``remainder`` is the order's resting remainder, already in the book.
        ``dropped_remainder`` is the unfilled quantity dropped on a partial fill under DROP;
        ``None`` when the order filled completely (including a capped close that flattened the
        held position)."""
        if remainder is not None:
            remaining = remainder.quantity
            partial = True
        elif dropped_remainder is not None:
            remaining = dropped_remainder
            partial = True
        else:
            remaining = Decimal("0")
            partial = False
        self._advance(at)
        return ExchangeEvent(
            kind=ExchangeEventKind.PARTIAL_FILL if partial else ExchangeEventKind.FILL,
            order_id=order.order_id,
            at=at,
            order=order,
            trade=trade,
            remaining_quantity=remaining,
        )

    def _held_event(self, order: PendingOrder, error: OrderCancelHeldError) -> ExchangeEvent:
        at = self._flush_time(order)
        self._advance(at)
        return ExchangeEvent(
            kind=ExchangeEventKind.CANCEL_HELD,
            order_id=order.order_id,
            at=at,
            order=order,
            error=error,
        )

    @staticmethod
    def _release_kind(
        order: PendingOrder,
        at: datetime,
        *,
        expired_ids: frozenset[str] = frozenset(),
    ) -> ExchangeEventKind:
        """Why ``try_fill_all`` / the quote path released an order the fill loop did not fill."""
        if order.order_id in expired_ids or (
            order.expires_at is not None and at > order.expires_at
        ):
            return ExchangeEventKind.EXPIRED
        if order.reduce_only and order.order_type is SignalOrderType.STOP:
            return ExchangeEventKind.CANCELLED
        return ExchangeEventKind.REJECTED

    def _released(
        self, orders: list[PendingOrder], kind: ExchangeEventKind, at: datetime
    ) -> list[ExchangeEvent]:
        return [self._event(kind, o, at) for o in orders]

    def _event(self, kind: ExchangeEventKind, order: PendingOrder, at: datetime) -> ExchangeEvent:
        self._advance(at)
        unfilled = kind in (ExchangeEventKind.EXPIRED, ExchangeEventKind.CANCELLED)
        return ExchangeEvent(
            kind=kind,
            order_id=order.order_id,
            at=at,
            order=order,
            remaining_quantity=order.quantity if unfilled else Decimal("0"),
        )

    def _advance(self, at: datetime) -> None:
        if self._clock is None or at > self._clock:
            self._clock = at

    def placed_at_for(self, order_id: str) -> Optional[datetime]:
        return self._placed_at_by_id.get(order_id)

    def _flush_time(self, order: PendingOrder) -> datetime:
        """Event time for a release no bar drove: the latest instant seen, never before creation."""
        if self._clock is None or self._clock < order.created_bar_timestamp:
            return order.created_bar_timestamp
        return self._clock
