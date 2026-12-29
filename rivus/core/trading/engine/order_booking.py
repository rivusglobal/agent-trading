"""TradingEngine methods moved verbatim from ``trading_engine.py``: order_booking."""

import logging
from contextlib import suppress
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from typing import (
    Callable,
    List,
    Optional,
    Sequence,
)

from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Trade
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.market_data.fields.book_quote import BookQuote, BookQuoteState
from rivus.core.trading.engine.constant import (
    PROTECTIVE_STOP_ORDER_ID_PREFIX,
    SUB_MINIMUM_TOP_UP_REASON,
)
from rivus.core.trading.engine.execution.adapter import OrderTelemetryContext
from rivus.core.trading.engine.fill.modelling import instrument_prefix
from rivus.core.trading.engine.orders.errors import OrderCancelHeldError
from rivus.core.trading.engine.orders.types import SubmitOrder
from rivus.core.trading.engine.structured_logger import (
    OrderFillTelemetryEvent,
    OrderTelemetryEvent,
    OrderTelemetryStatus,
    liquidity_from_is_maker,
    log_order_fill_telemetry,
    log_order_filled,
    log_order_telemetry,
    log_trade_closed,
    scrub_telemetry_text,
)
from rivus.core.trading.engine.trading_engine_state import TradingEngineState

logger = logging.getLogger(__name__)


class EngineOrderBooking(TradingEngineState):
    def drop_pending_entries_for_instrument(self, instrument_id: str) -> int:
        """Cancel pending strategy entries for ``instrument_id`` and persist the book.

        Preserves reduce-only exits/stops and engine-owned ``SUB_MINIMUM_TOP_UP_REASON`` buys.
        Callers must hold the engine state lock; ``OrderCancelHeldError`` propagates.
        """
        settled = self._tracker.portfolio.get_position(instrument_id)
        settled_quantity = settled.quantity if settled is not None else Decimal("0")

        def is_entry(order: PendingOrder) -> bool:
            if order.reduce_only or order.signal.reason == SUB_MINIMUM_TOP_UP_REASON:
                return False
            if settled_quantity == 0:
                return True
            return (order.quantity > 0) == (settled_quantity > 0)

        cancelled = self._cancel_pending_orders_for_instrument(
            instrument_id,
            order_filter=is_entry,
        )
        if cancelled and settled_quantity == 0:
            self._cancel_orphaned_flat_stops(instrument_id)
        return cancelled

    def _cancel_pending_orders_for_instrument(
        self,
        instrument_id: str,
        order_type: Optional[SignalOrderType] = None,
        direction_positive: Optional[bool] = None,
        order_filter: Optional[Callable[[PendingOrder], bool]] = None,
        *,
        for_exit: bool = False,
    ) -> int:
        """Cancel matching pending orders through the execution adapter first.

        ``PendingOrderQueue`` is only the engine-local intent cache. Live
        adapters may have already submitted a matching pending order to an
        external venue, so replacements must confirm adapter cancellation before
        mutating the local queue or submitting the new order.

        A cancel the adapter reports HELD (``OrderCancelHeldError``:
        the order's venue state is unresolved) does not end the run. The order
        leaves the fill queue for ``_cancel_held_orders`` (never posted again
        from here) and is re-cancelled every bar; already-parked orders on this
        instrument are re-cancelled first. While any stays held this raises
        ``OrderCancelHeldError`` AFTER the confirmed cancels are applied, so the
        caller queues no replacement. ``for_exit``: a held LIMIT does not raise, the
        live adapter accounts for it before it sends the exit. Every other unconfirmed cancel still
        raises ``RuntimeError``.
        """
        already_parked = set(self._exchange.held_orders)
        events = self._exchange.cancel_matching(
            instrument_id,
            order_type=order_type,
            direction_positive=direction_positive,
            order_filter=order_filter,
        )
        # Orders that left the book: confirmed (CANCELLED) or held (CANCEL_HELD, still dropped
        # locally); an already-parked order that stays held never was in the book.
        cancelled_count = sum(e.order_id not in already_parked for e in events)
        if cancelled_count:
            self._persist_pending_orders()
        self._exchange.confirm_fills_saved()
        held_errors = [
            e.error
            for e in events
            if e.error is not None
            and not (for_exit and e.order.order_type is SignalOrderType.LIMIT)
        ]
        if held_errors:
            raise held_errors[0]
        return cancelled_count

    def _cancel_pending_entries_for_instrument(
        self,
        instrument_id: str,
        order_type: SignalOrderType,
        *,
        direction_positive: Optional[bool] = None,
        for_exit: bool = False,
    ) -> int:
        """Retract pending entries of ``order_type`` for one instrument.

        An entry is a pending order that does NOT reduce the settled position:
        it opens exposure from flat or adds to the same side. Orders that
        reduce or flip the settled position (closes, take-profits) are never
        matched. Engine-owned TOP_UP_AND_SELL buys
        (``SUB_MINIMUM_TOP_UP_REASON``) are never matched either: they are part
        of the exit disposition, not a strategy entry. Scope and rationale:
        only strategy entries are retracted.
        """
        settled = self._portfolio_after_decided_exits().get_position(instrument_id)
        settled_quantity = settled.quantity if settled is not None else Decimal("0")

        def is_entry(order: PendingOrder) -> bool:
            if order.signal.reason == SUB_MINIMUM_TOP_UP_REASON:
                return False
            if settled_quantity == 0:
                return True
            return (order.quantity > 0) == (settled_quantity > 0)

        cancelled = self._cancel_pending_orders_for_instrument(
            instrument_id,
            order_type=order_type,
            direction_positive=direction_positive,
            order_filter=is_entry,
            for_exit=for_exit,
        )
        if cancelled and settled_quantity == 0:
            self._cancel_orphaned_flat_stops(instrument_id)
        return cancelled

    def _cancel_orphaned_flat_stops(self, instrument_id: str) -> None:
        """Cancel any reduce-only STOP on a flat instrument whose opposite-side entry is gone."""
        remaining = self._exchange.orders_for_instrument(instrument_id)
        has_buy_entry = any(
            o.order_type is not SignalOrderType.STOP and not o.reduce_only and o.quantity > 0
            for o in remaining
        )
        has_sell_entry = any(
            o.order_type is not SignalOrderType.STOP and not o.reduce_only and o.quantity < 0
            for o in remaining
        )

        def is_orphaned(order: PendingOrder) -> bool:
            if not order.reduce_only:
                return False
            return (order.quantity < 0 and not has_buy_entry) or (
                order.quantity > 0 and not has_sell_entry
            )

        self._cancel_pending_orders_for_instrument(
            instrument_id,
            order_type=SignalOrderType.STOP,
            order_filter=is_orphaned,
        )

    def _cancel_orphaned_flat_stops_after_expiry(
        self, expired_orders: Sequence[PendingOrder]
    ) -> None:
        """Cancel flat stops orphaned when ``expired_orders`` removed their entry."""
        for instrument_id in sorted(
            {
                o.instrument_id
                for o in expired_orders
                if o.order_type is not SignalOrderType.STOP and not o.reduce_only
            }
        ):
            if self._tracker.get_position_quantity(instrument_id) == 0:
                with suppress(OrderCancelHeldError):
                    self._cancel_orphaned_flat_stops(instrument_id)

    def _cancel_orders_after_stop(
        self,
        instrument_id: str,
        exit_quantity: Decimal,
        *,
        limits: bool = True,
        both_sides: bool = False,
    ) -> None:
        """End the waiting market orders, sized before the stop sold, and the limits on the side of
        ``exit_quantity`` (or both sides when ``both_sides`` is True, as when a decided exit is
        withdrawn and flat-book entry limits are invalidated): with nothing left to close, a
        take-profit would open the other side. An entry limit stays after a normal stop. A HELD
        order is parked and cancelled again every bar. On a real venue the limits stay: an exit
        does not end them there."""
        with suppress(OrderCancelHeldError):
            self._cancel_pending_orders_for_instrument(
                instrument_id, order_type=SignalOrderType.MARKET
            )
        if limits and self._adapter.is_simulated:
            self._cancel_pending_orders_for_instrument(
                instrument_id,
                order_type=SignalOrderType.LIMIT,
                direction_positive=None if both_sides else exit_quantity > 0,
            )

    def _cancel_expired_orders(self, expired_orders: List[PendingOrder]) -> None:
        """Confirm venue release for orders ``tick()``/``expire_all()`` already evicted from the
        queue, so a live resting order is never dropped without the venue confirming.

        Unlike ``_cancel_pending_orders_for_instrument`` (which cancels before mutating the queue),
        a raise here means local state and venue have already diverged; recovery relies on restart
        reconciliation. A HELD cancel (``OrderCancelHeldError``) is not raised: the order is parked
        in ``_cancel_held_orders`` (never back in the fill queue) and re-cancelled every bar. Any
        other unconfirmed cancel raises.
        """
        self._exchange.confirm_release(expired_orders)

    def _with_fill_bar_index(self, trade: Trade) -> Trade:
        """Stamp the current primary bar onto a fill that does not have one.

        Outside a bar step ``_fill_bar_index`` is None, so live intent fills
        and quote-triggered stops stay unstamped. A non-index is ignored
        rather than raised: one bad stamp must not drop the fill.
        """
        index = self._fill_bar_index
        if trade.bar_index is not None or index is None:
            return trade
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            return trade
        return replace(trade, bar_index=index)

    def _hold_fills(self, fills: List[Trade]) -> None:
        """Call before persisting a book these fills left: a crash must not lose both."""
        if self._state:
            self._state.hold_fills([self._with_fill_bar_index(trade) for trade in fills])

    def _record_trade(self, trade: Trade) -> None:
        """Record a trade from a fill.

        this is the MANDATORY recording path for any position mutation
        outside startup replay. Every closing and opening fill must
        route here, because this is where protective-exit lifecycle state is
        derived from the resulting position (``_sync_protective_exit_state``).
        A new caller that mutates the portfolio via ``_tracker.apply_trade``
        directly is a violation of that invariant — the two existing bare callers
        (``UnifiedRealtimeEngine.recover_state`` and
        ``_seed_portfolio_from_filled_intents``) replay fills already recorded
        elsewhere at startup, and legitimately bypass this.
        """
        trade = self._with_fill_bar_index(trade)
        if trade.fill_type is None:
            raise ValueError("filled Trade must identify its originating order type")

        # Validate before mutating: a fill the WAL would refuse must not reach the book, or a
        # restart re-applies the unapplied intent to a fresh book and fails the same way.
        # Held from here: booking can save the order book before the log write below.
        if self._state is not None:
            self._state.validate_trade(trade)
            self._state.hold_fills([trade])

        # Capture pre-trade position for P&L detection
        pre_trade_pos = self._tracker.portfolio.get_position(trade.instrument_id)

        self._tracker.apply_trade(trade)
        self._trades.append(trade)
        self._markout_tracker.record_fill(trade)

        # Reconcile protective-exit state against the position this
        # trade just produced, at the one choke point every closing path shares.
        exit_was_decided = self._protective_exit.is_exit_decided(trade.instrument_id)
        self._sync_protective_exit_state(trade, pre_trade_pos)
        if trade.instrument_id in self._part_filled_stops:
            self._sync_part_filled_stop(trade.instrument_id)
        if (
            self._adapter.is_simulated
            and trade.fill_type == SignalOrderType.STOP.value
            and not exit_was_decided
            and not self._tracker.portfolio.has_position(trade.instrument_id)
        ):
            self._cancel_orders_after_stop(trade.instrument_id, trade.quantity)

        # Feed the executed trade to the A-share T+1 ledger so
        # same-day buys are tracked for the next sellable-quantity check.
        if self._a_share_policy is not None:
            self._a_share_policy.record_trade(trade, session_day=self._a_share_session_day(trade))

        # Structured logging: order filled
        log_order_filled(trade)

        # Structured logging: trade closed (when position is reduced or closed)
        if pre_trade_pos and not pre_trade_pos.is_flat:
            post_trade_pos = self._tracker.portfolio.get_position(trade.instrument_id)
            position_closed = post_trade_pos is None or post_trade_pos.is_flat
            # Detect reduce or flip: sign change or position closed
            pre_sign = 1 if pre_trade_pos.quantity > 0 else -1
            trade_reduces = (pre_sign == 1 and trade.quantity < 0) or (
                pre_sign == -1 and trade.quantity > 0
            )
            if position_closed or trade_reduces:
                # Compute realized P&L for the closed portion
                closed_qty = min(abs(pre_trade_pos.quantity), abs(trade.quantity))
                realized_pnl = closed_qty * pre_sign * (trade.price - pre_trade_pos.entry_price)
                pnl_pct = (
                    (
                        (trade.price - pre_trade_pos.entry_price)
                        / pre_trade_pos.entry_price
                        * pre_sign
                        * Decimal("100")
                    )
                    if pre_trade_pos.entry_price != 0
                    else Decimal("0")
                )
                log_trade_closed(
                    trade,
                    entry_price=pre_trade_pos.entry_price,
                    quantity=closed_qty * pre_sign,
                    pnl=realized_pnl,
                    pnl_pct=pnl_pct,
                )

        if self._on_trade:
            self._on_trade(trade)
        if self._state:
            self._state.save_trade(trade)

    def _telemetry_book_quote(self, instrument_id: str) -> BookQuote:
        try:
            if self._book_quote is not None:
                quote = self._book_quote(instrument_id)
                if isinstance(quote, BookQuote) and quote.state is not BookQuoteState.NO_QUOTE:
                    return quote
            return BookQuote.from_l2_snapshot(self._current_books.get(instrument_id))
        except Exception as exc:
            logger.exception(
                "simulated_telemetry_book_quote_failed",
                exc_info=False,
                extra={
                    "instrument_id": instrument_id,
                    "error": scrub_telemetry_text(type(exc).__name__),
                },
            )
            return BookQuote.no_quote()

    def _telemetry_context_for(self, order_id: str) -> Optional[OrderTelemetryContext]:
        cached = self._order_telemetry_context.get(order_id)
        if cached is not None:
            return cached
        for pending in self._exchange.open_orders():
            if pending.order_id == order_id:
                return OrderTelemetryContext(
                    signal_id=pending.signal.signal_id,
                    signal_bar_ts=pending.created_bar_timestamp,
                    signal_bar_price=pending.signal_bar_price,
                    stop_price=pending.trigger_price,
                )
        return None

    def _emit_simulated_order_telemetry(self, order: PendingOrder) -> None:
        try:
            placed_at = self._exchange.placed_at_for(order.order_id)
            sent_at = placed_at if placed_at is not None else order.created_bar_timestamp
            mode = "paper" if (placed_at is not None or self._state is not None) else "backtest"
            quote = self._telemetry_book_quote(order.instrument_id)
            send_bid = quote.best_bid if quote.state is not BookQuoteState.NO_QUOTE else None
            send_ask = quote.best_ask if quote.state is not BookQuoteState.NO_QUOTE else None
            send_as_of = quote.as_of if quote.state is not BookQuoteState.NO_QUOTE else None
            log_order_telemetry(
                OrderTelemetryEvent(
                    order_id=order.order_id,
                    client_order_id=None,
                    exchange_order_id=None,
                    mode=mode,
                    venue=instrument_prefix(order.instrument_id) or "simulated",
                    instrument_id=order.instrument_id,
                    side="buy" if order.quantity > 0 else "sell",
                    order_type=order.order_type.value,
                    quantity=abs(order.quantity),
                    limit_price=order.limit_price,
                    stop_price=order.trigger_price,
                    reduce_only=order.reduce_only,
                    status=OrderTelemetryStatus.ACCEPTED,
                    decline_reason=None,
                    signal_id=order.signal.signal_id,
                    signal_bar_ts=order.created_bar_timestamp,
                    signal_bar_price=order.signal_bar_price,
                    sent_at=sent_at,
                    confirmed_at=sent_at,
                    send_best_bid=send_bid,
                    send_best_ask=send_ask,
                    send_quote_as_of=send_as_of,
                )
            )
        except Exception as exc:
            logger.exception(
                "simulated_order_telemetry_failed",
                exc_info=False,
                extra={
                    "order_id": order.order_id,
                    "error": scrub_telemetry_text(type(exc).__name__),
                },
            )

    def _emit_simulated_fill_telemetry(self, order_id: str, trade: Trade) -> None:
        try:
            log_order_fill_telemetry(
                OrderFillTelemetryEvent(
                    order_id=order_id,
                    fill_id=trade.trade_id,
                    instrument_id=trade.instrument_id,
                    side="buy" if trade.quantity > 0 else "sell",
                    filled_at=trade.timestamp,
                    price=trade.price,
                    size=abs(trade.quantity),
                    fee=trade.fees,
                    base_fee=Decimal("0"),
                    liquidity=liquidity_from_is_maker(trade.is_maker),
                )
            )
        except Exception as exc:
            logger.exception(
                "simulated_fill_telemetry_failed",
                exc_info=False,
                extra={
                    "order_id": order_id,
                    "fill_id": trade.trade_id,
                    "error": scrub_telemetry_text(type(exc).__name__),
                },
            )

    def _emit_simulated_synthetic_exit_telemetry(
        self,
        order_id: str,
        trade: Trade,
        *,
        signal_id: str,
        bar: Optional[Bar] = None,
    ) -> None:
        try:
            mode = "paper" if self._state is not None else "backtest"
            quote = self._telemetry_book_quote(trade.instrument_id)
            send_bid = quote.best_bid if quote.state is not BookQuoteState.NO_QUOTE else None
            send_ask = quote.best_ask if quote.state is not BookQuoteState.NO_QUOTE else None
            send_as_of = quote.as_of if quote.state is not BookQuoteState.NO_QUOTE else None
            signal_bar_price: Optional[Decimal] = None
            if bar is not None:
                parsed_close = Decimal(str(bar.close))
                if parsed_close.is_finite():
                    signal_bar_price = parsed_close
            log_order_telemetry(
                OrderTelemetryEvent(
                    order_id=order_id,
                    client_order_id=None,
                    exchange_order_id=None,
                    mode=mode,
                    venue=instrument_prefix(trade.instrument_id) or "simulated",
                    instrument_id=trade.instrument_id,
                    side="buy" if trade.quantity > 0 else "sell",
                    order_type=SignalOrderType.MARKET.value,
                    quantity=abs(trade.quantity),
                    limit_price=None,
                    stop_price=None,
                    reduce_only=True,
                    status=OrderTelemetryStatus.ACCEPTED,
                    decline_reason=None,
                    signal_id=signal_id,
                    signal_bar_ts=bar.timestamp if bar is not None else trade.timestamp,
                    signal_bar_price=signal_bar_price,
                    sent_at=trade.timestamp,
                    confirmed_at=trade.timestamp,
                    send_best_bid=send_bid,
                    send_best_ask=send_ask,
                    send_quote_as_of=send_as_of,
                )
            )
        except Exception as exc:
            logger.exception(
                "simulated_synthetic_exit_order_telemetry_failed",
                exc_info=False,
                extra={
                    "order_id": order_id,
                    "error": scrub_telemetry_text(type(exc).__name__),
                },
            )
        self._emit_simulated_fill_telemetry(order_id, trade)

    def _submit_order(self, cmd: SubmitOrder, *, engine_owned: bool = False) -> PendingOrder:
        """Submit one order to the exchange, persist the book, return the accepted order."""
        just_after = cmd.created_bar_end + timedelta(microseconds=1)
        (accepted,) = self._exchange.submit(
            cmd,
            engine_owned=engine_owned,
            last_bar=self._prior_sealed_bar(cmd.instrument_id, just_after),
        )
        order = accepted.order
        self._order_telemetry_context[order.order_id] = OrderTelemetryContext(
            signal_id=order.signal.signal_id,
            signal_bar_ts=order.created_bar_timestamp,
            signal_bar_price=order.signal_bar_price,
            stop_price=order.trigger_price,
        )
        if len(self._order_telemetry_context) > 4096:
            self._order_telemetry_context.pop(next(iter(self._order_telemetry_context)))
        self._persist_pending_orders()
        if self._adapter.is_simulated:
            self._emit_simulated_order_telemetry(order)
        return order

    def _persist_pending_orders(self) -> None:
        """Durably snapshot the pending-order queue after it mutates.

        Written after each mutation, not per bar, so a crash leaves the true queue on disk.
        A no-op without ``state_persistence`` (backtest, paper without a WAL).
        """
        if self._state:
            self._state.save_pending_orders_snapshot(
                self._exchange.checkpoint(self._decided_exit_orders())
            )

    def _persist_protective_exits(self) -> None:
        """Durably snapshot active protective-exit state after it mutates."""
        if self._state:
            # A decided exit is persisted in pending_orders.json (as a closing market order),
            # so an older image rolling back sells it once without re-triggering its trail stop.
            self._state.save_protective_exits_snapshot(
                self._protective_exit.export_saved_state(
                    held=self._tracker.portfolio.positions.keys()
                )
            )

    def _decided_exit_orders(self) -> List[PendingOrder]:
        """Each decided exit as the closing market order it is, for the saved book only: an image
        that does not know decided exits still sells the position."""
        portfolio = self._tracker.portfolio
        # A save during the start comes before the restored exits are taken up.
        decided = {**self._exchange.restored_exits, **self._protective_exit.decided_reasons()}
        return [
            PendingOrder(
                order_id=f"{PROTECTIVE_STOP_ORDER_ID_PREFIX}{instrument_id}",
                signal=Signal(
                    signal_id=f"{PROTECTIVE_STOP_ORDER_ID_PREFIX}{instrument_id}",
                    strategy_id=type(self._strategy).__name__,
                    instrument_id=instrument_id,
                    timestamp=portfolio.timestamp,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=Decimal("0"),
                    confidence=1.0,
                    reason=reason,
                ),
                instrument_id=instrument_id,
                quantity=-self._tracker.get_position_quantity(instrument_id),
                order_type=SignalOrderType.MARKET,
                trigger_price=None,
                limit_price=None,
                created_bar_timestamp=portfolio.timestamp,
                ttl_bars=None,
            )
            for instrument_id, reason in decided.items()
            if portfolio.has_position(instrument_id)
        ]
