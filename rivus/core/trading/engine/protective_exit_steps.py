"""TradingEngine methods moved verbatim from ``trading_engine.py``: protective_exit_steps."""

import logging
from contextlib import suppress
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from typing import (
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from rivus.core.contracts.portfolio import Portfolio, Trade
from rivus.core.contracts.protective_exit import ProtectiveExitParams
from rivus.core.contracts.signal import Signal, SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.market_data.bars.bar_builder import (
    FREQUENCY_DELTAS,
    Bar,
    Frequency,
)
from rivus.core.market_data.trading_calendar import (
    resolve_market_calendar,
)
from rivus.core.trading.engine.constant import (
    PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS,
    PROTECTIVE_STOP_ORDER_ID_PREFIX,
)
from rivus.core.trading.engine.execution.adapter import FillResult, fills_market_orders_at_open
from rivus.core.trading.engine.market.exchange_event import ExchangeEvent, ExchangeEventKind
from rivus.core.trading.engine.orders.errors import OrderCancelHeldError
from rivus.core.trading.engine.orders.open_exits import NOT_KEPT
from rivus.core.trading.engine.orders.pending_order_book import enters_before_stop
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.orders.types import BarTurn
from rivus.core.trading.engine.risk.protective_exit import StandingStop
from rivus.core.trading.engine.risk.sub_minimum_exit import (
    SubMinimumPosition,
)
from rivus.core.trading.engine.risk.types import ProtectiveExitNotSubmitted
from rivus.core.trading.engine.step_recording import _StepOutcome
from rivus.core.trading.engine.trading_engine_state import TradingEngineState

logger = logging.getLogger(__name__)


class EngineProtectiveExitSteps(TradingEngineState):
    def _apply_trail_params(self, step_bars: List[Bar], signals: List[Signal]) -> None:
        """Hand each TRAIL signal's parameters to the evaluator, for use from the next bar."""
        # Only on the instrument's own bar of this step, in session: params must not ratchet
        # off a bar that cannot trade. The strategy re-emits TRAIL every bar.
        own_bars = {b.instrument_id: b for b in step_bars}
        trail_signals = [s for s in signals if s.order_type == SignalOrderType.TRAIL]
        for trail_signal in trail_signals:
            if trail_signal.instrument_id in self._basis_mismatched_instruments:
                continue
            own_bar = own_bars.get(trail_signal.instrument_id)
            if own_bar is None or self._is_off_session_equity(trail_signal.instrument_id, own_bar):
                continue
            self._protective_exit.update_params(
                trail_signal.instrument_id, ProtectiveExitParams.from_signal(trail_signal)
            )

    def _portfolio_after_decided_exits(self) -> Portfolio:
        """The book this step's orders are sized for. A decided exit fills before them at the next
        open, so its position counts as sold at its mark."""
        portfolio = self._tracker.portfolio
        if self._book_after_exits is not None and self._book_after_exits[0] is portfolio:
            return self._book_after_exits[1]
        leaving = self._protective_exit.decided_exits() & portfolio.positions.keys()
        after = portfolio
        if leaving:
            proceeds = sum(portfolio.positions[i].market_value for i in sorted(leaving))
            after = replace(
                portfolio,
                cash=portfolio.cash + proceeds,
                positions={i: p for i, p in portfolio.positions.items() if i not in leaving},
            )
        self._book_after_exits = (portfolio, after)
        return after

    def _withdraw_unsellable_exits(
        self, decided_before: frozenset[str], step_cut: datetime, out: _StepOutcome
    ) -> None:
        """A position under the venue minimum cannot be sold, so it never carries a decided exit:
        the configured rule for such a rest applies instead (or on a whole-share venue, where
        top-up cannot clear a fractional residual, the blocked exit is surfaced). Orders sized for
        the book after an exit in ``decided_before`` go with the decision."""
        for instrument_id in sorted(self._protective_exit.decided_exits()):
            constraints = self._venue_constraints.constraints_for(instrument_id)
            held = abs(self._tracker.get_position_quantity(instrument_id))
            if constraints is None or held >= constraints.min_size:
                continue
            # After a restart another instrument's bar can come first; the rule needs a price.
            if self._latest_bar_or_none(instrument_id, step_cut) is None:
                continue
            self._protective_exit.withdraw_decision(instrument_id)
            if instrument_id in decided_before:
                self._cancel_orders_after_stop(
                    instrument_id,
                    -self._tracker.get_position_quantity(instrument_id),
                    both_sides=True,
                )
            if constraints.whole_share_only:
                if instrument_id not in out.exits_not_submitted:
                    out.exits_not_submitted[instrument_id] = self._protective_exit_not_submitted(
                        instrument_id,
                        OrderDeclineReason.BELOW_VENUE_MINIMUM,
                        self._protective_exits_not_submitted.get(instrument_id),
                    )
            else:
                self._dispose_of_unsellable_rest(instrument_id, constraints.min_size, step_cut)

    def _dispose_of_unsellable_rest(
        self, instrument_id: str, venue_minimum: Decimal, step_cut: datetime
    ) -> None:
        self._handle_sub_minimum_dust(
            SubMinimumPosition(
                instrument_id=instrument_id,
                held_quantity=self._tracker.get_position_quantity(instrument_id),
                price=Decimal(str(self._bar_as_of(instrument_id, step_cut).close)),
                venue_minimum=venue_minimum,
                timestamp=step_cut,
            )
        )

    def _run_protective_exits(
        self, bar: Bar, step_bars: List[Bar], step_cut: datetime, out: _StepOutcome
    ) -> Set[str]:
        """Evaluate the protective exit of every guarded position whose instrument has a bar in
        this step; returns the instruments an exit fill flattened."""
        own_bars = {b.instrument_id: b for b in step_bars}
        out.decided_before = self._protective_exit.decided_exits()
        simulated = self._adapter.is_simulated
        if simulated:
            self._settle_opens(bar, own_bars, step_cut, out)
            self._fill_turn(BarTurn.ENTRY_BEFORE_STOP, bar, own_bars, step_cut, out)
            own_bars_left = self._fill_nearer_own_stops(bar, own_bars, step_cut, out)
        else:
            self._retry_open_exits(bar, step_bars, step_cut, out, out.closed_by_exit)
        # The iteration domain is active protective state INTERSECTED with a currently-held
        # non-flat position — see ``_protectively_guarded_instruments``.
        for instrument_id in self._protectively_guarded_instruments():
            if instrument_id not in out.settled:
                self._run_protective_exit(
                    instrument_id, own_bars.get(instrument_id), bar, step_cut, out
                )
        if simulated:
            self._fill_turn(BarTurn.STOP, bar, own_bars_left, step_cut, out)
        else:
            # What the limits had filled that a live exit cancelled first.
            late = self._settle_held_orders(bar, step_bars, step_cut)
            out.fills.extend(late)
            moved = {trade.instrument_id for trade in late}
            out.closed_by_exit -= moved
            out.closed_by_exit |= {i for i in moved if self._tracker.get_position_quantity(i) == 0}
            self._retry_open_exits(bar, step_bars, step_cut, out, out.closed_by_exit)
        return out.closed_by_exit

    def _fill_nearer_own_stops(
        self, bar: Bar, own_bars: Dict[str, Bar], step_cut: datetime, out: _StepOutcome
    ) -> Dict[str, Bar]:
        """Fill the strategy's stops that the price meets before the engine's stop, which is tested
        on what they leave, and the entry limits between the two; returns the bars whose stops have
        not had their turn."""
        nearer = {
            i: own_bar for i, own_bar in own_bars.items() if self._own_stop_is_nearer(own_bar)
        }
        self._fill_turn(BarTurn.STOP, bar, nearer, step_cut, out)
        between = {i: b for i, b in nearer.items() if self._reached_engine_stop(b)}
        self._fill_turn(BarTurn.ENTRY_BEFORE_STOP, bar, between, step_cut, out)
        return {i: own_bar for i, own_bar in own_bars.items() if i not in nearer}

    def _own_stop_is_nearer(self, own_bar: Bar) -> bool:
        engine_stop = self._reached_engine_stop(own_bar)
        held = self._tracker.get_position_quantity(own_bar.instrument_id)
        side = 1 if held > 0 else -1
        opened = Decimal(str(own_bar.open))
        return engine_stop is not None and any(
            order.order_type is SignalOrderType.STOP
            and order.triggered_at is None
            and order.trigger_price is not None
            and order.quantity * held < 0
            and _stop_rank(side, opened, order.trigger_price, order.limit_price)
            < _stop_rank(side, opened, engine_stop.price, engine_stop.limit_price)
            for order in self._exchange.orders_for_instrument(own_bar.instrument_id)
        )

    def _run_protective_exit(
        self,
        instrument_id: str,
        own_bar: Optional[Bar],
        bar: Bar,
        step_cut: datetime,
        out: _StepOutcome,
    ) -> None:
        """Fill one decided exit, or test one standing stop."""
        # A protective-exit fill is a real submission: evaluate() calls
        # adapter.try_fill_stop_order, which for LiveAdapter hits the broker. It
        # therefore needs a bar of this step, as a pending order's fill does: in a
        # mixed universe a 24/7 market steps all weekend, when an equity's newest
        # bar is still Friday's. A name inside an untradable span (a delisted name that
        # still gets a stray bar) is closed by the engine, never by a stop. A blocked exit
        # stays reported meanwhile.
        if instrument_id in self._basis_mismatched_instruments:
            return
        if own_bar is None or self._without_bars(instrument_id):
            blocked = self._protective_exits_not_submitted.get(instrument_id)
            if blocked is not None:
                out.exits_not_submitted[instrument_id] = blocked
            return
        if self._is_off_session_equity(instrument_id, own_bar):
            logger.info(
                "protective_exit_skipped_off_session",
                extra={
                    "instrument_id": instrument_id,
                    "timestamp": self._bar_end_instant(
                        bar, self._config.primary_frequency
                    ).isoformat(),
                    "calendar": resolve_market_calendar(instrument_id).value,
                },
            )
            return
        position = self._tracker.portfolio.get_position(instrument_id)
        if position is not None and not position.is_flat:
            exit_quantity = self._closable_quantity(position)
            if exit_quantity == 0:
                out.exits_not_submitted[instrument_id] = self._protective_exit_not_submitted(
                    instrument_id,
                    OrderDeclineReason.HOLDINGS_UNRECONCILED,
                    self._protective_exits_not_submitted.get(instrument_id),
                )
                return
            self._protective_exit.set_closable_quantity(instrument_id, exit_quantity)
            if self._exchange.open_exits.covers(instrument_id, exit_quantity, None):
                self._protective_exit.set_closable_quantity(instrument_id, None)
                return
        trade = self._protective_exit.test_standing_stop(
            instrument_id=instrument_id,
            bar=own_bar,
            timestamp=self._bar_end_instant(bar, self._config.primary_frequency),
            adapter=self._adapter,
            portfolio=self._tracker.portfolio,
        )
        if trade is not None:
            self._audit_simulated_fill(trade, own_bar)
        self._book_protective_exit(instrument_id, own_bar, trade, step_cut, out)

    def _close_protective_bars(self, step_cut: datetime, out: _StepOutcome) -> Set[str]:
        """Move each stop on with this bar's settings and close; returns the instruments an exit
        has flattened this step."""
        for instrument_id in self._protective_exit.open_closes():
            audit_bar = self._latest_bar_or_none(instrument_id, step_cut)
            trade = self._protective_exit.take_close(
                instrument_id, self._adapter, self._tracker.portfolio
            )
            if trade is not None and audit_bar is not None:
                self._audit_simulated_fill(trade, audit_bar, allow_same_bar=True)
            self._book_protective_exit(instrument_id, audit_bar, trade, step_cut, out)
        self._protective_exits_not_submitted = out.exits_not_submitted
        self._advance_part_filled_stops(out)
        if not self._adapter.is_simulated:
            self._report_stop_declines(set())
        if self._protective_exit.active_instruments:
            self._persist_protective_exits()
        return out.closed_by_exit

    def _book_protective_exit(
        self,
        instrument_id: str,
        own_bar: Optional[Bar],
        trade: Optional[Trade],
        step_cut: datetime,
        out: _StepOutcome,
    ) -> None:
        """Record a protective exit's fill, or why its order was not submitted."""
        position = self._tracker.portfolio.get_position(instrument_id)
        exit_quantity = (
            Decimal("0")
            if position is None or position.is_flat
            else self._closable_quantity(position)
        )
        declined = self._protective_exit.take_decline(instrument_id)
        unsold = self._protective_exit.take_unsold(instrument_id)
        stop_limit_submitted = self._protective_exit.take_stop_limit_submitted(instrument_id)
        if stop_limit_submitted > 0:
            self._exchange.note_stop_limit_submitted(stop_limit_submitted)
        noted = (
            False
            if own_bar is None
            else self._note_protective_exit(own_bar, exit_quantity, trade, declined)
        )
        raw_constraints = (
            self._venue_constraints.constraints_for(instrument_id)
            if trade is None and declined is OrderDeclineReason.BELOW_VENUE_MINIMUM
            else None
        )
        # On a whole-share equity venue, TOP_UP_AND_SELL cannot resolve a fractional residual
        # (buying +1 share leaves a fractional remainder that loops buy-1/sell-1), so surface
        # the blocked stop instead of queuing a top-up buy.
        dust_constraints = (
            None if raw_constraints is None or raw_constraints.whole_share_only else raw_constraints
        )
        if dust_constraints is not None:
            self._dispose_of_unsellable_rest(instrument_id, dust_constraints.min_size, step_cut)
        if trade is None and declined is not None and dust_constraints is None and not noted:
            # BELOW_VENUE_MINIMUM is owned by the dust handler above when
            # the minimum is readable; when it is not, the dust handler
            # cannot run, so the blocked exit is counted here rather than
            # dropped silently.
            out.exits_not_submitted[instrument_id] = self._protective_exit_not_submitted(
                instrument_id, declined, self._protective_exits_not_submitted.get(instrument_id)
            )
        if trade:
            out.fills.append(trade)
            self._record_trade(trade)
            self._exchange.confirm_fills_saved()
            if self._adapter.is_simulated:
                self._emit_simulated_synthetic_exit_telemetry(
                    f"{PROTECTIVE_STOP_ORDER_ID_PREFIX}{instrument_id}:{trade.trade_id}",
                    trade,
                    signal_id=f"{PROTECTIVE_STOP_ORDER_ID_PREFIX}{instrument_id}",
                    bar=own_bar,
                )
            if unsold is not None and not noted:
                self._note_part_filled_stop(instrument_id, unsold, out)
            else:
                self._part_filled_stops.pop(instrument_id, None)

            # A protective stop is sized to the whole position,
            # but the bar's traded volume can cap the fill below that, so
            # a returned Trade no longer implies a completed exit. Only a
            # fill that actually flattened suppresses the strategy's own
            # exit signal for this bar — otherwise the residual would be
            # left with no stop AND no route out via the strategy, which
            # is strictly worse than the phantom fill the cap removes.
            # Mirrors the post-trade position re-read PendingOrderQueue
            # already uses for its flatten guard.
            #
            # This re-read now serves ONLY signal suppression.
            # Retiring the protective state is a different concern and is
            # no longer done here — ``_record_trade`` above derived it
            # from this same post-trade position, for every closing path
            # rather than just this one. Do not re-conflate the two.
            post_exit_position = self._tracker.portfolio.get_position(instrument_id)
            if post_exit_position is None or post_exit_position.is_flat:
                out.closed_by_exit.add(instrument_id)
                # An order of this step may open a new position, which a stop-limit that
                # waited for the old one must not exit. One that this bar triggered was sized for
                # that order too.
                with suppress(OrderCancelHeldError):
                    self._cancel_waiting_stop_limits(
                        instrument_id, trade.quantity, triggered_before=step_cut, for_exit=True
                    )

            # Orders queued since an exit was decided were already sized for the flat book.
            if instrument_id not in out.decided_before:
                self._cancel_orders_after_stop(
                    instrument_id, trade.quantity, limits=instrument_id in out.closed_by_exit
                )

    def _settle_opens(
        self, bar: Bar, own_bars: Dict[str, Bar], step_cut: datetime, out: _StepOutcome
    ) -> None:
        """Everything that comes before a later price of the bar, for all instruments of the step:
        cancel what may no longer fill, then fill the decided exits and what the opens fill."""
        due = [e.order for e in self._exchange.expire_due(step_cut)]
        self._cancel_expired_orders(due)
        self._cancel_orphaned_flat_stops_after_expiry(due)
        out.fills.extend(self._retire_before_fills(step_cut))
        for instrument_id in self._protectively_guarded_instruments():
            if instrument_id in out.decided_before:
                self._run_protective_exit(
                    instrument_id, own_bars.get(instrument_id), bar, step_cut, out
                )
        self._withdraw_unsellable_exits(out.decided_before, step_cut, out)
        out.settled |= out.decided_before
        self._fill_turn(BarTurn.AT_THE_OPEN, bar, own_bars, step_cut, out)

    def _fill_turn(
        self,
        turn: BarTurn,
        bar: Bar,
        own_bars: Dict[str, Bar],
        step_cut: datetime,
        out: _StepOutcome,
    ) -> None:
        """Fill the orders of one turn for every instrument of the step, a buy after the sales that
        pay for it."""
        # An order sized for the flat book waits until the decided exit is complete.
        waiting = out.decided_before & self._protective_exit.decided_exits()
        for own_bar in self._exchange.opening_buys_last(
            list(own_bars.values()), self._tracker.portfolio
        ):
            instrument_id = own_bar.instrument_id
            if (
                instrument_id in self._basis_mismatched_instruments
                or instrument_id in waiting
                or not self._exchange.orders_for_instrument(instrument_id)
            ):
                continue
            engine_stop = out.engine_stops.get(instrument_id)
            if instrument_id not in out.settled and turn is not BarTurn.STOP:
                reached = self._reached_engine_stop(own_bar)
                engine_stop = engine_stop if reached is None else reached.price
            if engine_stop is not None and turn is BarTurn.ENTRY_BEFORE_STOP:
                out.engine_stops[instrument_id] = engine_stop
            at = self._bar_end_instant(own_bar, self._config.primary_frequency)
            self._exchange.set_close_only(self._is_instrument_close_only(instrument_id))
            try:
                events = self._exchange.on_bar(
                    own_bar,
                    at,
                    reference_bar=self._prior_sealed_bar(instrument_id, at),
                    turn=turn,
                    engine_stop=engine_stop,
                )
            finally:
                self._exchange.set_close_only(self._loss_state.close_only)
            out.declined_closes.update(self._exchange.last_declined_closes)
            if not events:
                continue
            fills: List[Trade] = []
            for event in events:
                if event.trade is not None:
                    self._audit_simulated_fill(
                        event.trade,
                        own_bar,
                        created_bar_timestamp=event.order.created_bar_timestamp,
                    )
                    fills.append(event.trade)
            self._hold_fills(fills)
            self._persist_pending_orders()
            self._cancel_expired_orders([e.order for e in events if e.trade is None])
            held_before = self._tracker.get_position_quantity(instrument_id)
            self._book_fills(
                fills,
                own_bar,
                step_cut,
                turn="at_open" if turn is BarTurn.AT_THE_OPEN else "in_bar",
            )
            if self._adapter.is_simulated:
                for event in events:
                    if event.trade is not None:
                        self._emit_simulated_fill_telemetry(event.order_id, event.trade)
            self._record_stop_events(events, out)
            out.fills.extend(fills)
            if held_before * self._tracker.get_position_quantity(instrument_id) <= 0:
                out.settled.add(instrument_id)

    def _reached_engine_stop(self, own_bar: Bar) -> Optional[StandingStop]:
        """The protective stop that ``own_bar`` may trade and reaches."""
        instrument_id = own_bar.instrument_id
        if self._without_bars(instrument_id) or self._is_off_session_equity(instrument_id, own_bar):
            return None
        return self._protective_exit.reached_stop(
            own_bar, self._bar_end_instant(own_bar, self._config.primary_frequency)
        )

    def _waits_for_the_running_bar(self, instrument_id: str, at: datetime) -> bool:
        """Whether a simulated order that comes before a stop fills on the bar a quote at ``at`` is
        in. A thin market has bars far apart, so this holds for one bar after the market order, or
        after the stop that an entry limit goes before."""
        span = FREQUENCY_DELTAS[Frequency(self._config.primary_frequency)]
        orders = [
            order
            for order in self._exchange.orders_for_instrument(instrument_id)
            if order.created_bar_timestamp < at
        ]
        fresh = [order for order in orders if at <= order.created_bar_timestamp + span]
        if fills_market_orders_at_open(self._adapter) and any(
            order.order_type is SignalOrderType.MARKET for order in fresh
        ):
            return True
        return any(
            stop.trigger_price is not None
            and stop.triggered_at is None
            and stop.quantity * order.quantity < 0
            and enters_before_stop(order, stop.trigger_price)
            for stop in fresh
            if stop.order_type is SignalOrderType.STOP
            for order in orders
        )

    def _note_part_filled_stop(
        self, instrument_id: str, unsold_quantity: Decimal, out: Optional[_StepOutcome]
    ) -> None:
        """Record the unsigned unfilled size of a stop that filled only in part."""
        held = self._tracker.get_position_quantity(instrument_id)
        remaining = min(abs(unsold_quantity), abs(held))
        if held == 0 or remaining == 0:
            self._part_filled_stops.pop(instrument_id, None)
            return
        previous = self._part_filled_stops.get(instrument_id)
        if previous is None:
            bars = 1
        elif out is not None and instrument_id not in out.part_filled_noted:
            bars = previous.consecutive_bars + 1
        else:
            bars = previous.consecutive_bars
        report = ProtectiveExitNotSubmitted(
            instrument_id=instrument_id,
            position_quantity=held,
            decline_reason=OrderDeclineReason.STOP_NOT_FILLED,
            consecutive_bars=bars,
            unsold_quantity=remaining,
        )
        self._part_filled_stops[instrument_id] = report
        if out is not None:
            out.part_filled_noted.add(instrument_id)
        if previous is None or (
            bars != previous.consecutive_bars
            and bars % PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS == 0
        ):
            logger.error("protective_exit_not_submitted", extra=report.to_record())

    def _record_stop_events(
        self, events: Sequence[ExchangeEvent], out: Optional[_StepOutcome]
    ) -> None:
        """Surface any part-filled strategy stop, and clear it once a later stop fill finishes."""
        for event in events:
            if event.order.order_type is not SignalOrderType.STOP:
                continue
            if event.kind is ExchangeEventKind.PARTIAL_FILL and abs(event.remaining_quantity) > 0:
                self._note_part_filled_stop(
                    event.order.instrument_id, abs(event.remaining_quantity), out
                )
            elif event.kind is ExchangeEventKind.FILL:
                self._part_filled_stops.pop(event.order.instrument_id, None)

    def _advance_part_filled_stops(self, out: _StepOutcome) -> None:
        """Keep each part-filled stop reported on arriving bars until its position closes."""
        for instrument_id in list(self._part_filled_stops):
            if instrument_id in out.part_filled_noted or instrument_id not in self._step_ids:
                continue
            existing = self._part_filled_stops[instrument_id]
            held = self._tracker.get_position_quantity(instrument_id)
            if held * existing.position_quantity <= 0 or existing.unsold_quantity is None:
                self._part_filled_stops.pop(instrument_id, None)
                continue
            bars = existing.consecutive_bars + 1
            report = replace(
                existing,
                position_quantity=held,
                consecutive_bars=bars,
                unsold_quantity=min(existing.unsold_quantity, abs(held)),
            )
            self._part_filled_stops[instrument_id] = report
            if bars % PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS == 0:
                logger.error("protective_exit_not_submitted", extra=report.to_record())

    def _sync_part_filled_stop(self, instrument_id: str) -> None:
        """Drop a part-filled stop report when the position closes or flips, and cap its unsold
        size when another trade shrinks the position."""
        existing = self._part_filled_stops.get(instrument_id)
        if existing is None:
            return
        held = self._tracker.get_position_quantity(instrument_id)
        if held * existing.position_quantity <= 0:
            self._part_filled_stops.pop(instrument_id, None)
            return
        unsold = (
            None if existing.unsold_quantity is None else min(existing.unsold_quantity, abs(held))
        )
        self._part_filled_stops[instrument_id] = replace(
            existing, position_quantity=held, unsold_quantity=unsold
        )

    def _note_protective_exit(
        self,
        bar: Bar,
        quantity: Decimal,
        trade: Optional[Trade],
        declined: Optional[OrderDeclineReason],
    ) -> bool:
        """Keep a live hard, trailing or arm exit until the position is flat. ``False`` when there
        was none, and for one that trying again cannot help."""
        if self._adapter.is_simulated or (
            trade is None and (declined is None or declined in NOT_KEPT)
        ):
            return False
        self._exchange.note_exit(
            StopFillRequest(
                bar.instrument_id,
                f"{PROTECTIVE_STOP_ORDER_ID_PREFIX}{bar.instrument_id}",
                quantity,
                stop_price=Decimal(str(bar.close)),
                limit_price=None,
            ),
            FillResult(
                filled=trade is not None,
                trade=trade,
                declined=declined,
                partial=trade is not None and trade.quantity != quantity,
                blocked_by=self._protective_exit.take_blocking_order(bar.instrument_id),
            ),
            self._bar_end_instant(bar, self._config.primary_frequency),
        )
        return True

    def _retry_open_exits(
        self,
        bar: Bar,
        step_bars: List[Bar],
        step_cut: datetime,
        out: _StepOutcome,
        closed_instruments: Set[str],
    ) -> None:
        """Try the open exit of every arrived instrument again, once a bar whatever its price."""
        for own_bar in step_bars:
            instrument_id = own_bar.instrument_id
            if (
                instrument_id not in self._exchange.open_exits
                or instrument_id in self._basis_mismatched_instruments
                or self._open_exit_blocked_zero(instrument_id)
                or self._is_off_session_equity(instrument_id, own_bar)
            ):
                continue
            at = self._bar_end_instant(own_bar, self._config.primary_frequency)
            fills = self._exchange.retry_exit(own_bar, at)
            self._book_late_fills(fills, bar, step_cut, step_bars=step_bars)
            self._exchange.confirm_fills_saved()
            out.fills.extend(fills)
            if fills and self._tracker.get_position_quantity(instrument_id) == 0:
                closed_instruments.add(instrument_id)

    def _open_exit_blocked_zero(self, instrument_id: str) -> bool:
        position = self._tracker.portfolio.get_position(instrument_id)
        return (
            position is not None and not position.is_flat and self._closable_quantity(position) == 0
        )


def _stop_rank(
    side: int, opened: Decimal, price: Decimal, limit_price: Optional[Decimal]
) -> Tuple[int, Decimal]:
    """Which stop of a long (``side`` 1) or short (-1) position fills first on a bar, the smallest:
    the price met first on the way down for a long, then, of those whose limit refuses the price
    that reaches them, the nearest limit on the way back."""
    met = opened if (opened - price) * side <= 0 else price
    if limit_price is not None and (limit_price - met) * side > 0:
        return 1, limit_price * side
    return 0, -price * side
