"""TradingEngine methods moved verbatim from ``trading_engine.py``: step_recording."""

import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import (
    Dict,
    List,
    Optional,
    Set,
)

from rivus.core.backtesting.bar_snapshot import (
    BarSnapshot,
    ProtectiveStopSnapshot,
    snapshot_pending_order,
    snapshot_protective_stop,
)
from rivus.core.contracts.portfolio import Portfolio, Trade
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.market_data.bars.bar_builder import (
    Bar,
)
from rivus.core.market_data.trading_calendar import (
    is_calendar_bound_instrument,
)
from rivus.core.trading.engine.orders.errors import OrderCancelHeldError
from rivus.core.trading.engine.risk.types import ProtectiveExitNotSubmitted
from rivus.core.trading.engine.signal_sizing import (
    _PENDING_ORDER_CANCEL_HELD,
)
from rivus.core.trading.engine.structured_logger import (
    log_signal_generated,
)
from rivus.core.trading.engine.trading_engine_state import TradingEngineState
from rivus.core.trading.recording.types import PortfolioSnapshotRow

logger = logging.getLogger(__name__)

# Why a stop setting is listed as a signal that placed no order.
_STOP_SETTINGS = "stop_settings"


def _is_flat_target(signal: Signal) -> bool:
    """Whether ``signal`` asks for a zero weight or quantity target."""
    return signal.signal_type in (
        SignalType.TARGET_WEIGHT,
        SignalType.TARGET_QUANTITY,
    ) and signal.value == Decimal("0")


@dataclass
class _StepOutcome:
    """What one engine step did: its fills and every signal it generated or suppressed (with
    the reason, index-aligned). Built and filled by ``_evaluate_and_settle``'s phases."""

    generated_signals: List[Signal] = field(default_factory=list)
    suppressed_signals: List[Signal] = field(default_factory=list)
    suppression_reasons: List[str] = field(default_factory=list)
    # Collected for the order tables only.
    stop_settings: List[Signal] = field(default_factory=list)
    # Protective exits too, in the order they were booked.
    fills: List[Trade] = field(default_factory=list)
    # Protective exits, from the settlement before the decision to the close taken after it.
    decided_before: frozenset[str] = frozenset()
    closed_by_exit: Set[str] = field(default_factory=set)
    # Whose guarded position ended, turned or opened on this bar: no standing stop may touch it.
    settled: Set[str] = field(default_factory=set)
    # The protective stops that the bars of this step reach.
    engine_stops: Dict[str, Decimal] = field(default_factory=dict)
    exits_not_submitted: Dict[str, ProtectiveExitNotSubmitted] = field(default_factory=dict)
    # Closing orders of the strategy that were refused in any turn of this step's bars.
    declined_closes: Dict[str, OrderDeclineReason] = field(default_factory=dict)
    part_filled_noted: Set[str] = field(default_factory=set)
    prior_order_ids: Optional[frozenset[str]] = None
    stop_reported_on_step: Set[str] = field(default_factory=set)


class EngineStepRecording(TradingEngineState):
    def _skip_signal_step_action(
        self,
        signal: Signal,
        closed_instruments: Set[str],
        out: _StepOutcome,
    ) -> bool:
        """Handle signals suppressed or recorded without routing; return True to skip routing."""
        if signal.order_type == SignalOrderType.TRAIL:
            if self._config.record_order_tables:
                out.stop_settings.append(signal)
            return True
        if signal.instrument_id not in closed_instruments:
            return False
        # A pipeline CANCEL (entries_only) is a retraction, never an exit: it must reach
        # _process_signal_with_reason even on a bar where a protective exit flattened the
        # instrument. A legacy signal-level CANCEL keeps the original suppression.
        is_pipeline_cancel = signal.order_type == SignalOrderType.CANCEL and (
            signal.entries_only or signal.cancel_side is not None
        )
        is_exit_signal = not is_pipeline_cancel and _is_flat_target(signal)
        # A stop or take-profit is sized as from flat: it may belong to a new entry.
        if is_exit_signal and signal.order_type is SignalOrderType.MARKET:
            logger.debug(
                f"TradingEngine: Skipping exit signal for "
                f"{signal.instrument_id} - position already "
                f"closed by protective exit"
            )
            out.suppressed_signals.append(signal)
            out.suppression_reasons.append("protective_exit_already_closed")
            return True
        return False

    def _route_step_signals(
        self,
        signals: List[Signal],
        step_cut: datetime,
        closed_instruments: Set[str],
        out: _StepOutcome,
    ) -> None:
        """Queue this step's signals, pure reductions first and stops last; record each one
        generated or suppressed with its reason."""
        # 7. Process each signal (exclude TRAIL signals - they're metadata only)
        # Skip exit signals for instruments already closed by protective exit.
        # MARKET reductions of an instrument with exactly one signal are admitted
        # first (every other signal keeps its relative order): a queued MARKET
        # reduction nets out of the book's in-flight gross, so the same step's
        # entries see the room it frees instead of being clipped against the old
        # book. An instrument with several signals keeps its emitted order, whose
        # last signal wins.
        signals_per_instrument = Counter(s.instrument_id for s in signals)

        def is_reduction(signal: Signal) -> bool:
            signal_bar = self._signal_bar_for(signal.instrument_id, step_cut)
            return signals_per_instrument[
                signal.instrument_id
            ] == 1 and self._is_pure_market_reduction(
                signal, step_cut if signal_bar is None else signal_bar.timestamp
            )

        reductions = [s for s in signals if is_reduction(s)]
        reduction_ids = {id(s) for s in reductions}
        has_flat_entry = {
            s.instrument_id
            for s in signals
            if s.order_type in (SignalOrderType.MARKET, SignalOrderType.LIMIT)
            and s.value != 0
            and self._tracker.get_position_quantity(s.instrument_id) == 0
        }

        def placement_tier(signal: Signal) -> int:
            if signal.order_type is SignalOrderType.STOP:
                return 2
            if (
                signal.order_type is SignalOrderType.LIMIT
                and _is_flat_target(signal)
                and signal.instrument_id in has_flat_entry
            ):
                return 1
            return 0

        # Take-profits beside entries wait until the entry is queued; STOPs go last so every
        # stop is sized against that queued entry (and any waiting take-profit).
        reductions_first = sorted(
            reductions + [s for s in signals if id(s) not in reduction_ids],
            key=placement_tier,
        )
        self._step_queued_market_order_ids.clear()
        try:
            for signal in reductions_first:
                if self._skip_signal_step_action(signal, closed_instruments, out):
                    continue

                signal_bar = self._signal_bar_for(signal.instrument_id, step_cut)
                if signal_bar is None:
                    # No trade bar. A live book quote still prices the order
                    # (``_execution_price_for``); without one the signal is skipped. A
                    # calendar-bound or A-share-policed instrument reads its bar's date and
                    # close, so it raises instead of proceeding without one.
                    if self._book_mid_price(signal.instrument_id) is None:
                        self._record_unpriced_skip(signal.instrument_id, "signal")
                        out.suppressed_signals.append(signal)
                        out.suppression_reasons.append("unpriced_instrument")
                        continue
                    if (
                        is_calendar_bound_instrument(signal.instrument_id)
                        or self._a_share_policy is not None
                    ):
                        self._bar_as_of(signal.instrument_id, step_cut)

                self._signals_generated += 1
                if self._on_signal:
                    self._on_signal(signal)

                try:
                    reason = (
                        self._process_signal_with_reason(signal, signal_bar)
                        if signal_bar is not None
                        and self._bar_end_instant(signal_bar, self._config.primary_frequency)
                        == step_cut
                        else self._process_signal_at(signal, step_cut, signal_bar)
                    )
                except OrderCancelHeldError:
                    # The instrument has an order whose cancel
                    # is held, so no replacement is queued; the adapter logged
                    # the rate-limited ERROR. The next bar re-evaluates.
                    reason = _PENDING_ORDER_CANCEL_HELD
                if reason is None:
                    out.generated_signals.append(signal)
                    # Structured logging: signal accepted and queued. Reuse the
                    # SAME exclusion-aware basis that just sized this signal's
                    # order (see ``PositionBasis``) -- otherwise the
                    # just-queued PendingOrder would be counted against
                    # itself, sizing to ~0 and collapsing effective_direction
                    # to HOLD for an order that was, in fact, just accepted.
                    decision_basis = self._sizing_basis_for_signal(
                        signal,
                        self._get_execution_price(signal),
                        step_cut if signal_bar is None else signal_bar.timestamp,
                    )
                    decision_detail = self._signal_decision_detail(signal, decision_basis)
                    log_signal_generated(signal, decision_detail)
                else:
                    out.suppressed_signals.append(signal)
                    out.suppression_reasons.append(reason)
        finally:
            self._step_queued_market_order_ids.clear()

    def _record_step_timeline(self, bar: Bar, is_warmup: bool, out: _StepOutcome) -> None:
        """The step's timeline row, when the run records a timeline."""
        # Snapshot expired orders for timeline before tick() removes them
        expired_snapshots = []
        if self._config.record_timeline:
            step_cut = self._bar_end_instant(bar, self._config.primary_frequency)
            for order in self._exchange.open_orders():
                ttl = order.ttl_bars
                if (
                    ttl is not None
                    and ttl > 0
                    and order.created_bar_timestamp < step_cut
                    and order.bars_elapsed + 1 >= ttl
                ):
                    expired_snapshots.append(snapshot_pending_order(order))

        # 12. Record timeline snapshot (if enabled)
        if self._config.record_timeline:
            # For a batched process_step call, `bar` is the step's
            # representative bar (not necessarily this snapshot's own
            # instrument) — telemetry identity is keyed to one bar per step
            # by design.
            #
            # ONE ``portfolio`` read per bar. ``PortfolioTracker.
            # portfolio`` is a property that builds a fresh ``Portfolio`` AND a
            # fresh ``dict(self._positions)`` on every access, so reading it
            # twice here allocated two of each per recorded bar -- and every
            # snapshot retains its dict for the run's lifetime.
            portfolio = self._tracker.portfolio
            snapshot = BarSnapshot(
                timestamp=self._bar_end_instant(bar, self._config.primary_frequency),
                bar_index=self._bars_processed - 1,
                bar=bar,
                signals_generated=out.generated_signals,
                signals_suppressed=out.suppressed_signals + out.stop_settings,
                suppression_reasons=out.suppression_reasons
                + [_STOP_SETTINGS] * len(out.stop_settings),
                trades_filled=list(out.fills),
                pending_orders=[snapshot_pending_order(o) for o in self._exchange.open_orders()],
                orders_expired=expired_snapshots,
                portfolio=portfolio,
                equity=portfolio.total_equity,
                is_warmup=is_warmup,
                protective_stops=(
                    self._protective_stop_snapshots(portfolio)
                    if self._config.record_order_tables
                    else []
                ),
            )
            self._recorder.record_timeline(snapshot)
            self._last_timeline_snapshot = snapshot

    def _protective_stop_snapshots(self, portfolio: Portfolio) -> List[ProtectiveStopSnapshot]:
        """The engine's own stops of the positions still held after this step."""
        stops = []
        for instrument_id in self._protective_exit.active_instruments:
            state = self._protective_exit.get_state(instrument_id)
            position = portfolio.get_position(instrument_id)
            if state is None or state.params is None or position is None or position.is_flat:
                continue
            stops.append(snapshot_protective_stop(state, state.params))
        return stops

    def _log_step_signals(self, bar: Bar, out: _StepOutcome) -> None:
        """Per-signal step log: every signal at DEBUG, otherwise the suppressed ones at INFO."""
        # Backtest log: time along with each signal. Debug = every bar + every
        # signal; Info = only suppressed signals (generated ones are per-order
        # volume and live in the structured channel and the trade results).
        ts_str = self._bar_end_instant(bar, self._config.primary_frequency).strftime(
            "%Y-%m-%d %H:%M"
        )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Bar ts=%s bar_index=%s signals_generated=%s signals_suppressed=%s",
                ts_str,
                self._bars_processed - 1,
                len(out.generated_signals),
                len(out.suppressed_signals),
            )
            for sig in out.generated_signals:
                logger.debug(
                    "  signal ts=%s id=%s type=%s inst=%s value=%s order_type=%s (generated)",
                    ts_str,
                    sig.signal_id,
                    sig.signal_type.value,
                    sig.instrument_id,
                    sig.value,
                    (
                        sig.order_type.value
                        if isinstance(sig.order_type, SignalOrderType)
                        else str(sig.order_type)
                    ),
                )
            for sig, reason in zip(out.suppressed_signals, out.suppression_reasons, strict=False):
                logger.debug(
                    "  signal ts=%s id=%s type=%s inst=%s value=%s (suppressed: %s)",
                    ts_str,
                    sig.signal_id,
                    sig.signal_type.value,
                    sig.instrument_id,
                    sig.value,
                    reason,
                )
        elif out.suppressed_signals:
            for sig, reason in zip(out.suppressed_signals, out.suppression_reasons, strict=False):
                logger.info(
                    "signal ts=%s id=%s type=%s inst=%s value=%s (suppressed: %s)",
                    ts_str,
                    sig.signal_id,
                    sig.signal_type.value,
                    sig.instrument_id,
                    sig.value,
                    reason,
                )

    def _record_step_snapshot(self, bar: Bar) -> None:
        """The throttled portfolio snapshot (and its Sharpe annualization input)."""
        # 9. Periodic snapshot
        if self._should_snapshot(self._bar_end_instant(bar, self._config.primary_frequency)):
            self._recorder.record_portfolio_snapshot(
                PortfolioSnapshotRow(
                    timestamp=self._bar_end_instant(bar, self._config.primary_frequency),
                    portfolio=self._tracker.portfolio,
                )
            )
            self._last_snapshot_time = self._bar_end_instant(bar, self._config.primary_frequency)
            self._note_snapshot_for_sharpe(self._last_snapshot_time)
