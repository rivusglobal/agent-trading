"""TradingEngine methods moved verbatim from ``trading_engine.py``: evaluation_log."""

import logging
from typing import (
    Any,
    Dict,
    Optional,
    Tuple,
)

from rivus.core.contracts.signal import Signal, SignalOrderType
from rivus.core.contracts.types import PositionBasis
from rivus.core.market_data.bars.bar_builder import (
    Bar,
)
from rivus.core.trading.engine.orders import pending_order_book as order_book
from rivus.core.trading.engine.strategy.evaluation import (
    StrategyDecisionDetail,
    StrategyEvaluationDetail,
)
from rivus.core.trading.engine.structured_logger import (
    EvaluationSignals,
    EvaluationSpan,
    StrategyEvaluationSkipReason,
    StrategyEvaluationState,
    StrategyExecutionState,
    log_strategy_evaluated,
    log_strategy_evaluation_skipped,
)
from rivus.core.trading.engine.trading_engine_state import TradingEngineState

logger = logging.getLogger(__name__)

# Strategy evaluations happen once per sealed bar in paper/live operation. Hold
# evaluations are aggregated at this fixed cadence so structured-log volume is
# bounded without hiding that the strategy is actively being calculated.
_MAX_HOLD_EVALUATIONS_PER_LOG = 60


class EngineEvaluationLog(TradingEngineState):
    def _record_strategy_evaluation(
        self,
        bar: Bar,
        freq: str,
        signals: list[Signal],
        execution_state: StrategyExecutionState,
        strategy_detail: Optional[Dict[str, Any]],
    ) -> None:
        """Record a completed strategy dispatch with engine-owned outcomes.

        ``freq`` is passed in: the primary bar may be a plain ``Bar`` without ``.frequency``.
        """
        key = (bar.instrument_id, freq)
        self._flush_paused_evaluation(key)
        evaluation = StrategyEvaluationDetail(
            decisions=tuple(
                self._signal_decision_detail(
                    signal,
                    order_book.position_basis(
                        self._exchange.open_orders(),
                        signal.instrument_id,
                        self._tracker.portfolio,
                        self._bar_end_instant(bar, freq),
                    ),
                )
                for signal in signals
            ),
            strategy_detail=strategy_detail,
        )
        if self._on_strategy_evaluation_with_detail:
            self._on_strategy_evaluation_with_detail(bar, signals, execution_state, evaluation)
        if not signals:
            if strategy_detail is not None:
                # A hold that carries the strategy's own diagnostics (e.g. the
                # gate that blocked an entry) is the operator-visible record of
                # why nothing was emitted. Batching it into a count-only
                # aggregate would discard that payload, so flush the pending
                # aggregate and emit this evaluation as its own event.
                self._flush_hold_evaluation(key)
                log_strategy_evaluated(
                    self._single_evaluation_span(bar, freq),
                    StrategyEvaluationState.HOLD,
                    signal_count=0,
                    signals=EvaluationSignals(execution_state, []),
                    diagnostics=strategy_detail,
                )
                return
            if key in self._hold_evaluations and (
                key not in self._hold_evaluation_states
                or self._hold_evaluation_states[key] != execution_state
            ):
                self._flush_hold_evaluation(key)
            if key not in self._hold_evaluations:
                # The first hold is immediate so an interrupted paper run still
                # proves that the strategy dispatch completed successfully.
                log_strategy_evaluated(
                    self._single_evaluation_span(bar, freq),
                    StrategyEvaluationState.HOLD,
                    signal_count=0,
                    signals=EvaluationSignals(execution_state, []),
                )
                self._hold_evaluations[key] = (
                    0,
                    self._bar_end_instant(bar, freq),
                    self._bar_end_instant(bar, freq),
                )
                self._hold_evaluation_states[key] = execution_state
                return
            count, first_timestamp, _ = self._hold_evaluations[key]
            if count == 0:
                self._hold_evaluations[key] = (
                    1,
                    self._bar_end_instant(bar, freq),
                    self._bar_end_instant(bar, freq),
                )
                return
            self._hold_evaluations[key] = (
                count + 1,
                first_timestamp,
                self._bar_end_instant(bar, freq),
            )
            if count + 1 >= _MAX_HOLD_EVALUATIONS_PER_LOG:
                self._flush_hold_evaluation(key)
            return

        # Make preceding holds visible before reporting the first emitted
        # signal, so a short paper run proves both calculations occurred.
        self._flush_hold_evaluation(key)
        signal_details = [decision.to_record() for decision in evaluation.decisions]
        if len(signal_details) == 1:
            decision = evaluation.decisions[0]
            log_strategy_evaluated(
                self._single_evaluation_span(bar, freq),
                decision.effective_direction,
                signal_count=1,
                signals=EvaluationSignals(execution_state, signal_details),
                diagnostics=strategy_detail,
            )
            return

        # A strategy dispatch can return decisions for multiple instruments or
        # opposing targets. There is no honest scalar such as "mixed" in the
        # operator contract: emit one hold/buy/sell record per decision and use
        # a deterministic evaluation ID to identify their shared dispatch.
        evaluation_id = f"{bar.instrument_id}:{freq}:{self._bar_end_instant(bar, freq).isoformat()}"
        decision_count = len(signal_details)
        for decision_index, decision in enumerate(evaluation.decisions, start=1):
            log_strategy_evaluated(
                self._single_evaluation_span(bar, freq),
                decision.effective_direction,
                signal_count=decision_count,
                signals=EvaluationSignals(
                    execution_state,
                    [decision.to_record()],
                    evaluation_id=evaluation_id,
                    decision_index=decision_index,
                    decision_count=decision_count,
                ),
                diagnostics=strategy_detail,
            )

    def _signal_decision_detail(
        self, signal: Signal, basis: PositionBasis
    ) -> StrategyDecisionDetail:
        """Describe a strategy target using the engine's actual delta sizing.

        Direction is intentionally derived from ``target - committed position``
        through :class:`SignalProcessor`, not from the target's sign. Therefore
        a zero target while short is a buy-to-cover and a zero target while long
        is a sell. This is pre-risk telemetry; only ``ORDER_SUBMITTED`` proves
        that the target passed the gates and became an executable order.

        ``basis`` is supplied by the caller (see ``PositionBasis``):
        the pre-queue call site (``_record_strategy_evaluation``) uses a plain,
        unrefined basis; the post-queue call site
        (``_process_signal_with_reason``'s telemetry) reuses the exact
        exclusion-aware basis that sized the just-queued order, so the
        recomputed quantity here reproduces what was actually queued instead
        of collapsing to HOLD against its own just-added PendingOrder.
        """
        # Telemetry reports the sized quantity BEFORE pre-trade admission clipping.
        # ``basis`` can be the book after a decided exit; the position is what is held now.
        current_quantity = self._tracker.get_position_quantity(signal.instrument_id)
        execution_price = self._get_execution_price(signal)
        effective_quantity = (
            self._signal_processor.compute_order_quantity(
                signal,
                basis,
                execution_price,
                exact_shares=signal.signal_id in self._exact_share_signal_ids,
            )
            if execution_price is not None
            and signal.order_type not in {SignalOrderType.TRAIL, SignalOrderType.CANCEL}
            else None
        )
        if effective_quantity is None:
            effective_direction = StrategyEvaluationState.HOLD
            target_position_quantity = basis.settled_quantity
        elif effective_quantity > 0:
            effective_direction = StrategyEvaluationState.BUY
            target_position_quantity = basis.settled_quantity + effective_quantity
        elif effective_quantity < 0:
            effective_direction = StrategyEvaluationState.SELL
            target_position_quantity = basis.settled_quantity + effective_quantity
        else:
            effective_direction = StrategyEvaluationState.HOLD
            target_position_quantity = basis.settled_quantity
        return StrategyDecisionDetail(
            signal_instrument_id=signal.instrument_id,
            signal_type=signal.signal_type.value,
            effective_direction=effective_direction,
            target_value=signal.value,
            current_position_quantity=current_quantity,
            effective_order_quantity=effective_quantity,
            target_position_quantity=target_position_quantity,
            order_type=signal.order_type.value,
            reason=signal.reason,
        )

    def _single_evaluation_span(self, bar: Bar, freq: str) -> EvaluationSpan:
        """One evaluation of ``bar`` at ``freq``, stamped at the bar's end."""
        end = self._bar_end_instant(bar, freq)
        return EvaluationSpan(
            timestamp=end,
            instrument_id=bar.instrument_id,
            frequency=freq,
            count=1,
            first_at=end,
            last_at=end,
        )

    def _flush_hold_evaluation(self, key: Tuple[str, str]) -> None:
        """Emit and clear one bounded aggregate of completed hold evaluations."""
        aggregate = self._hold_evaluations.pop(key, None)
        execution_state = self._hold_evaluation_states.pop(key, None)
        if aggregate is None:
            return
        count, first_timestamp, last_timestamp = aggregate
        if count == 0:
            return
        instrument_id, frequency = key
        log_strategy_evaluated(
            EvaluationSpan(
                timestamp=last_timestamp,
                instrument_id=instrument_id,
                frequency=frequency,
                count=count,
                first_at=first_timestamp,
                last_at=last_timestamp,
            ),
            StrategyEvaluationState.HOLD,
            signal_count=0,
            signals=None if execution_state is None else EvaluationSignals(execution_state, []),
        )

    def _flush_hold_evaluations(self) -> None:
        """Emit all pending hold aggregates before terminal engine state."""
        for key in list(self._hold_evaluations):
            self._flush_hold_evaluation(key)

    def _record_paused_evaluation(self, bar: Bar, freq: str) -> None:
        """Record a data-sync pause without presenting it as a calculated hold."""
        key = (bar.instrument_id, freq)
        self._flush_hold_evaluation(key)
        count, first_timestamp, _ = self._paused_evaluations.get(
            key,
            (0, self._bar_end_instant(bar, freq), self._bar_end_instant(bar, freq)),
        )
        self._paused_evaluations[key] = (
            count + 1,
            first_timestamp,
            self._bar_end_instant(bar, freq),
        )
        if count + 1 >= _MAX_HOLD_EVALUATIONS_PER_LOG:
            self._flush_paused_evaluation(key)

    def _flush_paused_evaluation(self, key: Tuple[str, str]) -> None:
        """Emit and clear one bounded aggregate of skipped data-sync bars."""
        aggregate = self._paused_evaluations.pop(key, None)
        if aggregate is None:
            return
        count, first_timestamp, last_timestamp = aggregate
        instrument_id, frequency = key
        log_strategy_evaluation_skipped(
            EvaluationSpan(
                timestamp=last_timestamp,
                instrument_id=instrument_id,
                frequency=frequency,
                count=count,
                first_at=first_timestamp,
                last_at=last_timestamp,
            ),
            StrategyEvaluationSkipReason.DATA_SYNC_PAUSED,
        )

    def _flush_paused_evaluations(self) -> None:
        """Emit all pending paused-sync aggregates before terminal engine state."""
        for key in list(self._paused_evaluations):
            self._flush_paused_evaluation(key)
