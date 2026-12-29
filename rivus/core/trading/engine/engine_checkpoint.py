"""TradingEngine methods moved verbatim from ``trading_engine.py``: engine_checkpoint."""

import logging
from datetime import datetime
from typing import (
    Dict,
    List,
    Tuple,
    TypeVar,
)

from rivus.core.backtesting.bar_snapshot import BarSnapshot
from rivus.core.backtesting.checkpoint_codec import decode_checkpoint_value, encode_checkpoint_value
from rivus.core.backtesting.run.errors import BacktestCheckpointInvalidError
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.research.analysis.constant import FILL_RULES
from rivus.core.trading.engine.config import VALID_FREQUENCIES
from rivus.core.trading.engine.evaluation_log import _MAX_HOLD_EVALUATIONS_PER_LOG
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter
from rivus.core.trading.engine.loss_guard_steps import LossGuardState, has_loss_limit
from rivus.core.trading.engine.orders.lifecycle_counts import OrderLifecycleCounts
from rivus.core.trading.engine.portfolio.contributions import MonthlyContributionPoint
from rivus.core.trading.engine.settlement import (
    _life_extended_ids,
)
from rivus.core.trading.engine.trading_engine_state import TradingEngineState
from rivus.core.trading.recording.types import PortfolioSnapshotRow, RecordedStreamKind, ScoreRow

logger = logging.getLogger(__name__)

_Decoded = TypeVar("_Decoded")
_PROTECTIVE_STOP_LIMIT_ARMED_KEY = "protective_stop_limit_armed"


def _decode_protective_stop_limit_armed(block: dict[str, object]) -> tuple[str, ...]:
    if _PROTECTIVE_STOP_LIMIT_ARMED_KEY not in block:
        return ()
    raw = block[_PROTECTIVE_STOP_LIMIT_ARMED_KEY]
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ValueError(
            "TradingEngine checkpoint protective_stop_limit_armed must be a list of strings"
        )
    return tuple(raw)


def _typed(value: object, kind: type[_Decoded], name: str) -> _Decoded:
    """``value`` as the container or scalar the restored field holds."""
    if not isinstance(value, kind):
        raise BacktestCheckpointInvalidError(f"TradingEngine {name} must be a {kind.__name__}")
    return value


def _decoded(engine_state: dict[str, object], name: str, kind: type[_Decoded]) -> _Decoded:

    return _typed(decode_checkpoint_value(engine_state[name]), kind, name)


def _decoded_instant(engine_state: dict[str, object], name: str) -> datetime | None:

    value = decode_checkpoint_value(engine_state[name])
    return None if value is None else _typed(value, datetime, name)


def _block(engine_state: dict[str, object], name: str) -> dict[str, object]:
    """A collaborator's own checkpoint block, which it validates itself."""
    return dict(_typed(engine_state[name], dict, name))


def _flag(engine_state: dict[str, object], name: str) -> bool:
    return _typed(engine_state[name], bool, name)


def _counter(engine_state: dict[str, object], name: str) -> int:
    value = engine_state[name]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"TradingEngine {name} must be a non-negative integer")
    return value


class EngineCheckpoint(TradingEngineState):
    @staticmethod
    def _serialize_evaluation_aggregates(
        aggregates: Dict[Tuple[str, str], Tuple[int, datetime, datetime]],
    ) -> list[dict[str, object]]:
        """Convert bounded telemetry aggregates to an explicit JSON-safe schema."""
        return [
            {
                "instrument_id": instrument_id,
                "frequency": frequency,
                "count": count,
                "first_timestamp": first_timestamp.isoformat(),
                "last_timestamp": last_timestamp.isoformat(),
            }
            for (instrument_id, frequency), (count, first_timestamp, last_timestamp) in sorted(
                aggregates.items()
            )
        ]

    @staticmethod
    def _restore_evaluation_aggregates(
        state: object,
        *,
        name: str,
        allow_initial_hold_marker: bool,
    ) -> Dict[Tuple[str, str], Tuple[int, datetime, datetime]]:
        """Validate and restore JSON-safe bounded telemetry aggregate state."""
        if not isinstance(state, list):
            raise BacktestCheckpointInvalidError(f"TradingEngine {name} must be a list")

        restored: Dict[Tuple[str, str], Tuple[int, datetime, datetime]] = {}
        expected_fields = {
            "instrument_id",
            "frequency",
            "count",
            "first_timestamp",
            "last_timestamp",
        }
        for entry in state:
            if not isinstance(entry, dict) or set(entry) != expected_fields:
                raise ValueError(f"TradingEngine {name} entries do not match schema")
            instrument_id = entry["instrument_id"]
            frequency = entry["frequency"]
            count = entry["count"]
            first_timestamp = entry["first_timestamp"]
            last_timestamp = entry["last_timestamp"]
            if not isinstance(instrument_id, str) or not instrument_id:
                raise ValueError(f"TradingEngine {name} instrument_id must be a non-empty string")
            if not isinstance(frequency, str) or frequency not in VALID_FREQUENCIES:
                raise ValueError(f"TradingEngine {name} frequency is invalid")
            if isinstance(count, bool) or not isinstance(count, int):
                raise BacktestCheckpointInvalidError(
                    f"TradingEngine {name} count must be an integer"
                )
            if count < 0 or count >= _MAX_HOLD_EVALUATIONS_PER_LOG:
                raise ValueError(f"TradingEngine {name} count is outside the bounded range")
            if count == 0 and not allow_initial_hold_marker:
                raise ValueError(f"TradingEngine {name} count must be positive")
            if not isinstance(first_timestamp, str) or not isinstance(last_timestamp, str):
                raise BacktestCheckpointInvalidError(
                    f"TradingEngine {name} timestamps must be ISO strings"
                )
            try:
                first = datetime.fromisoformat(first_timestamp)
                last = datetime.fromisoformat(last_timestamp)
            except ValueError as exc:
                raise ValueError(
                    f"TradingEngine {name} timestamps must be valid ISO datetimes"
                ) from exc
            if (
                first.tzinfo is None
                or first.utcoffset() is None
                or last.tzinfo is None
                or last.utcoffset() is None
                or first > last
            ):
                raise ValueError(f"TradingEngine {name} timestamps are invalid")
            key = (instrument_id, frequency)
            if key in restored:
                raise ValueError(f"TradingEngine {name} contains duplicate aggregate keys")
            restored[key] = (count, first, last)
        return restored

    def export_checkpoint_state(self) -> tuple[dict[str, object], dict[str, object]]:
        """Suspend without terminal finalization and export exact JSON-safe state."""
        from collections.abc import Mapping

        if self._is_pipeline_strategy or not isinstance(self._strategy, StrategyBase):
            raise RuntimeError("pipeline strategies do not yet support stateful checkpoints")
        if not self._strategy.supports_backtest_continuation():
            raise RuntimeError(
                f"{type(self._strategy).__name__} does not explicitly support "
                "stateful backtest continuation"
            )
        if not isinstance(self._adapter, SimulatedAdapter):
            raise TypeError("stateful checkpoints require the stateless SimulatedAdapter")
        if self._state is not None:
            raise RuntimeError("stateful checkpoints do not support external state callbacks")
        if self._field_store is not None or self._basket_client is not None:
            raise RuntimeError("stateful checkpoints cannot omit FieldStore or BasketClient state")

        strategy_state = self._strategy.export_backtest_state()
        if not isinstance(strategy_state, Mapping):
            raise TypeError("strategy export_backtest_state must return a mapping")
        order_lifecycle_block: dict[str, object] = dict(self._exchange.order_lifecycle.to_block())
        armed_stop_limits = self._protective_exit.export_stop_limit_armed()
        if armed_stop_limits:
            order_lifecycle_block[_PROTECTIVE_STOP_LIMIT_ARMED_KEY] = armed_stop_limits
        engine_state: dict[str, object] = {
            "portfolio_tracker": self._tracker.export_checkpoint_state(),
            "pending_orders": self._exchange.checkpoint(),
            "order_lifecycle": order_lifecycle_block,
            "protective_exit": self._protective_exit.export_checkpoint_state(),
            "a_share_policy": (
                None
                if self._a_share_policy is None
                else self._a_share_policy.export_checkpoint_state()
            ),
            "historical_bars": encode_checkpoint_value(self._historical_bars),
            "bar_timestamps": encode_checkpoint_value(self._bar_timestamps),
            "current_books": encode_checkpoint_value(self._current_books),
            "contract_specs": encode_checkpoint_value(self._contract_specs),
            "reference_instrument_ids": encode_checkpoint_value(self._reference_instrument_ids),
            "unresolved_instrument_queries": encode_checkpoint_value(
                self._unresolved_instrument_queries
            ),
            **(
                {"loss_guard": self._loss_state.to_dict()}
                if has_loss_limit(self._config.limits)
                else {}
            ),
            "stopped": self._stopped,
            "signal_generation_paused": self._signal_generation_paused,
            "signals_generated": self._signals_generated,
            "bars_processed": self._bars_processed,
            "trades": encode_checkpoint_value(self._trades),
            # Unchanged checkpoint shape: still the encoded ``[(timestamp,
            # Portfolio), ...]`` list. The rows come from the recorder now, but
            # the encoded bytes are identical, so no in-flight chain is
            # affected. ``open_stream`` reads without closing the run and
            # REFUSES on a spilled sink -- chained runs record IN_MEMORY
            # precisely because a spill root is per-job scratch that no later
            # segment can reach.
            "portfolio_snapshots": encode_checkpoint_value(
                [
                    (row.timestamp, row.portfolio)
                    for row in self._recorder.open_stream(RecordedStreamKind.PORTFOLIO_SNAPSHOTS)
                ]
            ),
            "start_time": encode_checkpoint_value(self._start_time),
            "end_time": encode_checkpoint_value(self._end_time),
            # Same unchanged shape as ``portfolio_snapshots`` above: the
            # encoded ``[(timestamp, {instrument_id: score}), ...]`` lists. Both
            # are provably empty on every checkpointed run --
            # ``record_signal_history=not is_stateful_child``
            # (``backtest_executor.py``) means the streams are not even
            # recorded there -- so this is bytes-for-bytes what shipped before,
            # and AC9 removes both keys outright.
            "rebalance_rankings": encode_checkpoint_value(
                self._checkpoint_scores(RecordedStreamKind.REBALANCE_RANKINGS)
            ),
            "signal_scores": encode_checkpoint_value(
                self._checkpoint_scores(RecordedStreamKind.SIGNAL_SCORES)
            ),
            "last_signal_score_dict": encode_checkpoint_value(self._last_signal_score_dict),
            "hold_evaluations": self._serialize_evaluation_aggregates(self._hold_evaluations),
            "paused_evaluations": self._serialize_evaluation_aggregates(self._paused_evaluations),
            # Unchanged checkpoint shape: still ``{"snapshots": <encoded list>}``
            # or None. The rows now come from the recorder instead of a
            # ``BacktestTimeline``, but the encoded bytes are identical, so no
            # in-flight chain is affected by the switch from the timeline to the recorder.
            # ``open_stream`` reads without closing the run, and REFUSES on a
            # spilled sink — chained runs record IN_MEMORY precisely because a
            # spill root is per-job scratch that no later segment can reach.
            "timeline": (
                {
                    "snapshots": encode_checkpoint_value(
                        list(self._recorder.open_stream(RecordedStreamKind.TIMELINE))
                    )
                }
                if self._config.record_timeline
                else None
            ),
        }
        engine_state["fill_rules"] = FILL_RULES
        # Present only when funding is charged, so funding-off checkpoints keep
        # their exact pre-funding shape and in-flight chains are unaffected.
        if self._perp_funding is not None:
            engine_state["perp_funding"] = self._perp_funding.export_checkpoint_state()
        # Only a run with warmup needs it; other checkpoints keep their shape.
        if self._config.start_trading_date is not None:
            engine_state["first_decided_time"] = encode_checkpoint_value(self._first_decided_time)
        if self._config.monthly_contribution is not None:
            engine_state["contribution_schedule_state"] = self._export_contribution_schedule_state()
        return engine_state, dict(strategy_state)

    def _export_contribution_schedule_state(self) -> object:
        """Encode all 12 recurring-contribution tracking fields as a JSON-safe tuple."""
        monthly_point_rows = [
            (
                pt.date,
                pt.year,
                pt.month,
                pt.put_in,
                pt.value,
                pt.cash_waiting,
                pt.cash_peak_before_buy,
                pt.bought,
                pt.buys_cumulative,
            )
            for _, pt in sorted(self._monthly_points.items())
        ]
        return encode_checkpoint_value(
            (
                self._last_contribution_month,
                self._idle_cash_sum,
                self._idle_cash_steps,
                self._max_idle_cash,
                self._max_idle_cash_date,
                self._tw_prev_equity,
                self._tw_index,
                self._tw_peak,
                self._tw_max_dd,
                monthly_point_rows,
                self._current_month_bought,
                self._current_month_cash_peak,
            )
        )

    def _restore_contribution_schedule_state(self, engine_state: dict[str, object]) -> None:
        """Validate and restore all 12 recurring-contribution tracking fields."""
        contrib_state = _decoded(engine_state, "contribution_schedule_state", tuple)
        if len(contrib_state) != 12:
            raise BacktestCheckpointInvalidError(
                "TradingEngine contribution_schedule_state must be a 12-tuple"
            )
        (
            self._last_contribution_month,
            self._idle_cash_sum,
            self._idle_cash_steps,
            self._max_idle_cash,
            self._max_idle_cash_date,
            self._tw_prev_equity,
            self._tw_index,
            self._tw_peak,
            self._tw_max_dd,
            monthly_point_rows,
            current_month_bought,
            self._current_month_cash_peak,
        ) = contrib_state
        if not isinstance(monthly_point_rows, list):
            raise BacktestCheckpointInvalidError(
                "TradingEngine contribution_schedule_state monthly_points must be a list"
            )
        if not isinstance(current_month_bought, bool):
            raise BacktestCheckpointInvalidError(
                "TradingEngine contribution_schedule_state current_month_bought must be a bool"
            )
        restored_points: Dict[Tuple[int, int], MonthlyContributionPoint] = {}
        for row in monthly_point_rows:
            if not isinstance(row, tuple) or len(row) != 9:
                raise BacktestCheckpointInvalidError(
                    "TradingEngine contribution_schedule_state monthly_point row must be a 9-tuple"
                )
            (
                pt_date,
                pt_year,
                pt_month,
                pt_put_in,
                pt_value,
                pt_cash_waiting,
                pt_cash_peak_before_buy,
                pt_bought,
                pt_buys_cumulative,
            ) = row
            restored_points[(pt_year, pt_month)] = MonthlyContributionPoint(
                date=pt_date,
                year=pt_year,
                month=pt_month,
                put_in=pt_put_in,
                value=pt_value,
                cash_waiting=pt_cash_waiting,
                cash_peak_before_buy=pt_cash_peak_before_buy,
                bought=pt_bought,
                buys_cumulative=pt_buys_cumulative,
            )
        self._monthly_points = restored_points
        self._current_month_bought = current_month_bought

    def _checkpoint_scores(
        self, kind: RecordedStreamKind
    ) -> List[Tuple[datetime, Dict[str, float]]]:
        """Project one score stream back to the checkpoint's legacy tuple shape.

        Returns an empty list when the run does not record signal history at
        all, which is the only case a checkpointed run ever takes: the streams
        are not constructed, so there is nothing to read and nothing to encode.
        """
        if not self._config.record_signal_history:
            return []
        return [(row.timestamp, row.as_mapping()) for row in self._recorder.open_stream(kind)]

    def _restore_scores(
        self, kind: RecordedStreamKind, encoded: object
    ) -> List[Tuple[datetime, Dict[str, float]]]:
        """Replay one checkpointed score stream back into the recorder.

        Returns the decoded tuples so the caller can re-derive its scalar dedup
        state from them. Refuses a non-empty payload for a run that does not
        record signal history rather than dropping it silently: that
        combination means the checkpoint and this engine's config disagree
        about what the run records, which is exactly the kind of mismatch the
        surrounding schema guard exists to catch.
        """

        decoded: List[Tuple[datetime, Dict[str, float]]] = _typed(
            decode_checkpoint_value(encoded), list, kind.value
        )
        if not self._config.record_signal_history:
            if decoded:
                raise ValueError(
                    f"TradingEngine checkpoint carries {len(decoded)} {kind} rows but this "
                    "engine has record_signal_history=False"
                )
            return decoded
        for timestamp, scores in decoded:
            self._recorder.record_scores(kind, ScoreRow.from_mapping(timestamp, scores))
        return decoded

    def _expected_checkpoint_fields(self) -> set[str]:
        """Required keys of ``engine_state`` for the active engine configuration."""
        expected = {
            "fill_rules",
            "portfolio_tracker",
            "pending_orders",
            "order_lifecycle",
            "protective_exit",
            "a_share_policy",
            "historical_bars",
            "bar_timestamps",
            "current_books",
            "contract_specs",
            "reference_instrument_ids",
            "unresolved_instrument_queries",
            "stopped",
            "signal_generation_paused",
            "signals_generated",
            "bars_processed",
            "trades",
            "portfolio_snapshots",
            "start_time",
            "end_time",
            "rebalance_rankings",
            "signal_scores",
            "last_signal_score_dict",
            "hold_evaluations",
            "paused_evaluations",
            "timeline",
        }
        if self._config.start_trading_date is not None:
            expected.add("first_decided_time")
        if self._perp_funding is not None:
            expected.add("perp_funding")
        if self._config.monthly_contribution is not None:
            expected.add("contribution_schedule_state")
        if has_loss_limit(self._config.limits):
            expected.add("loss_guard")
        return expected

    def _restore_portfolio_snapshots(
        self, engine_state: dict[str, object]
    ) -> List[Tuple[datetime, Portfolio]]:
        """Replay recorded portfolio snapshots into the recorder and Sharpe window."""
        restored_snapshots: List[Tuple[datetime, Portfolio]] = _decoded(
            engine_state, "portfolio_snapshots", list
        )
        for snapshot_timestamp, snapshot_portfolio in restored_snapshots:
            self._recorder.record_portfolio_snapshot(
                PortfolioSnapshotRow(timestamp=snapshot_timestamp, portfolio=snapshot_portfolio)
            )
            self._note_snapshot_for_sharpe(snapshot_timestamp)
        return restored_snapshots

    def restore_checkpoint_state(
        self, engine_state: dict[str, object], strategy_state: dict[str, object]
    ) -> None:
        """Restore a child-decoded checkpoint into a freshly constructed engine."""
        # Same guard as ``export_checkpoint_state``: a pipeline strategy has no
        # ``restore_backtest_state`` method at all, so this would otherwise
        # AttributeError deep inside restore instead of failing loudly up front.
        if self._is_pipeline_strategy or not isinstance(self._strategy, StrategyBase):
            raise RuntimeError("pipeline strategies do not yet support stateful checkpoints")

        if "fill_rules" not in engine_state or engine_state["fill_rules"] != FILL_RULES:
            # Resuming would splice two rule sets into one result.
            raise ValueError(
                "TradingEngine checkpoint was taken under other fill rules; "
                "run the backtest again from the start"
            )

        if set(engine_state) != self._expected_checkpoint_fields():
            raise ValueError("TradingEngine checkpoint fields do not match schema")
        if self._config.monthly_contribution is not None:
            self._restore_contribution_schedule_state(engine_state)
        if self._perp_funding is not None:
            self._perp_funding.restore_checkpoint_state(_block(engine_state, "perp_funding"))
        self._tracker.restore_checkpoint_state(_block(engine_state, "portfolio_tracker"))
        self._exchange.restore(_block(engine_state, "pending_orders"))
        order_lifecycle_block = _block(engine_state, "order_lifecycle")
        self._exchange.restore_order_lifecycle(
            OrderLifecycleCounts.from_block(order_lifecycle_block)
        )
        self._protective_exit.restore_checkpoint_state(_block(engine_state, "protective_exit"))
        self._protective_exit.restore_stop_limit_armed(
            _decode_protective_stop_limit_armed(order_lifecycle_block)
        )
        if has_loss_limit(self._config.limits):
            self._loss_state = LossGuardState.from_dict(_block(engine_state, "loss_guard"))
        a_share_state = engine_state["a_share_policy"]
        if (self._a_share_policy is None) != (a_share_state is None):
            raise ValueError("TradingEngine A-share policy configuration mismatch")
        if self._a_share_policy is not None:
            self._a_share_policy.restore_checkpoint_state(_block(engine_state, "a_share_policy"))

        self._restore_universe(engine_state)
        self._restore_run_counters(engine_state)
        self._trades = _decoded(engine_state, "trades", list)
        restored_snapshots = self._restore_portfolio_snapshots(engine_state)
        self._start_time = _decoded_instant(engine_state, "start_time")
        self._first_decided_time = (
            _decoded_instant(engine_state, "first_decided_time")
            if self._config.start_trading_date is not None
            else self._start_time
        )
        self._end_time = _decoded_instant(engine_state, "end_time")
        restored_rankings = self._restore_scores(
            RecordedStreamKind.REBALANCE_RANKINGS, engine_state["rebalance_rankings"]
        )
        # Re-derive the scalar dedup/throttle state from the restored
        # accumulators rather than carrying two more checkpoint keys: the
        # schema guard is strict set equality with no version field, so every
        # added key breaks every in-flight chain.
        self._last_snapshot_time = restored_snapshots[-1][0] if restored_snapshots else None
        self._last_rebalance_ranking = dict(restored_rankings[-1][1]) if restored_rankings else {}
        self._restore_scores(RecordedStreamKind.SIGNAL_SCORES, engine_state["signal_scores"])
        self._last_signal_score_dict = _decoded(engine_state, "last_signal_score_dict", dict)
        self._hold_evaluations = self._restore_evaluation_aggregates(
            engine_state["hold_evaluations"],
            name="hold_evaluations",
            allow_initial_hold_marker=True,
        )
        self._paused_evaluations = self._restore_evaluation_aggregates(
            engine_state["paused_evaluations"],
            name="paused_evaluations",
            allow_initial_hold_marker=False,
        )
        self._restore_timeline(engine_state["timeline"])
        self._strategy.restore_backtest_state(strategy_state)
        self._resolution_read_failures_partial = True
        self._life_fidelity_partial = True

    def _restore_universe(self, engine_state: dict[str, object]) -> None:
        """Bar history, books, contract specs and the instrument sets of a checkpoint."""
        self._historical_bars = _decoded(engine_state, "historical_bars", dict)
        self._bar_timestamps = _decoded(engine_state, "bar_timestamps", dict)
        self._current_books = _decoded(engine_state, "current_books", dict)
        self._instrument_universe_version += 1
        self._bar_store_version += 1
        self._static_universe_cache = None
        self._book_exposure_cache.invalidate()
        self._contract_specs = _decoded(engine_state, "contract_specs", dict)
        self._life_extended_ids = _life_extended_ids(self._contract_specs)
        # A restored checkpoint replaces the specs wholesale —
        # drop any resolve-once universe snapshot so the next DataContext build
        # re-resolves against the restored specs.
        self._resolved_universe_specs = None
        # The ContractTerms projection is
        # memoized alongside the specs snapshot above, so it is invalidated at
        # the same boundary.
        self._resolved_universe_contract_terms = None
        # Same boundary for the resolve-once InstrumentMeta projection.
        self._resolved_universe_spec_metas = None
        self._reference_instrument_ids = frozenset(
            _decoded(engine_state, "reference_instrument_ids", set)
        )
        self._unresolved_instrument_queries = set(
            _decoded(engine_state, "unresolved_instrument_queries", set)
        )

    def _restore_run_counters(self, engine_state: dict[str, object]) -> None:
        """The run flags and counters of a checkpoint, each type-checked."""
        stopped = _flag(engine_state, "stopped")
        paused = _flag(engine_state, "signal_generation_paused")
        signals_generated = _counter(engine_state, "signals_generated")
        bars_processed = _counter(engine_state, "bars_processed")
        self._stopped = stopped
        self._signal_generation_paused = paused
        self._signals_generated = signals_generated
        self._bars_processed = bars_processed

    def _restore_timeline(self, timeline_state: object) -> None:
        """The recorded timeline of a checkpoint; present exactly when this run records one."""

        if self._config.record_timeline != (timeline_state is not None):
            raise ValueError("TradingEngine timeline configuration mismatch")
        if timeline_state is not None:
            state = dict(_typed(timeline_state, dict, "timeline"))
            if set(state) != {"snapshots"}:
                raise ValueError("TradingEngine timeline checkpoint fields do not match schema")
            snapshots = decode_checkpoint_value(state["snapshots"])
            if not isinstance(snapshots, list) or not all(
                isinstance(item, BarSnapshot) for item in snapshots
            ):
                raise ValueError("invalid TradingEngine timeline checkpoint snapshots")
            for snapshot in snapshots:
                self._recorder.record_timeline(snapshot)
                self._last_timeline_snapshot = snapshot
