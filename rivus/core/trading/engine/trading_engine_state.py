"""The state and cross-calls ``TradingEngine``'s mixins share, declared once for the type checker.

Annotations only: this class assigns nothing and, at runtime, defines no method, so it cannot
shadow instance state or change which implementation is found. ``TradingEngine.__init__`` creates
every attribute; the mixin named in each block of signatures implements it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import threading
    from datetime import date, datetime, timedelta
    from decimal import Decimal
    from pathlib import Path
    from typing import (
        Callable,
        Dict,
        List,
        Literal,
        Mapping,
        Optional,
        Protocol,
        Sequence,
        Set,
        Tuple,
    )

    from rivus.core.backtesting.bar_snapshot import BarSnapshot
    from rivus.core.backtesting.strategy_evaluation_diagnostics import (
        StrategyEvaluationDiagnostics,
    )
    from rivus.core.contracts.pending_order import PendingOrder
    from rivus.core.contracts.portfolio import Portfolio, Position, Trade
    from rivus.core.contracts.signal import Signal, SignalOrderType
    from rivus.core.contracts.types import OrderDeclineReason, PositionBasis
    from rivus.core.market_data.bars.bar_builder import Bar
    from rivus.core.market_data.baskets.client import BasketClient
    from rivus.core.market_data.catalog.field_definition import FieldDefinition
    from rivus.core.market_data.fields.book_quote import BookQuote
    from rivus.core.market_data.fields.book_snapshot import BookSnapshot
    from rivus.core.market_data.fields.contract_terms import ContractTerms
    from rivus.core.market_data.fields.field.store import FieldStore
    from rivus.core.market_data.fields.ingestion.wallet.positions_baseline import (
        WalletPositionsBaseline,
    )
    from rivus.core.market_data.fields.ingestion.wallet.types import WalletPositionsSnapshot
    from rivus.core.market_data.fields.instrument_meta import InstrumentMeta
    from rivus.core.market_data.fields.types import ResolvedUniverse
    from rivus.core.market_data.trading_calendar import MarketCalendar
    from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
        PredictionContractSpec,
    )
    from rivus.core.prediction_markets.contracts.venue_resolution import VenueResolution
    from rivus.core.prediction_markets.data.venue_resolution_store import VenueResolutionStore
    from rivus.core.research.features.bar.grid import BarGrid
    from rivus.core.strategies.capabilities import EngineStrategy
    from rivus.core.strategies.pipeline.constraint_resolver import ConstraintAdjustment
    from rivus.core.trading.engine.account_comparison import AccountComparisonTracker
    from rivus.core.trading.engine.attachments import EngineStateSink
    from rivus.core.trading.engine.config import EngineConfig
    from rivus.core.trading.engine.contract.life_fidelity import ContractLifeFidelity
    from rivus.core.trading.engine.exchange import Exchange
    from rivus.core.trading.engine.execution.adapter import ExecutionAdapter, OrderTelemetryContext
    from rivus.core.trading.engine.field.types import FieldHealth
    from rivus.core.trading.engine.fill.integrity_audit import FillIntegrityAuditor
    from rivus.core.trading.engine.fill.markout import PostFillMarkoutTracker
    from rivus.core.trading.engine.loss_guard_steps import LossGuardState
    from rivus.core.trading.engine.market.exchange_event import ExchangeEvent
    from rivus.core.trading.engine.orders.types import SubmitOrder
    from rivus.core.trading.engine.orders.unresolved import UnresolvedPosition
    from rivus.core.trading.engine.perp_funding import PerpFundingCharger
    from rivus.core.trading.engine.portfolio.contributions import MonthlyContributionPoint
    from rivus.core.trading.engine.portfolio.tracker import PortfolioTracker
    from rivus.core.trading.engine.portfolio.value_source import InMemoryPortfolioValueSource
    from rivus.core.trading.engine.risk.protective_exit import ProtectiveExitEvaluator
    from rivus.core.trading.engine.risk.sub_minimum_exit import (
        SubMinimumExitHandler,
        SubMinimumPosition,
    )
    from rivus.core.trading.engine.risk.types import ProtectiveExitNotSubmitted
    from rivus.core.trading.engine.signal_processor import SignalProcessor
    from rivus.core.trading.engine.signal_sizing import _BookExposureCache
    from rivus.core.trading.engine.skipped.item_ledger import SkippedItemLedger
    from rivus.core.trading.engine.step_recording import _StepOutcome
    from rivus.core.trading.engine.strategy.evaluation import (
        StrategyDecisionDetail,
        StrategyEvaluationDetail,
    )
    from rivus.core.trading.engine.strategy.field_coverage_tally import StrategyFieldCoverageTally
    from rivus.core.trading.engine.strategy_state import StrategyStateTracker
    from rivus.core.trading.engine.structured_logger import StrategyExecutionState
    from rivus.core.trading.engine.venue.constraints_source import VenueConstraintsSource
    from rivus.core.trading.execution.a_share_policy import AShareExecutionPolicy
    from rivus.core.trading.recording.run_recorder import RunRecorder

    class _SubmitOrder(Protocol):
        def __call__(self, cmd: SubmitOrder, *, engine_owned: bool = False) -> PendingOrder: ...


class TradingEngineState:
    # Strategy, collaborators and observers.
    _strategy: EngineStrategy
    _is_pipeline_strategy: bool
    _strategy_field_coverage: StrategyFieldCoverageTally
    _strategy_state_tracker: Optional[StrategyStateTracker]
    _adapter: ExecutionAdapter
    _exchange: Exchange
    # The portfolio and the book after its decided exits, built once per step.
    _book_after_exits: Optional[Tuple[Portfolio, Portfolio]] = None
    _config: EngineConfig
    _venue_constraints: VenueConstraintsSource
    _sub_minimum: SubMinimumExitHandler
    _deferred_top_ups: List[Tuple[Signal, Decimal]]
    _state: Optional[EngineStateSink]
    _on_trade: Optional[Callable[[Trade], None]]
    _on_signal: Optional[Callable[[Signal], None]]
    _on_bar: Optional[Callable[[Bar], None]]
    _on_order_queued: Optional[Callable[[PendingOrder], None]]
    _on_strategy_evaluation: Optional[Callable[[Bar, List[Signal], StrategyExecutionState], None]]
    _on_strategy_evaluation_diagnostics: Optional[
        Callable[
            [Bar, List[Signal], StrategyExecutionState, Optional[StrategyEvaluationDiagnostics]],
            None,
        ]
    ]
    _on_strategy_evaluation_with_detail: Optional[
        Callable[[Bar, List[Signal], StrategyExecutionState, StrategyEvaluationDetail], None]
    ]
    _on_strategy_evaluation_skipped: Optional[Callable[[Bar, str], None]]
    _on_intent_rejected: Optional[Callable[[str, str], None]]
    _last_rejected_instrument_id: Optional[str]
    _tracker: PortfolioTracker
    _portfolio_value_source: InMemoryPortfolioValueSource
    _signal_processor: SignalProcessor
    _limit_adjustments: Dict[Tuple[str, str], ConstraintAdjustment]
    _protective_exit: ProtectiveExitEvaluator
    _protective_exits_not_submitted: Dict[str, ProtectiveExitNotSubmitted]
    _stop_orders_not_submitted: Dict[str, ProtectiveExitNotSubmitted]
    # Instruments whose report a quote already counted for the bar that is still forming.
    _stop_reports_counted: Set[str]
    _closing_orders_not_submitted: Dict[str, ProtectiveExitNotSubmitted]
    _part_filled_stops: Dict[str, ProtectiveExitNotSubmitted]
    _protective_exit_participating: bool
    _loss_state: "LossGuardState"
    _loss_unchecked: frozenset[str]
    _a_share_policy: Optional[AShareExecutionPolicy]
    _a_share_prev_close: Dict[str, Decimal]

    # Bar history, instrument universe, fields and settlement.
    _historical_bars: Dict[str, Dict[str, List[Bar]]]
    _bar_timestamps: Dict[str, Dict[str, List[datetime]]]
    _current_books: Dict[str, BookSnapshot]
    _effective_read_cap_by_frequency: Dict[str, int]
    _instrument_universe_version: int
    _bar_store_version: int
    _full_instruments_cache: Optional[Tuple[int, List[str]]]
    _static_universe_cache: Optional[Tuple[int, ResolvedUniverse]]
    _plain_instrument_metas: Dict[str, InstrumentMeta]
    _primary_bar_grid: Optional[BarGrid]
    _book_exposure_cache: _BookExposureCache
    _universe_calendars: Set[MarketCalendar]
    _universe_calendars_version: int
    _trading_snapshots: int
    _trading_session_days: int
    _last_trading_snapshot_day: Optional[date]
    _frequency_probe_order_cache: Optional[List[str]]
    _field_store: FieldStore | None
    _field_store_root: Path | None
    _declared_field_names_cache: Optional[Tuple[FieldStore, frozenset[str]]]
    _known_catalog_field_names: Optional[frozenset[str]]
    _wallet_positions: Callable[[str, datetime], WalletPositionsSnapshot | None] | None
    _wallet_positions_activation: (
        Callable[[str, datetime, bool, frozenset[str]], WalletPositionsBaseline | None] | None
    )
    _book_quote: Callable[[str], BookQuote] | None
    _field_health: FieldHealth | None
    _contract_specs: Dict[str, PredictionContractSpec]
    _contract_specs_lock: threading.RLock
    _found_resolutions: Dict[Tuple[str, str], Tuple[VenueResolution, datetime]]
    _realtime_resolution_handling: bool
    _pending_catchup_history_ts: Dict[str, Set[datetime]]
    _basis_mismatched_instruments: Set[str]
    _bar_refresh_hook: Optional[Callable[[str, str], Sequence[Bar]]]
    _order_telemetry_context: Dict[str, OrderTelemetryContext]
    _sweep_seen_instruments: Set[str]
    _resolved_universe_specs: Optional[Dict[str, PredictionContractSpec]]
    _resolved_universe_contract_terms: Optional[Dict[str, ContractTerms]]
    _resolved_universe_spec_metas: Optional[Dict[str, InstrumentMeta]]
    _basket_client: BasketClient | None
    _perp_funding: Optional[PerpFundingCharger]
    _unresolved_instrument_queries: set[str]
    _evicted_history_before: Dict[Tuple[str, str], datetime]

    # Run flags, counters, accumulators and the recorder.
    _stopped: bool
    _signal_generation_paused: bool
    _signals_generated: int
    _unpriced_skips: int
    _unpriced_step: int
    _unpriced_seen: set[str]
    _unguarded_quote_only: set[str]
    _bars_processed: int
    _fill_bar_index: Optional[int]
    _trades: List[Trade]
    _markout_tracker: PostFillMarkoutTracker
    _fill_integrity_auditor: FillIntegrityAuditor
    _last_snapshot_time: Optional[datetime]
    _start_time: Optional[datetime]
    _first_decided_time: Optional[datetime]  # first step that is not warmup
    _last_contribution_month: Optional[Tuple[int, int]]
    _idle_cash_sum: Decimal
    _idle_cash_steps: int
    _max_idle_cash: Decimal
    _max_idle_cash_date: Optional[str]
    _tw_prev_equity: Optional[float]
    _tw_index: float
    _tw_peak: float
    _tw_max_dd: float
    _monthly_points: Dict[Tuple[int, int], MonthlyContributionPoint]
    _current_month_bought: bool
    _current_month_cash_peak: Decimal
    _end_time: Optional[datetime]
    _last_rebalance_ranking: Dict[str, float]
    _last_signal_score_dict: Dict[str, float]
    _membership_day: date
    _step_open: datetime  # the current step's bar-open time
    _step_ids: frozenset[str]  # instruments with a bar this step
    _step_queued_market_order_ids: Set[str]
    _hold_evaluations: Dict[Tuple[str, str], Tuple[int, datetime, datetime]]
    _hold_evaluation_states: Dict[Tuple[str, str], StrategyExecutionState]
    _paused_evaluations: Dict[Tuple[str, str], Tuple[int, datetime, datetime]]
    _direction_settlement_pending_logged_at: Dict[str, datetime]
    _run_settled_at_payout_in_window: int
    _run_settled_at_payout_after_window: int
    _life_settled_in_window: int
    _life_settled_after_window: int
    _life_settled_at_mark: int
    _life_extended_ids: frozenset[str]
    _last_volume_bar: Dict[str, datetime]
    _life_fidelity_partial: bool
    _unusable_resolutions: dict[str, str]
    _resolution_store_read_failures: dict[str, tuple[int, str]]
    _resolution_read_retry_at: dict[str, datetime]
    _resolution_read_failures_partial: bool
    _event_resolution_absent_checked_at: Dict[str, datetime]
    skipped_ledger: SkippedItemLedger
    _exact_share_signal_ids: set[str]
    _reduce_only_signal_ids: set[str]
    copied_exit_below_venue_min_ticks: Dict[str, int]
    _recorder: RunRecorder
    _last_timeline_snapshot: Optional[BarSnapshot]

    # Installed from the run's ``RunSpec``.
    _nba_game_specs: Dict[str, PredictionContractSpec]
    _effective_fields: Mapping[str, FieldDefinition]
    _inline_live_field_names: frozenset[str]
    _field_health_instruments: tuple[str, ...]
    _field_health_instruments_by_field: tuple[tuple[str, tuple[str, ...]], ...]
    _field_store_seed: Callable[[FieldStore], None] | None
    _reference_instrument_ids: frozenset[str]
    _hedge_instrument_ids: frozenset[str]
    _venue_resolution_store: VenueResolutionStore | None
    _account_comparisons: AccountComparisonTracker
    _independent_batch_settlement_end: Optional[datetime]

    if TYPE_CHECKING:
        # TradingEngine
        def _bar_end_instant(self, bar: Bar, frequency: str) -> datetime: ...
        def _market_order_ttl_bars(self, instrument_id: str) -> int: ...
        def _market_order_ttl_duration(self, instrument_id: str) -> Optional[timedelta]: ...
        def _signal_bar_for(self, instrument_id: str, step_cut: datetime) -> Optional[Bar]: ...
        def _protectively_guarded_instruments(self) -> List[str]: ...
        def _sync_protective_exit_state(
            self, trade: Trade, pre_trade_pos: Optional[Position]
        ) -> None: ...
        def _audit_simulated_fill(
            self,
            trade: Trade,
            bar: Bar,
            *,
            created_bar_timestamp: Optional[datetime] = None,
            allow_same_bar: bool = False,
        ) -> None: ...

        # EngineBarMarks
        def _bar_as_of(self, instrument_id: str, timestamp: datetime) -> Bar: ...
        def _latest_bar_or_none(self, instrument_id: str, timestamp: datetime) -> Optional[Bar]: ...
        def _prior_sealed_bar(
            self, instrument_id: str, before_timestamp: datetime
        ) -> Optional[Bar]: ...
        def _book_mid_price(self, instrument_id: str) -> Optional[float]: ...
        def _cached_full_instruments(self) -> List[str]: ...
        def _execution_price_for(self, instrument_id: str) -> Optional[Decimal]: ...
        def _get_execution_price(self, signal: Signal) -> Optional[Decimal]: ...
        def _get_held_prices(self) -> Dict[str, Decimal]: ...
        def _get_latest_prices(self) -> Dict[str, Decimal]: ...
        def _record_unpriced_skip(self, instrument_id: str, site: str) -> None: ...

        # EngineIndexMembers
        def _member_instruments(self) -> List[str]: ...
        def _outside_index(self, instrument_id: str) -> bool: ...
        def _retire_before_fills(self, step_cut: datetime) -> List[Trade]: ...
        def _without_bars(self, instrument_id: str) -> bool: ...

        # EngineOrderBooking
        def _cancel_expired_orders(self, expired_orders: List[PendingOrder]) -> None: ...
        def _cancel_orphaned_flat_stops(self, instrument_id: str) -> None: ...
        def _cancel_orphaned_flat_stops_after_expiry(
            self, expired_orders: Sequence[PendingOrder]
        ) -> None: ...
        def _cancel_pending_entries_for_instrument(
            self,
            instrument_id: str,
            order_type: SignalOrderType,
            *,
            direction_positive: Optional[bool] = None,
            for_exit: bool = False,
        ) -> int: ...
        def _cancel_pending_orders_for_instrument(
            self,
            instrument_id: str,
            order_type: Optional[SignalOrderType] = None,
            direction_positive: Optional[bool] = None,
            order_filter: Optional[Callable[[PendingOrder], bool]] = None,
            *,
            for_exit: bool = False,
        ) -> int: ...
        def _hold_fills(self, fills: List[Trade]) -> None: ...
        def _persist_protective_exits(self) -> None: ...
        def _cancel_orders_after_stop(
            self,
            instrument_id: str,
            exit_quantity: Decimal,
            *,
            limits: bool = True,
            both_sides: bool = False,
        ) -> None: ...
        def _persist_pending_orders(self) -> None: ...
        def _record_trade(self, trade: Trade) -> None: ...
        def _emit_simulated_fill_telemetry(self, order_id: str, trade: Trade) -> None: ...
        def _emit_simulated_synthetic_exit_telemetry(
            self,
            order_id: str,
            trade: Trade,
            *,
            signal_id: str,
            bar: Optional[Bar] = None,
        ) -> None: ...
        def _telemetry_context_for(self, order_id: str) -> Optional[OrderTelemetryContext]: ...
        def _telemetry_book_quote(self, instrument_id: str) -> BookQuote: ...

        # An attribute, not a ``def``: the order-gate scan reads every order-named function as one
        # that can send. The real one is ``EngineOrderBooking._submit_order``, which it covers.
        _submit_order: _SubmitOrder

        # EngineTradingSessionPolicy
        def _a_share_session_day(self, trade: Trade) -> date: ...
        def _a_share_stop_size(
            self, instrument_id: str, quantity: Decimal, bar: Bar
        ) -> Decimal: ...
        def _check_a_share_policy(
            self,
            signal: Signal,
            qty: Decimal,
            order_type: SignalOrderType,
            current_bar: Bar,
            sizing_basis: Optional[PositionBasis] = None,
        ) -> Optional[str]: ...
        def _check_trading_session(self, signal: Signal, current_bar: Bar) -> Optional[str]: ...
        def _is_off_session_equity(self, instrument_id: str, bar: Bar) -> bool: ...

        # EngineEvaluationLog
        def _flush_hold_evaluations(self) -> None: ...
        def _flush_paused_evaluations(self) -> None: ...
        def _signal_decision_detail(
            self, signal: Signal, basis: PositionBasis
        ) -> StrategyDecisionDetail: ...

        # EngineUniverseFields
        def _engine_universe(self, timestamp: datetime) -> ResolvedUniverse: ...
        def _note_snapshot_for_sharpe(self, timestamp: datetime) -> None: ...
        def _note_universe_calendars(self) -> None: ...
        def _should_snapshot(self, timestamp: datetime) -> bool: ...

        # EngineProtectiveExitSteps
        def _portfolio_after_decided_exits(self) -> Portfolio: ...
        def _record_stop_events(
            self, events: Sequence[ExchangeEvent], out: Optional[_StepOutcome]
        ) -> None: ...
        def _sync_part_filled_stop(self, instrument_id: str) -> None: ...

        # EngineSettlement
        def _absence_cached(self, instrument_id: str, now: datetime) -> bool: ...
        def _contract_life_fidelity(self, run_end: datetime) -> ContractLifeFidelity: ...
        def _record_independent_batch_boundary_settlement_closes(self) -> None: ...
        def _record_settlement_closes(
            self, prices: Dict[str, Decimal]
        ) -> Tuple[UnresolvedPosition, ...]: ...
        def _unusable_resolutions_for_result(
            self, unresolved_positions: Tuple[UnresolvedPosition, ...]
        ) -> Tuple[Tuple[str, str], ...]: ...
        def _venue_resolution_for(
            self, spec: PredictionContractSpec, now: datetime
        ) -> Optional[VenueResolution]: ...

        # LossGuardSteps
        @property
        def loss_limits_record_lost(self) -> bool: ...
        def _is_instrument_close_only(self, instrument_id: str) -> bool: ...
        def _closable_quantity(self, position: Position) -> Decimal: ...
        def _close_only_quantity(self, instrument_id: str, qty: Decimal) -> Optional[Decimal]: ...
        def cancel_close_only_entries(self) -> int: ...

        # TradingEngine
        def _audit_simulated_fill(
            self,
            trade: Trade,
            bar: Bar,
            *,
            created_bar_timestamp: Optional[datetime] = None,
            allow_same_bar: bool = False,
        ) -> None: ...
        def _book_fills(
            self,
            fills: List[Trade],
            bar: Bar,
            step_cut: datetime,
            *,
            step_bars: Optional[List[Bar]] = None,
            turn: Literal["in_bar", "at_open", "after_close"] = "in_bar",
        ) -> None: ...
        def _settle_held_orders(
            self, bar: Bar, step_bars: List[Bar], step_cut: datetime
        ) -> List[Trade]: ...
        def _book_late_fills(
            self,
            fills: List[Trade],
            bar: Bar,
            step_cut: datetime,
            *,
            step_bars: Optional[List[Bar]] = None,
        ) -> None: ...
        def _report_stop_declines(self, arrived: Set[str]) -> None: ...

        # EngineSignalSizing
        def _cancel_waiting_stop_limits(
            self,
            instrument_id: str,
            qty: Decimal,
            limit_price: Optional[Decimal] = None,
            *,
            triggered_before: Optional[datetime] = None,
            for_exit: bool = False,
        ) -> None: ...
        def _handle_sub_minimum_dust(
            self, position: SubMinimumPosition, exit_signal: Optional[Signal] = None
        ) -> str: ...
        def _is_pure_market_reduction(self, signal: Signal, as_of: datetime) -> bool: ...
        def _process_signal_at(
            self, signal: Signal, as_of: datetime, current_bar: Optional[Bar]
        ) -> Optional[str]: ...
        def _process_signal_with_reason(
            self, signal: Signal, current_bar: Bar
        ) -> Optional[str]: ...
        def _protective_exit_not_submitted(
            self,
            instrument_id: str,
            declined: OrderDeclineReason,
            previous: Optional[ProtectiveExitNotSubmitted],
        ) -> ProtectiveExitNotSubmitted: ...
        def _sizing_basis_for_signal(
            self, signal: Signal, price: Optional[Decimal], as_of: datetime
        ) -> PositionBasis: ...
