"""Unified Trading Engine

The ONLY difference between modes is:
1. Where bars come from (upstream BarDataProducer — not our concern)
2. Which ExecutionAdapter is injected
Paper and live also trigger a resting stop from a quote before the bar seals
(``trigger_stops_on_quote``); backtest fills it from the sealed bar's high/low.
"""

import logging
import math
import threading
from contextlib import contextmanager, suppress
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Collection,
    Dict,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    cast,
)

from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.backtesting.strategy_evaluation_diagnostics import StrategyEvaluationDiagnostics
from rivus.core.contracts.errors import CandidateContractViolationError
from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import (
    SPLIT_CASH_IN_LIEU_REASON,
    SPLIT_CASH_IN_LIEU_TRADE_ID_PREFIX,
    Portfolio,
    Position,
    Trade,
)
from rivus.core.contracts.protective_exit import ProtectiveExitParams, ProtectiveExitState
from rivus.core.contracts.signal import Signal, SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.infra.wire_adapter import JsonMapping
from rivus.core.market_data.bars.bar_builder import (
    FREQUENCY_DELTAS,
    Bar,
    Frequency,
    bar_end_instant,
)
from rivus.core.market_data.catalog.canonical import canonicalize_source_id_if_needed
from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.market_data.warmup import resolve_effective_read_cap_by_frequency
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.order_lifetime_policy import resolve_order_lifetime_policy
from rivus.core.strategies.capabilities import (
    EngineStrategy,
    strategy_consume_evaluation_diagnostics,
    strategy_participates_in_protective_exit,
    strategy_required_warmup_bars,
)
from rivus.core.strategies.pipeline.strategy import Strategy as _PipelineStrategy
from rivus.core.strategies.pipeline.views.pending_order_view_consumer import (
    PendingOrderViewConsumer,
)
from rivus.core.strategies.validation.removed_surface import refuse_removed_hooks
from rivus.core.trading.engine.account_comparison import (
    AccountComparisonAdapterHooks,
    AccountComparisonTracker,
    InstrumentAccountState,
    InstrumentComparison,
    closable_position_quantity,
    within_order_step,
)
from rivus.core.trading.engine.attachments import (
    NO_ATTACHMENTS,
    EngineAttachments,
    PortfolioSnapshotSink,
    SplitEventSink,
    WalEventReader,
)
from rivus.core.trading.engine.bar_marks import EngineBarMarks
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.constant import (
    PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS,
    SUB_MINIMUM_TOP_UP_REASON,
)
from rivus.core.trading.engine.engine_checkpoint import EngineCheckpoint
from rivus.core.trading.engine.engine_finalize import EngineFinalize
from rivus.core.trading.engine.evaluation_log import (
    EngineEvaluationLog,
)
from rivus.core.trading.engine.exchange import Exchange
from rivus.core.trading.engine.execution.adapter import (
    ExecutionAdapter,
    TelemetryContextBindable,
    apply_split_to_adapter,
    bar_volume_scope_for,
    bind_price_scale_factor_resolver_for,
    is_approval_gated,
    is_live_equity_adapter,
    max_participation_rate_for,
    read_broker_positions_for,
    resolve_split_ratio_for,
    routes_on_decision_step,
    sends_after_decision,
)
from rivus.core.trading.engine.fill.integrity_audit import FillIntegrityAuditor
from rivus.core.trading.engine.fill.markout import PostFillMarkoutTracker
from rivus.core.trading.engine.index_members import EngineIndexMembers
from rivus.core.trading.engine.loss_guard_steps import (
    EngineLossGuardSteps,
    LossGuardState,
    LossStop,
)
from rivus.core.trading.engine.market.exchange_event import ExchangeEvent
from rivus.core.trading.engine.order_booking import EngineOrderBooking
from rivus.core.trading.engine.orders.errors import OrderCancelHeldError
from rivus.core.trading.engine.orders.pending_order_queue import quote_bar
from rivus.core.trading.engine.orders.stop_quote import StopQuote
from rivus.core.trading.engine.orders.stop_types import whole_exit
from rivus.core.trading.engine.orders.types import CancelOrder, OrderSizingMark
from rivus.core.trading.engine.perp_funding import PerpFundingCharger, is_funded_perp
from rivus.core.trading.engine.portfolio.contributions import (
    MIN_MONTHLY_CONTRIBUTION_CASH,
    MonthlyContributionPoint,
)
from rivus.core.trading.engine.portfolio.tracker import PortfolioTracker
from rivus.core.trading.engine.portfolio.value_source import InMemoryPortfolioValueSource
from rivus.core.trading.engine.protective_exit_steps import EngineProtectiveExitSteps
from rivus.core.trading.engine.result import EngineResult
from rivus.core.trading.engine.risk.protective_exit import (
    EntryBar,
    ProtectiveExitEvaluator,
    ProtectiveExitRecomputeContext,
)
from rivus.core.trading.engine.risk.sub_minimum_exit import (
    SubMinimumExitHandler,
)
from rivus.core.trading.engine.risk.types import ProtectiveExitNotSubmitted
from rivus.core.trading.engine.run_spec import RunSpec
from rivus.core.trading.engine.settlement import (
    EngineSettlement,
    _as_utc,
    _life_extended_ids,
)
from rivus.core.trading.engine.signal_processor import SignalProcessor
from rivus.core.trading.engine.signal_sizing import (
    EngineSignalSizing,
    _BookExposureCache,
)
from rivus.core.trading.engine.simulation_exchange import (
    SimulationExchange,
    scale_bar_for_split,
)
from rivus.core.trading.engine.skipped.item_ledger import SkippedItemLedger
from rivus.core.trading.engine.step_recording import EngineStepRecording, _StepOutcome
from rivus.core.trading.engine.strategy.field_coverage_tally import StrategyFieldCoverageTally
from rivus.core.trading.engine.strategy_state import StrategyStateTracker
from rivus.core.trading.engine.structured_logger import (
    StrategyEvaluationSkipReason,
    StrategyExecutionState,
)
from rivus.core.trading.engine.trading_session_policy import EngineTradingSessionPolicy
from rivus.core.trading.engine.types import WorkingRecoveredOrders
from rivus.core.trading.engine.universe_fields import EngineUniverseFields
from rivus.core.trading.engine.venue.constraints_source import (
    static_or_none,
)
from rivus.core.trading.engine.venue.order_rules import SubMinimumExitDisposition
from rivus.core.trading.engine.venue.reconciliation import (
    EquitySplitQuote,
    EquitySplitSyncRecord,
    confirm_equity_split_ratio,
    is_price_basis_mismatched,
    reconcile_flat_instruments,
    sync_broker_authoritative_position,
)
from rivus.core.trading.engine.venue.types import RestingOrder, VenuePositionSeed
from rivus.core.trading.engine.view.queue_pending_order_view import QueuePendingOrderView
from rivus.core.trading.execution.a_share_policy import (
    AShareExecutionPolicy,
)
from rivus.core.trading.live.state_records import WalSplitEvent
from rivus.core.trading.recording.run_recorder import RunRecorder
from rivus.core.trading.recording.types import RecordedStreamKind, ScoreRow

if TYPE_CHECKING:
    from rivus.core.market_data.baskets.client import BasketClient
    from rivus.core.market_data.fields.book_quote import BookQuote
    from rivus.core.market_data.fields.ingestion.wallet.positions_baseline import (
        WalletPositionsBaseline,
    )
    from rivus.core.market_data.fields.ingestion.wallet.types import WalletPositionsSnapshot
    from rivus.core.trading.live.execution_engine import VenuePosition

logger = logging.getLogger(__name__)


def _refuse_unenforced_fields(signals: Sequence[Signal]) -> None:
    """Refused here, not in ``Signal``: old recordings with these values must still load."""
    for signal in signals:
        if signal.stop_loss_pct is not None:
            raise CandidateContractViolationError(
                f"{signal.instrument_id}: Signal.stop_loss_pct is not enforced by the engine. "
                "Send a second Signal with order_type=SignalOrderType.STOP, value 0 and "
                "stop_price, again on every bar while the position is open (a stop order "
                "lasts one bar)."
            )
        if signal.max_position_size is not None:
            raise CandidateContractViolationError(
                f"{signal.instrument_id}: Signal.max_position_size is not enforced by the engine. "
                "Cap each instrument with the run's limits.instrument_cost_cap_pct "
                "(a fraction of equity)."
            )


def _config_for(config: EngineConfig, adapter: ExecutionAdapter) -> EngineConfig:
    """``config``, unless ``adapter`` cannot trade it safely."""
    if config.execution_policy == "twap" and not adapter.is_simulated:
        raise ValueError(
            "execution_policy='twap' cannot trade live: its parts share one saved order "
            "record, so a crash between two parts would send the whole order again"
        )
    return config


class TradingEngine(
    EngineStepRecording,
    EngineProtectiveExitSteps,
    EngineLossGuardSteps,
    EngineFinalize,
    EngineOrderBooking,
    EngineTradingSessionPolicy,
    EngineEvaluationLog,
    EngineCheckpoint,
    EngineIndexMembers,
    EngineUniverseFields,
    EngineBarMarks,
    EngineSettlement,
    EngineSignalSizing,
):
    """
    Unified trading engine. Consumes sealed bars only.
    One engine for backtest, paper and live. Fills come from the injected ExecutionAdapter, so
    simulated fills differ from real ones.
    """

    # What this start took out of the book because its exchange no longer lists the coin.
    delisted_coins_sold: tuple[str, ...] = ()
    # The exchange ids of the customer's own orders an earlier start left resting; ``None``
    # until this engine has started once. ``customer_orders`` are those this start left.
    known_customer_orders: frozenset[str] | None = None
    customer_orders: tuple[RestingOrder, ...] = ()

    def __init__(
        self,
        strategy: EngineStrategy,
        execution_adapter: ExecutionAdapter,
        config: Optional[EngineConfig] = None,
        *,
        exchange: Optional[Exchange] = None,
        attachments: EngineAttachments = NO_ATTACHMENTS,
    ):
        self._strategy = strategy
        # Dual dispatch: detect the strategy contract by
        # EXPLICIT type at construction (never a per-tick hasattr probe). A
        # pipeline ``Strategy`` (``target_intents(ctx, portfolio)``) routes
        # through the new DataContext/TradingIntent path; a legacy
        # ``StrategyBase`` (``generate_signals(context)``) routes through the
        # frozen MarketContext/Signal path. The ``Strategy`` protocol is
        # ``runtime_checkable`` but structural, and ``StrategyBase`` defines no
        # ``target_intents``, so the isinstance check is unambiguous. Import is

        self._is_pipeline_strategy = isinstance(strategy, _PipelineStrategy) and not isinstance(
            strategy, StrategyBase
        )
        self._strategy_field_coverage, self._strategy_state_tracker = (
            StrategyFieldCoverageTally(),
            StrategyStateTracker(strategy) if attachments.state_persistence is not None else None,
        )
        self._adapter = execution_adapter
        # Client order ids live recovery adopted at startup, which a venue's stale-order cancel
        # leaves resting. Kept here because an execution policy may wrap ``_adapter``.
        self.adopted_order_ids: frozenset[str] = frozenset()
        # What a recovered order filled is booked from its own fills, so startup reconciliation
        # does not flatten its instrument, and a spot venue leaves some books to those fills
        # (``WorkingRecoveredOrders.left_to_fills``).
        self.recovered_working = WorkingRecoveredOrders(frozenset(), frozenset())
        self.had_prior_record: bool = False
        self._account_comparisons = AccountComparisonTracker()
        self._persisted_split_keys: set[tuple[str, Decimal, datetime]] = set()
        self._config = _config_for(config or EngineConfig(), execution_adapter)
        # ONE source of the venue minimum order size. Live injects the
        # venue's own per-token reader; backtest/paper model the static minimum
        # in ``venue_order_rules``. Supplying both is ambiguous, so it raises.
        rules = self._config.venue_order_rules
        venue_constraints = attachments.venue_constraints
        if venue_constraints is not None and rules.min_order_size is not None:
            raise ValueError(
                "venue_order_rules.min_order_size and an injected venue_constraints source "
                "are two sources of the venue minimum; configure exactly one"
            )
        self._venue_constraints = (
            venue_constraints
            if venue_constraints is not None
            else static_or_none(rules.min_order_size)
        )
        if (
            rules.sub_minimum_exit is not SubMinimumExitDisposition.ALERT_ONLY
            and venue_constraints is None
            and rules.min_order_size is None
        ):
            raise ValueError(
                f"sub_minimum_exit={rules.sub_minimum_exit.value} needs a venue minimum "
                "(venue_order_rules.min_order_size or a live constraints source); "
                "without one it would silently do nothing"
            )
        self._sub_minimum = SubMinimumExitHandler(rules)
        # Top-up buys requested mid-bar by the protective-exit path, queued once
        # this bar's TTL tick has run (see ``_reconcile_sub_minimum_state``).
        self._deferred_top_ups = []
        self._state = attachments.state_persistence

        self._init_callbacks(attachments)

        # Core components
        self._tracker = PortfolioTracker(self._config.initial_capital)
        self._portfolio_value_source = InMemoryPortfolioValueSource(self._tracker)
        self._signal_processor = SignalProcessor(
            max_position_pct=self._config.max_position_pct,
            min_trade_notional=self._config.min_trade_notional,
            rebalance_band_pct=self._config.rebalance_band_pct,
        )
        # Exchange-client refactor, stage 2: the engine is a CLIENT of an ``Exchange``. The
        # exchange owns the order book and decides every fill, expiry, release and cancel; the
        # engine submits, advances it per bar, reads the book via ``open_orders()`` and books
        # the fills the events carry. Every production builder passes its exchange; ``None`` is
        # the one documented default (a simulated exchange built from this config) for direct
        # construction.
        self._exchange = (
            SimulationExchange.for_config(self._config) if exchange is None else exchange
        )
        self._exchange.bind(lambda: self._adapter, lambda: self._tracker.portfolio)
        # Pre-trade admission clip records, folded by (code, constraint) like constructor clamps.
        self._limit_adjustments = {}
        # The ONE wiring site of the read-only pending-order
        # view. A pipeline strategy sees a settled portfolio only (it runs before last
        # bar's order fills), so one that latches state at emission asks this view whether
        # its order is still in flight. Same injection pattern as FieldsDeclaring /
        # WarmupDeclaring (explicit Protocol, not a hasattr probe); same for every run mode.

        refuse_removed_hooks(strategy)
        if self._is_pipeline_strategy and issubclass(type(strategy), PendingOrderViewConsumer):
            cast(PendingOrderViewConsumer, strategy).set_pending_order_view(
                QueuePendingOrderView(self._exchange)
            )
        # Ralph Iter 8: Integrate ProtectiveExitEvaluator for trail stops
        self._init_protective_exit(strategy)
        self._loss_state = LossGuardState()

        # opt-in China A-share pre-trade market-rule gate. "none"
        # (default) leaves crypto-style behavior untouched — exactly one
        # explicit branch. When enabled, the policy is consulted before an
        # order is queued and fed every executed trade for its T+1 ledger.
        self._a_share_policy = (
            AShareExecutionPolicy(field_store_getter=lambda: self._field_store)
            if self._config.market_rule_policy == "a_share"
            else None
        )
        # The previous bar's close per instrument: the price-limit reference a MARKET order's
        # fill bar is limit-locked against (prev_close = bar close is valid for 1d bars only).
        self._a_share_prev_close = {}
        if self._a_share_policy is not None:
            self._exchange.set_market_fill_gate(self._a_share_market_fill_gate)
            self._exchange.set_stop_size(self._a_share_stop_size)
            bind_price_scale_factor_resolver_for(self._adapter, self._a_share_price_scale_factor)

        self._init_universe_state(attachments.perp_funding)
        self._init_run_state(attachments.run_spec)
        self._init_contribution_state()
        self._order_telemetry_context = {}
        if issubclass(type(self._adapter), TelemetryContextBindable):
            cast(TelemetryContextBindable, self._adapter).bind_telemetry_context(
                order_context=self._telemetry_context_for,
                book_quote=self._telemetry_book_quote,
                mode="confirm" if is_approval_gated(self._adapter) else "live",
            )

    def _init_callbacks(self, attachments: EngineAttachments) -> None:
        self._on_trade = attachments.on_trade
        self._on_signal = attachments.on_signal
        self._on_bar = attachments.on_bar
        # Evaluation hooks observe the raw result immediately after the strategy
        # returns, before alpha/warmup/execution branches can filter it.
        # They are intentionally not best-effort: a recorder failure must stop
        # the run rather than create an apparently complete parity artifact.
        self._on_strategy_evaluation = attachments.on_strategy_evaluation
        self._on_strategy_evaluation_diagnostics = attachments.on_strategy_evaluation_diagnostics
        self._on_strategy_evaluation_with_detail = attachments.on_strategy_evaluation_with_detail
        self._on_strategy_evaluation_skipped = attachments.on_strategy_evaluation_skipped
        self._on_intent_rejected = attachments.on_intent_rejected
        self._last_rejected_instrument_id: Optional[str] = None
        # Fires once per pending order actually queued (accept path only, never
        # for a rejected signal). Distinct from ``on_signal`` (which fires for
        # every generated signal, pre-accept/reject) so a consumer that must
        # correlate to the real order — e.g. IntentEmittingAdapter, which needs
        # the engine-assigned ``PendingOrder.order_id`` — has a dedicated hook
        # rather than clobbering the single ``on_signal`` slot.
        self._on_order_queued = attachments.on_order_queued

    def _init_protective_exit(self, strategy: EngineStrategy) -> None:
        self._protective_exit = ProtectiveExitEvaluator(
            self._config.stop_fill_model,
            self._exchange.restored_exits,
            self._a_share_stop_size if self._config.market_rule_policy == "a_share" else whole_exit,
        )
        if self._state is not None:
            recovered_exits = self._state.recover_protective_exits()
            if recovered_exits is not None:
                self._protective_exit.load_recovered_states(dict(recovered_exits))
        self._protective_exits_not_submitted, self._closing_orders_not_submitted = {}, {}
        self._part_filled_stops = {}
        self._stop_orders_not_submitted = {}
        self._stop_reports_counted = set()
        self._protective_exit_participating = strategy_participates_in_protective_exit(strategy)

    def _init_universe_state(self, perp_funding: Optional[PerpFundingCharger]) -> None:
        """Bar history, the instrument universe and its caches, field and settlement state."""
        # Bar history for market context
        self._historical_bars = {}
        # Parallel timestamp index for O(log n) bisect lookup in _build_market_context
        self._bar_timestamps = {}
        self._current_books = {}

        # The per-frequency effective read cap — ``max(declared_warmup,
        # max_historical_bars)`` for every frequency this engine is configured
        # for. Computed once here (the strategy and config are both fixed for
        # the life of the engine) and consumed by BOTH the in-memory bar-history
        # trim (``_store_bar_at_frequency``) and the lazy read view
        # (``_build_market_context``), so a strategy is never handed fewer bars
        # than it declares needing regardless of a shallow
        # ``max_historical_bars`` ceiling. This is the SAME derivation
        # ``RealtimeRunner._resolve_max_historical_bars`` uses (collapsed to a
        # single scalar there, since ``EngineConfig.max_historical_bars`` is one
        # engine-wide int) — one shared formula, so backtest and realtime cannot
        # silently disagree on how deep a declared frequency reaches.
        self._effective_read_cap_by_frequency = resolve_effective_read_cap_by_frequency(
            self._strategy, self._config.frequencies, self._config.max_historical_bars
        )

        # Per-tick hot-path caches (pure performance; results unchanged).
        #
        # ``_full_instruments_cache``: the sorted ``full_instruments`` list handed to every
        # ``MarketContext`` snapshot, keyed by ``_instrument_universe_version`` — a counter bumped
        # on every mutation that changes the KEY SET of ``_historical_bars``/``_current_books``
        # (insert, evict, or wholesale reassignment). It replaces a ``(len(_historical_bars),
        # len(_current_books))`` key: with mid-run instrument eviction
        # (``UnifiedBacktestEngine``'s retirement sweep) a dict's key COUNT is not monotonic
        # within a run and can revisit a previously-cached length while the actual key SET has
        # changed — silently handing the strategy a stale, instrument-omitting list. A monotonic
        # counter compared by equality cannot collide this way: it never repeats and never
        # decreases. Every site that adds or removes a key from either dict must bump it —
        # ``_store_bar_at_frequency`` (insert), ``evict_instrument_bar_history`` (evict),
        # ``set_historical_bars`` and checkpoint restore (wholesale reassignment), and
        # ``bump_instrument_universe_version()`` for external code that mutates these dicts directly
        # instead of through a ``TradingEngine`` method (e.g.
        # ``UnifiedBacktestEngine._evict_settled_instruments``, which also evicts
        # ``_current_books``). Per-key bar-LIST trims (``_store_bar_at_frequency``'s own max-bars
        # trim, ``_slide_non_primary_window``) do not change the key set and do not bump this
        # counter.
        self._instrument_universe_version = 0
        self._bar_store_version = 0
        self._full_instruments_cache = None
        self._static_universe_cache = None
        self._plain_instrument_metas = {}
        self._primary_bar_grid = None
        self._book_exposure_cache = _BookExposureCache()
        # Sharpe annualization inputs, accumulated at each snapshot so eviction
        # of settled instruments cannot erase them and no retired id is kept:
        # the venue calendars the trading universe has spanned (re-read only
        # when ``_instrument_universe_version`` moves), and the trading-period
        # snapshot / session-day counts (used for calendar-bound intraday runs).
        self._universe_calendars = set()
        self._universe_calendars_version = -1
        self._trading_snapshots = 0
        self._trading_session_days = 0
        self._last_trading_snapshot_day = None
        # ``_frequency_probe_order_cache``: ``_frequency_probe_order`` depends only
        # on the immutable config primary frequency + the module-level
        # ``VALID_FREQUENCIES``, so compute it once per engine.
        self._frequency_probe_order_cache = None

        # The engine-owned FieldStore (built-in BAR fields
        # served from the live in-memory bars + gamestate EVENT fields appended by
        # the paper engine). Lazily built on first use so a run that never reads a
        # DataContext (every legacy-only backtest today) pays nothing and never
        # touches the fields/catalog import graph. The on-disk root holds only
        # appended EVENT-field parquets (built-ins are in-memory) and is removed on
        # ``stop`` so sequential sessions never accrete orphaned stores. Folds the
        # paper engine's former per-run gamestate store into one engine-wide store.
        self._field_store = None
        self._field_store_root = None
        self._declared_field_names_cache = None
        self._known_catalog_field_names = None
        self._wallet_positions = None
        # (wallet, decision time, may claim) -> this run's positions activation
        # A and the holdings at A; behind the default ``ctx.get_wallet_positions`` read.
        self._wallet_positions_activation = None
        self._book_quote = None
        # The latest verdict on the declared external fields (``None`` = fresh or nothing
        # declared). Informational: never read by a decision path.
        self._field_health = None

        # Prediction-contract specs for the rolling-universe backtester.
        # Populated by V3Runner after ``_resolve_prediction_universe()`` runs.
        # Empty for pure-crypto configs, so ``MarketContext.active_instruments``
        # reduces to ``instruments`` and existing strategies see no change.
        self._contract_specs = {}
        self._contract_specs_lock = threading.RLock()
        # Venue resolutions already read, by (venue, condition id), with the step time
        # they were read at. A backtest store is static, so a found one is read once; a
        # realtime one is re-read after ``FOUND_RESOLUTION_CACHE_TTL`` so a corrected
        # record is not shadowed forever.
        self._found_resolutions = {}
        # True on a paper/live engine: the mid-run settlement step then throttles and
        # quarantines storage/record faults like the realtime sweep; a backtest raises.
        self._realtime_resolution_handling = False
        self._pending_catchup_history_ts = {}
        self._basis_mismatched_instruments = set()
        self._bar_refresh_hook = None
        # Instruments the sweep has seen in the universe; a restored engine starts empty, so an
        # order restored ahead of its first bar is never read as removed.
        self._sweep_seen_instruments = set()

        # resolve-once contract-spec snapshot for the
        # ``DataContext`` universe path. ``_build_data_context`` must not lock and
        # copy ``_contract_specs`` on every tick, so the specs are snapshotted a
        # single time (lazily, on the first ``_engine_universe`` build) and cached
        # here. The specs are set once before a backtest ``run()`` and only
        # replaced on a paper/live rolling-universe rollover
        # (``replace_contract_specs``) or a checkpoint restore — never inside the tick
        # loop — so both of those boundaries invalidate the snapshot back to
        # ``None`` and the next build re-resolves. A crypto-only backtest resolves
        # exactly once for the whole run. Membership (``full_instruments``) still
        # tracks the live, growing ``_historical_bars`` per tick; only the
        # spec-derived data (active-window filtering + spec-keyed membership) reads
        # this snapshot.
        self._resolved_universe_specs = None
        # ContractTerms projection of the
        # same resolve-once snapshot above, cached alongside it and invalidated
        # at the SAME two boundaries (checkpoint restore, replace_contract_specs)
        # rather than a third invalidation site. Built lazily the first time
        # _engine_universe runs after either boundary.
        self._resolved_universe_contract_terms = None
        # Resolve-once InstrumentMeta projection, keyed the same as the specs
        # snapshot above and invalidated at the SAME two boundaries. Building an
        # InstrumentMeta per spec-covered instrument is pure spec+ContractTerms
        # data (Phase 4a: never changes inside a backtest run), so reconstructing
        # it from scratch on every ``_engine_universe`` tick was O(len(specs))
        # allocation for no reason — for a rolling-contract catalog spanning the
        # whole backtest window (thousands of specs) that dominated per-tick cost.
        self._resolved_universe_spec_metas = None

        # Basket surface (additive, optional — mirrors funding). Set via
        # ``set_basket_client`` by the mode-specific hydration block
        # (backtest_executor.py / paper_runner.py / live_runner.py) BEFORE the
        # run starts, only when the strategy declares basket need. None for
        # every strategy that never calls ``declared_basket_etfs()`` with a
        # non-empty result — ``MarketContext.has_basket`` stays False.
        self._basket_client = None
        # Perp funding ledger. Passed in
        # ``EngineAttachments.perp_funding`` only when the run opts into charging funding;
        # None means funding is not modelled, and every result is unchanged.
        self._perp_funding = perp_funding

        # Fail-loud safety net for a never-known reference instrument,
        # a single mutable set
        # OWNED by the engine and passed by reference into every
        # ``MarketContext`` snapshot (see ``_build_market_context``), so a
        # miss recorded on any tick accumulates here for the whole run.
        # ``BacktestExecutor.run`` checks this once after ``engine.run()``
        # returns. Paper/live share this engine class, so the set IS written
        # on a miss there too — but never read (bounded cardinality, no consumer).
        self._unresolved_instrument_queries = set()

        # Streaming-retention attribution, durable half. ``(instrument_id,
        # frequency) -> cutoff`` written ONLY by
        # ``UnifiedBacktestEngine._slide_non_primary_window`` when it actually
        # drops bars, and read via the per-snapshot ``RetentionLedger`` built in
        # ``_build_market_context`` so ``MarketContext.get_bars`` can attribute a
        # short read to the right cause. Stays empty on the eager path, paper
        # and live, where nothing is evicted mid-run.
        self._evicted_history_before = {}
        self._exchange.set_cut_buy_size(self._cut_buy_size)
        self._fill_integrity_auditor = FillIntegrityAuditor(
            price_scale_factor_resolver=(
                self._a_share_price_scale_factor if self._a_share_policy is not None else None
            )
        )

    def _a_share_price_scale_factor(self, instrument_id: str, bar: Bar) -> Optional[Decimal]:
        """Resolve per-bar price-adjustment scale factor from A-share session context."""
        if self._a_share_policy is None:
            return None
        ctx = self._a_share_policy.resolve_session_context(instrument_id, bar.timestamp)
        if ctx is None:
            return None
        if (ctx.is_suspended or ctx.is_intraday_halt) and not (float(bar.volume) > 0.0):
            return None
        if (
            ctx.require_price_scale_factor
            and ctx.price_scale_factor is None
            and not isinstance(bar.price_scale_factor, bool)
            and math.isnan(float(bar.price_scale_factor))
        ):
            raise ValueError(
                f"A-share session context for {instrument_id!r} at {bar.timestamp.isoformat()} "
                "requires a positive price_scale_factor, got None"
            )
        return ctx.price_scale_factor

    def _init_run_state(self, run_spec: RunSpec) -> None:
        """Run flags and counters, trade and evaluation accumulators, the run recorder, and the
        run's inputs known before the engine existed."""
        # State
        self._stopped = False
        self._signal_generation_paused = False  # Pause during WebSocket reconnect/sync
        self._signals_generated = 0
        # held/followed instruments skipped for want of any price, counted once per
        # instrument per step; instruments already reported as quote-only without a stop.
        self._unpriced_skips = 0
        self._unpriced_step = -1
        self._unpriced_seen = set()
        self._unguarded_quote_only = set()
        self._bars_processed = 0
        # Set only while a primary bar step (or the terminal settlement close)
        # is recording fills. Quote and live-intent fills leave it None.
        self._fill_bar_index = None
        self._trades = []
        self._markout_tracker = PostFillMarkoutTracker(self._config.primary_frequency)
        # Snapshot/dedup state kept as SCALARS rather than read back off the
        # accumulators' tails: a write-through sink has no ``[-1]``.
        # Both are recoverable from the accumulators, so neither is added to
        # the checkpoint schema (a key change breaks every in-flight chain);
        # ``restore_checkpoint_state`` re-derives them instead.
        self._last_snapshot_time = None
        self._start_time = None
        self._first_decided_time = None
        self._end_time = None
        # Dedup state for the REBALANCE_RANKINGS stream. Scalar, not the
        # accumulator's tail: a write-through sink has no ``[-1]``.
        self._last_rebalance_ranking = {}
        self._last_signal_score_dict = {}  # forward-fill state
        self._membership_day = date.min  # the current step's bar date
        self._step_open = datetime.min.replace(tzinfo=timezone.utc)
        self._step_ids = frozenset()
        self._step_queued_market_order_ids = set()
        # Consecutive successful zero-signal dispatches, keyed by the sealed
        # bar's engine-owned (instrument, frequency) identity. Each value is
        # (count, first_timestamp, last_timestamp). It is cleared on emission,
        # keeping each aggregate bounded by _MAX_HOLD_EVALUATIONS_PER_LOG.
        self._hold_evaluations = {}
        # Paused data-sync bars are tracked separately from holds. A hold
        # proves evaluation completed; a paused bar explicitly proves it did
        # not, so the two must never share an event or aggregate.
        self._paused_evaluations = {}
        # Per-position dedup for "direction_settlement_pending" (see
        # _DIRECTION_SETTLEMENT_PENDING_LOG_INTERVAL above). Keyed by
        # instrument_id, not checkpointed: worst case after a restore is one
        # extra warning, not a correctness issue. Only popped on the
        # settlement-success path (settle_expired_direction_positions); a
        # position closed some other way (manual liquidation, a
        # force-close) leaves its entry here for the rest of the process —
        # inert since it never reappears in open_positions, bounded by the
        # number of distinct expired-contract instrument_ids ever stuck.
        self._direction_settlement_pending_logged_at = {}
        self._init_settlement_tracking()
        # D2 r4 (B3/N1): ids of the Signals ``_intents_to_signals`` built from an intent's
        # ``target_quantity`` (share-exact targets), replaced on every translation. Kept here,
        # NOT as a Signal field: the pending-order checkpoint codec enforces the exact Signal
        # field set, and a new field would strand every older image on rollback.
        # Sizing reads it in the same evaluation that built the Signals.
        self._exact_share_signal_ids = set()
        # Ids of the Signals from a step that had a refused over-sized intent: sizing lets
        # them only reduce or close what is held. Replaced on every translation.
        self._reduce_only_signal_ids = set()
        # D2 r4 (N1): per market, consecutive sizing passes whose copied exit was below the
        # venue minimum (status count; reset when the exit places or stops being needed).
        self.copied_exit_below_venue_min_ticks = {}

        # Write-through recording. ``record_timeline`` says WHETHER
        # to record; ``config.recording`` says WHERE the rows go. On the SPILL
        # path nothing per-bar stays resident: the sink writes a Parquet row
        # group every ``flush_rows`` snapshots, so engine memory is O(working
        # set) rather than O(bars elapsed).
        # PORTFOLIO_SNAPSHOTS is unconditional: no flag has ever gated it, and
        # ``EngineResult.sharpe_ratio``/``max_drawdown_pct`` read it on every
        # run. It is throttled to one row per simulated hour by
        # ``_should_snapshot``, so it was never the leak -- it goes through a
        # sink so that "result fields are handles or bounded collections, never
        # per-bar lists" holds for the whole of ``EngineResult``.
        recorded_kinds: Set[RecordedStreamKind] = {RecordedStreamKind.PORTFOLIO_SNAPSHOTS}
        if self._config.record_timeline:
            recorded_kinds.add(RecordedStreamKind.TIMELINE)
        if self._config.record_signal_history:
            recorded_kinds.add(RecordedStreamKind.SIGNAL_SCORES)
            recorded_kinds.add(RecordedStreamKind.REBALANCE_RANKINGS)
        self._recorder = RunRecorder(self._config.recording, recorded_kinds)
        # Last recorded per-bar timeline row: ``_finalize`` derives the terminal
        # settlement row's timestamp/bar from it (the spilled sink has no tail).
        self._last_timeline_snapshot = None
        self._apply_run_spec(run_spec)

    def _init_settlement_tracking(self) -> None:
        """Initialize contract-settlement counters and resolution-read tracking."""
        # venue-payout closes recorded by this run's terminal sweeps
        # (boundary + end-of-run), logged with the mark-close count in
        # ``settlement_close_summary`` and reset there.
        self._run_settled_at_payout_in_window = 0
        self._run_settled_at_payout_after_window = 0
        # The same buckets summed over every terminal sweep (never reset), for the result's
        # ``contract_life_fidelity`` label; the events marked at the end count apart from crypto.
        self._life_settled_in_window = 0
        self._life_settled_after_window = 0
        self._life_settled_at_mark = 0
        # Traded-market life fidelity: instruments whose life the venue close extended past
        # Gamma's endDate, and the last bar with volume seen for each (the carry starts there).
        # Not in the checkpoint (a restored run is flagged partial, like the read failures).
        self._life_extended_ids = frozenset()
        self._last_volume_bar = {}
        self._life_fidelity_partial = False
        # Standing order 13: instrument -> error type of a held position whose resolution record
        # was unusable at a sweep (it stayed open); reported on the EngineResult, not only logged.
        self._unusable_resolutions = {}
        # Standing order 13: instrument -> (failed reads, last error type) of every venue-
        # resolution store read that raised (storage error or unreadable record), recovered or not.
        # Count at the common read boundary, before any caller handles it. Reported on EngineResult
        # and the run summary's skipped units, so a run's log tail is never the only record.
        self._resolution_store_read_failures = {}
        # Retry clocks are separate from genuine store misses: a failed read is never
        # permanent absence in a backtest. Count actual failed reads, not throttled calls.
        self._resolution_read_retry_at = {}
        # True once restored from a stateful checkpoint: the read-failure counter is not part of
        # the checkpoint schema, so this run's count covers its own segment only and
        # is reported as partial, never as an authoritative total.
        self._resolution_read_failures_partial = False
        # The realtime sweep's last negative store read per held event
        # instrument, throttling re-reads to EVENT_RESOLUTION_STORE_RECHECK. Not
        # checkpointed: a restore costs at most one extra read per instrument.
        self._event_resolution_absent_checked_at = {}
        # Standing order 13: paper/live items skipped instead of failing the run
        # (warmup fetch, gap reconciliation, corrupt resolution record).
        self.skipped_ledger = SkippedItemLedger()

    def run(self, bars: Iterator[Bar]) -> EngineResult:
        """Main entry point. Consumes sealed bars from any source.
        Blocks until iterator exhausted or stop() called.
        """
        for bar in bars:
            if self._stopped:
                break
            self.process_bar(bar)

        return self._finalize()

    def trigger_stops_on_quote(
        self,
        instrument_id: str,
        *,
        quote: StopQuote,
        timestamp: datetime,
    ) -> List[Trade]:
        """Fill resting stops crossed by this quote, and book the fills.

        Called from the paper and live event path only. A quote that has not
        crossed leaves the queue untouched, including its durable snapshot. One that
        triggers a stop without filling it changes the queue and fills nothing.

        While a decided exit waits for its open, the stops in the queue belong to what comes
        after it, so no quote may trigger them. A simulated order that fills on the bar
        this quote is in, before the stop, holds the quote back: the finished bar settles both.
        """
        if quote.bid is None and quote.ask is None:
            return []
        if instrument_id in self._basis_mismatched_instruments:
            return []
        if self._protective_exit.is_exit_decided(instrument_id):
            return []
        if self._adapter.is_simulated and self._waits_for_the_running_bar(instrument_id, timestamp):
            return []
        version = self._exchange.orders_version
        events = self._exchange.on_quote(instrument_id, quote, timestamp)
        fills = [e.trade for e in events if e.trade is not None]
        self._hold_fills(fills)
        if self._exchange.orders_version != version:
            self._persist_pending_orders()
        self._cancel_expired_orders([e.order for e in events if e.trade is None])
        self._record_late_fills(fills)
        if self._adapter.is_simulated:
            for event in events:
                if event.trade is not None:
                    self._emit_simulated_fill_telemetry(event.order_id, event.trade)
        self.cancel_close_only_entries()
        self._record_stop_events(events, None)
        if fills:
            # No bar step follows a quote: drop the logged fills from the file now.
            self._persist_pending_orders()
        self._exchange.confirm_fills_saved()
        if self._exchange.orders_version != version:
            fills += self.book_exit_answers(at=timestamp)
        if fills:
            self._compare_account_after_fill()
        price = quote.bid if self._tracker.get_position_quantity(instrument_id) > 0 else quote.ask
        if instrument_id in self._exchange.open_exits and price is not None:
            fills += self._retry_exit_on_quote(quote_bar(instrument_id, timestamp, price))
        self._report_stop_declines(set())
        return fills

    def _retry_exit_on_quote(self, quoted: Bar) -> List[Trade]:
        if (
            quoted.instrument_id in self._basis_mismatched_instruments
            or self._is_off_session_equity(quoted.instrument_id, quoted)
            or self._open_exit_blocked_zero(quoted.instrument_id)
        ):
            return []
        last_try = self._exchange.open_exits.get(quoted.instrument_id)
        fills = self._exchange.retry_exit(quoted, quoted.timestamp)
        self._record_late_fills(fills)
        self._exchange.confirm_fills_saved()
        if self._exchange.open_exits.get(quoted.instrument_id) is not last_try:
            fills += self.book_exit_answers(at=quoted.timestamp)
        return fills

    @property
    def exit_open(self) -> bool:
        """Whether an exit was sent and is not through. Any thread may read it. While it is true,
        ``protective_exits_not_submitted`` changes with the clock, not only with bars."""
        return self._exchange.open_exits.any

    @property
    def exit_unclear(self) -> bool:
        """Whether the venue still owes the answer to an exit. Any thread may read it."""
        return self._exchange.open_exits.any_unclear

    def book_exit_answers(self, *, at: Optional[datetime] = None) -> List[Trade]:
        """Book what the venue has meanwhile said about held orders. Hold the state lock."""
        late = self._exchange.settle_held()
        self._record_late_fills(late)
        extra = self._raise_triggered_stops(late, step_cut=at)
        if extra:
            late.extend(extra)
        self._persist_pending_orders()
        self._exchange.confirm_fills_saved()
        self._report_stop_declines(set())
        return late

    def _record_late_fills(self, fills: List[Trade]) -> None:
        entry_fills: List[Trade] = []
        with self._withdrawing_outdated_orders(fills):
            for trade in fills:
                if self._is_new_entry_fill(trade):
                    entry_fills.append(trade)
                self._record_trade(trade)
        self._arm_protective_exits(entry_fills, None, after_close=True)

    def process_bar(self, bar: Bar) -> None:
        """
        Push-based alternative to run(). For paper/live where the
        BarDataProducer calls us on each sealed bar. Thin alias for the
        single-bar case of the batched multi-instrument path.
        """
        return self.process_step([bar])

    def stop(self) -> None:
        """Signal the engine to stop processing and release per-run resources.

        Removes the run-unique on-disk field-store root (appended EVENT-field
        parquets) so sequential sessions in the long-lived trading worker never
        accrete orphaned stores. Best-effort ``rmtree`` guarded by
        ``ignore_errors`` — a stop must never raise on cleanup.

        Also releases the recorder's rows. Only paper/live reach this method
        (backtest never calls ``stop()``), and they record in BOUNDED_MEMORY,
        so this hands the retention windows back at shutdown instead of holding
        them until the engine object is collected. It cannot destroy a spilled
        backtest's result handle, because no backtest path calls ``stop()``.

        The release is permanent: ``get_result()``/``_finalize()`` called
        after ``stop()`` will raise rather than return a stream emptied
        underneath it. Read a result before stopping, not after.
        """
        self._stopped = True
        try:
            self._flush_hold_evaluations()
            self._flush_paused_evaluations()
            self._recorder.discard()
            if self._field_store_root is not None:
                require_local_file_io().remove_tree(self._field_store_root)
                logger.info(
                    "engine_field_store_removed",
                    extra={"root": str(self._field_store_root)},
                )
                self._field_store = None
                self._field_store_root = None
                self._declared_field_names_cache = None
                self._known_catalog_field_names = None
        finally:
            self.emit_strategy_field_coverage_warning()

    def emit_strategy_field_coverage_warning(self) -> None:
        """Log the run's one field-coverage warning (nothing when no skips); clears the tally.

        Called once at run end: ``stop()`` for paper/live, ``UnifiedBacktestEngine.finalize``
        for a backtest. Not from ``get_result``, which finalizes the run. A run that
        raises before ``finalize``/``stop`` emits nothing.
        """
        self._strategy_field_coverage.emit_warning_and_reset()

    def get_result(self) -> EngineResult:
        """Finalize the run and return its result. Call once, at the end.

        Settles open positions, expires orders and closes recording, so no further bar can
        be processed. For progress mid-run read ``.portfolio`` and ``.trades``.
        """
        return self._finalize()

    @property
    def portfolio(self) -> Portfolio:
        return self._tracker.portfolio

    @property
    def trades(self) -> List[Trade]:
        return list(self._trades)

    @property
    def loss_stop(self) -> Optional[LossStop]:
        """The account loss limit that has stopped this run, if one has."""
        return self._loss_state.stop

    @property
    def loss_unchecked_instruments(self) -> frozenset[str]:
        """Held positions whose loss limit could not be checked on the latest bar."""
        return self._loss_unchecked

    def loss_guard_state(self) -> dict[str, object]:
        return self._loss_state.to_dict()

    @property
    def account_comparisons(self) -> Dict[str, InstrumentComparison]:
        """Per-instrument comparison between the bot's own record and the account."""
        return self._account_comparisons.all_comparisons()

    def account_comparison(self, instrument_id: str) -> Optional[InstrumentComparison]:
        return self._account_comparisons.comparison(instrument_id)

    def is_settled_unclaimed(
        self, instrument_id: str, account_quantity: Decimal, order_step: Decimal
    ) -> bool:
        """True when a flat book settled by resolution while venue shares remain unclaimed."""
        if account_quantity == 0 or self._tracker.get_position_quantity(instrument_id) != 0:
            return False
        latest = next((t for t in reversed(self._trades) if t.instrument_id == instrument_id), None)
        if latest is None or latest.reason != "resolution_settlement":
            return False
        return within_order_step(-latest.quantity, account_quantity, order_step)

    def closable_quantity(self, position: Position) -> Decimal:
        """How much a protective stop or loss limit may close now (one shared helper)."""
        return closable_position_quantity(
            position.quantity,
            self._account_comparisons.comparison(position.instrument_id),
        )

    def record_account_comparison_sample(
        self,
        state: InstrumentAccountState,
        now: Optional[datetime] = None,
        *,
        force_confirm: bool = False,
    ) -> InstrumentComparison:
        at = datetime.now(timezone.utc) if now is None else now
        comparison = self._account_comparisons.record_sample(state, at, force_confirm=force_confirm)
        self._sync_adapter_comparison(comparison)
        return comparison

    def record_account_comparison_failure(
        self,
        instrument_id: str,
        now: Optional[datetime] = None,
        *,
        venue_label: str = "exchange",
    ) -> InstrumentComparison:
        at = datetime.now(timezone.utc) if now is None else now
        comparison = self._account_comparisons.record_failure(
            instrument_id, at, venue_label=venue_label
        )
        self._sync_adapter_comparison(comparison)
        return comparison

    def record_account_comparison_unknown(
        self, instrument_id: str, now: Optional[datetime] = None
    ) -> InstrumentComparison:
        at = datetime.now(timezone.utc) if now is None else now
        comparison = self._account_comparisons.record_unknown_order(instrument_id, at)
        self._sync_adapter_comparison(comparison)
        return comparison

    def _sync_adapter_comparison(self, comparison: InstrumentComparison) -> None:
        if issubclass(type(self._adapter), AccountComparisonAdapterHooks):
            cast(AccountComparisonAdapterHooks, self._adapter).update_account_comparison(comparison)

    def _compare_account_after_fill(self) -> None:
        """Compare record against account once after a fill when backed by a live adapter."""
        if issubclass(type(self._adapter), AccountComparisonAdapterHooks):
            cast(AccountComparisonAdapterHooks, self._adapter).compare_after_fill(self)

    @property
    def protective_exits_not_submitted(self) -> tuple[ProtectiveExitNotSubmitted, ...]:
        """Exits that did not protect their position: a triggered protective exit, declined
        closing order, part-filled stop, or live stop order the venue path did not fill (or a
        live stop with no price to watch). Each is an open position with no working stop."""
        merged = {
            **self._part_filled_stops,
            **self._stop_orders_not_submitted,
            **self._protective_exits_not_submitted,
        }
        for instrument_id, blocked in self._closing_orders_not_submitted.items():
            existing = merged.get(instrument_id)
            if existing is None or blocked.consecutive_bars > existing.consecutive_bars:
                merged[instrument_id] = blocked
        reports: List[ProtectiveExitNotSubmitted] = []
        for instrument_id, report in merged.items():
            held = self._tracker.get_position_quantity(instrument_id)
            if held == 0:
                continue
            open_exit = self._exchange.open_exits.get(instrument_id)
            if open_exit is not None:
                report = replace(
                    report,
                    position_quantity=held,
                    refusals=open_exit.refusals,
                    refused_since=open_exit.since,
                    unprotected=open_exit.unprotected,
                    unsold_quantity=min(abs(open_exit.request.quantity), abs(held)),
                    blocked_by=open_exit.blocked_by,
                )
            reports.append(report)
        return tuple(reports)

    @property
    def _cancel_held_orders(self) -> Mapping[str, PendingOrder]:
        """Evicted pending orders whose venue cancel is HELD, by order id.

        Owned by the exchange (never back in the fill queue, re-cancelled every bar until the
        venue resolves them). Not checkpointed: on restart the adapter re-registers the
        persisted in-flight record held."""
        return self._exchange.held_orders

    @property
    def pending_orders(self) -> tuple[PendingOrder, ...]:
        return self._exchange.open_orders()

    @property
    def restored_exit_instruments(self) -> frozenset[str]:
        """Instruments whose protective exit was decided when the restored book was saved."""
        return frozenset(self._exchange.restored_exits)

    @property
    def pending_order_count(self) -> int:
        return len(self._exchange.open_orders())

    @property
    def on_signal(self) -> Optional[Callable[[Signal], None]]:
        return self._on_signal

    @on_signal.setter
    def on_signal(self, cb: Optional[Callable[[Signal], None]]) -> None:
        self._on_signal = cb

    @property
    def on_trade(self) -> Optional[Callable[[Trade], None]]:
        return self._on_trade

    @on_trade.setter
    def on_trade(self, cb: Optional[Callable[[Trade], None]]) -> None:
        self._on_trade = cb

    @property
    def on_order_queued(self) -> Optional[Callable[[PendingOrder], None]]:
        return self._on_order_queued

    @on_order_queued.setter
    def on_order_queued(self, cb: Optional[Callable[[PendingOrder], None]]) -> None:
        self._on_order_queued = cb

    @property
    def signal_generation_paused(self) -> bool:
        return self._signal_generation_paused

    def pause_signal_generation(self) -> None:
        """Pause signal generation (e.g., during WebSocket reconnect)."""
        self._signal_generation_paused = True
        logger.debug("Signal generation PAUSED")

    def resume_signal_generation(self) -> None:
        """Resume signal generation after sync is complete."""
        self._signal_generation_paused = False
        logger.debug("Signal generation RESUMED")

    def mark_bar_sealed_for_sync(self, instrument: str, frequency: str) -> None:
        """Mark a bar as sealed during sync. Called by the runner when orchestrating
        reconnect recovery. The runner should call this with the data client's
        mark_bar_sealed() result to track sync completion.
        """
        # Note: The actual sync state tracking happens in the data client.
        # This method is provided for future sync coordination in the engine
        # if needed (e.g., coordinating multi-frequency bar seals).
        pass

    def _begin_step(self, timestamp: datetime) -> None:
        """Advance step-level bookkeeping.

        Called exactly once per dispatched step: once per ``process_step``
        call (the single-bar case is simply ``process_step([bar])`` — see
        ``process_bar``) — never once per bar within a batch. This keeps
        ``_bars_processed`` (used as ``bar_index`` for protective-exit
        trailing math) aligned with ``_protective_exit.tick()``'s
        once-per-step firing semantics.
        """
        if self._start_time is None:
            self._start_time = timestamp
        start_trading = self._config.start_trading_date
        if self._first_decided_time is None and (
            start_trading is None or timestamp >= start_trading
        ):
            self._first_decided_time = timestamp
        self._end_time = timestamp
        self._bars_processed += 1

    def process_step(self, bars: List[Bar], *, newest: bool = True) -> None:
        """Batched multi-instrument path: one strategy evaluation per step.

        ``newest`` is False for a step that a later one follows at once (several released
        together): a live engine then sends nothing the strategy decided in it, the newest step
        does.

        ``bars`` must all share one step timestamp — every primary
        ``(instrument_id, frequency)`` bar the ``BarDispatchBarrier`` released
        together for that step. Stores every bar, then evaluates the
        strategy exactly once against a context built from the shared step
        timestamp, resolving each per-instrument OHLC-dependent operation
        (protective-exit checks, the A-share price-band gate, pending-order
        tick/fill) against that instrument's own bar via
        ``_evaluate_and_settle``'s ``bar_for()``.
        """
        if not bars:
            raise ValueError("process_step requires at least one bar")
        timestamps = {b.timestamp for b in bars}
        if len(timestamps) != 1:
            raise ValueError(
                f"process_step requires bars sharing one step timestamp, got {sorted(timestamps)!r}"
            )
        # The step's shared timestamp is the interval start; the step's
        # actionable/close instant (used for mark-to-market, settlement, and
        # run start/end bookkeeping) is the bar end — derived here so plain
        # ``market_data_client.Bar`` (backtest replay) and stage-a bars agree.
        step_timestamp = self._bar_end_instant(bars[0], self._config.primary_frequency)
        self._begin_step(step_timestamp)
        self._step_open = _as_utc(bars[0].timestamp)
        self._step_ids = frozenset(b.instrument_id for b in bars)
        self._fill_bar_index = self._bars_processed - 1
        try:
            if self._realtime_resolution_handling:
                self._reconcile_bar_splits(bars, step_timestamp)
            for bar in bars:
                self._store_bar_at_frequency(bar, self._config.primary_frequency)
                self._markout_tracker.on_bar(
                    bar, self._bar_end_instant(bar, self._config.primary_frequency)
                )
            representative_bar = min(bars, key=lambda b: b.instrument_id)
            self._release_untradable_orders(step_timestamp)
            # One scope for the step: an exit taken at the close shares the volume of the bar too.
            with bar_volume_scope_for(self._adapter):
                self._evaluate_and_settle(representative_bar, step_bars=bars, newest=newest)
            self._settle_resolved_positions(step_timestamp)
        finally:
            self._fill_bar_index = None

    def _cut_buy_size(self, instrument_id: str, size: Decimal) -> Decimal:
        if self._a_share_policy is not None:
            size = self._a_share_policy.round_sized_quantity(
                size, instrument_id, now=self._step_open
            )
        constraints = self._venue_constraints.constraints_for(instrument_id)
        if constraints is not None and size < constraints.min_size:
            return Decimal("0")
        return size

    def _market_order_ttl_bars(self, instrument_id: str) -> int:
        """Own-bar fill attempts a MARKET order gets before its remainder is released.

        International Polymarket family (``polymarket:``, ``polymarket_<sport>:`` per-game ids):
        ``max(1, ceil(fill_timeout_seconds / primary bar seconds))``, paired with the matching
        event-time ``expires_at`` horizon from :meth:`_market_order_ttl_duration` so both dense
        and sparse tapes mirror the live adapter's fill-poll deadline. Other venues keep 0 (GTC
        retry). The rule per family is owned by ``OrderLifetimePolicy``; this only supplies the
        run's timing.
        """
        bar_seconds = FREQUENCY_DELTAS[Frequency(self._config.primary_frequency)].total_seconds()
        return resolve_order_lifetime_policy(instrument_id).market_ttl_bars(
            fill_timeout_seconds=self._config.fill_timeout_seconds, bar_seconds=bar_seconds
        )

    def _market_order_ttl_duration(self, instrument_id: str) -> Optional[timedelta]:
        """Event-time deadline offset matching :meth:`_market_order_ttl_bars`, or ``None`` for GTC.

        Uses ``ttl_bars * bar_seconds`` so dense bars keep exact bar-count fill behavior
        (including ``fill_timeout_seconds < bar_seconds`` getting its next-bar open attempt),
        while sparse contracts expire via ``expire_due`` once event time passes the horizon
        even when ``bars_elapsed == 0``.
        """
        bar_seconds = FREQUENCY_DELTAS[Frequency(self._config.primary_frequency)].total_seconds()
        return resolve_order_lifetime_policy(instrument_id).market_ttl_duration(
            fill_timeout_seconds=self._config.fill_timeout_seconds, bar_seconds=bar_seconds
        )

    def _tick_protective_exits(self) -> None:
        self._protective_exit.tick(self._basis_mismatched_instruments)
        if self._protective_exit.active_instruments:
            self._persist_protective_exits()

    def _bar_end_instant(self, bar: Bar, frequency: str) -> datetime:
        """The close/actionable instant for ``bar`` at ``frequency``."""
        if type(bar) is Bar:
            return bar.end_ts
        return bar_end_instant(bar, Frequency(frequency))

    def _settle_before_decision(
        self,
        bar: Bar,
        step_bars: List[Bar],
        step_cut: datetime,
        out: _StepOutcome,
        *,
        is_warmup: bool,
    ) -> set[str]:
        """This bar's protective exits and pending fills, settled BEFORE the strategy decides so
        the portfolio it reads holds them. They use the orders and protective settings of
        earlier bars only; this bar's decisions apply from the next bar. Returns the
        instruments a protective exit flattened; warmup and alpha-only steps trade nothing."""
        if is_warmup or self._config.evaluate_alpha_only:
            return set()
        return self._settle_step(bar, step_bars, step_cut, out)

    def _maybe_record_strategy_evaluation(
        self,
        bar: Bar,
        signals: List[Signal],
        execution_state: StrategyExecutionState,
        strategy_detail: Optional[Dict[str, Any]],
        *,
        paused: bool,
    ) -> None:
        if not paused:
            self._record_strategy_evaluation(
                bar,
                self._config.primary_frequency,
                signals,
                execution_state,
                strategy_detail,
            )

    def _evaluate_and_settle(
        self,
        bar: Bar,
        *,
        step_bars: List[Bar],
        newest: bool,
    ) -> None:
        """Decide and settle one step: signals, fills, protective exits.

        ``step_bars`` is every bar that arrived this step (always non-empty —
        ``process_step`` raises on an empty ``bars`` list). It is used ONLY to
        scope the pending-order fill and tick/expire loops so each arriving
        instrument's orders are settled once per step — NOT for OHLC
        resolution. Per-instrument OHLC resolution (protective-exit
        evaluation, the off-session gate, the A-share price-band gate) is
        always storage-based via ``bar_for()`` -> ``self._bar_as_of()``, which
        resolves an instrument's own most-recently-stored bar as of this
        step's timestamp, across whichever frequency it is stored at — never
        another instrument's bar, and never the representative bar as a
        fallback.
        ``bar`` is the step's representative bar, used only for timestamp-based work.
        """

        step_cut = self._bar_end_instant(bar, self._config.primary_frequency)
        # The bar's own date, as alpha eval reads membership; the close instant of a daily
        # bar is already the next day.
        self._membership_day = bar.timestamp.date()

        # Determine if this bar is in the warmup period
        is_warmup = self._is_warmup(step_cut)

        # Credit scheduled monthly contribution on the first non-warmup trading day of each month
        # before strategy evaluation and before pending orders fill at this bar's open.
        step_contribution = self._maybe_apply_monthly_contribution(bar, is_warmup)

        # Ralph Iter 8: Tick protective exit (increment bars_since_entry)
        self._tick_protective_exits()

        # Held venue orders first: their fills are in the book before anything is marked,
        # decided or sent this step.
        late_fills = self._settle_held_orders(bar, step_bars, step_cut)

        # 4. Mark-to-market all positions. Held-only prices: mark_to_market reads
        # only open positions, so this is byte-identical to the full price dict
        # while avoiding the per-tick all-instrument rebuild.
        prices = self._get_held_prices()
        self._tracker.mark_to_market(prices, step_cut)

        out = _StepOutcome()
        out.fills.extend(late_fills)
        closed_instruments = self._settle_before_decision(
            bar, step_bars, step_cut, out, is_warmup=is_warmup
        )

        # 5-6. Generate the target book (blocked if data sync is in progress).
        # MarketContext is built only when a legacy ``StrategyBase`` runs; a
        # pipeline ``Strategy`` consumes ``DataContext`` directly and never reads
        # MarketContext or its execution feedback snapshot.
        # Dual dispatch: a pipeline ``Strategy`` returns
        # ``TradingIntent``s from ``target_intents(DataContext, portfolio)``, which
        # the named boundary adapter ``_intents_to_signals`` translates into the
        # engine's internal ``Signal`` list; a legacy ``StrategyBase`` returns
        # ``Signal``s directly from ``generate_signals(MarketContext)``. Both
        # produce the SAME downstream ``Signal`` list, so every step after this —
        # sizing, pricing, fills — is identical and engine-internal.
        # The optional diagnostics payload is read through ONE contract-agnostic
        # accessor (``strategy_consume_evaluation_diagnostics``), so a
        # pipeline evaluation and a StrategyBase evaluation are indistinguishable
        # here. A StrategyBase declares the channel on the base class; a pipeline
        # Strategy participates by implementing ``EvaluationDiagnosticsDeclaring``.
        # A pipeline Strategy that does not implement it delivers None —
        # fail-closed, never a substituted default.
        #
        # Bar T+1 fill contract (documentation
        # only, no behaviour here depends on this comment). Strategy evaluation
        # happens once per SEALED bar, so every Signal minted below is stamped
        # with the closing timestamp of a bar whose prices are already fully
        # observed. In a simulated run a signal generated at bar T is therefore NEVER filled at
        # bar T (live sends it once bar T is over, ``_run_sending_pass``)
        # — it is queued as a PendingOrder and the earliest fill is bar T+1
        # (SimulatedAdapter.try_fill_market_order fills at the NEXT bar's open).
        # This is what makes the backtest lookahead-free, and it is why a
        # simulated Trade.timestamp is grid-aligned (TimestampSemantic
        # .BUCKET_CLOSE) while a LiveAdapter fill carries the venue's own
        # continuous instant (TimestampSemantic.EXCHANGE_TIME): the two are not
        # directly comparable for ordering or staleness without accounting for
        # the bar interval.
        signal_generation_paused = self._signal_generation_paused
        signals, diagnostics = self._generate_step_signals(bar, step_cut, signal_generation_paused)
        self._persist_strategy_state_after_step(signal_generation_paused)
        signals, withheld = self._split_untradable(signals)
        strategy_detail: Optional[Dict[str, Any]] = (
            None if diagnostics is None else diagnostics.to_record()
        )
        execution_state = (
            StrategyExecutionState.ALPHA_ONLY
            if self._config.evaluate_alpha_only
            else (
                StrategyExecutionState.WARMUP_SUPPRESSED
                if is_warmup
                else StrategyExecutionState.EXECUTION_ELIGIBLE
            )
        )
        if not signal_generation_paused:
            if self._on_strategy_evaluation:
                self._on_strategy_evaluation(bar, signals, execution_state)
            if self._on_strategy_evaluation_diagnostics:
                self._on_strategy_evaluation_diagnostics(bar, signals, execution_state, diagnostics)

        self._record_signal_history(bar, signals, is_warmup)

        if self._config.evaluate_alpha_only:
            self._maybe_record_strategy_evaluation(
                bar, signals, execution_state, strategy_detail, paused=signal_generation_paused
            )
            return

        if is_warmup:
            self._maybe_record_strategy_evaluation(
                bar, signals, execution_state, strategy_detail, paused=signal_generation_paused
            )
            if self._config.record_timeline:
                for signal in signals:
                    out.suppressed_signals.append(signal)
                    out.suppression_reasons.append("warmup_period")
        else:
            self._apply_trail_params(step_bars, signals)
            closed_instruments |= self._settle_bar_close(step_cut, out)
            self._maybe_record_strategy_evaluation(
                bar, signals, execution_state, strategy_detail, paused=signal_generation_paused
            )
            self._tick_step_orders(bar, step_bars)
            out.suppressed_signals.extend(signal for signal, _ in withheld)
            out.suppression_reasons.extend(reason for _, reason in withheld)
            signals = self._signals_past_loss_stop(
                signals + self._leaver_exits(step_cut, signal_generation_paused), out
            )
            out.prior_order_ids = self._open_order_ids_before_signals()
            self._route_step_signals(signals, step_cut, closed_instruments, out)

        # Perp funding for settlements in (previous step close, this step close],
        # against the position held over that interval (this step's fills happen
        # at the bar open), before this step's equity is recorded.
        self._charge_perp_funding(step_cut, step_bars)
        sent_bars = self._run_sending_pass(bar, step_bars, signals, out, newest=newest)
        if not is_warmup:
            self._record_declined_closes(sent_bars, out.declined_closes)

        self._finalize_step_bookkeeping(bar, step_cut, is_warmup, step_contribution, out)

    def _finalize_step_bookkeeping(
        self,
        bar: Bar,
        step_cut: datetime,
        is_warmup: bool,
        step_contribution: Decimal,
        out: _StepOutcome,
    ) -> None:
        # 4b. Re-mark at the bar close. Step 4 marked BEFORE this step's fills,
        # and ``apply_trade`` leaves a just-filled position at its fill price,
        # so without this the bar's recorded equity (timeline + periodic
        # snapshot) carried fill-price marks. A no-op for every position that
        # did not trade this step (same prices, same timestamp).
        self._tracker.mark_to_market(self._get_held_prices(), step_cut)
        self._save_loss_step()
        self._record_contribution_step_metrics(bar, is_warmup, step_contribution, out.fills)
        self._record_step_timeline(bar, is_warmup, out)

        self._log_step_signals(bar, out)

        self._record_step_snapshot(bar)

        # 10. Callbacks
        if self._on_bar:
            self._on_bar(bar)

    def _persist_strategy_state_after_step(self, signal_generation_paused: bool) -> None:
        if not signal_generation_paused and not self._config.evaluate_alpha_only:
            self.persist_strategy_state()

    def persist_strategy_state(self) -> None:
        """Persist mutated strategy runtime state to the attached state store, if any."""
        if self._state is None or self._strategy_state_tracker is None:
            return
        snapshot = self._strategy_state_tracker.export_if_changed()
        if snapshot is None:
            return
        self._state.save_strategy_state(snapshot)
        self._strategy_state_tracker.mark_persisted(snapshot)

    def restore_strategy_state(self, snapshot: JsonMapping) -> None:
        """Restore persisted strategy runtime state after an engine restart."""
        if self._strategy_state_tracker is None:
            self._strategy_state_tracker = StrategyStateTracker(self._strategy)
        self._strategy_state_tracker.restore(snapshot)

    def _init_contribution_state(self) -> None:
        """Initialize recurring monthly contribution tracking state."""
        self._last_contribution_month = None
        self._idle_cash_sum = Decimal("0")
        self._idle_cash_steps = 0
        self._max_idle_cash = Decimal("0")
        self._max_idle_cash_date = None
        self._tw_prev_equity = None
        self._tw_index = 1.0
        self._tw_peak = 1.0
        self._tw_max_dd = 0.0
        self._monthly_points = {}
        self._current_month_bought = False
        self._current_month_cash_peak = Decimal("0")

    def _maybe_apply_monthly_contribution(self, bar: Bar, is_warmup: bool) -> Decimal:
        """Credit ``monthly_contribution`` once on the first non-warmup bar of each month."""
        monthly = self._config.monthly_contribution
        if is_warmup or monthly is None:
            return Decimal("0")
        step_month = (bar.timestamp.year, bar.timestamp.month)
        if self._last_contribution_month == step_month:
            return Decimal("0")
        self._last_contribution_month = step_month
        self._current_month_bought = False
        self._current_month_cash_peak = Decimal("0")
        self._tracker.apply_contribution(monthly, bar.timestamp)
        return monthly

    def _record_contribution_step_metrics(
        self,
        bar: Bar,
        is_warmup: bool,
        step_contribution: Decimal,
        fills: List[Trade],
    ) -> None:
        """Track waiting cash, time-weighted drawdown (deposits excluded), and month-end points."""
        if is_warmup or self._config.monthly_contribution is None:
            return
        has_pending_buy = any(
            order.order_type is SignalOrderType.MARKET and order.quantity > 0
            for order in self._exchange.open_orders()
        )
        raw_idle_cash = Decimal("0") if has_pending_buy else max(self._tracker.cash, Decimal("0"))
        idle_cash = Decimal("0") if raw_idle_cash < MIN_MONTHLY_CONTRIBUTION_CASH else raw_idle_cash
        self._idle_cash_sum += idle_cash
        self._idle_cash_steps += 1
        bar_date = bar.timestamp.date()
        ym = (bar_date.year, bar_date.month)
        if idle_cash > self._max_idle_cash:
            self._max_idle_cash = idle_cash
            self._max_idle_cash_date = bar_date.isoformat()

        # Time-weighted drawdown on total account value, taking new deposits out:
        # idx *= V_t / (V_{t-1} + C_t).
        equity_now = float(self._tracker.equity)
        if self._tw_prev_equity is not None:
            denom = self._tw_prev_equity + float(step_contribution)
            if denom > 0.0:
                self._tw_index *= equity_now / denom
        if self._tw_index > self._tw_peak:
            self._tw_peak = self._tw_index
        if self._tw_peak > 0.0:
            dd = 1.0 - (self._tw_index / self._tw_peak)
            if dd > self._tw_max_dd:
                self._tw_max_dd = dd
        self._tw_prev_equity = equity_now

        if any(trade.quantity > 0 for trade in fills):
            self._current_month_bought = True
        if idle_cash > self._current_month_cash_peak:
            self._current_month_cash_peak = idle_cash
        buys_so_far = sum(1 for trade in self._trades if trade.quantity > 0)
        self._monthly_points[ym] = MonthlyContributionPoint(
            date=bar_date.isoformat(),
            year=bar_date.year,
            month=bar_date.month,
            put_in=self._tracker.total_contributed,
            value=self._tracker.equity,
            cash_waiting=idle_cash,
            cash_peak_before_buy=self._current_month_cash_peak,
            bought=self._current_month_bought,
            buys_cumulative=buys_so_far,
        )

    def _signal_bar_for(self, instrument_id: str, step_cut: datetime) -> Optional[Bar]:
        """Stored bar, or None for a followed market that never traded.

        Only an engine with a book-quote reader (paper realtime) tolerates the
        absence; a backtest, eval or live engine keeps ``_bar_as_of``'s loud raise.
        """
        if self._book_quote is None:
            return self._bar_as_of(instrument_id, step_cut)
        return self._latest_bar_or_none(instrument_id, step_cut)

    def _generate_step_signals(
        self, bar: Bar, step_cut: datetime, paused: bool
    ) -> Tuple[List[Signal], Optional[StrategyEvaluationDiagnostics]]:
        """The strategy's signals for this step (none while data sync pauses generation) and
        the diagnostics it attached to the evaluation."""
        # Pre-clear through the one unified accessor, before dispatch and outside
        # the contract split, so a value produced by a previous evaluation can
        # never leak into this one — for EITHER contract. StrategyBase subclasses
        # commonly omit super().__init__(), so the clear goes through the lazy
        # diagnostics API rather than an attribute reset.
        strategy_consume_evaluation_diagnostics(self._strategy)
        if paused:
            logger.debug(f"Signal generation blocked: data sync in progress (bar: {step_cut})")
            signals = []
            self._record_paused_evaluation(bar, self._config.primary_frequency)
            if self._on_strategy_evaluation_skipped:
                self._on_strategy_evaluation_skipped(
                    bar,
                    StrategyEvaluationSkipReason.DATA_SYNC_PAUSED.value,
                )
        elif isinstance(self._strategy, StrategyBase):
            context = self._build_market_context(step_cut)
            # A list: the check below must not use up a generator's signals.
            signals = list(self._strategy.generate_signals(context))
            _refuse_unenforced_fields(signals)
        else:
            data_context = self._build_data_context(step_cut)
            intents = self._strategy.target_intents(data_context, self._tracker.portfolio)
            self._strategy_field_coverage.record_evaluation(data_context.field_coverage_tally())
            signals = self._intents_to_signals(intents, step_cut)
        diagnostics: Optional[StrategyEvaluationDiagnostics] = (
            strategy_consume_evaluation_diagnostics(self._strategy)
        )
        return signals, diagnostics

    def _record_signal_history(self, bar: Bar, signals: List[Signal], is_warmup: bool) -> None:
        """Signal scores (forward-filled) and rebalance rankings, when the run records them."""
        # Collect signal scores every bar for IC evaluation (forward-fill between rebalances).
        # When generate_signals() returns non-empty results, update the cached dict.
        # Always emit the latest known scores so the parquet has one row per cadence bar.
        if not is_warmup and self._config.record_signal_history:
            if signals:
                score_dict: Dict[str, float] = {}
                for sig in signals:
                    if sig.order_type == SignalOrderType.TRAIL:
                        continue  # Skip trail stop params (not alpha signals)
                    score = sig.score if sig.score is not None else float(sig.value)
                    score_dict[sig.instrument_id] = score
                if score_dict:
                    self._last_signal_score_dict = score_dict
            member_scores = self._members_of(self._last_signal_score_dict)
            if member_scores:
                self._recorder.record_scores(
                    RecordedStreamKind.SIGNAL_SCORES,
                    ScoreRow.from_mapping(
                        self._bar_end_instant(bar, self._config.primary_frequency),
                        member_scores,
                    ),
                )

        # Optional: collect rebalance rankings for IC (e.g. CSM)
        # Only record when rankings change (i.e., at actual rebalance bars).
        # get_last_rebalance_rankings() persists between rebalances, so without
        # deduplication every bar gets recorded → 552K entries instead of ~269,
        # making IC computation take hours instead of seconds.
        if self._config.record_signal_history:
            rankings = self._members_of(self._strategy_rebalance_rankings() or {})
            # Deduplicate against SCALAR state, not against the accumulator's
            # tail: a write-through sink has no ``[-1]``.
            if rankings and rankings != self._last_rebalance_ranking:
                self._last_rebalance_ranking = dict(rankings)
                self._recorder.record_scores(
                    RecordedStreamKind.REBALANCE_RANKINGS,
                    ScoreRow.from_mapping(
                        self._bar_end_instant(bar, self._config.primary_frequency), rankings
                    ),
                )

    def _settle_step(
        self, bar: Bar, step_bars: List[Bar], step_cut: datetime, out: _StepOutcome
    ) -> set[str]:
        """Run protective exits, retirements, and pending fills."""
        before_fills = dict(self._tracker.portfolio.positions)
        decided_before = self._protective_exit.decided_exits()
        self.cancel_close_only_entries()
        closed_instruments = self._run_protective_exits(bar, step_bars, step_cut, out)
        if not self._adapter.is_simulated:
            out.fills.extend(self._retire_before_fills(step_cut))
        # An order sized for the flat book waits until the decided exit is complete.
        unfinished = decided_before & self._protective_exit.decided_exits()
        self._settle_step_orders(bar, step_bars, unfinished, out)
        self.cancel_close_only_entries()
        self._mark_fills_at_close(step_cut, out)
        if out.fills:
            self._compare_account_after_fill()
        # An order sized for the flat book, or an entry limit beyond a simulated stop, may have
        # opened a new position after the exit.
        reopened = {
            i
            for i in (closed_instruments if self._adapter.is_simulated else decided_before)
            if self._tracker.portfolio.has_position(i)
        }
        closed_instruments -= reopened
        closed_instruments |= self._run_loss_guard(step_bars, step_cut, out, before_fills)
        return closed_instruments

    def _settle_bar_close(self, step_cut: datetime, out: _StepOutcome) -> set[str]:
        """The protective work that needs the settings sent at this bar's close, then the pending
        orders an exit decided here invalidates."""
        decided_at_open = self._protective_exit.decided_exits()
        fills_before = len(out.fills)
        closed_instruments = self._close_protective_bars(step_cut, out)
        self._withdraw_unsellable_exits(frozenset(), step_cut, out)
        self._book_after_exits = None
        newly_decided = self._protective_exit.decided_exits() - out.decided_before
        for instrument_id in sorted(newly_decided):
            # What is still unfilled was sized for the position the decided exit will sell, and so
            # was a stop-limit that waits.
            exit_quantity = -self._tracker.get_position_quantity(instrument_id)
            self._cancel_orders_after_stop(instrument_id, exit_quantity)
            self._cancel_waiting_stop_limits(instrument_id, exit_quantity)
        if self._protective_exit.decided_exits() != decided_at_open:
            self._persist_pending_orders()
        self._mark_fills_at_close(step_cut, out)
        if len(out.fills) > fills_before:
            self._compare_account_after_fill()
        return closed_instruments

    def _mark_fills_at_close(self, step_cut: datetime, out: _StepOutcome) -> None:
        """A fill leaves its position at the fill price; this step's orders are sized from equity
        at the bar close."""
        sizes_at_close = (
            self._realtime_resolution_handling
            or self._config.order_sizing_mark is OrderSizingMark.BAR_CLOSE
        )
        if sizes_at_close and out.fills:
            self._tracker.mark_to_market(self._get_held_prices(), step_cut)

    def _settle_step_orders(
        self, bar: Bar, step_bars: List[Bar], waiting: frozenset[str], out: _StepOutcome
    ) -> None:
        """Expire, then fill every arriving instrument's orders except those of ``waiting``; book
        the fills and arm the protective exit of each new entry."""
        step_cut = self._bar_end_instant(bar, self._config.primary_frequency)
        # What the open or the way to the engine's stop filled left the queue in the turns before
        # (protective_exit_steps.py); this is the last pass of the bar.
        #
        # Next-bar fills, no look-ahead: every pass runs before the orders of this bar are queued,
        # and the queue refuses a bar that does not end after the bar that created the order. (In
        # a simulated run this is the only site that dispatches fills for pending orders; live only
        # reads back here what is already at the venue and ``_run_sending_pass`` sends.)
        # Multi-instrument batches (process_step): each instrument's
        # pending orders are only filled against that instrument's own
        # bar (PendingOrderQueue.try_fill_all already scopes internally
        # by bar.instrument_id, see pending_order_queue.py), so calling
        # once per bar in the batch is safe and matches the single-bar
        # call below exactly when there is no batch.
        # time-bounded orders lapse on the step clock, for any
        # instrument's bar, before this step can fill them.
        due = [e.order for e in self._exchange.expire_due(step_cut)]
        released_on_fill: List[PendingOrder] = list(due)
        self._cancel_orphaned_flat_stops_after_expiry(due)
        if self._exchange.has_any_orders():
            for settle_bar in self._exchange.opening_buys_last(step_bars, self._tracker.portfolio):
                if settle_bar.instrument_id in self._basis_mismatched_instruments:
                    continue
                settle_bar_end = self._bar_end_instant(settle_bar, self._config.primary_frequency)
                if settle_bar.instrument_id in waiting:
                    self._exchange.judge_waiting(settle_bar, settle_bar_end)
                    continue
                self._exchange.set_close_only(
                    self._is_instrument_close_only(settle_bar.instrument_id)
                )
                try:
                    bar_events = self._exchange.on_bar(
                        settle_bar,
                        settle_bar_end,
                        reference_bar=self._prior_sealed_bar(
                            settle_bar.instrument_id, settle_bar_end
                        ),
                    )
                finally:
                    self._exchange.set_close_only(self._loss_state.close_only)
                out.declined_closes.update(self._exchange.last_declined_closes)
                released_on_fill.extend(
                    self._book_step_events(bar_events, settle_bar, step_cut, out)
                )
        if self._a_share_policy is not None:
            # After this step's fills: the next step's fill bar is limit-locked against it.
            for settle_bar in step_bars:
                self._a_share_prev_close[settle_bar.instrument_id] = Decimal(str(settle_bar.close))
        self._persist_pending_orders()
        # Confirm venue release for every sibling STOP the fill loop
        # auto-released this bar — closes the two previously-
        # silent no-venue-cancel drops in try_fill_all's flatten-guard
        # branches; see _cancel_expired_orders's docstring.
        self._cancel_expired_orders(released_on_fill)
        self._exchange.confirm_fills_saved()
        out.fills.extend(self._settle_held_orders(bar, step_bars, step_cut))
        self._retry_open_exits(bar, step_bars, step_cut, out, set())
        arrived = {b.instrument_id for b in step_bars}
        self._report_stop_declines(arrived)
        out.stop_reported_on_step.update(arrived & self._stop_orders_not_submitted.keys())

    def _book_step_events(
        self,
        bar_events: List[ExchangeEvent],
        settle_bar: Bar,
        step_cut: datetime,
        out: _StepOutcome,
    ) -> List[PendingOrder]:
        """Audit, hold, persist, and book fills from ``bar_events``; return released orders."""
        in_bar_fills: List[Trade] = []
        after_close_fills: List[Trade] = []
        released: List[PendingOrder] = []
        same_close_bar = not self._adapter.is_simulated and not sends_after_decision(self._adapter)
        for event in bar_events:
            if event.trade is None:
                released.append(event.order)
                continue
            self._audit_simulated_fill(
                event.trade,
                settle_bar,
                created_bar_timestamp=event.order.created_bar_timestamp,
            )
            if same_close_bar or (
                not self._adapter.is_simulated and event.order.order_type is SignalOrderType.MARKET
            ):
                after_close_fills.append(event.trade)
            else:
                in_bar_fills.append(event.trade)
        bar_fills = in_bar_fills + after_close_fills
        if bar_fills:
            self._hold_fills(bar_fills)
            self._persist_pending_orders()
            if in_bar_fills:
                self._book_fills(in_bar_fills, settle_bar, step_cut)
            if after_close_fills:
                self._book_fills(after_close_fills, settle_bar, step_cut, turn="after_close")
            if self._adapter.is_simulated:
                for event in bar_events:
                    if event.trade is not None:
                        self._emit_simulated_fill_telemetry(event.order_id, event.trade)
            self._record_stop_events(bar_events, out)
            out.fills.extend(bar_fills)
        return released

    def _report_stop_declines(self, arrived: Set[str]) -> None:
        """Publish why a live stop order did not protect a position that is still open.

        A report stands until the position closes, the exit it is about ends, or a finished bar
        finds a stop waiting for its price. It counts each bar once, also when a quote already
        reported it. ``arrived`` holds the instruments with a finished bar, none after a quote."""
        declines = self._exchange.take_stop_declines()
        previous = self._stop_orders_not_submitted
        reasons = {i: report.decline_reason for i, report in previous.items()} | declines
        reports: Dict[str, ProtectiveExitNotSubmitted] = {}
        for instrument_id, reason in reasons.items():
            if self._tracker.get_position_quantity(instrument_id) == 0:
                continue
            last = previous.get(instrument_id)
            declined = instrument_id in declines
            open_exit = self._exchange.open_exits.get(instrument_id)
            if open_exit is None and not declined and last is not None and last.refused_since:
                continue
            due = instrument_id in arrived or declined
            if last is not None and (instrument_id in self._stop_reports_counted or not due):
                report = replace(last, decline_reason=reason)
            elif declined or open_exit is not None or not self._has_waiting_stop(instrument_id):
                report = self._protective_exit_not_submitted(instrument_id, reason, last)
            else:
                continue
            reports[instrument_id] = replace(
                report, refused_since=None if open_exit is None else open_exit.since
            )
        self._stop_orders_not_submitted = reports
        self._stop_reports_counted = (self._stop_reports_counted | declines.keys()) - arrived

    def _has_waiting_stop(self, instrument_id: str) -> bool:
        return any(
            order.order_type is SignalOrderType.STOP and order.triggered_at is None
            for order in self._exchange.orders_for_instrument(instrument_id)
        )

    def _record_declined_closes(
        self, step_bars: List[Bar], declined_closes: Mapping[str, OrderDeclineReason]
    ) -> None:
        """Track consecutive bars on which a closing order could not be submitted to the venue."""
        non_blocked = frozenset(
            {
                OrderDeclineReason.BELOW_VENUE_MINIMUM,
                OrderDeclineReason.CONFIRM_PROPOSAL_CLOSED,
                OrderDeclineReason.CONFIRM_ENGINE_CANNOT_SEND,
                OrderDeclineReason.BAR_VOLUME_TAKEN,
            }
        )
        arrived = {b.instrument_id for b in step_bars}
        updated: Dict[str, ProtectiveExitNotSubmitted] = {
            instrument_id: blocked
            for instrument_id, blocked in self._closing_orders_not_submitted.items()
            if instrument_id not in arrived
            and self._tracker.get_position_quantity(instrument_id) != 0
        }
        for instrument_id, reason in declined_closes.items():
            if reason in non_blocked:
                continue
            position_qty = self._tracker.get_position_quantity(instrument_id)
            if position_qty == 0:
                continue
            previous = self._closing_orders_not_submitted.get(instrument_id)
            blocked = ProtectiveExitNotSubmitted(
                instrument_id=instrument_id,
                position_quantity=position_qty,
                decline_reason=reason,
                consecutive_bars=1 if previous is None else previous.consecutive_bars + 1,
            )
            if (
                blocked.consecutive_bars == 1
                or blocked.consecutive_bars % PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS == 0
            ):
                logger.error("protective_exit_not_submitted", extra=blocked.to_record())
            updated[instrument_id] = blocked
        self._closing_orders_not_submitted = updated

    def _open_order_ids_before_signals(self) -> Optional[frozenset[str]]:
        if not sends_after_decision(self._adapter):
            return None
        return frozenset(o.order_id for o in self._exchange.open_orders())

    def _route_decision_step_orders(
        self,
        bar: Bar,
        step_bars: List[Bar],
        step_cut: datetime,
        out: _StepOutcome,
    ) -> None:
        """Send unsent live orders on this decision step (kept as an internal test hook)."""
        if not routes_on_decision_step(self._adapter):
            return
        sent_bars = self._run_sending_pass(bar, step_bars, [], out, newest=True)
        self._record_declined_closes(sent_bars, out.declined_closes)

    def _settle_held_orders(
        self, bar: Bar, step_bars: List[Bar], step_cut: datetime
    ) -> List[Trade]:
        """Book what held venue orders turned out to have filled."""
        version = self._exchange.orders_version
        fills = self._exchange.settle_held()
        self._book_late_fills(fills, bar, step_cut, step_bars=step_bars)
        pre_raise_version = self._exchange.orders_version
        extra = self._raise_triggered_stops(fills, step_cut=step_cut, step_bars=step_bars)
        if extra:
            fills.extend(extra)
            self._persist_pending_orders()
        elif self._exchange.orders_version != pre_raise_version or (
            not fills and self._exchange.orders_version != version
        ):
            self._persist_pending_orders()
        self._exchange.confirm_fills_saved()
        return fills

    def _raise_triggered_stops(
        self,
        fills: List[Trade],
        *,
        step_cut: Optional[datetime] = None,
        step_bars: Optional[List[Bar]] = None,
    ) -> List[Trade]:
        """Raise live triggered stops after limit fills increase held positions."""
        if self._adapter.is_simulated or not fills:
            return []
        bars = {b.instrument_id: b for b in step_bars} if step_bars is not None else {}
        by_instrument: Dict[str, Trade] = {}
        for trade in fills:
            if trade.quantity != 0:
                by_instrument[trade.instrument_id] = trade
        if not by_instrument:
            return []

        def bar_for(instrument_id: str) -> Optional[Bar]:
            bar = bars.get(instrument_id)
            if bar is not None:
                return bar
            trade = by_instrument[instrument_id]
            ts = step_cut or trade.timestamp
            return self._latest_bar_or_none(instrument_id, ts) or quote_bar(
                instrument_id, ts, trade.price
            )

        extra = self._exchange.offer_triggered_stops(
            set(by_instrument), bar_for, step_cut or fills[-1].timestamp
        )
        if extra:
            with self._withdrawing_outdated_orders(extra):
                for trade in extra:
                    self._record_trade(trade)
        return extra

    def _book_late_fills(
        self,
        fills: List[Trade],
        bar: Bar,
        step_cut: datetime,
        *,
        step_bars: Optional[List[Bar]] = None,
    ) -> None:
        with self._withdrawing_outdated_orders(fills):
            self._book_fills(fills, bar, step_cut, step_bars=step_bars)

    @contextmanager
    def _withdrawing_outdated_orders(self, fills: List[Trade]) -> Iterator[None]:
        """Around the booking of fills that come outside their order's turn. A pending MARKET order
        on a filled instrument was sized before that fill, so it is retracted (the strategy
        re-emits its target). While a position is left, one that closes all of it stays, and so does
        the rest of a part-filled close (``is_rest_due``)."""
        if not fills:
            yield
            return
        self._hold_fills(fills)
        self._persist_pending_orders()
        filled = sorted({trade.instrument_id for trade in fills})
        held = {name: self._tracker.get_position_quantity(name) for name in filled}
        yield
        self._persist_pending_orders()
        self._exchange.confirm_fills_saved()

        def was_sized_before(order: PendingOrder) -> bool:
            name, before = order.instrument_id, held[order.instrument_id]
            now = self._tracker.get_position_quantity(name)
            if now == 0:
                return True
            if order.reduce_only and order.quantity == -now:
                return False
            own = [trade for trade in fills if trade.instrument_id == name]
            return order.quantity != -before and not self._exchange.is_rest_due(order, own, before)

        for instrument_id in filled:
            with suppress(OrderCancelHeldError):
                self._cancel_pending_orders_for_instrument(
                    instrument_id,
                    order_type=SignalOrderType.MARKET,
                    order_filter=was_sized_before,
                )
        self._persist_pending_orders()

    def _audit_simulated_fill(
        self,
        trade: Trade,
        bar: Bar,
        *,
        created_bar_timestamp: Optional[datetime] = None,
        allow_same_bar: bool = False,
    ) -> None:
        """Record one simulated fill against its executing ``bar`` for integrity auditing."""
        if not self._adapter.is_simulated:
            return
        self._fill_integrity_auditor.record_fill(
            trade,
            bar,
            created_bar_timestamp=created_bar_timestamp,
            max_participation_rate=max_participation_rate_for(self._adapter, trade.instrument_id),
            allow_same_bar=allow_same_bar,
        )

    def _is_warmup(self, step_cut: datetime) -> bool:
        start = self._config.start_trading_date
        return start is not None and step_cut < start

    def _run_sending_pass(
        self,
        bar: Bar,
        step_bars: List[Bar],
        signals: List[Signal],
        out: _StepOutcome,
        *,
        newest: bool,
    ) -> List[Bar]:
        """Send what the strategy has decided to a real venue: market orders, then limits. Each
        waits for a bar of its own instrument (or the latest stored bar when decision-step routing
        allows it). An order that ends before the next bar does is done: this step has read it back,
        and a simulated run could not fill it any more."""
        step_cut = self._bar_end_instant(bar, self._config.primary_frequency)
        if not newest or self._is_warmup(step_cut) or not sends_after_decision(self._adapter):
            return step_bars
        next_close = step_cut + FREQUENCY_DELTAS[Frequency(self._config.primary_frequency)]
        self._release_lapsed(self._exchange.expire_due(next_close))
        own_bars = {b.instrument_id: b for b in step_bars}
        attempted_bars = list(step_bars)
        attempted_instruments = set(own_bars)
        use_stored_bars = routes_on_decision_step(self._adapter)
        decided = {s.instrument_id for s in signals if s.order_type is SignalOrderType.MARKET}
        for order_type in (SignalOrderType.MARKET, SignalOrderType.LIMIT):
            sent = False
            candidates: List[tuple[PendingOrder, Bar]] = []
            for order in self._exchange.unsent_orders(order_type):
                own_bar = own_bars.get(order.instrument_id)
                if (
                    own_bar is None
                    and use_stored_bars
                    and order.instrument_id not in self._basis_mismatched_instruments
                ):
                    own_bar = self._latest_bar_or_none(order.instrument_id, step_cut)
                if (
                    own_bar is None
                    or order.instrument_id in self._basis_mismatched_instruments
                    or self._must_wait(order)
                ):
                    continue
                candidates.append((order, own_bar))
            bars_by_inst: Dict[str, Bar] = {}
            for _order, own_bar in candidates:
                bars_by_inst.setdefault(own_bar.instrument_id, own_bar)
            ordered_bars = self._exchange.opening_buys_last(
                list(bars_by_inst.values()), self._tracker.portfolio
            )
            rank = {ordered.instrument_id: idx for idx, ordered in enumerate(ordered_bars)}
            candidates.sort(key=lambda pair: rank.get(pair[0].instrument_id, len(rank)))
            for order, own_bar in candidates:
                if order.instrument_id not in attempted_instruments:
                    attempted_bars.append(own_bar)
                    attempted_instruments.add(order.instrument_id)
                if (
                    order_type is SignalOrderType.MARKET
                    and order.instrument_id in decided
                    and (out.prior_order_ids is None or order.order_id in out.prior_order_ids)
                    and order.created_bar_timestamp < step_cut
                    and order.signal.reason != SUB_MINIMUM_TOP_UP_REASON
                ):
                    # The strategy decided again and wants no trade: this target is outdated.
                    self._exchange.cancel(CancelOrder(order.order_id))
                    self._persist_pending_orders()
                    self._exchange.confirm_fills_saved()
                    continue
                events = self._exchange.send(order, own_bar, step_cut)
                out.declined_closes.update(self._exchange.last_declined_closes)
                fills = [e.trade for e in events if e.trade is not None]
                self._book_fills(fills, bar, step_cut, step_bars=step_bars, turn="after_close")
                self._release_lapsed([e for e in events if e.trade is None])
                self._exchange.confirm_fills_saved()
                out.fills.extend(fills)
                sent = True
            if sent and order_type is SignalOrderType.MARKET:
                # What the limits had filled that a market close ended first.
                out.fills.extend(self._settle_held_orders(bar, step_bars, step_cut))
                self._retry_open_exits(bar, step_bars, step_cut, out, set())
        if use_stored_bars:
            attempted_instruments.update(
                self._retry_stored_open_exits(bar, step_bars, step_cut, out)
            )
        self._stop_reports_counted |= out.stop_reported_on_step & attempted_instruments
        self._report_stop_declines(attempted_instruments)
        return attempted_bars

    def _retry_stored_open_exits(
        self,
        bar: Bar,
        step_bars: List[Bar],
        step_cut: datetime,
        out: _StepOutcome,
    ) -> Set[str]:
        """Retry open exits whose instruments are absent from ``step_bars`` using stored bars."""
        seen = {b.instrument_id for b in step_bars}
        retried: Set[str] = set()
        for instrument_id in list(self._tracker.portfolio.positions):
            if (
                instrument_id in seen
                or instrument_id in self._basis_mismatched_instruments
                or instrument_id not in self._exchange.open_exits
            ):
                continue
            stored = self._latest_bar_or_none(instrument_id, step_cut)
            if stored is None or self._is_off_session_equity(instrument_id, stored):
                continue
            fills = self._exchange.retry_exit(stored, step_cut)
            self._book_late_fills(fills, bar, step_cut, step_bars=step_bars)
            self._exchange.confirm_fills_saved()
            out.fills.extend(fills)
            retried.add(instrument_id)
        return retried

    def _release_lapsed(self, events: List[ExchangeEvent]) -> None:
        self._persist_pending_orders()
        self._cancel_expired_orders([e.order for e in events])
        self._exchange.confirm_fills_saved()

    def _must_wait(self, order: PendingOrder) -> bool:
        """While the data is out of sync only a close goes out."""
        held = self._tracker.get_position_quantity(order.instrument_id)
        closes = held * order.quantity < 0 and abs(order.quantity) <= abs(held)
        return self._signal_generation_paused and not closes

    def _is_new_entry_fill(self, trade: Trade) -> bool:
        """Whether ``trade`` opens (or simulated-flips into) a position."""
        prev_pos = self._tracker.portfolio.get_position(trade.instrument_id)
        turns = (
            self._adapter.is_simulated
            and prev_pos is not None
            and prev_pos.quantity * (prev_pos.quantity + trade.quantity) < 0
        )
        return prev_pos is None or prev_pos.is_flat or turns

    def _arm_protective_exits(
        self,
        entry_fills: List[Trade],
        step_cut: Optional[datetime],
        *,
        bars_by_instrument: Optional[Mapping[str, Bar]] = None,
        at_open: bool = False,
        after_close: bool = False,
    ) -> None:
        """Initialize trailing-exit state for new entry fills."""
        if not self._protective_exit_participating or not entry_fills:
            return
        entered = False
        bars = bars_by_instrument or {}
        for trade in entry_fills:
            pos = self._tracker.portfolio.get_position(trade.instrument_id)
            if pos and not pos.is_flat:
                side = 1 if pos.quantity > 0 else -1
                self._protective_exit.clear_recovered_state(trade.instrument_id)
                bar_ts = step_cut or trade.timestamp
                high: Optional[Decimal] = None
                low: Optional[Decimal] = None
                use_bar_extremes = not after_close and (
                    trade.fill_type != SignalOrderType.LIMIT.value or at_open
                )
                if use_bar_extremes:
                    entry_step_bar = bars.get(trade.instrument_id) or self._bar_as_of(
                        trade.instrument_id, bar_ts
                    )
                    high = Decimal(str(entry_step_bar.high))
                    low = Decimal(str(entry_step_bar.low))
                self._protective_exit.on_entry(
                    instrument_id=trade.instrument_id,
                    entry_price=pos.entry_price,
                    side=side,
                    entry_bar=EntryBar(
                        bar_index=self._bars_processed - 1,
                        timestamp=bar_ts,
                        high=high,
                        low=low,
                        close=self._close_after_entry(trade.instrument_id, bar_ts),
                    ),
                )
                entered = True
        if entered:
            self._persist_protective_exits()

    def _book_fills(
        self,
        fills: List[Trade],
        bar: Bar,
        step_cut: datetime,
        *,
        step_bars: Optional[List[Bar]] = None,
        turn: Literal["in_bar", "at_open", "after_close"] = "in_bar",
    ) -> None:
        """Record a step's fills on ``bar`` and arm the protective exit of each new entry.
        ``turn == 'after_close'``: they came after the bar, so its high and low say nothing about
        the new position."""
        entry_fills: List[Trade] = []
        for trade in fills:
            if self._is_new_entry_fill(trade):
                entry_fills.append(trade)

            # A pending-order fill that closes (or flips) the
            # position retires/re-arms protective state inside
            # ``_record_trade``, derived from the post-trade position; a
            # manual re-read here would cover only one of two closing paths, which is the leak
            # this derivation fixes.
            self._record_trade(trade)

        bars_by_instrument = (
            {step_bar.instrument_id: step_bar for step_bar in step_bars}
            if step_bars is not None
            else {bar.instrument_id: bar}
        )
        self._arm_protective_exits(
            entry_fills,
            step_cut,
            bars_by_instrument=bars_by_instrument,
            at_open=(turn == "at_open"),
            after_close=(turn == "after_close"),
        )

    def _tick_step_orders(self, bar: Bar, step_bars: List[Bar]) -> None:
        """Advance order lifetimes on every arriving instrument and cancel what lapsed."""
        # Expire stale pending orders (increment TTL counters).
        # Pass instrument_id so multi-instrument strategies don't
        # prematurely age orders for other instruments when multiple
        # instruments share the same bar timestamp.
        # A TTL-expired order is already gone from the queue when
        # tick() returns it, so the venue must be notified here rather
        # than at the replace-path cancel check below (see
        # fill_semantics.md). The failure SHAPE matches
        # _cancel_pending_orders_for_instrument (log + raise on an
        # unconfirmed cancel_order) but NOT its ordering guarantee: that
        # method calls the adapter via find_for_cancel BEFORE mutating
        # the local queue, so on failure local state is untouched. Here
        # the local queue has ALREADY dropped the order by the time
        # cancel_order is called, so an unconfirmed cancel means local
        # state and the venue have already diverged — see
        # _cancel_expired_orders's docstring and fill_semantics.md.
        # Every parked HELD cancel is retried here, once a bar.
        expired_orders: List[PendingOrder] = list(self._cancel_held_orders.values())
        if self._exchange.has_any_orders():
            for settle_bar in step_bars:
                expired_orders.extend(
                    e.order
                    for e in self._exchange.tick(
                        settle_bar.instrument_id,
                        self._bar_end_instant(settle_bar, self._config.primary_frequency),
                    )
                )
        self._persist_pending_orders()
        self._cancel_expired_orders(expired_orders)
        self._cancel_orphaned_flat_stops_after_expiry(expired_orders)
        self._exchange.confirm_fills_saved()
        # After the TTL tick, so a follow-up exit queued here is
        # not aged out on the bar that created it.
        self._reconcile_sub_minimum_state(
            self._bar_end_instant(bar, self._config.primary_frequency)
        )

    def _process_signal(
        self,
        signal: Signal,
        current_bar: Bar,
    ) -> None:
        """
        Process a signal, discarding the reason.

        Delegates to _process_signal_with_reason and ignores the return value.
        """
        self._process_signal_with_reason(signal, current_bar)

    def _sync_protective_exit_state(self, trade: Trade, pre_trade_pos: Optional[Position]) -> None:
        """Derive protective-exit lifecycle from the post-trade position.

        Invariant, enforced only here: exit state exists iff the position is non-flat and
        ``state.position_side`` matches its sign. ``_record_trade`` is the single choke point of
        every non-startup position mutation (protective fill, pending fill, redemption sweep,
        end-of-run sweep, external intent reconciliation).

        - Flat: retire (``on_exit`` is idempotent). A partial protective fill stays non-flat, so the
          residual keeps its stop.
        - Sign flip in one fill: retire and re-arm for the new side, anchored at the fill price (no
          bar extremes here); otherwise the dead side's stop would guard the new position.
        """
        instrument_id = trade.instrument_id
        position = self._tracker.portfolio.get_position(instrument_id)
        if position is None or position.is_flat:
            if self._protective_exit.has_state(instrument_id):
                self._protective_exit.on_exit(instrument_id)
                self._persist_protective_exits()
            return

        state = self._protective_exit.get_state(instrument_id)
        position_side = 1 if position.quantity > 0 else -1
        if state is not None and state.position_side == position_side:
            return

        if state is None:
            # No state to transition. Distinguish the two ways this happens,
            # because one is routine and one is an invariant violation:
            #
            # * ``pre_trade_pos`` flat -> this is a fresh ENTRY. Arming is the
            #   entry-fill handler's job (it has the bar, so it can seed
            #   highest/lowest from the bar extremes per RALPH_ITER_47), and it
            #   runs later in the same step. Routine; say nothing. A warning
            #   here would fire on every single entry fill.
            # * ``pre_trade_pos`` non-flat with the OPPOSITE sign -> a flip
            #   whose pre-flip side had no state, so the invariant was already
            #   broken before this trade. Warn, matching
            #   ``evict_retired_instrument``'s philosophy: an invariant
            #   violation is surfaced, never silently absorbed. The known way
            #   to reach this is a position restored by startup seeding, which
            #   never arms a stop.
            #
            # Deliberately does NOT arm here: a position that had no protective
            # stop before this fill must not acquire one the strategy never
            # asked for. The gap is reported, not papered over.
            #
            # Gated on participation. For a strategy that cannot emit
            # TRAIL, absent state is the designed condition, not a broken
            # invariant, so this would fire on every sign flip and describe
            # nothing.
            if (
                self._protective_exit_participating
                and pre_trade_pos is not None
                and not pre_trade_pos.is_flat
            ):
                pre_trade_side = 1 if pre_trade_pos.quantity > 0 else -1
                if pre_trade_side != position_side:
                    logger.warning(
                        "protective_exit_state_absent_at_flip",
                        extra={
                            "instrument_id": instrument_id,
                            "pre_trade_side": pre_trade_side,
                            "post_trade_side": position_side,
                            "timestamp": trade.timestamp.isoformat(),
                        },
                    )
            return

        # Sign flip: the state above describes a side that no longer exists.
        # Retirement is unconditional — leaked state is what it exists to
        # prevent, and that must not become a function of the strategy type.
        # The TRAIL capability gates only the RE-ARM: a strategy that cannot emit TRAIL must
        # not acquire state whose params can never arrive.
        self._protective_exit.on_exit(instrument_id)
        if self._protective_exit_participating:
            if self._bars_processed > 0:
                self._protective_exit.clear_recovered_state(instrument_id)
            self._protective_exit.on_entry(
                instrument_id=instrument_id,
                entry_price=position.entry_price,
                side=position_side,
                entry_bar=EntryBar(
                    bar_index=self._bars_processed - 1,
                    timestamp=trade.timestamp,
                    close=self._close_after_entry(instrument_id, trade.timestamp),
                ),
            )
        if self._bars_processed > 0 or not self._protective_exit.has_recovered_state(instrument_id):
            self._persist_protective_exits()

    def _close_after_entry(self, instrument_id: str, as_of: datetime) -> Optional[Decimal]:
        """The close of the bar an entry filled in. None on a real venue: there the last bar
        closed before the order was sent."""
        bar = self._latest_bar_or_none(instrument_id, as_of)
        if bar is None or not self._adapter.is_simulated:
            return None
        return Decimal(str(bar.close))

    def _protectively_guarded_instruments(self) -> List[str]:
        """Instruments the protective-exit loop may evaluate this step: active exit state
        INTERSECTED with a currently non-flat position.

        ``_bar_as_of`` raises for pruned history, and only held instruments are guaranteed bars
        (retired contracts are pruned once flat), so the evaluator's own set is not trusted.
        ``evaluate`` would return None for flat anyway. A residual entry is skipped silently;
        ``evict_retired_instrument`` reports that leak.
        """
        portfolio = self._tracker.portfolio
        guarded: List[str] = []
        for instrument_id in self._protective_exit.active_instruments:
            position = portfolio.get_position(instrument_id)
            if position is None or position.is_flat:
                continue
            guarded.append(instrument_id)
        return guarded

    def _apply_run_spec(self, spec: RunSpec) -> None:
        """Install the run's inputs known before the engine existed (see ``RunSpec``).

        A crypto-only run declares no contract specs, which keeps
        ``MarketContext.active_instruments`` identical to ``MarketContext.instruments``.
        """

        self.replace_contract_specs(spec.contract_specs)
        # Per-game NBA moneyline identities. Deliberately NOT in ``_contract_specs``: that
        # registry drives fee treatment, which a game must not inherit. They feed the universe
        # expiry filter for ``active()`` only and settlement via ``_settlement_decision``.
        self._nba_game_specs = dict(spec.nba_game_specs)
        # The definitions of the run's declared external fields (the strategy's
        # ``required_fields``); empty registers none (bars-only). Consumed once, lazily, when
        # the engine-owned FieldStore is built.
        self._effective_fields = spec.effective_fields
        self._inline_live_field_names = spec.inline_live_field_names
        # The instruments the declared fields are verified for while the engine runs.
        self._field_health_instruments = tuple(
            sorted({canonicalize_source_id_if_needed(i) for i in spec.field_health_instruments})
        )
        self._field_health_instruments_by_field = MappingProxyType(
            {
                name: tuple(sorted({canonicalize_source_id_if_needed(i) for i in scoped}))
                for name, scoped in spec.field_health_instruments_by_field.items()
            }
        )
        # Backtest-only: fills the freshly built store with the run's declared gamestate series
        # once, when the store is first built. The seed reads only staged files, never engine
        # state. Stateful checkpoints are unsupported for such a run: ``export_checkpoint_state``
        # refuses a pipeline strategy, and any run with a built store.
        self._field_store_seed = spec.field_store_seed
        # Data-only instruments excluded from ``active_instruments``: the SAME list that feeds
        # the eval path's ``score_instruments``, so the data and score universes cannot drift.
        self._reference_instrument_ids = spec.reference_instrument_ids
        # Backtest-only subset of ``_reference_instrument_ids`` declared with ``hedge=true``:
        # still excluded from ``active_instruments``, IC and beta panels, but exempt from
        # ``EngineIndexMembers._outside_index`` so explicit index-hedge orders are not withheld.
        self._hedge_instrument_ids = spec.hedge_instrument_ids
        # The durable venue-resolution reader, the SOLE settlement authority for expired
        # prediction contracts and not gated on reference instruments. ``None`` only for
        # engines that never register a direction contract; an expiring one then raises
        # (``DirectionSettlementUnavailableError``). A reader over injected storage, so it is
        # absent from the checkpoint: a resumed child is re-wired by its executor.
        self._venue_resolution_store = spec.venue_resolution_store
        # The exclusive endpoint of an independent child window, kept apart from ``_end_time``
        # (a daily replay can finish at 23:59 while its logical endpoint is 00:00). Only an
        # independent child sets it, so legacy, stateful, paper and live finalization are
        # unchanged.
        self._independent_batch_settlement_end = spec.independent_batch_settlement_end

    def replace_contract_specs(self, specs: Mapping[str, PredictionContractSpec]) -> None:
        """Replace the prediction-contract specs visible to MarketContext.

        A rollover publishes its full spec set through this, so a pruned retired contract
        leaves the engine. The mapping is shallow-copied so later mutation of the caller's
        mapping does not affect the engine.
        """
        with self._contract_specs_lock:
            self._contract_specs = dict(specs)
            self._life_extended_ids = _life_extended_ids(self._contract_specs)
            # A rolling-universe rollover replaces the specs,
            # so drop the resolve-once universe snapshot under the same lock
            # as the write above — otherwise a concurrent _resolve_universe_once
            # rebuild (RollingContractCoordinator invalidates from its own
            # background rollover thread, not the tick thread) could finish
            # and overwrite this reset with a stale pre-rollover snapshot.
            # The next DataContext build re-resolves against the new specs.
            self._resolved_universe_specs = None
            # Same invalidation boundary
            # for the memoized ContractTerms projection.
            self._resolved_universe_contract_terms = None
            # Same invalidation boundary for the memoized InstrumentMeta projection.
            self._resolved_universe_spec_metas = None

    def refresh_contract_specs(self, fresh: Dict[str, PredictionContractSpec]) -> None:
        """Add or replace specs a running engine discovered mid-run, keeping every other spec.

        The merge and the replacement happen under one lock hold, so a concurrent rollover
        cannot slip a write between reading the current specs and replacing them.
        """
        with self._contract_specs_lock:
            self.replace_contract_specs({**self._contract_specs, **fresh})

    def contract_specs_snapshot(self) -> Dict[str, PredictionContractSpec]:
        """Return one lock-consistent immutable-by-convention spec snapshot."""
        with self._contract_specs_lock:
            return dict(self._contract_specs)

    def evict_instrument_bar_history(self, instrument_id: str) -> None:
        """Drop ``instrument_id``'s bar-history/timestamp-index residency.

        Backtest-side eviction primitive used by ``UnifiedBacktestEngine``'s retired-instrument
        sweep (``UnifiedRealtimeEngine.evict_retired_instrument`` keeps its own inline pops).
        Intentionally does not touch ``_current_books`` (``_evict_settled_instruments`` handles it).
        Bumps ``_instrument_universe_version`` so ``_cached_full_instruments()`` never returns a
        stale, pre-eviction list.

        Bar eviction is a data-retention concern; protective-exit lifecycle is derived from the
        position at ``_record_trade``. Retiring state here would give this layer a second, weaker
        source of truth about position liveness, and would silently absorb a leak from any future
        closing path that forgets the hook — trading a loud, findable failure for an invisible one.
        """
        self._historical_bars.pop(instrument_id, None)
        self._bar_timestamps.pop(instrument_id, None)
        self._instrument_universe_version += 1
        self._bar_store_version += 1

    def bump_instrument_universe_version(self) -> None:
        """Invalidate ``_cached_full_instruments()`` after an external direct mutation.

        For callers that mutate ``_historical_bars``/``_bar_timestamps``/
        ``_current_books`` directly instead of through a ``TradingEngine``
        method — ``UnifiedBacktestEngine._evict_settled_instruments`` (which
        also evicts ``_current_books``, a concern ``evict_instrument_bar_history``
        intentionally does not handle) and ``UnifiedRealtimeEngine.evict_retired_instrument``
        (which keeps its own inline pops rather than calling
        ``evict_instrument_bar_history``, per that method's own docstring).
        Not on the hot per-bar path, so an unconditional bump here is cheap.
        """
        self._instrument_universe_version += 1
        self._bar_store_version += 1

    # and the book-quote reader close over the built engine, so each is installed once after
    # construction by the runner or executor. Every other run input arrives in ``RunSpec``.

    def set_basket_client(self, client: "BasketClient") -> None:
        """Set the shared ``BasketClient`` visible to every ``MarketContext``.

        Called by the mode-specific hydration block (backtest_executor.py /
        paper_runner.py / live_runner.py) BEFORE the run starts, only when the
        strategy declares basket need (``strategy.declared_basket_etfs()`` is
        non-empty). Strategies that never declare basket need leave this
        unset — ``MarketContext.has_basket`` stays False and pays zero I/O.
        """
        self._basket_client = client

    def set_wallet_positions_reader(
        self, reader: Callable[[str, datetime], "WalletPositionsSnapshot | None"]
    ) -> None:
        """Install the reader behind ``ctx.get_wallet_positions``: the live producer's
        in a paper engine, the staged-fills reader in a backtest."""
        self._wallet_positions = reader

    def set_wallet_positions_activation(
        self,
        reader: Callable[[str, datetime, bool, frozenset[str]], "WalletPositionsBaseline | None"],
    ) -> None:
        """Install this run's positions activation behind the default ``ctx.get_wallet_positions``
        read. Without one the default read refuses."""
        self._wallet_positions_activation = reader

    def set_book_quote_reader(self, reader: Callable[[str], "BookQuote"]) -> None:
        """Install the reader behind ``ctx.get_book_quote``: a paper/live
        engine's current books. A backtest installs none and answers NO_QUOTE."""
        self._book_quote = reader

    def enable_realtime_resolution_handling(self) -> None:
        """Mark this a paper/live engine (see ``_settle_resolved_positions``, and the re-mark
        before sizing in ``_settle_step``)."""
        self._realtime_resolution_handling = True

    def ingest_catchup_history_bar(self, bar: Bar) -> None:
        """Store a late/catch-up historical bar already in the latest split-adjusted basis.

        Tracked until the next step for ``bar.instrument_id`` so an accompanying split on that
        step does not scale this bar a second time.
        """
        self._store_bar(bar)
        self._pending_catchup_history_ts.setdefault(bar.instrument_id, set()).add(bar.timestamp)

    def apply_split(
        self,
        instrument_id: str,
        ratio: Decimal,
        *,
        adjust_history: bool = True,
        snapshot_before: Optional[datetime] = None,
    ) -> None:
        """Adjust held shares, entry price, stops, open orders and history for a stock split.

        ``ratio`` is post-split shares per pre-split share (e.g. ``10`` for 10:1, ``0.1`` for
        1:10 reverse split). Cash and unrealized P&L are unchanged.
        """
        if not ratio.is_finite() or ratio <= 0:
            raise ValueError(f"split ratio must be finite and positive, got {ratio!r}")
        if ratio == Decimal("1"):
            return
        updated_position = self._tracker.apply_split(instrument_id, ratio)
        self._protective_exit.apply_split(instrument_id, ratio)
        if instrument_id in self._a_share_prev_close:
            self._a_share_prev_close[instrument_id] /= ratio
        # Before the position is saved: a crash in between leaves a stop too far away, not one at
        # the old price that sells everything.
        if self._protective_exit.has_state(
            instrument_id
        ) or self._protective_exit.has_recovered_state(instrument_id):
            self._persist_protective_exits()
        self._exchange.apply_split(instrument_id, ratio, adjust_history=adjust_history)
        apply_split_to_adapter(self._adapter, instrument_id, ratio)
        self._book_exposure_cache.invalidate()
        if adjust_history and instrument_id in self._historical_bars:
            skip_ts = (
                self._pending_catchup_history_ts[instrument_id]
                if instrument_id in self._pending_catchup_history_ts
                else set()
            )
            for frequency, bar_list in self._historical_bars[instrument_id].items():
                self._historical_bars[instrument_id][frequency] = [
                    stored_bar
                    if stored_bar.timestamp in skip_ts
                    else scale_bar_for_split(stored_bar, ratio)
                    for stored_bar in bar_list
                ]
            self._bar_store_version += 1
        self._persist_split_state(instrument_id, ratio, updated_position, snapshot_before)
        logger.info(
            "engine_stock_split_applied",
            extra={
                "instrument_id": instrument_id,
                "ratio": str(ratio),
                "new_quantity": str(updated_position.quantity) if updated_position else "0",
                "new_entry_price": (
                    str(updated_position.entry_price) if updated_position else None
                ),
            },
        )

    def _persist_split_state(
        self,
        instrument_id: str,
        ratio: Decimal,
        updated_position: Optional[Position],
        snapshot_before: Optional[datetime],
    ) -> None:
        if self._state is None:
            return
        split_ts = (
            snapshot_before if snapshot_before is not None else self._tracker.portfolio.timestamp
        )
        if updated_position is not None and not updated_position.is_flat:
            if issubclass(type(self._state), SplitEventSink):
                cast(SplitEventSink, self._state).save_split(instrument_id, ratio, split_ts)
            if issubclass(type(self._state), PortfolioSnapshotSink):
                snapshot = self._tracker.portfolio
                if snapshot_before is not None and snapshot.timestamp >= snapshot_before:
                    snapshot = Portfolio(
                        timestamp=snapshot_before - timedelta(microseconds=1),
                        cash=snapshot.cash,
                        positions=snapshot.positions,
                    )
                cast(PortfolioSnapshotSink, self._state).save_portfolio_snapshot(snapshot)
        self._persist_pending_orders()

    def set_bar_refresh_hook(self, hook: Optional[Callable[[str, str], Sequence[Bar]]]) -> None:
        """Install a vendor-backed bar refresher used on live-equity split/basis resync."""
        self._bar_refresh_hook = hook

    def evict_orphaned_protective_exit(self, instrument_id: str) -> None:
        """Evict active and recovered protective-exit state for a flat instrument."""
        had_state = self._protective_exit.has_state(instrument_id)
        had_recovered = self._protective_exit.has_recovered_state(instrument_id)
        if not had_state and not had_recovered:
            return
        self._protective_exit.on_exit(instrument_id)
        self._protective_exit.clear_recovered_state(instrument_id)
        self._persist_protective_exits()

    def on_broker_position_synced(self, snapshot_timestamp: Optional[datetime] = None) -> None:
        """Invalidate exposure caches and persist a portfolio snapshot after broker sync."""
        self._book_exposure_cache.invalidate()
        if self._state is not None and issubclass(type(self._state), PortfolioSnapshotSink):
            portfolio = self._tracker.portfolio
            stamp = snapshot_timestamp or max(datetime.now(timezone.utc), portfolio.timestamp)
            snapshot = Portfolio(
                timestamp=stamp,
                cash=portfolio.cash,
                positions=portfolio.positions,
            )
            cast(PortfolioSnapshotSink, self._state).save_portfolio_snapshot(snapshot)

    def _last_wal_event_timestamp(self, instrument_id: str) -> Optional[datetime]:
        if self._state is not None and issubclass(type(self._state), WalEventReader):
            events = cast(WalEventReader, self._state).recover_wal_events()
            timestamps = [
                _as_utc(event.timestamp) for event in events if event.instrument_id == instrument_id
            ]
            return max(timestamps, default=None)
        trade_timestamps = [
            _as_utc(trade.timestamp)
            for trade in self._trades
            if trade.instrument_id == instrument_id
        ]
        return max(trade_timestamps, default=None)

    def explicit_split_ratio_since_last_wal_event(self, instrument_id: str) -> Optional[Decimal]:
        """Cumulative explicit bar ``split_factor`` after the latest WAL event for an instrument."""
        last_ts = self._last_wal_event_timestamp(instrument_id)
        if last_ts is None or instrument_id not in self._historical_bars:
            return None
        bars = self._stored_bars_for(instrument_id, self._config.primary_frequency)
        if not bars:
            per_freq = self._historical_bars[instrument_id]
            for freq in sorted(per_freq):
                if per_freq[freq]:
                    bars = per_freq[freq]
                    break
        cumulative = Decimal("1")
        found = False
        for bar in bars:
            if _as_utc(bar.end_ts) <= last_ts:
                continue
            factor = float(bar.split_factor)
            if (
                math.isfinite(factor)
                and factor > 0.0
                and not math.isclose(factor, 1.0, rel_tol=1e-6)
            ):
                cumulative *= Decimal(str(factor))
                found = True
        return cumulative if found and cumulative != Decimal("1") else None

    def _latest_split_bar_end_ts(self, instrument_id: str) -> Optional[datetime]:
        if instrument_id not in self._historical_bars:
            return None
        latest: Optional[datetime] = None
        for bar_list in self._historical_bars[instrument_id].values():
            for bar in bar_list:
                factor = float(bar.split_factor)
                if (
                    math.isfinite(factor)
                    and factor > 0.0
                    and not math.isclose(factor, 1.0, rel_tol=1e-6)
                ):
                    end_ts = _as_utc(bar.end_ts)
                    if latest is None or end_ts > latest:
                        latest = end_ts
        return latest

    def _has_persisted_wal_split(
        self, instrument_id: str, ratio: Decimal, timestamp: datetime
    ) -> bool:
        key = (instrument_id, ratio, timestamp)
        if key in self._persisted_split_keys:
            return True
        if self._state is not None and issubclass(type(self._state), WalEventReader):
            for event in cast(WalEventReader, self._state).recover_wal_events():
                if (
                    isinstance(event, WalSplitEvent)
                    and event.instrument_id == instrument_id
                    and event.ratio == ratio
                    and _as_utc(event.timestamp) == timestamp
                ):
                    self._persisted_split_keys.add(key)
                    return True
        return False

    def _persist_broker_synced_split(self, record: EquitySplitSyncRecord) -> None:
        """Append a confirmed split (and cash-in-lieu fractional residual, if any) to the WAL."""
        if self._state is None or not record.ratio.is_finite() or record.ratio <= 0:
            return
        if record.ratio == Decimal("1"):
            return
        split_ts = _as_utc(record.timestamp)
        if self._has_persisted_wal_split(record.instrument_id, record.ratio, split_ts):
            return
        residual = record.broker_quantity - (record.pre_split_quantity * record.ratio)
        cash_in_lieu: Optional[Trade] = None
        if residual != 0:
            cash_in_lieu = Trade(
                trade_id=(
                    f"{SPLIT_CASH_IN_LIEU_TRADE_ID_PREFIX}"
                    f"{record.instrument_id}:{split_ts.isoformat()}"
                ),
                instrument_id=record.instrument_id,
                timestamp=split_ts,
                quantity=residual,
                price=record.split_entry_price,
                fees=Decimal("0"),
                reason=SPLIT_CASH_IN_LIEU_REASON,
                fill_type="market",
            )
            # Validate before saving the split event so a refusal never leaves a dangling split.
            self._state.validate_trade(cash_in_lieu)
        if issubclass(type(self._state), SplitEventSink):
            cast(SplitEventSink, self._state).save_split(
                record.instrument_id, record.ratio, split_ts
            )
        if cash_in_lieu is not None:
            self._state.save_trade(cash_in_lieu)
            self._trades.append(cash_in_lieu)
        self._persisted_split_keys.add((record.instrument_id, record.ratio, split_ts))

    def on_confirmed_equity_split_synced(self, record: EquitySplitSyncRecord) -> None:
        """Persist a startup-confirmed broker split to WAL and align stops and open orders."""
        if not record.ratio.is_finite() or record.ratio <= 0 or record.ratio == Decimal("1"):
            return
        latest_split_bar_ts = self._latest_split_bar_end_ts(record.instrument_id)
        split_ts = _as_utc(record.timestamp)
        if latest_split_bar_ts is not None and latest_split_bar_ts > split_ts:
            split_ts = latest_split_bar_ts
        dated_record = replace(record, timestamp=split_ts)
        self._protective_exit.apply_split(dated_record.instrument_id, dated_record.ratio)
        if self._protective_exit.has_state(
            dated_record.instrument_id
        ) or self._protective_exit.has_recovered_state(dated_record.instrument_id):
            self._persist_protective_exits()
        self._exchange.apply_split(
            dated_record.instrument_id, dated_record.ratio, adjust_history=False
        )
        apply_split_to_adapter(self._adapter, dated_record.instrument_id, dated_record.ratio)
        self._persist_broker_synced_split(dated_record)
        self._persist_pending_orders()

    def pause_instrument_basis_mismatch(self, instrument_id: str) -> None:
        """Fail closed for ``instrument_id`` alone while broker mark and bar close disagree."""
        self._basis_mismatched_instruments.add(instrument_id)

    def clear_instrument_basis_mismatch(self, instrument_id: str) -> None:
        """Resume normal evaluation for ``instrument_id`` once price basis has converged."""
        self._basis_mismatched_instruments.discard(instrument_id)

    def is_instrument_basis_mismatched(self, instrument_id: str) -> bool:
        """True while ``instrument_id`` is paused for broker/bar price-basis divergence."""
        return instrument_id in self._basis_mismatched_instruments

    @property
    def basis_mismatched_instruments(self) -> frozenset[str]:
        """Instruments currently paused for broker/bar price-basis mismatch."""
        return frozenset(self._basis_mismatched_instruments)

    def replace_instrument_bars(
        self, instrument_id: str, frequency: str, bars: Sequence[Bar]
    ) -> None:
        """Replace one instrument's stored bars at ``frequency`` and refresh its bisect index."""
        ordered = sorted(bars, key=lambda b: b.timestamp)
        is_new_instrument = instrument_id not in self._historical_bars
        self._historical_bars.setdefault(instrument_id, {})[frequency] = list(ordered)
        self._bar_timestamps.setdefault(instrument_id, {})[frequency] = [
            b.end_ts if type(b) is Bar else bar_end_instant(b, Frequency(frequency))
            for b in ordered
        ]
        if is_new_instrument:
            self._instrument_universe_version += 1
        self._bar_store_version += 1

    def resolve_position_entry_timestamp(
        self, instrument_id: str, position_side: int
    ) -> Tuple[Optional[datetime], bool]:
        """Return ``(original_entry_timestamp, arm_exit_emitted)`` for an open position.

        Returns ``(None, False)`` when neither recovered protective-exit state
        nor WAL trade history shows this position as previously open on
        ``position_side`` (e.g. a manual owner fill placed while the bot was
        offline), so callers clamp conservatively to restart ``now``.
        """
        existing = self._protective_exit.get_state(instrument_id)
        if existing is not None and existing.position_side == position_side:
            return existing.entry_timestamp, existing.arm_exit_emitted
        recovered = self._protective_exit.get_recovered_state(instrument_id)
        if recovered is not None and recovered.position_side == position_side:
            return recovered.entry_timestamp, recovered.arm_exit_emitted

        running_qty = Decimal("0")
        leg_entry_ts: Optional[datetime] = None
        for trade in self._trades:
            if trade.instrument_id != instrument_id:
                continue
            prev_qty = running_qty
            running_qty += trade.quantity
            if running_qty == 0:
                leg_entry_ts = None
            elif prev_qty == 0 or (prev_qty > 0) != (running_qty > 0):
                leg_entry_ts = trade.timestamp
        same_side = (running_qty > 0 and position_side > 0) or (
            running_qty < 0 and position_side < 0
        )
        if running_qty != 0 and same_side:
            return leg_entry_ts, False
        return None, False

    def _stored_bars_for(self, instrument_id: str, frequency: str) -> List[Bar]:
        if instrument_id not in self._historical_bars:
            return []
        per_freq = self._historical_bars[instrument_id]
        return per_freq[frequency] if frequency in per_freq else []

    def compute_startup_trail_params(
        self,
        instrument_ids: Collection[str],
        *,
        as_of: Optional[datetime] = None,
    ) -> Dict[str, ProtectiveExitParams]:
        """Run a read-only strategy signal pass on fresh warmup bars and extract TRAIL params.

        Emits zero entry/exit orders and writes no timeline or recorder entries.
        """
        if not self._protective_exit_participating or not instrument_ids:
            return {}
        target_ids = frozenset(instrument_ids)
        primary_freq = self._config.primary_frequency
        latest_bars: List[Bar] = []
        for iid in sorted(target_ids):
            series = self._stored_bars_for(iid, primary_freq)
            if series:
                latest_bars.append(series[-1])
        if not latest_bars:
            return {}
        representative_bar = max(
            latest_bars,
            key=lambda b: self._bar_end_instant(b, primary_freq),
        )
        step_cut = (
            as_of if as_of is not None else self._bar_end_instant(representative_bar, primary_freq)
        )
        prev_membership_day = self._membership_day
        prev_step_open = self._step_open
        prev_step_ids = self._step_ids
        self._membership_day = representative_bar.timestamp.date()
        self._step_open = _as_utc(representative_bar.timestamp)
        self._step_ids = target_ids
        try:
            signals, _ = self._generate_step_signals(representative_bar, step_cut, paused=False)
        finally:
            self._membership_day = prev_membership_day
            self._step_open = prev_step_open
            self._step_ids = prev_step_ids
        params_by_instrument: Dict[str, ProtectiveExitParams] = {}
        for signal in signals:
            if signal.order_type == SignalOrderType.TRAIL and signal.instrument_id in target_ids:
                params_by_instrument[signal.instrument_id] = ProtectiveExitParams.from_signal(
                    signal
                )
        return params_by_instrument

    def recompute_live_equity_protective_exit(
        self,
        instrument_id: str,
        *,
        now: Optional[datetime] = None,
        trail_params: Optional[ProtectiveExitParams] = None,
        extra_bars: Sequence[Bar] = (),
    ) -> Optional[ProtectiveExitState]:
        """Recompute and persist ``ProtectiveExitState`` for one held live equity position."""
        if not self._protective_exit_participating:
            return None
        position = self._tracker.portfolio.get_position(instrument_id)
        if position is None or position.is_flat:
            return None
        side = 1 if position.quantity > 0 else -1
        entry_ts, arm_exit_emitted = self.resolve_position_entry_timestamp(instrument_id, side)
        stored = list(self._stored_bars_for(instrument_id, self._config.primary_frequency))
        if extra_bars:
            seen_ts = {b.timestamp for b in stored}
            for extra in extra_bars:
                if extra.timestamp not in seen_ts:
                    stored.append(extra)
            stored.sort(key=lambda b: b.timestamp)
        resolved_params = trail_params
        if resolved_params is None:
            resolved_params = self.compute_startup_trail_params([instrument_id], as_of=now).get(
                instrument_id
            )
        state = self._protective_exit.recompute_from_fresh_data(
            instrument_id=instrument_id,
            position=position,
            bars=stored,
            strategy_trail_params=resolved_params,
            context=ProtectiveExitRecomputeContext(
                entry_timestamp=entry_ts,
                now=now,
                arm_exit_emitted=arm_exit_emitted,
            ),
        )
        self._persist_protective_exits()
        return state

    def _refresh_live_equity_bars_via_hook(
        self,
        instrument_id: str,
        current_bar: Bar,
        bar_close: Decimal,
    ) -> bool:
        """Invoke ``_bar_refresh_hook`` fail-closed; never wipe history on empty/stale refresh."""
        hook = self._bar_refresh_hook
        if hook is None:
            return False
        primary_freq = self._config.primary_frequency
        freqs = (
            list(self._historical_bars[instrument_id].keys())
            if instrument_id in self._historical_bars
            else [primary_freq]
        )
        if primary_freq not in freqs:
            freqs.append(primary_freq)
        declared_warmup = strategy_required_warmup_bars(self._strategy)
        primary_ready = False
        for freq in freqs:
            prior_stored = [
                b
                for b in self._stored_bars_for(instrument_id, freq)
                if b.timestamp < current_bar.timestamp
            ]
            if not prior_stored and (freq not in declared_warmup or declared_warmup[freq] <= 0):
                if freq == primary_freq:
                    primary_ready = True
                continue
            try:
                refreshed = hook(instrument_id, freq)
            except (OSError, RuntimeError, ValueError, LookupError) as exc:
                logger.warning(
                    "equity_bar_refresh_failed",
                    extra={
                        "instrument_id": instrument_id,
                        "frequency": freq,
                        "error_type": type(exc).__name__,
                    },
                )
                return False
            prior_bars = [b for b in refreshed if b.timestamp < current_bar.timestamp]
            if not prior_bars:
                if freq == primary_freq:
                    logger.warning(
                        "equity_bar_refresh_empty",
                        extra={"instrument_id": instrument_id, "frequency": freq},
                    )
                    return False
                continue
            latest_refreshed_close = Decimal(str(prior_bars[-1].close))
            if latest_refreshed_close <= 0 or is_price_basis_mismatched(
                latest_refreshed_close, bar_close
            ):
                if freq == primary_freq:
                    logger.warning(
                        "equity_bar_refresh_basis_unconverged",
                        extra={
                            "instrument_id": instrument_id,
                            "frequency": freq,
                            "refreshed_close": str(latest_refreshed_close),
                            "bar_close": str(bar_close),
                        },
                    )
                    return False
                continue
            self.replace_instrument_bars(instrument_id, freq, prior_bars)
            if freq == primary_freq:
                primary_ready = True
        return primary_ready

    def _refresh_or_rescale_live_equity_bars(
        self,
        instrument_id: str,
        current_bar: Bar,
        *,
        qty_ratio: Optional[Decimal],
        was_paused: bool,
    ) -> bool:
        """Ensure stored history for ``instrument_id`` matches ``current_bar``'s share basis.

        Returns ``True`` only when stored history is verified to be on ``current_bar``'s
        price basis (safe to clear pause and recompute stops).
        """
        bar_close = Decimal(str(current_bar.close))
        if self._bar_refresh_hook is not None:
            return self._refresh_live_equity_bars_via_hook(instrument_id, current_bar, bar_close)

        if instrument_id not in self._historical_bars:
            return True
        scale_ratio: Optional[Decimal] = None
        valid_qty_ratio = (
            qty_ratio is not None
            and qty_ratio.is_finite()
            and qty_ratio > 0
            and qty_ratio != Decimal("1")
        )
        if valid_qty_ratio and qty_ratio is not None:
            scale_ratio = qty_ratio
        elif was_paused:
            primary_series = self._stored_bars_for(instrument_id, self._config.primary_frequency)
            if primary_series:
                last_close = Decimal(str(primary_series[-1].close))
                if (
                    last_close > 0
                    and bar_close > 0
                    and is_price_basis_mismatched(last_close, bar_close)
                ):
                    scale_ratio = last_close / bar_close
        if scale_ratio is None or scale_ratio == Decimal("1"):
            return True
        skip_ts = self._pending_catchup_history_ts.get(instrument_id)
        for frequency, bar_list in self._historical_bars[instrument_id].items():
            self._historical_bars[instrument_id][frequency] = [
                stored_bar
                if (
                    (skip_ts is not None and stored_bar.timestamp in skip_ts)
                    or (not is_price_basis_mismatched(Decimal(str(stored_bar.close)), bar_close))
                )
                else scale_bar_for_split(stored_bar, scale_ratio)
                for stored_bar in bar_list
            ]
        self._bar_store_version += 1
        return True

    def _record_unconfirmed_equity_quantity_mismatch(
        self,
        instrument_id: str,
        record_quantity: Decimal,
        account_quantity: Decimal,
        timestamp: datetime,
    ) -> None:
        self.record_account_comparison_sample(
            InstrumentAccountState(
                instrument_id=instrument_id,
                record_quantity=record_quantity,
                account_quantity=account_quantity,
                free_quantity=account_quantity,
                order_step=Decimal("1"),
                is_contract=False,
                is_equity=True,
                confirmed_split_ratio=None,
            ),
            now=timestamp,
            force_confirm=True,
        )

    def _apply_live_equity_bar_resync(
        self,
        bar: Bar,
        broker_pos: "VenuePosition",
        *,
        step_timestamp: datetime,
        was_paused: bool,
        confirmed_split_ratio: Optional[Decimal] = None,
    ) -> bool:
        """Re-sync bars, broker position, resting orders, and protective exit on split/recovery.

        Returns ``False`` (keeping the instrument paused fail-closed) if bar refresh fails,
        broker prices are invalid, or quantity diverged without a confirmed split.
        """
        iid = bar.instrument_id
        position = self._tracker.portfolio.get_position(iid)
        old_qty = position.quantity if position is not None else Decimal("0")
        if confirmed_split_ratio is None and broker_pos.quantity != old_qty:
            self._record_unconfirmed_equity_quantity_mismatch(
                iid, old_qty, broker_pos.quantity, step_timestamp
            )
            return False

        if broker_pos.entry_price is not None and broker_pos.mark_price is not None:
            if (
                not broker_pos.entry_price.is_finite()
                or broker_pos.entry_price <= 0
                or not broker_pos.mark_price.is_finite()
                or broker_pos.mark_price <= 0
            ):
                self.pause_instrument_basis_mismatch(iid)
                return False
            bars_ready = self._refresh_or_rescale_live_equity_bars(
                iid,
                bar,
                qty_ratio=confirmed_split_ratio,
                was_paused=was_paused,
            )
            if not bars_ready:
                self.pause_instrument_basis_mismatch(iid)
                logger.warning(
                    "equity_resync_deferred_bars_not_ready",
                    extra={"instrument_id": iid, "bar_close": str(bar.close)},
                )
                return False
            entry_to_sync = (
                position.entry_price / confirmed_split_ratio
                if (
                    confirmed_split_ratio is not None
                    and position is not None
                    and not position.is_flat
                )
                else broker_pos.entry_price
            )
            sync_broker_authoritative_position(
                self,
                VenuePositionSeed(
                    instrument_id=iid,
                    venue_quantity=broker_pos.quantity,
                    entry_price=entry_to_sync,
                    mark_price=broker_pos.mark_price,
                ),
                dust=Decimal("1"),
                snapshot_timestamp=step_timestamp - timedelta(microseconds=1),
            )
            if confirmed_split_ratio is not None and confirmed_split_ratio != Decimal("1"):
                split_ts = max(_as_utc(step_timestamp), _as_utc(bar.end_ts))
                self._persist_broker_synced_split(
                    EquitySplitSyncRecord(
                        instrument_id=iid,
                        ratio=confirmed_split_ratio,
                        pre_split_quantity=old_qty,
                        broker_quantity=broker_pos.quantity,
                        split_entry_price=entry_to_sync,
                        timestamp=split_ts,
                    )
                )
                self._exchange.apply_split(iid, confirmed_split_ratio, adjust_history=False)
                apply_split_to_adapter(self._adapter, iid, confirmed_split_ratio)
                self._persist_pending_orders()
            synced_qty = self._tracker.get_position_quantity(iid)
            self.record_account_comparison_sample(
                InstrumentAccountState(
                    instrument_id=iid,
                    record_quantity=synced_qty,
                    account_quantity=broker_pos.quantity,
                    free_quantity=broker_pos.quantity,
                    order_step=Decimal("1"),
                    is_contract=False,
                    is_equity=True,
                    confirmed_split_ratio=confirmed_split_ratio,
                ),
                now=step_timestamp,
                force_confirm=True,
            )
        else:
            fallback_ratio = resolve_split_ratio_for(self._adapter, iid, position, bar)
            if fallback_ratio is not None and fallback_ratio != Decimal("1"):
                self.apply_split(iid, fallback_ratio, snapshot_before=step_timestamp)
                synced_qty = self._tracker.get_position_quantity(iid)
                self.record_account_comparison_sample(
                    InstrumentAccountState(
                        instrument_id=iid,
                        record_quantity=synced_qty,
                        account_quantity=broker_pos.quantity,
                        free_quantity=broker_pos.quantity,
                        order_step=Decimal("1"),
                        is_contract=False,
                        is_equity=True,
                        confirmed_split_ratio=fallback_ratio,
                    ),
                    now=step_timestamp,
                    force_confirm=True,
                )

        if was_paused:
            self.clear_instrument_basis_mismatch(iid)
        self.recompute_live_equity_protective_exit(iid, now=step_timestamp)
        return True

    def _reconcile_single_live_equity_bar(
        self,
        bar: Bar,
        broker_pos: Optional["VenuePosition"],
        step_timestamp: datetime,
    ) -> None:
        iid = bar.instrument_id
        position = self._tracker.portfolio.get_position(iid)
        was_paused = iid in self._basis_mismatched_instruments
        if (position is None or position.is_flat) and not was_paused:
            return

        bar_close = Decimal(str(bar.close))
        if broker_pos is None or broker_pos.quantity == 0:
            if was_paused:
                reconcile_flat_instruments(
                    self, [iid], (), dust=lambda _instrument_id: Decimal("1")
                )
                self.clear_instrument_basis_mismatch(iid)
            return

        broker_mark = broker_pos.mark_price
        bad_mark = broker_mark is None or not broker_mark.is_finite() or broker_mark <= 0
        bad_entry = broker_pos.entry_price is not None and (
            not broker_pos.entry_price.is_finite() or broker_pos.entry_price <= 0
        )
        if bad_mark or bad_entry or broker_mark is None:
            self.pause_instrument_basis_mismatch(iid)
            logger.warning(
                "equity_broker_invalid_price",
                extra={
                    "instrument_id": iid,
                    "broker_entry": (
                        str(broker_pos.entry_price) if broker_pos.entry_price is not None else None
                    ),
                    "broker_mark": (str(broker_mark) if broker_mark is not None else None),
                },
            )
            return

        if is_price_basis_mismatched(broker_mark, bar_close):
            self.pause_instrument_basis_mismatch(iid)
            if (
                position is not None
                and not position.is_flat
                and position.quantity == broker_pos.quantity
            ):
                self._tracker.mark_to_market({iid: broker_mark}, step_timestamp)
            logger.warning(
                "equity_price_basis_mismatch",
                extra={
                    "instrument_id": iid,
                    "broker_mark": str(broker_mark),
                    "bar_close": str(bar_close),
                    "ratio": str(broker_mark / bar_close),
                    "phase": "per_bar",
                },
            )
            return

        bar_factor = float(bar.split_factor)
        explicit_ratio = (
            Decimal(str(bar_factor))
            if (
                math.isfinite(bar_factor)
                and bar_factor > 0.0
                and not math.isclose(bar_factor, 1.0, rel_tol=1e-6)
            )
            else None
        )
        has_explicit_split = explicit_ratio is not None
        confirmed_split_ratio = (
            confirm_equity_split_ratio(
                EquitySplitQuote(
                    old_quantity=position.quantity,
                    old_entry_price=position.entry_price,
                    broker_quantity=broker_pos.quantity,
                    broker_entry_price=broker_pos.entry_price,
                    broker_mark_price=broker_mark,
                ),
                explicit_split_ratio=explicit_ratio,
            )
            if position is not None and not position.is_flat and broker_pos.entry_price is not None
            else None
        )
        old_qty = position.quantity if position is not None else Decimal("0")
        if confirmed_split_ratio is None and broker_pos.quantity != old_qty:
            if was_paused or has_explicit_split:
                self._record_unconfirmed_equity_quantity_mismatch(
                    iid, old_qty, broker_pos.quantity, step_timestamp
                )
            return
        if was_paused or has_explicit_split or confirmed_split_ratio is not None:
            resynced = self._apply_live_equity_bar_resync(
                bar,
                broker_pos,
                step_timestamp=step_timestamp,
                was_paused=was_paused,
                confirmed_split_ratio=confirmed_split_ratio,
            )
            if resynced:
                logger.info(
                    "equity_split_or_basis_resynced",
                    extra={
                        "instrument_id": iid,
                        "was_paused": was_paused,
                        "explicit_split": has_explicit_split,
                        "confirmed_split_ratio": (
                            str(confirmed_split_ratio)
                            if confirmed_split_ratio is not None
                            else None
                        ),
                        "venue_quantity": str(broker_pos.quantity),
                        "venue_entry_price": (
                            str(broker_pos.entry_price)
                            if broker_pos.entry_price is not None
                            else None
                        ),
                        "bar_close": str(bar_close),
                    },
                )
        elif broker_pos.entry_price is None:
            fallback_ratio = resolve_split_ratio_for(self._adapter, iid, position, bar)
            if fallback_ratio is not None and fallback_ratio != Decimal("1"):
                self.apply_split(iid, fallback_ratio, snapshot_before=step_timestamp)

    def _reconcile_live_equity_bar_splits(self, bars: List[Bar], step_timestamp: datetime) -> None:
        """Per-bar basis-consistency guard and intraday late-booked split sync for live equities."""
        needs_check = any(
            bar.instrument_id in self._basis_mismatched_instruments
            or (
                (pos := self._tracker.portfolio.get_position(bar.instrument_id)) is not None
                and not pos.is_flat
            )
            for bar in bars
        )
        if not needs_check:
            for bar in bars:
                self._pending_catchup_history_ts.pop(bar.instrument_id, None)
            return

        broker_positions = read_broker_positions_for(self._adapter)
        if broker_positions is None:
            return

        for bar in bars:
            self._reconcile_single_live_equity_bar(
                bar,
                broker_positions.get(bar.instrument_id),
                step_timestamp,
            )
            self._pending_catchup_history_ts.pop(bar.instrument_id, None)

    def _reconcile_bar_splits(self, bars: List[Bar], step_timestamp: datetime) -> None:
        """Adjust positions and prior bars for any stock split before evaluating ``bars``."""
        if is_live_equity_adapter(self._adapter):
            self._reconcile_live_equity_bar_splits(bars, step_timestamp)
            return
        for bar in bars:
            position = self._tracker.portfolio.get_position(bar.instrument_id)
            ratio = resolve_split_ratio_for(self._adapter, bar.instrument_id, position, bar)
            if ratio is not None and ratio != Decimal("1"):
                self.apply_split(bar.instrument_id, ratio, snapshot_before=step_timestamp)
            self._pending_catchup_history_ts.pop(bar.instrument_id, None)

    def _charge_perp_funding(self, as_of: datetime, step_bars: Sequence[Bar] = ()) -> None:
        ledger = self._perp_funding
        if ledger is None:
            return
        quantities = {
            instrument_id: self._tracker.get_position_quantity(instrument_id)
            for instrument_id in self._tracker.held_instrument_ids()
        }
        marks = {
            bar.instrument_id: Decimal(str(bar.close))
            for bar in step_bars
            if is_funded_perp(bar.instrument_id)
        }
        marks.update(self._get_held_prices())
        self._tracker.apply_funding(ledger.charge(as_of, quantities, marks))

    @property
    def unresolved_instrument_queries(self) -> frozenset[str]:
        """Instrument ids strategies queried via ``get_bars`` that were never a
        key in ``_historical_bars`` for the whole run. Non-empty means a
        strategy referenced an instrument id the worker never fetched —
        always a bug (canonical/prefixed id mismatch or a wrong reference).
        Checked once by ``BacktestExecutor`` after the run; written but
        never read in paper/live.
        """
        return frozenset(self._unresolved_instrument_queries)

    def set_historical_bars(
        self,
        bars: Dict[str, Dict[str, List[Bar]]],
    ) -> None:
        """Set pre-built bar history for backtest mode."""
        self._historical_bars = {
            inst: {freq: list(bar_list) for freq, bar_list in freq_bars.items()}
            for inst, freq_bars in bars.items()
        }
        # Build parallel timestamp index for O(log n) bisect lookups
        self._bar_timestamps = {
            inst: {freq: [b.end_ts for b in bar_list] for freq, bar_list in freq_bars.items()}
            for inst, freq_bars in bars.items()
        }
        self._instrument_universe_version += 1
        self._bar_store_version += 1
