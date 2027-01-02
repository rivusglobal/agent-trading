"""Typed mode boundary for the shared realtime runtime.

A live Polymarket engine — the single ``POLYMARKET_DIRECT`` branch, which every
declared prediction universe, NBA included, resolves to — takes a
funder-scoped lease before it reconciles anything (a prerequisite for cancelling), so
two engines cannot share one wallet. The composed drain hook releases it on
engine stop; ``atexit`` is only the process-death backstop, and a process that
dies without either leaves the claim to its 180-second TTL. A process that stays
alive without ever calling ``stop()`` is not covered -- see
``polymarket_funder_lease`` for that.
A market discovered mid-run registers through the same hook as a configured one: its fee schedule is
captured and persisted first, then the venue holding is reconciled. No league has its own execution
path.
"""

from __future__ import annotations

import logging
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import partial
from typing import (
    TYPE_CHECKING,
    Callable,
    Literal,
    Optional,
    assert_never,
)

from rivus.core.contracts.execution_mode import ROUTING_IS_PAPER_ONLY, ExecutionMode
from rivus.core.contracts.execution_venue import resolve_config_execution_venue
from rivus.core.contracts.market_event import MarketEvent
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.contracts.venue.types import VenueAssetClass
from rivus.core.infra.process.deployed_env import require_deployed_env_for
from rivus.core.infra.process.env_hook import read_process_env
from rivus.core.market_data.paths import engine_state_dir
from rivus.core.trading.engine.account.equity_ceiling_gate import AccountEquityCeilingGate
from rivus.core.trading.engine.account.snapshot_reader import AccountSnapshotReader
from rivus.core.trading.engine.confirm.errors import ConfirmLaunchRefusedError
from rivus.core.trading.engine.confirm.gate_adapter import ConfirmGateAdapter
from rivus.core.trading.engine.constant import DEFAULT_FILL_TIMEOUT_SECONDS
from rivus.core.trading.engine.error.errors import (
    LiveVenueDeclarationMissingError,
    StaticMinimumOnLiveVenueError,
)
from rivus.core.trading.engine.execution.adapter import (
    ExecutionAdapter,
    SimulatedAdapter,
    SimulatedFillSettings,
)
from rivus.core.trading.engine.execution.halt import AdapterHalt
from rivus.core.trading.engine.execution.live_adapter import (
    SHARED_LIVE_ADAPTER_POLICY,
    LiveAdapter,
    LiveAdapterPacing,
    LiveAdapterPolicy,
)
from rivus.core.trading.engine.fee.model import FeeModelKind
from rivus.core.trading.engine.fee.rate_source import FeeRateSource
from rivus.core.trading.engine.fill.modelling import resolve_fill_modelling
from rivus.core.trading.engine.orders.lease_fence import (
    ENGINE_LEASE_FILE_ENV,
    ENGINE_LEASE_OWNER_UID_ENV,
    LeaseFencedAdmission,
    lease_validity_from_env,
)
from rivus.core.trading.engine.orders.loss_guard_fence import (
    LOSS_GUARD_SYNC_FD_ENV,
    LOSS_GUARD_SYNC_REQUIRED_ENV,
    ClosableLossGuardSyncPort,
    LossGuardFencedAdmission,
    LossGuardSyncPort,
    loss_guard_sync_from_env,
)
from rivus.core.trading.engine.perp_funding import PerpFundingCharger
from rivus.core.trading.engine.risk.pre_trade_limits import PreTradeLimits
from rivus.core.trading.engine.startup_instrument_reconciler import StartupInstrumentReconciler
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.engine.venue.constraints_source import (
    ExecutionEngineVenueConstraints,
    VenueConstraintsSource,
    WholeShareEquityConstraints,
    static_or_none,
)
from rivus.core.trading.engine.venue.order_rules import VenueOrderRules
from rivus.core.trading.execution.settlement_currency import require_one_currency
from rivus.core.trading.live.confirm_no_send_adapter import ConfirmNoSendAdapter
from rivus.core.trading.live.constant import LIVE_ADAPTER_POLL_INTERVAL_SECONDS
from rivus.core.trading.live.execution_engine import (
    ExchangeAdapter,
    ExecutionEngine,
)
from rivus.core.trading.live.io import StateStore, require_live_io
from rivus.core.trading.live.order_rejection_log import OrderRejectionLog
from rivus.core.trading.realtime.instrument_activation import InstrumentActivation
from rivus.core.trading.realtime.intent_emitting_adapter import TradeIntentRouting
from rivus.core.trading.realtime.live_state_dir import live_state_dir
from rivus.core.trading.realtime.live_venue_builders import require_live_venue_builders
from rivus.core.trading.realtime.paper_venue_fees_hook import require_paper_venue_fees_builder
from rivus.core.trading.realtime.types import ConfirmWiring

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig
    from rivus.core.trading.engine.orders.admission import OrderAdmissionGate
    from rivus.core.trading.realtime.live_recorder import LiveRecorder
    from rivus.core.trading.realtime.live_runner import LiveRunner

logger = logging.getLogger(__name__)

ExecutionCapability = Literal["paper", "live_exchange", "live_confirm"]
EngineHook = Callable[[TradingEngine], None]
PriceSyncHook = Callable[[MarketEvent], None]
DataConnectHook = Callable[[], None]
InstrumentRegistrationHook = Callable[[str], InstrumentActivation]


_DEFAULT_VENUE_ORDER_RULES = VenueOrderRules()


@dataclass(frozen=True)
class EngineWiring:
    """The engine-side collaborators a capability hands to the realtime engine as given. Every
    live capability requires ``startup_reconciler``; ``paper`` may omit it."""

    state_manager: Optional[StateStore] = None
    recorder: Optional[LiveRecorder] = None
    startup_gate: Optional[EngineHook] = None
    startup_reconciler: Optional[EngineHook] = None
    drain_hook: Optional[EngineHook] = None
    instrument_registration_hook: Optional[InstrumentRegistrationHook] = None
    perp_funding: Optional[PerpFundingCharger] = None


_NO_WIRING = EngineWiring()


@dataclass(frozen=True)
class LiveVenueSettings:
    """How :meth:`RealtimeRuntimeComponents.live` drives one venue: whether the venue reports its
    own order-size constraints, its last-moment order gate, the LiveAdapter's fill timeout, poll
    cadence and booking policy, and the venue's own report-only per-bar check."""

    order_admission: "OrderAdmissionGate"
    venue_reports_order_constraints: bool = False
    whole_share_only: bool = False
    fill_timeout_seconds: float = DEFAULT_FILL_TIMEOUT_SECONDS
    order_poll_interval_seconds: float = LIVE_ADAPTER_POLL_INTERVAL_SECONDS
    policy: LiveAdapterPolicy = SHARED_LIVE_ADAPTER_POLICY
    periodic_venue_check: Optional[Callable[[], None]] = None


@dataclass(frozen=True)
class RealtimeRuntimeComponents:
    """Mode-specific capabilities injected into one realtime engine.

    The shared engine never branches on paper versus live; the constructors validate the execution
    capability once, before event processing.
    """

    execution_capability: ExecutionCapability
    execution_adapter: ExecutionAdapter
    state_manager: Optional[StateStore]
    recorder: Optional[LiveRecorder]
    trade_intent_routing: Optional[TradeIntentRouting]
    execution_engine: Optional[ExecutionEngine]
    startup_gate: Optional[EngineHook]
    # Required for every live capability; only ``paper`` may leave this ``None``, since
    # SimulatedAdapter has no external venue state to reconcile.
    startup_reconciler: Optional[EngineHook]
    drain_hook: Optional[EngineHook]
    price_sync_hook: Optional[PriceSyncHook]
    after_data_connect_hook: Optional[DataConnectHook]
    instrument_registration_hook: Optional[InstrumentRegistrationHook]
    # The ONE place ``UnifiedRealtimeEngine`` reads "the venue refused an
    # order" from, so it never has to branch on which object holds that fact
    # for the capability in play. Always present (an empty log is a real,
    # readable "no rejections" answer); the live constructors below hand the
    # same instance to whichever adapter/engine actually talks to the venue.
    order_rejections: OrderRejectionLog = field(default_factory=OrderRejectionLog)
    # The live venue's own order-size constraints (Polymarket: per-token CLOB
    # ``min_order_size``), injected into the engine. None: the engine models the
    # static minimum from ``EngineConfig.venue_order_rules`` (paper/backtest).
    venue_constraints: Optional[VenueConstraintsSource] = None
    # A venue's own report-only check, run once per sealed bar after the adapter
    # reconcile pass and rate-limited by the venue (Polymarket: holdings drift).
    # It reads the venue outside any engine lock and never writes
    # engine or routing state. None: this venue has none.
    periodic_venue_check: Optional[Callable[[], None]] = None
    # Paper only: charges perp funding to held positions as a backtest does, once a funding
    # feed supplies a ``PerpFundingCharger``. None: this run charges no funding.
    perp_funding: Optional[PerpFundingCharger] = None
    # Paper only: the wall clock each order is placed at, so it never fills from a bar that had
    # already closed. None: backtest semantics.
    placement_clock: Optional[Callable[[], datetime]] = None
    # Live only: synchronous pre-send loss-guard persistence channel inherited from the parent.
    loss_guard_sync: Optional[LossGuardSyncPort] = None

    @property
    def adapter_halt(self) -> Optional[AdapterHalt]:
        """The ``LiveAdapter`` HALT latch, or ``None`` (latch off, or no LiveAdapter).

        Only the LiveAdapter capabilities latch a HALT; ``paper`` (SimulatedAdapter)
        has none, which is ``None`` here, not an error.
        """
        live = self._live_adapter()
        return live.halt if live is not None else None

    def _live_adapter(self) -> Optional[LiveAdapter]:
        """The ``LiveAdapter`` that talks to the venue: the adapter itself, or the one a
        ``ConfirmGateAdapter`` wraps; ``None`` for any other adapter. Exact types only."""
        adapter = self.execution_adapter
        if type(adapter) is LiveAdapter:
            return adapter
        if type(adapter) is ConfirmGateAdapter and type(adapter.inner) is LiveAdapter:
            return adapter.inner
        return None

    def reconcile_adapter_halt(self, state_lock: AbstractContextManager[object]) -> None:
        """Run the ``LiveAdapter``'s per-bar reconcile pass, which
        takes ``state_lock`` only around its own state, never around a venue
        read; a no-op for every other adapter, which has no HALT."""
        live = self._live_adapter()
        if live is not None:
            live.reconcile(state_lock)
        if self.periodic_venue_check is not None:
            self.periodic_venue_check()

    def awaits_venue(self, engine: TradingEngine) -> bool:
        """Whether a timer has work between two bars: an exit is not through, or the fate of an
        order of ours is unknown. Any thread may ask."""
        live = self._live_adapter()
        return live is not None and (engine.exit_open or live.halt is not None)

    def check_unclear_exits(
        self, engine: TradingEngine, state_lock: AbstractContextManager[object]
    ) -> None:
        """Settle orders whose answer was lost, for a timer: call it every five seconds while
        ``awaits_venue``, from a thread that does not hold ``state_lock``. Without an unclear exit
        or order it takes no lock and asks the venue nothing."""
        live = self._live_adapter()
        if live is not None and (engine.exit_unclear or live.halt is not None):
            live.check_unclear_exits(state_lock, engine.book_exit_answers)

    def maybe_compare_periodic(
        self, engine: TradingEngine, state_lock: AbstractContextManager[object]
    ) -> bool:
        """Run periodic 1-minute (or 5s fast-recheck) comparison against the account."""
        adapter = self.execution_adapter
        if type(adapter) is ConfirmGateAdapter:
            return adapter.maybe_compare_periodic_unlocked(engine, state_lock)
        if type(adapter) is LiveAdapter:
            return adapter._maybe_compare_periodic_unlocked(engine, state_lock)
        return False

    def compare_account_now(
        self, engine: TradingEngine, state_lock: AbstractContextManager[object]
    ) -> bool:
        """Run an immediate comparison against the account (triggered by 'Check again')."""
        adapter = self.execution_adapter
        if type(adapter) is ConfirmGateAdapter:
            return adapter.compare_account_now_unlocked(engine, state_lock)
        if type(adapter) is LiveAdapter:
            return adapter.compare_account_now_unlocked(engine, state_lock)
        return False

    def __post_init__(self) -> None:
        if self.execution_capability == "paper":
            if type(self.execution_adapter) is not SimulatedAdapter:
                raise ValueError(
                    "paper capability requires the exact SimulatedAdapter; "
                    "real-order adapters are forbidden"
                )
            if self.execution_engine is not None:
                raise ValueError("paper capability cannot contain live execution")
            return

        if self.trade_intent_routing is not None:
            raise ValueError(ROUTING_IS_PAPER_ONLY)

        if self.execution_capability == "live_confirm":
            self._check_live_confirm()
            return

        if self.execution_capability == "live_exchange":
            if type(self.execution_adapter) is not LiveAdapter:
                raise ValueError(f"{self.execution_capability} requires a concrete LiveAdapter")
            if self.execution_engine is None:
                raise ValueError(
                    f"{self.execution_capability} requires an ExecutionEngine capability"
                )
            return

        raise ValueError(f"Unknown realtime execution capability {self.execution_capability!r}")

    def _check_live_confirm(self) -> None:
        if type(self.execution_adapter) is not ConfirmGateAdapter:
            raise ValueError("live_confirm requires the exact ConfirmGateAdapter")
        if type(self.execution_adapter.inner) is not LiveAdapter:
            raise ValueError("live_confirm requires a ConfirmGateAdapter over a LiveAdapter")
        if self.execution_engine is None:
            raise ValueError("live_confirm requires an ExecutionEngine capability")
        sending_engine = self.execution_adapter.inner.execution_engine
        if (
            sending_engine.execution_venue in require_venue_descriptors().confirm_venues()
            and type(sending_engine.exchange_adapter) is not ConfirmNoSendAdapter
        ):
            raise ValueError(
                f"a {sending_engine.execution_venue} confirm engine must run on "
                "ConfirmNoSendAdapter: its process holds no credentialed send path"
            )
        if sending_engine is not self.execution_engine:
            raise ValueError(
                "live_confirm requires the gate's LiveAdapter to send through the "
                "components' execution engine"
            )

    @classmethod
    def paper(
        cls,
        *,
        fills: SimulatedFillSettings,
        venue_order_rules: VenueOrderRules = _DEFAULT_VENUE_ORDER_RULES,
        fee_rates: Optional[FeeRateSource] = None,
        trade_intent_routing: Optional[TradeIntentRouting] = None,
        wiring: EngineWiring = _NO_WIRING,
    ) -> RealtimeRuntimeComponents:
        """``fills.decline_unpriced`` is derived: a paper engine with ``fee_rates`` declines a
        market with no tradeable schedule, one without never does."""
        order_rejections = OrderRejectionLog()
        return cls(
            execution_capability="paper",
            execution_adapter=SimulatedAdapter(
                replace(fills, decline_unpriced=fee_rates is not None),
                venue_constraints=static_or_none(venue_order_rules.min_order_size),
                fee_rates=fee_rates,
                order_rejections=order_rejections,
            ),
            state_manager=wiring.state_manager,
            recorder=wiring.recorder,
            trade_intent_routing=trade_intent_routing,
            execution_engine=None,
            startup_gate=wiring.startup_gate,
            startup_reconciler=wiring.startup_reconciler,
            drain_hook=wiring.drain_hook,
            price_sync_hook=None,
            after_data_connect_hook=None,
            instrument_registration_hook=wiring.instrument_registration_hook,
            order_rejections=order_rejections,
            perp_funding=wiring.perp_funding,
        )

    @classmethod
    def live(
        cls,
        *,
        exchange_adapter: ExchangeAdapter,
        wiring: EngineWiring,
        venue: LiveVenueSettings,
    ) -> RealtimeRuntimeComponents:
        """Build the ExecutionEngine/LiveAdapter stack shared by every venue
        that goes through a real ``ExchangeAdapter``: OKX, Coinbase and Polymarket (whose
        ``LiveVenueSettings.venue_reports_order_constraints`` is set, see
        ``PolymarketExchangeAdapter``).

        ``wiring.startup_reconciler`` is required (ValueError without it): the caller
        must always name what venue state this exchange adapter needs read
        back at startup — ``exchange_adapter.reconcile_at_startup`` bound with
        whatever extra context that venue's method needs. This
        classmethod always runs in-flight order recovery
        (``LiveAdapter.reconcile_at_startup``) BEFORE the caller's
        reconciler, so an order recovery adopts is never re-cancelled as
        stale by a venue's own reconciliation logic.
        """
        startup_reconciler = wiring.startup_reconciler
        if startup_reconciler is None:
            raise ValueError("a live capability requires wiring.startup_reconciler")
        state_manager = wiring.state_manager
        if state_manager is None:
            raise ValueError(
                "a live capability requires wiring.state_manager: without saved order records a "
                "restart cannot tell which orders it already sent"
            )
        io = require_live_io()
        order_rejections = OrderRejectionLog()
        execution_engine = ExecutionEngine(
            exchange_adapter=exchange_adapter,
            order_rejections=order_rejections,
        )
        lease_validity = lease_validity_from_env(
            read_process_env(ENGINE_LEASE_FILE_ENV), read_process_env(ENGINE_LEASE_OWNER_UID_ENV)
        )
        loss_guard_sync, loss_guard_sync_required = loss_guard_sync_from_env(
            read_process_env(LOSS_GUARD_SYNC_FD_ENV),
            read_process_env(LOSS_GUARD_SYNC_REQUIRED_ENV),
        )
        loss_guard_gate: Optional[LossGuardFencedAdmission] = (
            LossGuardFencedAdmission(
                venue.order_admission,
                loss_guard_sync,
                required=loss_guard_sync_required,
            )
            if (loss_guard_sync is not None or loss_guard_sync_required)
            else None
        )
        admission: OrderAdmissionGate = (
            venue.order_admission if loss_guard_gate is None else loss_guard_gate
        )
        if lease_validity is not None:
            admission = LeaseFencedAdmission(
                admission, lease_validity, lambda: datetime.now(timezone.utc)
            )
        execution_adapter = LiveAdapter(
            execution_engine=execution_engine,
            state_manager=wiring.state_manager,
            order_admission=admission,
            policy=venue.policy,
            pacing=LiveAdapterPacing(
                fill_timeout_seconds=venue.fill_timeout_seconds,
                poll_interval_seconds=venue.order_poll_interval_seconds,
                sleeper=io.sleeper,
                clock=io.monotonic,
            ),
        )

        def reconciler(engine: TradingEngine) -> None:
            if loss_guard_gate is not None:
                loss_guard_gate.bind_state_provider(engine.loss_guard_state)
            if loss_guard_sync is not None:
                engine.bind_loss_guard_sync(loss_guard_sync)
            execution_adapter.reconcile_at_startup(engine)
            startup_reconciler(engine)
            execution_adapter.bind_comparison_engine(engine, list(engine.account_comparisons))
            state_manager.save_customer_orders(
                [order.exchange_order_id for order in engine.customer_orders]
            )

        drain_then = wiring.drain_hook
        if loss_guard_sync is not None:
            drain_then = _close_sync_on_drain(loss_guard_sync, drain_then)

        return cls(
            order_rejections=order_rejections,
            execution_capability="live_exchange",
            execution_adapter=execution_adapter,
            state_manager=wiring.state_manager,
            recorder=wiring.recorder,
            trade_intent_routing=None,
            execution_engine=execution_engine,
            startup_gate=wiring.startup_gate,
            startup_reconciler=reconciler,
            drain_hook=resting_order_drain_hook(execution_adapter.cancel_all_resting, drain_then),
            price_sync_hook=None,
            after_data_connect_hook=None,
            instrument_registration_hook=wiring.instrument_registration_hook,
            venue_constraints=(
                ExecutionEngineVenueConstraints(execution_engine)
                if venue.venue_reports_order_constraints
                else (WholeShareEquityConstraints() if venue.whole_share_only else None)
            ),
            periodic_venue_check=venue.periodic_venue_check,
            loss_guard_sync=loss_guard_sync,
        )

    @property
    def requires_state_recovery(self) -> bool:
        return self.state_manager is not None


def _close_sync_on_drain(
    sync_client: ClosableLossGuardSyncPort,
    then: Optional[EngineHook],
) -> EngineHook:
    def _drain(engine: TradingEngine) -> None:
        try:
            if then is not None:
                then(engine)
        finally:
            sync_client.close()

    return _drain


def resting_order_drain_hook(
    cancel_all_resting: Callable[[], list[str]],
    then: Optional[EngineHook] = None,
) -> EngineHook:
    """Build the live drain hook that cancels resting broker orders on stop.

    ``then`` is a caller-supplied drain hook, run AFTER cancellation. Live
    capabilities compose rather than default (``drain_hook or this``) so that a
    caller wanting its own drain hook cannot silently displace order
    cancellation — the failure mode there is invisible and the loss is resting
    live orders. It runs even when cancellation raises: a caller's own cleanup
    (the Polymarket funder lease, for one) must not be skipped because the venue
    cancel failed, and ``then`` itself is responsible for not masking that error.

    A cancellation the venue does not confirm is logged at ERROR rather than
    raised: ``V3Runner.stop()`` wraps ``engine.stop()`` in a broad
    ``except Exception`` that would flatten the detail into one generic line,
    and raising would also skip the final portfolio snapshot. Shutdown
    continues, but it never reports a clean stop — the ids that may still be
    resting are named in the log.
    Stopping a live engine must not leave orders resting untracked at the venue.
    Every live capability drains through here before the engine declares itself stopped.
    """

    def _drain(engine: TradingEngine) -> None:
        try:
            unconfirmed = cancel_all_resting()
            if unconfirmed:
                logger.error(
                    "live_stop_resting_orders_uncancelled",
                    extra={
                        "engine_order_ids": unconfirmed,
                        "uncancelled_count": len(unconfirmed),
                    },
                )
        finally:
            if then is not None:
                then(engine)

    return _drain


def realtime_market_rule_policy(config: RivusConfig) -> str:
    """Resolve market rules at the typed paper/live boundary.

    The A-share rule ledger is a simulation capability. Live execution keeps the frozen ``none``
    policy until a broker-backed live contract is approved. This is a venue simulation (paper models
    A-share exchange rules the live broker enforces itself), not a risk gate.
    """
    if not ExecutionMode.is_realtime_value(config.mode):
        raise ValueError(
            f"realtime_market_rule_policy requires mode='paper' or 'live', got {config.mode!r}"
        )
    require_one_currency(config.instruments)
    return "none" if ExecutionMode(config.mode).routes_to_venue else config.market_rule_policy


def realtime_pre_trade_limits(config: RivusConfig) -> PreTradeLimits:
    """Resolve pre-trade limits at the typed paper/live boundary.

    Returns ``config.limits`` verbatim for every realtime mode (paper, confirm, live).
    ``VenueDescriptor.supports_short`` is a broker/venue property checked fail-closed at
    launch preflight (rejecting a long/short strategy targeting a long-only broker) and in
    live broker adapters — paper never silently rewrites ``limits.allow_short`` to False.
    """
    if not ExecutionMode.is_realtime_value(config.mode):
        raise ValueError(
            f"realtime_pre_trade_limits requires mode='paper' or 'live', got {config.mode!r}"
        )
    return config.limits


def _hosted_paper_state_manager() -> Optional[StateStore]:
    """WAL for a hosted paper engine.

    ``RIVUS_ENGINE_ID`` is the dispatch job id, already passed into the
    sandboxed child. Absent that id (unit tests, unmanaged CLI) the paper
    book stays memory-only — same as before engine ids.
    """
    engine_id = (read_process_env("RIVUS_ENGINE_ID") or "").strip()
    if not engine_id:
        return None

    return require_live_io().open_state_store(engine_state_dir(engine_id))


def account_equity_gate(
    config: RivusConfig, venue: VenueId, adapter: object
) -> AccountEquityCeilingGate:
    """The per-order account-equity gate (ceiling option B) for an engine-signed venue's
    adapter. An adapter that cannot read its account has no way to check an order, so the
    engine does not start: a missing check is never skipped."""
    if not isinstance(adapter, AccountSnapshotReader):
        raise TypeError(
            f"{venue} live engine: the adapter offers no account snapshot read, so its "
            "orders cannot be checked against the account's own equity"
        )
    return AccountEquityCeilingGate(venue, config.limits, adapter)


def exchange_adapter_components(
    config: RivusConfig,
    runner: LiveRunner,
    recorder: Optional[LiveRecorder],
    state_manager: StateStore,
) -> RealtimeRuntimeComponents:
    """Live components for the exchange named by ``config.exchange``."""
    exchange_adapter = runner._create_exchange_adapter()
    if not isinstance(exchange_adapter, StartupInstrumentReconciler):
        raise TypeError(
            f"{config.exchange} live engine: the adapter offers no instrument startup "
            "reconcile, so the engine cannot be seeded with the venue's holdings"
        )
    reconciler_adapter = exchange_adapter
    engine_instruments = list(config.instruments)

    def _reconciler(engine: TradingEngine) -> None:
        reconciler_adapter.reconcile_at_startup(engine, engine_instruments)

    return RealtimeRuntimeComponents.live(
        exchange_adapter=exchange_adapter,
        wiring=EngineWiring(
            state_manager=state_manager, recorder=recorder, startup_reconciler=_reconciler
        ),
        venue=LiveVenueSettings(
            fill_timeout_seconds=config.fill_timeout_seconds,
            order_admission=account_equity_gate(
                config,
                require_venue_descriptors().declarable_venue(config.exchange),
                exchange_adapter,
            ),
        ),
    )


def create_runtime_components(
    *,
    config: RivusConfig,
    runner: LiveRunner,
    recorder: Optional[LiveRecorder] = None,
    trade_intent_routing: Optional[TradeIntentRouting] = None,
    confirm_wiring: Optional[ConfirmWiring] = None,
) -> RealtimeRuntimeComponents:
    """Construct the sole paper/live/confirm capability boundary for ``RealtimeRunner``.

    ``confirm_wiring`` is read only by confirm mode, which refuses to build without it.
    """
    if config.mode not in ExecutionMode:
        raise ValueError(
            "create_runtime_components requires mode='paper', 'live' or 'confirm', got "
            f"{config.mode!r}"
        )
    mode = ExecutionMode(config.mode)
    # Refused before any venue stack is built. Dropping the routing would let a plain
    # LiveAdapter send the orders the user expects their own agent to approve and place.
    if trade_intent_routing is not None and mode is not ExecutionMode.PAPER:
        raise ValueError(ROUTING_IS_PAPER_ONLY)
    if mode is ExecutionMode.PAPER:
        venue_fees = None
        if config.fee_model is not None and config.fee_model.kind is FeeModelKind.VENUE_SCHEDULE:
            venue_fees = require_paper_venue_fees_builder()(runner)
        fill_modelling = resolve_fill_modelling(
            config.exchange, config.max_participation_rate, config.thin_bar_min_volume
        )
        components = RealtimeRuntimeComponents.paper(
            fills=SimulatedFillSettings(
                fees_maker_bps=config.resolved_maker_fees_bps,
                fees_taker_bps=config.fees_bps,
                slippage_bps=config.slippage_bps,
                fee_model=config.fee_model,
                max_participation_rate=fill_modelling.max_participation_rate,
                thin_bar_min_volume=fill_modelling.thin_bar_min_volume,
                fill_volume_basis=config.fill_volume_basis,
                limit_fill_policy=config.limit_fill_policy,
                fee_model_by_prefix=config.fee_model_by_prefix,
                slippage_bps_by_prefix=config.slippage_bps_by_prefix,
                max_participation_rate_by_prefix=config.max_participation_rate_by_prefix,
            ),
            venue_order_rules=config.venue_order_rules,
            fee_rates=None if venue_fees is None else venue_fees.fee_rates,
            trade_intent_routing=trade_intent_routing,
            wiring=EngineWiring(
                state_manager=_hosted_paper_state_manager(),
                recorder=recorder,
                instrument_registration_hook=(
                    None if venue_fees is None else venue_fees.registration_hook
                ),
            ),
        )
        components = replace(components, placement_clock=partial(datetime.now, timezone.utc))
    elif mode is ExecutionMode.LIVE:
        components = _live_runtime_components(config, runner, recorder)
    elif mode is ExecutionMode.CONFIRM:
        if confirm_wiring is None:
            raise ConfirmLaunchRefusedError(
                "confirm mode needs an engine proposal port; none was supplied"
            )
        components = _confirm_runtime_components(config, recorder, confirm_wiring)
    elif mode is ExecutionMode.BACKTEST:
        raise ValueError(
            "create_runtime_components requires mode='paper', 'live' or 'confirm', got "
            f"{config.mode!r}"
        )
    else:
        assert_never(mode)
    # The seam invariant: only a mode that asks the user to approve each order gets the gate.
    if mode.requires_order_approval != (components.execution_capability == "live_confirm"):
        raise ValueError(
            f"mode {mode.value!r} built execution capability {components.execution_capability!r}"
        )
    return components


def _confirm_runtime_components(
    config: RivusConfig,
    recorder: Optional[LiveRecorder],
    wiring: ConfirmWiring,
) -> RealtimeRuntimeComponents:
    """The live stack for a confirm-eligible venue with a ``ConfirmGateAdapter`` over its
    ``LiveAdapter``; its startup reconcile then supersedes the unsent proposals a restart
    orphaned. The engine's ``LiveAdapter`` has no venue access (see
    the venue's confirm builder)."""
    venue = resolve_config_execution_venue(
        exchange=config.exchange,
        instruments=config.instruments,
        selected_execution_venue=config.selected_execution_venue,
        declares_prediction_universe=bool(config.prediction_universes),
    )
    if venue not in require_venue_descriptors().confirm_venues():
        raise ConfirmLaunchRefusedError(f"confirm mode does not support the {venue!r} venue")
    live = require_live_venue_builders().confirm[venue](config, recorder)
    inner = live._live_adapter()
    if inner is None or live.startup_reconciler is None:
        raise ValueError("a confirm engine needs the venue's LiveAdapter and startup reconciler")
    inner.set_compare_instruments(config.instruments)
    gate = ConfirmGateAdapter(
        inner,
        wiring.port,
        user_id=wiring.user_id,
        engine_id=wiring.engine_id,
        clock=wiring.clock,
    )
    venue_reconciler = live.startup_reconciler

    def reconciler(engine: TradingEngine) -> None:
        venue_reconciler(engine)
        gate.reconcile_proposals_at_startup(engine)

    return replace(
        live,
        execution_capability="live_confirm",
        execution_adapter=gate,
        startup_reconciler=reconciler,
    )


def _live_runtime_components(
    config: RivusConfig, runner: LiveRunner, recorder: Optional[LiveRecorder]
) -> RealtimeRuntimeComponents:

    # Before any credential is read: every live venue below (OKX and Coinbase from the
    # process/owner env, Polymarket CLOB from POLY_*, Robinhood) builds an
    # adapter that can place real orders. Deployed engine processes receive RIVUS_ENV.
    require_deployed_env_for(f"{config.exchange} live engine")

    # The venue selection is factored out so the worker parent can reach the
    # same answer before launching the engine — it scopes broker-only controls
    # to the venue that actually receives orders, and a second, independently
    # derived copy of this decision would fail silently, every health signal green.
    execution_venue = resolve_config_execution_venue(
        exchange=config.exchange,
        instruments=config.instruments,
        selected_execution_venue=config.selected_execution_venue,
        declares_prediction_universe=bool(config.prediction_universes),
    )
    # Live Polymarket reads the venue's own per-token minimum; a promoted
    # backtest/paper config may still carry the static minimum it simulated with.
    # Refuse it before the state store creates the state dir/lock or any credential,
    # adapter is touched.
    if (
        require_venue_descriptors().execution_venue_serves(
            execution_venue, VenueAssetClass.PREDICTION
        )
        and config.venue_order_rules.min_order_size is not None
    ):
        raise StaticMinimumOnLiveVenueError(
            "live Polymarket reads the minimum order size from the venue per token; "
            f"venue_order_rules.min_order_size={config.venue_order_rules.min_order_size} "
            "must be unset (null) in a live config"
        )
    if config.venue_declaration_policy is None:
        raise LiveVenueDeclarationMissingError(
            f"live engine {config.strategy_name!r} on {config.exchange!r} (execution venue "
            f"{execution_venue!r}) carries no venue_declaration_policy"
        )
    state_manager = require_live_io().open_state_store(live_state_dir(config.strategy_name))
    return require_live_venue_builders().live[execution_venue](
        config, runner, recorder, state_manager
    )
