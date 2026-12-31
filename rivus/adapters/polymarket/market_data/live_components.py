"""Live components for the one Polymarket direct execution path (``POLYMARKET_DIRECT``).

The engine child entry passes it as ``RunWiring.live_components``, so no other process imports
this module's order-signing client;
``rivus.core.trading.realtime.runtime_components`` calls it
for a Polymarket direct live engine and never builds the Polymarket stack itself.
"""

from __future__ import annotations

import atexit
import logging
import threading
import time
import uuid
from decimal import Decimal
from functools import partial
from typing import TYPE_CHECKING, Callable, Mapping, Optional

from rivus.adapters.polymarket.descriptor import POLYMARKET_VENUE_ID
from rivus.adapters.polymarket.discovery.capture_priceable_fee_schedule import (
    capture_priceable_fee_schedule,
)
from rivus.adapters.polymarket.trading.constant import (
    VENUE_HOLDINGS_RETRY_INITIAL_SECONDS,
    VENUE_HOLDINGS_RETRY_MAX_EXPONENT,
    VENUE_HOLDINGS_RETRY_MAX_SECONDS,
)
from rivus.adapters.polymarket.trading.exchange_adapter import (
    PolymarketExchangeAdapter,
    PolymarketExecutionSpec,
)
from rivus.adapters.polymarket.trading.funder_lease import (
    POLYMARKET_FUNDER_LEASE_PK,
    PolymarketFunderLease,
    adopted_polymarket_funder_lease,
    build_polymarket_funder_lease,
    configured_polymarket_funder,
)
from rivus.adapters.polymarket.trading.types import ReconcileRetry
from rivus.core.contracts.exchange import declares_game_market, is_schedule_driven
from rivus.core.infra.failures.capture import log_emitter, log_failure
from rivus.core.infra.failures.closed import attempt
from rivus.core.market_data import paths as market_data_paths
from rivus.core.market_data.fields.ingestion.coordination_claims import CoordinationClaims
from rivus.core.prediction_markets.contracts.types import DiscoveredMarket
from rivus.core.prediction_markets.discovery.catalog_fee_rate_source import (
    RefreshableCatalogFeeRateSource,
    durable_fee_rate_source,
)
from rivus.core.prediction_markets.discovery.constant import GAMMA_API_HOST
from rivus.core.prediction_markets.discovery.venue_fee_schedule_store import VenueFeeScheduleStore
from rivus.core.trading.engine.execution.live_adapter import LiveAdapterPolicy
from rivus.core.trading.engine.fee.rate_source import (
    BoundedLogOnce,
    FeeSchedulePreflightError,
    ensure_fee_schedules,
)
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.execution.constant import POSITIONS_SIZE_THRESHOLD_SEED
from rivus.core.trading.live.constant import DECLINE_LOG_MAX_INSTRUMENTS
from rivus.core.trading.live.io import StateStore
from rivus.core.trading.realtime.instrument_activation import InstrumentActivation
from rivus.core.trading.realtime.runtime_components import (
    EngineWiring,
    LiveVenueSettings,
    RealtimeRuntimeComponents,
    account_equity_gate,
)

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig
    from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
        PredictionContractSpec,
    )
    from rivus.core.trading.realtime.live_recorder import LiveRecorder
    from rivus.core.trading.realtime.live_runner import LiveRunner

logger = logging.getLogger(__name__)


def polymarket_live_components(
    config: RivusConfig,
    runner: LiveRunner,
    recorder: Optional[LiveRecorder],
    state_manager: StateStore,
    *,
    coordination_backend: Callable[[str], CoordinationClaims | None],
) -> RealtimeRuntimeComponents:
    """Live components for the one Polymarket direct execution path."""
    hooks = _PolymarketLiveHooks(config, runner, coordination_backend)
    adapter = hooks.adapter
    # Ledger AND routing state from one venue read; a
    # failed read raises, so the engine does not start.
    return RealtimeRuntimeComponents.live(
        exchange_adapter=adapter,
        wiring=EngineWiring(
            state_manager=state_manager,
            recorder=recorder,
            startup_reconciler=hooks.startup,
            instrument_registration_hook=hooks.register,
            drain_hook=hooks.drain,
        ),
        venue=LiveVenueSettings(
            venue_reports_order_constraints=True,
            fill_timeout_seconds=config.fill_timeout_seconds,
            periodic_venue_check=adapter.poll_holdings_drift,
            order_admission=account_equity_gate(config, POLYMARKET_VENUE_ID, adapter),
            policy=LiveAdapterPolicy(holdings_lag_fills=True),
        ),
    )


class _PolymarketLiveHooks:
    """The startup, registration and drain hooks of one Polymarket live engine, and the
    fee, discovery and funder-lease state they share.

    ONE Polymarket live-execution path. Static, config-time contract specs (the BTC
    direction family) stay exactly as they are: ``_resolved_contract_specs`` is read,
    never written, from here.
    """

    def __init__(
        self,
        config: RivusConfig,
        runner: LiveRunner,
        coordination_backend: Callable[[str], CoordinationClaims | None],
    ) -> None:
        self._config = config
        self._runner = runner
        self._coordination_backend = coordination_backend
        # A market discovered mid-stream has no spec at config time. The registration hook
        # is the only writer of both maps: ``_discovered_markets`` holds every one seen
        # (retry and fee bookkeeping), ``_discovered_specs`` only those the adapter may route.
        self._discovers_markets = is_schedule_driven(
            config.mode, config.prediction_universes
        ) or declares_game_market(config.mode, config.prediction_universes)
        self._discovered_markets: dict[str, DiscoveredMarket] = {}
        # Condition ids whose CURRENT schedule was captured and saved in this run: the only
        # ones the shared snapshot may price. A stored row from an earlier run must never
        # price a market whose current row was refused or not saved.
        self._discovered_conditions: dict[str, str] = {}
        self._discovered_specs: dict[str, DiscoveredMarket] = {}
        # Validate the funder BEFORE constructing the adapter: the adapter's
        # CLOB client reads POLY_FUNDER_ADDRESS eagerly in ``__init__``, so an
        # unset setting would otherwise raise a bare KeyError from the venue
        # rather than this module's typed error. The resolved value is captured
        # here because the adapter's client captured the same value at
        # construction; a later env change cannot retroactively retarget the
        # lease.
        self._funder = configured_polymarket_funder()
        # The live adapter cannot price a fill it has no schedule for,
        # and there is no fallback rate. Read the durable store ONCE here and hand
        # the resulting source to the adapter; the startup preflight then
        # refuses the start when any configured instrument is unmetered, BEFORE
        # the funder lease is taken.
        #
        # The source is refreshable: a rolling successor is resolved AFTER this
        # snapshot and must not be permanently DEFERRED, so instrument
        # registration refreshes the snapshot from the current resolver and one
        # store read (the capture path may already have appended its schedule).
        # The fill path never reads storage — it prices from the in-memory
        # snapshot.
        #
        # ONE shared source: the static catalog resolver, plus an explicit
        # instrument->condition resolver for discovered markets (empty at startup).
        # Later refreshes from either resolver keep the other's entries.
        startup_snapshot = durable_fee_rate_source(
            storage_backend=market_data_paths.get_storage_backend(),
            contract_specs=self._static_contract_specs(),
            instrument_conditions={} if self._discovers_markets else None,
            expected_host=GAMMA_API_HOST,
        )
        self._fee_rates = RefreshableCatalogFeeRateSource(startup_snapshot)
        # Instruments whose fee coverage the refreshed snapshot must never
        # silently lose: everything the construction snapshot preflighted counts
        # as registered from the start and successors join on ACTIVATED. It is
        # pruned to the live catalog on every registration, but that catalog is
        # APPEND-ONLY today (``runner._resolved_contract_specs`` never shrinks),
        # so a retired contract stays in this set for the process lifetime: a
        # known limit, bounded by the contracts this engine ever traded, never
        # grown per event. No new view of venue facts is created.
        self._fee_protected_instruments: set[str] = set(self._static_contract_specs())
        # A configured instrument whose venue fee cannot be priced
        # no longer refuses the whole engine at start-up (owner direction: do not
        # block trading, warn instead). It stays in ``contract_specs`` — removing
        # it would also remove it from the startup VENUE reconcile, hiding a
        # position already held in that market — and the adapter instead declines
        # its orders before routing (``unpriced_instruments``). Never a fallback
        # rate, never a venue fill that only fails when the fee is booked. The
        # instrument becomes tradeable when a capture prices it (registration
        # ACTIVATEs it and discards the entry).
        self._unpriced_fee_instruments: set[str] = set()
        # The fee bookkeeping is shared by two registration callers (the rolling
        # coordinator and the streaming loop) and the hook runs OUTSIDE the
        # engine's state lock. Held only around these in-memory dict/set
        # operations, never across the store read or ``ensure_fee_schedules``:
        # an unsynchronized ``intersection_update`` during iteration raises
        # "set changed size during iteration", and the retry check-then-act could
        # duplicate a full store read.
        self._fee_state_lock = threading.Lock()
        # Registration refreshes the fee snapshot, bounded by the holdings-check
        # retry shape (5s -> 300s): a DEFERRED instrument is re-registered on every
        # event, and a full ``load_latest()`` per event would be an unbounded read storm.
        self._fee_refresh_retries: dict[str, ReconcileRetry] = {}
        self._refresh_failure_logged = BoundedLogOnce()
        self._refresh_rejected_logged = BoundedLogOnce()
        self._unmetered_registration_logged = BoundedLogOnce()
        self._capture_refused_logged = BoundedLogOnce()
        self._tokens_unresolved_logged = BoundedLogOnce()
        self._retire_listener_attached = False
        # What the hooks need after ``startup``: the engine, and the funder lease
        # so the drain hook can release it without re-deriving the claim.
        self._engine: TradingEngine | None = None
        self._lease: PolymarketFunderLease | None = None
        self.adapter = PolymarketExchangeAdapter(
            contract_specs=self._contract_specs,
            fee_rates=self._fee_rates,
            unpriced_instruments=self._unpriced_instruments,
        )

    def _static_contract_specs(self) -> dict[str, PredictionContractSpec]:
        return dict(self._runner._resolved_contract_specs or {})

    def _contract_specs(self) -> dict[str, PolymarketExecutionSpec]:
        composed: dict[str, PolymarketExecutionSpec] = dict(self._static_contract_specs())
        composed.update(self._discovered_specs)
        return composed

    def _unpriced_instruments(self) -> frozenset[str]:
        """The instruments the adapter must refuse to send an order for."""
        with self._fee_state_lock:
            return frozenset(self._unpriced_fee_instruments)

    @staticmethod
    def _release_lease(lease: PolymarketFunderLease, *, context: str) -> None:
        # Release must never mask the stop/startup failure it accompanies;
        # a failed release leaves the claim to its TTL.
        log_failure(
            "polymarket_live.release_lease",
            lease.release,
            log_emitter(
                logger,
                "polymarket_funder_lease_release_failed",
                {"funder_tail": lease.funder_tail, "owner": lease.owner, "context": context},
                logging.WARNING,
            ),
        )

    # -- startup and stop -----------------------------------------------------------------

    def startup(self, engine: TradingEngine) -> None:
        unmetered = self._mark_unmetered_at_startup()
        lease = self._claim_funder()
        self._engine = engine
        self._lease = lease
        try:
            # A discovery-only universe is empty at startup: each market's registration
            # seeds its own routing state and ledger, so startup has nothing
            # to read and must not refuse to start on a venue read.
            if self._discovers_markets and not self._contract_specs():
                logger.info(
                    "polymarket_startup_reconcile_skipped_empty_catalog",
                    extra={"strategy_name": self._config.strategy_name},
                )
            else:
                self.adapter.reconcile_at_startup(engine)
        except Exception:
            # A startup that failed must not keep the funder claimed. The
            # release is best-effort so it cannot mask the reconcile error.
            self._release_lease(lease, context="startup_reconcile_failed")
            raise
        self._refuse_unmetered_holding(engine, unmetered, lease)
        atexit.register(partial(self._release_lease, lease, context="atexit"))

    def _mark_unmetered_at_startup(self) -> tuple[tuple[str, str], ...]:
        """Warn, do not block (owner direction): a configured instrument whose venue fee has no
        captured, host-matching, taker-priced schedule does not refuse the engine. It is named in
        ONE warning and the adapter declines its orders before routing, so no order is ever sent for
        a fill that could only fail when its fee is booked. Nothing is substituted or guessed: there
        is no fallback fee rate.
        """

        unmetered: tuple[tuple[str, str], ...] = ()
        try:
            ensure_fee_schedules(self._fee_rates, self._static_contract_specs())
        except FeeSchedulePreflightError as exc:
            unmetered = tuple(exc.unmetered)
        if not unmetered:
            return unmetered
        capped = unmetered[:DECLINE_LOG_MAX_INSTRUMENTS]
        with self._fee_state_lock:
            self._unpriced_fee_instruments.update(i for i, _ in unmetered)
            # An unpriced instrument cannot activate, so it must not pin
            # the refresh guard: leaving it protected would make the guard
            # refuse every later refresh, freezing the snapshot so no
            # rolling successor could ever activate.
            self._fee_protected_instruments.difference_update(self._unpriced_fee_instruments)
        logger.warning(
            "polymarket_live_fee_schedules_unmetered",
            extra={
                "n_instruments": len(unmetered),
                "instrument_ids": [instrument_id for instrument_id, _ in capped],
                "truncated": len(unmetered) > len(capped),
                "detail": "; ".join(
                    f"{instrument_id}: {reason}" for instrument_id, reason in capped
                ),
                "consequence": (
                    "these instruments are excluded from order submission and every "
                    "order for them is declined; the engine starts and trades the rest"
                ),
            },
        )
        return unmetered

    def _claim_funder(self) -> PolymarketFunderLease:
        # A sandboxed child adopts the lease its credentialed parent holds;
        # every other engine process claims the funder itself.
        adopted_lease = adopted_polymarket_funder_lease(self._funder)
        if adopted_lease is not None:
            lease = adopted_lease
            owner = adopted_lease.owner
        else:
            owner = uuid.uuid4().hex
            lease = build_polymarket_funder_lease(
                self._coordination_backend(POLYMARKET_FUNDER_LEASE_PK), self._funder, owner=owner
            )
            lease.acquire()
        logger.info(
            "polymarket_funder_lease_acquired",
            extra={"funder_tail": self._funder[-4:], "owner": owner},
        )
        return lease

    def _refuse_unmetered_holding(
        self,
        engine: TradingEngine,
        unmetered: tuple[tuple[str, str], ...],
        lease: PolymarketFunderLease,
    ) -> None:
        """The ONE case that still refuses the start: a held position in a
        market whose fee cannot be priced. Without this the position would
        be unmanageable — its protective exits decline as unreconciled —
        and the ledger/venue conflict barrier would be
        skipped for exactly that instrument. Checked AFTER the venue
        reconcile, so a position that exists only at the venue (a lost WAL,
        a renamed strategy, a position opened outside this engine) is seen
        too, not just a ledger-recovered one.
        """

        held = tuple(
            (instrument_id, reason)
            for instrument_id, reason in unmetered
            if abs(engine._tracker.get_position_quantity(instrument_id))
            >= POSITIONS_SIZE_THRESHOLD_SEED
        )
        dust = tuple(
            instrument_id
            for instrument_id, _reason in unmetered
            if Decimal("0")
            < abs(engine._tracker.get_position_quantity(instrument_id))
            < POSITIONS_SIZE_THRESHOLD_SEED
        )
        if dust:
            logger.warning(
                "polymarket_live_fee_schedules_unmetered_dust",
                extra={
                    "instrument_ids": list(dust),
                    "detail": (
                        "sub-minimum ledger residuals in markets with no fee schedule; "
                        "the venue cannot report a holding this small, so they are kept "
                        "for the operator rather than blocking the engine"
                    ),
                },
            )
        if held:
            logger.error(
                "polymarket_live_fee_schedules_unmetered_holding",
                extra={
                    "n_instruments": len(held),
                    "instrument_ids": [instrument_id for instrument_id, _ in held],
                    "detail": "; ".join(f"{i}: {r}" for i, r in held),
                    "consequence": (
                        "the engine refuses to start: a live position in a market whose "
                        "fee cannot be priced would be stranded unreconciled"
                    ),
                },
            )
            self._release_lease(lease, context="startup_unmetered_holding")
            raise FeeSchedulePreflightError(held)

    def drain(self, engine: TradingEngine) -> None:
        # ``UnifiedRealtimeEngine.stop()`` runs this through the composed
        # drain hook, after resting-order cancellation (and even when that
        # cancellation raises -- see ``resting_order_drain_hook``).
        if self._lease is None:
            return
        self._release_lease(self._lease, context="engine_stop")

    # -- fee coverage -----------------------------------------------------------------------

    def _defer_fee_refresh(self, instrument_id: str) -> None:
        """No new fee-store read for this instrument before the next attempt."""
        with self._fee_state_lock:
            previous = self._fee_refresh_retries.get(instrument_id)
            attempts = 1 if previous is None else previous.attempts + 1
            exponent = min(attempts - 1, VENUE_HOLDINGS_RETRY_MAX_EXPONENT)
            delay = min(
                VENUE_HOLDINGS_RETRY_INITIAL_SECONDS * 2**exponent,
                VENUE_HOLDINGS_RETRY_MAX_SECONDS,
            )
            self._fee_refresh_retries[instrument_id] = ReconcileRetry(
                attempts=attempts, next_attempt_at=time.monotonic() + delay
            )

    def _snapshot_fee_error(self, instrument_id: str) -> Optional[FeeSchedulePreflightError]:
        """The in-memory snapshot's refusal for ``instrument_id``, or None."""

        try:
            ensure_fee_schedules(self._fee_rates, (instrument_id,))
        except FeeSchedulePreflightError as exc:
            return exc
        return None

    def _protected_now(self) -> frozenset[str]:
        with self._fee_state_lock:
            return frozenset(self._fee_protected_instruments)

    def _prune_retired_fee_coverage(self, catalog: Mapping[str, object]) -> None:
        """Drop instruments that left the catalog from every protected set.

        The shared source's lock is taken OUTSIDE ``_fee_state_lock``: it is held
        across a store read by a refresh, so it is only taken when something retired.

        Retirement is tied to 'no position held': an id leaves the catalog only
        after the rolling coordinator pruned it flat (``_flat``), so a retired id
        no longer needs the veto.

        The retire decision is made under ``_fee_state_lock`` but the discard runs under
        the source's lock: ``_protected_now`` is re-read there, so an activation that
        raced in between keeps its protection whether or not the catalog can shrink.
        """
        with self._fee_state_lock:
            retired = self._fee_protected_instruments - catalog.keys()
            self._fee_protected_instruments.difference_update(retired)
        if retired:
            self._fee_rates.discard_activated(retired, still_protected=self._protected_now)

    def _claim_fee_refresh(
        self, instrument_id: str, catalog: Mapping[str, object]
    ) -> tuple[tuple[str, ...], bool]:
        """Under the lock: prune, honour backoff, and claim the one store read.

        Returns ``(protected_instrument_ids, claim)``: ``claim`` is True when
        this caller must perform the refresh, False when the snapshot already
        prices the instrument or another caller holds the in-flight window.
        """
        with self._fee_state_lock:
            for stale in set(self._fee_refresh_retries) - set(catalog):
                del self._fee_refresh_retries[stale]
            if self._snapshot_fee_error(instrument_id) is None:
                return (), False
            retry = self._fee_refresh_retries.get(instrument_id)
            if retry is not None and time.monotonic() < retry.next_attempt_at:
                return (), False
            # Claim before releasing the lock: a concurrent registration for
            # the same instrument then sees the open window and performs no
            # second store read.
            self._fee_refresh_retries[instrument_id] = ReconcileRetry(
                attempts=1,
                next_attempt_at=time.monotonic() + VENUE_HOLDINGS_RETRY_INITIAL_SECONDS,
            )
            return tuple(self._fee_protected_instruments), True

    def _activate_fee_coverage(self, instrument_id: str) -> None:
        with self._fee_state_lock:
            self._fee_protected_instruments.add(instrument_id)
            self._fee_refresh_retries.pop(instrument_id, None)
            # A capture priced this instrument, so the adapter may send its
            # orders again.
            self._unpriced_fee_instruments.discard(instrument_id)
        self._fee_rates.mark_activated(instrument_id)

    def _refresh_fee_snapshot(
        self,
        instrument_id: str,
        protected_instrument_ids: tuple[str, ...],
        *,
        contract_specs: Optional[Mapping[str, PredictionContractSpec]] = None,
        instrument_conditions: Optional[Mapping[str, str]] = None,
    ) -> bool:
        """One store read into the shared snapshot; ``True`` once it prices the instrument."""
        try:
            refreshed = attempt(
                "polymarket_live.fee_refresh",
                lambda: self._fee_rates.refresh(
                    storage_backend=market_data_paths.get_storage_backend(),
                    contract_specs=contract_specs,
                    instrument_conditions=instrument_conditions,
                    expected_host=GAMMA_API_HOST,
                    protected_instrument_ids=protected_instrument_ids,
                ),
                propagate=(FeeSchedulePreflightError,),
            )
        except FeeSchedulePreflightError as exc:
            # The rebuilt snapshot would un-meter an instrument this engine already
            # trades. The old snapshot stays in force; the registering instrument stays
            # DEFERRED rather than let a fill be the first to notice.
            if self._refresh_rejected_logged.first_time(instrument_id):
                logger.exception(
                    "polymarket_fee_refresh_rejected_unmeters_active_instrument",
                    extra={"instrument_id": instrument_id, "detail": str(exc)},
                )
            self._defer_fee_refresh(instrument_id)
            return False
        # durable-store I/O boundary; the next registration retries
        if refreshed.failure is not None:
            if self._refresh_failure_logged.first_time(instrument_id):
                logger.error(
                    "polymarket_registration_fee_refresh_failed",
                    extra={
                        "instrument_id": instrument_id,
                        "error_type": refreshed.failure.error_type,
                    },
                )
            self._defer_fee_refresh(instrument_id)
            return False
        unmetered = self._snapshot_fee_error(instrument_id)
        if unmetered is not None:
            if self._unmetered_registration_logged.first_time(instrument_id):
                logger.error(
                    "polymarket_registration_unmetered_fee_schedule",
                    extra={"instrument_id": instrument_id, "detail": str(unmetered)},
                )
            self._defer_fee_refresh(instrument_id)
            return False
        return True

    def _retire_market(self, instrument_id: str) -> None:
        """A completed market stops vetoing fee refreshes. Never unmetered."""
        with self._fee_state_lock:
            self._fee_protected_instruments.discard(instrument_id)
            self._fee_refresh_retries.pop(instrument_id, None)
        self._fee_rates.discard_activated((instrument_id,), still_protected=self._protected_now)

    # -- registration -----------------------------------------------------------------------

    def _price_discovered_market(self, market: DiscoveredMarket) -> bool:
        """Capture, persist and load ``market``'s fee schedule; ``False`` defers it.

        Persisted before it is priced: backtests and restarts read the durable store, so
        the market must not trade on a schedule the store does not have.
        """
        instrument_id = market.instrument_id
        catalog = {**self._contract_specs(), **self._discovered_markets}
        self._prune_retired_fee_coverage(catalog)
        protected_instrument_ids, claimed = self._claim_fee_refresh(instrument_id, catalog)
        if not claimed:
            return self._snapshot_fee_error(instrument_id) is None
        capture = capture_priceable_fee_schedule(market, expected_host=GAMMA_API_HOST)
        if capture.schedule is None:
            if self._capture_refused_logged.first_time(instrument_id):
                logger.error(
                    "polymarket_discovered_market_fee_schedule_refused",
                    extra={
                        "instrument_id": instrument_id,
                        "reason": capture.reason,
                        "detail": capture.detail,
                    },
                )
            self._defer_fee_refresh(instrument_id)
            return False
        schedule = capture.schedule
        # Retries are paced by the backoff window, so every failure is worth a log line.
        failed = log_failure(
            "runtime_components.persist_discovered_fee_schedule",
            lambda: VenueFeeScheduleStore(market_data_paths.get_storage_backend()).append(
                (schedule,)
            ),
            log_emitter(
                logger,
                "polymarket_discovered_market_fee_schedule_persist_failed",
                {"instrument_id": instrument_id},
                logging.ERROR,
            ),
        )
        if failed is not None:
            self._defer_fee_refresh(instrument_id)
            return False
        self._discovered_conditions[instrument_id] = schedule.condition_id
        return self._refresh_fee_snapshot(
            instrument_id,
            protected_instrument_ids,
            instrument_conditions=dict(self._discovered_conditions),
        )

    def _settle(self, instrument_id: str) -> bool:
        # Ledger and routing state from one venue read. A failed read never ends
        # the run: the instrument stays unreconciled and its next registration retries.
        return self.adapter.reconcile_registered_instrument(self._started_engine(), instrument_id)

    def _started_engine(self) -> TradingEngine:
        if self._engine is None:
            raise RuntimeError("a Polymarket instrument registered before the engine started")
        return self._engine

    def _register_discovered_market(self, market: DiscoveredMarket) -> InstrumentActivation:
        instrument_id = market.instrument_id
        if not market.yes_token_id or not market.no_token_id:
            if self._tokens_unresolved_logged.first_time(instrument_id):
                logger.error(
                    "polymarket_discovered_market_tokens_unresolved",
                    extra={"instrument_id": instrument_id},
                )
            return InstrumentActivation.DEFERRED
        self._discovered_markets[instrument_id] = market
        if self._snapshot_fee_error(instrument_id) is not None and not (
            self._price_discovered_market(market)
        ):
            return InstrumentActivation.DEFERRED
        # ``runner._data_client`` is assigned after the components are built, so the
        # listener attaches on the first discovered market.
        with self._fee_state_lock:
            if not self._retire_listener_attached:
                self._runner._data_client.add_market_retire_listener(self._retire_market)
                self._retire_listener_attached = True
        # Protected before the adapter can resolve it, then routable, then reconciled.
        self._activate_fee_coverage(instrument_id)
        self._discovered_specs[instrument_id] = market
        if not self._settle(instrument_id):
            return InstrumentActivation.DEFERRED
        # The one record of which token an order treats as YES.
        schedule = self._fee_rates.schedule_for(instrument_id)
        logger.info(
            "polymarket_discovered_market_registered",
            extra={
                "instrument_id": instrument_id,
                "condition_id": schedule.condition_id,
                "fee_type": schedule.fee_type,
                "fee_rate": str(schedule.rate),
                "yes_token": market.yes_token_id[:20],
                "no_token": market.no_token_id[:20],
                "tick_size": market.tick_size,
                "neg_risk": market.neg_risk,
            },
        )
        return InstrumentActivation.ACTIVATED

    def register(self, instrument_id: str) -> InstrumentActivation:
        catalog = self._static_contract_specs()
        if instrument_id not in catalog:
            return self._register_uncatalogued(instrument_id)
        seen = {**self._contract_specs(), **self._discovered_markets}
        self._prune_retired_fee_coverage(seen)
        protected_instrument_ids, refresh_claimed = self._claim_fee_refresh(instrument_id, seen)
        if refresh_claimed:
            # The startup snapshot cannot price this instrument (a rolling
            # successor resolved after it). Refresh from the current catalog
            # + one store read, unless the backoff window is still
            # open (registration is retried on every event, and a full
            # ``load_latest()`` per event would be an unbounded read storm).
            if not self._refresh_fee_snapshot(
                instrument_id,
                protected_instrument_ids,
                contract_specs=catalog,
            ):
                return InstrumentActivation.DEFERRED
        elif self._snapshot_fee_error(instrument_id) is not None:
            # One caller holds the in-flight refresh window; this registration
            # must not read the store behind it or reconcile on a stale
            # snapshot.
            return InstrumentActivation.DEFERRED
        # A rolling successor contract appears after startup; it is
        # reconciled before it can trade. A failed read never
        # ends the run: the instrument stays unreconciled and DEFERRED, so
        # its next registration retries (with the adapter's backoff). The
        # next registration also skips the store refresh (the snapshot now
        # prices this instrument), so reconciliation retries do no store refresh.
        # Activation itself (``_activate_fee_coverage``) takes the shared source's
        # refresh lock and can wait behind another resolver's in-flight store read.
        if not self._settle(instrument_id):
            return InstrumentActivation.DEFERRED
        self._activate_fee_coverage(instrument_id)
        return InstrumentActivation.ACTIVATED

    def _register_uncatalogued(self, instrument_id: str) -> InstrumentActivation:
        if self._discovers_markets and self._runner._data_client.discovers(instrument_id):
            market = self._runner._data_client.discovered_market(instrument_id)
            if market is not None:
                return self._register_discovered_market(market)
            if instrument_id not in self._discovered_specs:
                # Not loaded yet. ACTIVATED is terminal, so activating now would
                # never read the venue and would decline every exit.
                return InstrumentActivation.DEFERRED
            # Retired while its venue read was pending: keep retrying that read.
        # Reference price feeds (and any non-Polymarket instrument) have
        # no execution spec and no fee schedule to resolve. The adapter's own
        # reconciliation settles them as is; do not read the store for them.
        settled = self._settle(instrument_id)
        return InstrumentActivation.ACTIVATED if settled else InstrumentActivation.DEFERRED
