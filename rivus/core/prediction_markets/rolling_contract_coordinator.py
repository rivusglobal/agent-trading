"""Settlement-safe current/next Polymarket subscription maintenance."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Iterable, Mapping, Protocol

from rivus.core.infra.failures.closed import attempt
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.discovery.prediction_universe_filter import (
    NoCurrentDirectionContractError,
)

logger = logging.getLogger(__name__)


class RollingSubscriptionClient(Protocol):
    """Minimal structural contract ``RollingContractCoordinator`` needs from
    whatever owns the underlying subscription transport.
    """

    def subscribe_contracts(self, specs: Iterable[PredictionContractSpec]) -> None: ...

    def unsubscribe_contracts(self, instrument_ids: Iterable[str]) -> None: ...

    def fail_session(self, error: BaseException) -> None: ...

    @property
    def disconnect_requested(self) -> bool: ...


# "if an error repeats 5+, let it fail" (CLAUDE.md convention) was the
# original value here, and it was WRONG: at the default 30s refresh cadence,
# 5 consecutive failures is only ~2.5 minutes. ``_client`` IS the live
# ``PolymarketStreamingClient`` also carrying the real-time bar feed, and its
# ``fail_session`` fatally kills that client's read loop. That live
# client has its own reconnect budget -- ``reconnect_delay=5.0`` doubling per
# attempt up to ``reconnect_delay_cap=30.0``, for its default
# ``max_reconnects=60`` -- costing 5+10+20+(57*30) = 1745s, ~29 minutes,
# before it gives up on its own. Escalating (and fatally
# killing that same live client) 13x sooner than its own patience budget
# would forcibly abort a connection that might have self-healed on its own,
# well before a plausible single-venue outage (one observed outage
# lasted ~34 minutes) has any chance to clear -- directly undercutting the
# "self-heal through the whole outage" design. 60 mirrors the client's own
# ``max_reconnects=60``: at the 30s refresh cadence that is 1800s (30
# minutes), comfortably >= the client's ~29-minute budget, so the rollover
# coordinator's own escalation cannot plausibly fire first. This remains a
# real bound, not a silent infinite retry: a persistently, deterministically
# broken Gamma integration still escalates loudly once this many
# *consecutive* failures accrue (and ``_run_once`` keeps looping afterward —
# see its docstring).
_MAX_CONSECUTIVE_REFRESH_FAILURES = 60
_REFRESH_INTERVAL_SECONDS = 30.0
# A discovery that finds no current contract right at a boundary is retried this many
# times, this far apart, before the refresh gives up until the next cadence tick.
_ZERO_CURRENT_RETRY_INTERVAL_SECONDS = 1.0
_ZERO_CURRENT_MAX_RETRIES = 1


class StartedThread(Protocol):
    """The handle ``spawn_thread`` returns for a thread that is already running."""

    def is_alive(self) -> bool: ...

    def join(self, timeout: float | None = None) -> None: ...


SpawnThread = Callable[[Callable[[], None], str], StartedThread]


@dataclass(frozen=True)
class RolloverEngineHooks:
    """The engine callbacks a rollover drives: ``publish_specs`` (every spec, retired
    included), ``position_is_flat`` (gates pruning a retired spec), optional
    ``register_specs`` and ``prune_reconciliation_baseline`` (answers whether evicted).
    """

    publish_specs: Callable[[dict[str, PredictionContractSpec]], None]
    position_is_flat: Callable[[str], bool]
    register_specs: Callable[[dict[str, PredictionContractSpec]], None] | None = None
    prune_reconciliation_baseline: Callable[[str], bool] | None = None


class RollingContractCoordinator:
    """Refresh a bounded rolling strip off the market-data receiver thread."""

    def __init__(
        self,
        *,
        initial_specs: Mapping[str, PredictionContractSpec],
        discover: Callable[[datetime], Iterable[PredictionContractSpec]],
        streaming_client: RollingSubscriptionClient,
        spawn_thread: SpawnThread,
        engine_hooks: RolloverEngineHooks,
    ) -> None:
        self._specs = dict(initial_specs)
        # Every spec published to the engine, including retired ones while
        # their reconciliation baseline is still live — the engine needs a
        # retired spec's expiry to clamp gap reconciliation if a transport gap
        # is in flight, and future settlement of expired positions needs it too.
        # Pruned promptly once retired, expired, flat, and evicted via
        # ``prune_reconciliation_baseline`` (which returns False while
        # reconciliation is paused, deferring until resume).
        self._published_specs = dict(initial_specs)
        self._active_ids = {
            spec.instrument_id
            for spec in initial_specs.values()
            if spec.expiry > datetime.now(timezone.utc)
        }
        self._discover = discover
        self._client = streaming_client
        self._spawn_thread = spawn_thread
        self._publish_specs = engine_hooks.publish_specs
        self._register_specs = engine_hooks.register_specs
        self._position_is_flat = engine_hooks.position_is_flat
        self._prune_reconciliation_baseline = engine_hooks.prune_reconciliation_baseline
        self._refresh_interval = _REFRESH_INTERVAL_SECONDS
        self._zero_current_retry_interval = _ZERO_CURRENT_RETRY_INTERVAL_SECONDS
        self._zero_current_max_retries = _ZERO_CURRENT_MAX_RETRIES
        self._max_consecutive_refresh_failures = _MAX_CONSECUTIVE_REFRESH_FAILURES
        self._consecutive_refresh_failures = 0
        self._refresh_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: StartedThread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = self._spawn_thread(self._run, "polymarket-contract-rollover")

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)

    def refresh_once(self, now: datetime | None = None) -> None:
        at = now or datetime.now(timezone.utc)
        with self._refresh_lock:
            discovered = self._discover_with_zero_current_retry(at)
            if discovered is None:
                return
            new_by_id = self._validated_by_id(discovered)
            # Retry-idempotency invariant (verified, load-bearing): if
            # ``_register_specs`` raises (e.g. the recovery coordinator's
            # ambiguous-source check), this whole method — including this
            # ``additions`` computation — is safely re-entered on the next
            # ``refresh_once`` call for the same discovered set, because
            # neither branch below has mutated ``self._specs`` yet at the
            # point of the raise. ``_register_specs`` -> ``register_instrument``
            # is itself idempotent (membership-guarded), and
            # ``subscribe_contracts`` validates before mutating so a raise
            # never leaves the client half-subscribed. The one fragile link:
            # ``_register_specs``'s closure (``realtime_runner.py``) captures
            # ``self.runner._polymarket_historical_source`` by identity —
            # do not change that attribute to be reconstructed per call, or a
            # retry would route successive attempts to different route
            # objects and this idempotency guarantee breaks silently.
            additions = [spec for key, spec in new_by_id.items() if key not in self._specs]
            if additions:
                if self._register_specs is not None:
                    self._register_specs({spec.instrument_id: spec for spec in additions})
                self._client.subscribe_contracts(additions)
            with self._state_lock:
                self._specs.update(new_by_id)
                self._active_ids = set(new_by_id)
                self._published_specs.update(new_by_id)
                self._publish_specs(dict(self._published_specs))
            self._retire_flat_specs(at)
            self._prune_published_specs(at)

    def _discover_with_zero_current_retry(
        self, at: datetime
    ) -> list[PredictionContractSpec] | None:
        """The discovery at ``at``; ``None`` when the zero-current retry is exhausted or stopped."""
        discovered: list[PredictionContractSpec] | None = None
        for retry in range(self._zero_current_max_retries + 1):
            try:
                discovered = list(self._discover(at))
                break
            except NoCurrentDirectionContractError:
                # Gamma can briefly expose neither adjacent 15-minute
                # contract at the exact question-window boundary. Retry
                # only that zero-current state, always against the same
                # timestamp, so stale or future contracts cannot be chosen.
                if retry >= self._zero_current_max_retries:
                    logger.warning(
                        "rolling_contract_zero_current_retry_exhausted",
                        extra={
                            "reference_time": at.isoformat(),
                            "retries": self._zero_current_max_retries,
                        },
                    )
                    return None
                if self._wait_interrupted(self._zero_current_retry_interval):
                    return None
        assert discovered is not None
        return discovered

    @staticmethod
    def _validated_by_id(
        discovered: list[PredictionContractSpec],
    ) -> dict[str, PredictionContractSpec]:
        new_by_id = {spec.instrument_id: spec for spec in discovered}
        if len(new_by_id) != len(discovered):
            raise ValueError("Rolling discovery returned duplicate canonical instruments")
        token_ids = [spec.yes_token_id for spec in discovered]
        if any(not token for token in token_ids) or len(set(token_ids)) != len(token_ids):
            raise ValueError("Rolling discovery returned missing or duplicate YES tokens")
        if len(discovered) != 2:
            raise ValueError("Rolling discovery must return exactly current and next contracts")
        return new_by_id

    def _retire_flat_specs(self, at: datetime) -> None:
        retire = [
            spec
            for key, spec in self._specs.items()
            if key not in self._active_ids and spec.expiry <= at and self._position_is_flat(key)
        ]
        if retire:
            self._client.unsubscribe_contracts([spec.instrument_id for spec in retire])
            with self._state_lock:
                for spec in retire:
                    self._specs.pop(spec.instrument_id, None)
                # Retiring a spec only ends the SUBSCRIPTION here — it stays
                # published to the engine until the bounded-pruning check
                # below also considers it safe to drop.

    def _prune_published_specs(self, at: datetime) -> None:
        prunable = [
            spec
            for key, spec in self._published_specs.items()
            if key not in self._specs and spec.expiry <= at and self._position_is_flat(key)
        ]
        if prunable and self._prune_reconciliation_baseline is None:
            # A None callable means unbounded retention is back — loud
            # signal so a future call site that forgets the wiring cannot
            # silently reintroduce the growth this pruning bounds.
            logger.warning(
                "rolling_contract_prune_callback_unwired_specs_retained",
                extra={
                    "instrument_ids": [spec.instrument_id for spec in prunable],
                    "reference_time": at.isoformat(),
                },
            )
        if prunable and self._prune_reconciliation_baseline is not None:
            pruned_ids: list[str] = []
            with self._state_lock:
                for spec in prunable:
                    if self._prune_reconciliation_baseline(spec.instrument_id):
                        self._published_specs.pop(spec.instrument_id, None)
                        pruned_ids.append(spec.instrument_id)
                if pruned_ids:
                    self._publish_specs(dict(self._published_specs))
            if pruned_ids:
                logger.info(
                    "rolling_contract_retired_specs_pruned",
                    extra={"instrument_ids": pruned_ids, "reference_time": at.isoformat()},
                )

    def _wait_interrupted(self, timeout: float) -> bool:
        if self._stop.is_set() or self._client_disconnect_requested():
            return True
        if self._stop.wait(timeout):
            return True
        return self._client_disconnect_requested()

    def _client_disconnect_requested(self) -> bool:
        # The Protocol makes disconnect_requested a required property, so a
        # getattr-with-default is no longer a legitimate boundary case —
        # every RollingSubscriptionClient implementation must declare it.
        return self._client.disconnect_requested

    @property
    def specs_snapshot(self) -> dict[str, PredictionContractSpec]:
        with self._state_lock:
            return dict(self._specs)

    def _run_once(self) -> None:
        """One refresh cycle that never kills the caller's thread.

        A transient failure retries next tick; ``_max_consecutive_refresh_failures`` in a row
        escalate once via ``fail_session``, and the loop keeps running (exiting would starve
        discovery).
        """
        failure = attempt("rolling_contract_coordinator.refresh_once", self.refresh_once).failure
        if failure is None:
            self._consecutive_refresh_failures = 0
            return
        self._consecutive_refresh_failures += 1
        logger.warning(
            "rolling_contract_refresh_failed",
            extra={
                "consecutive_failures": self._consecutive_refresh_failures,
                "error_type": failure.error_type,
                "error_origin": failure.frame,
            },
        )
        if self._consecutive_refresh_failures >= self._max_consecutive_refresh_failures:
            logger.error(
                "rolling_contract_refresh_escalated",
                extra={
                    "consecutive_failures": self._consecutive_refresh_failures,
                    "error_type": failure.error_type,
                },
            )
            self._client.fail_session(failure.as_cause())
            self._consecutive_refresh_failures = 0

    def _run(self) -> None:
        """Refresh loop; the first cycle runs at once, because ``seed_history`` may have seeded a
        strip already stale near a rollover boundary.
        """
        self._run_once()
        while not self._stop.wait(self._refresh_interval):
            self._run_once()
