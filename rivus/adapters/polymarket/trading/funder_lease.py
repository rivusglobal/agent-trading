"""One live Polymarket engine per funder wallet, enforced in the coordination store.

Every live Polymarket engine trades one funder wallet (``POLY_FUNDER_ADDRESS``).
A planned startup sweep will adopt-or-cancel the funder's open orders, and that
cancel must never reach another engine's order (or one the operator placed by
hand). This module is the exclusivity guard that makes that safe: a live engine
takes a TTL claim on its funder before it reconciles anything, renews it while it
runs, and refuses to start when a peer holds it.

Lifetime: the claim is released on a clean engine stop through the composed
drain hook, and ``atexit`` is only the process-death backstop. A process that
dies without running either leaves the claim to its TTL (<= 180 s by default),
which is what makes a crashed host reclaimable without operator action. A
process that stays alive but stops driving the engine WITHOUT calling ``stop()``
is NOT covered: its renew thread keeps renewing, so the claim never lapses. That
case (a crashed engine thread inside the 24/7 worker, for example) needs a
host-liveness release path, which that startup sweep must add.

Scope: every live Polymarket engine takes this lease (one ``POLYMARKET_DIRECT``
branch composes ``nba`` and static prediction universes alike). The startup sweep must
still call ``assert_held()`` before any cancel, so an engine that lost the claim can
never sweep the funder.

The store's ``try_claim`` never re-wins a live claim for a new call, so renewal
releases this holder's own claim and then claims again. A peer can win the
instant between the two calls; this holder then sees ``False`` and must treat
the funder as lost. A release that raises is not proof of loss -- the claim may
still be live -- so the lease survives until a full TTL has passed since the
last successful claim. A release that returns followed by a claim that raises IS
proof of loss: the store has already dropped this holder's claim.

Known limit: the claim is not a fencing token. A holder that stalls past its TTL
can still act for at most one TTL after a peer legitimately takes the funder.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Protocol

from rivus.core.infra.failures.closed import attempt
from rivus.core.infra.process.env_hook import read_process_env
from rivus.core.infra.process.spawn_hook import StartedThread, require_thread_spawner
from rivus.core.market_data.fields.ingestion.coordination_claims import CoordinationClaims

logger = logging.getLogger(__name__)

#: Coordination partition holding the per-funder claims. Its own partition, as
#: ``PostgresBackend.try_claim`` requires: no ordinary row lives here.
POLYMARKET_FUNDER_LEASE_PK = "engine-funder-lease"
POLYMARKET_FUNDER_LEASE_KEY_PREFIX = "polymarket-funder/"
POLYMARKET_FUNDER_ENV_VAR = "POLY_FUNDER_ADDRESS"
#: Set by the credentialed parent of a sandboxed engine child to the owner id of the funder
#: lease the PARENT holds for it. The child has no store access, so it adopts the lease
#: instead of claiming one. Only the parent-held capability and the child-side adopter read it.
VENUE_FUNDER_LEASE_OWNER_ENV = "RIVUS_POLYMARKET_FUNDER_LEASE_OWNER"

POLYMARKET_FUNDER_LEASE_TTL_SECONDS = 180
POLYMARKET_FUNDER_LEASE_RENEW_INTERVAL_SECONDS = 60.0
#: Bounded wait for the renew thread on release. A store call that hangs must
#: not hang a worker's shutdown; see :meth:`PolymarketFunderLease.release`.
POLYMARKET_FUNDER_LEASE_RELEASE_JOIN_SECONDS = 5.0

_FUNDER_PATTERN = re.compile(r"0x[0-9a-fA-F]{40}")
_TRANSIENT_RENEW_HTTP_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_RENEW_HTTP_STATUS_RE = re.compile(
    r"(?:lease_renew_http_|http[\s_:]|status[\s_:=])(\d{3})\b|\b(401|403)\b",
    re.IGNORECASE,
)


class PolymarketFunderNotConfiguredError(RuntimeError):
    """The live Polymarket funder wallet is not configured.

    Raised before any adapter or venue call, so an unset setting is this typed
    error instead of the ``KeyError`` the CLOB client's eager construction would
    otherwise raise. The message names the setting, never a value.
    """

    def __init__(self) -> None:
        super().__init__(
            f"{POLYMARKET_FUNDER_ENV_VAR} is not set; a live Polymarket engine cannot "
            "identify the funder wallet it trades and must not start"
        )


class PolymarketFunderInUseError(RuntimeError):
    """A live Polymarket engine must not trade a funder another engine holds.

    The message names only the funder's last four characters: the address is an
    account identifier, and this exception reaches logs and operator alerts.
    """

    def __init__(self, funder: str, *, held_by_peer: bool, reason: str | None = None) -> None:
        self.funder_tail = funder[-4:]
        self.reason = reason
        if held_by_peer:
            message = (
                f"Polymarket funder ...{self.funder_tail} is held by another live "
                "Polymarket engine; refusing to run a second engine on one funder wallet"
            )
        elif reason is not None:
            message = (
                f"Polymarket funder ...{self.funder_tail} lease lost ({reason}); "
                "refusing an action that requires the funder lease"
            )
        else:
            message = (
                f"Polymarket funder ...{self.funder_tail} is not held by this engine; "
                "refusing an action that requires the funder lease"
            )
        super().__init__(message)


def configured_polymarket_funder() -> str:
    """The funder wallet this process trades, from ``POLY_FUNDER_ADDRESS``.

    The same source the order path signs with (``build_clob_client``) and the
    positions read uses (``polymarket_positions.fetch_open_positions``).
    ``RivusConfig`` carries no funder, so there is no config source to prefer and a
    second one could disagree with the wallet orders actually leave from.
    """
    configured = read_process_env(POLYMARKET_FUNDER_ENV_VAR)
    if configured is None or not configured.strip():
        raise PolymarketFunderNotConfiguredError()
    return configured.strip()


class PolymarketFunderLease:
    """This process's renewable claim on one Polymarket funder wallet."""

    def __init__(
        self,
        backend: CoordinationClaims,
        funder: str,
        owner: str,
        *,
        renew_interval_seconds: float = POLYMARKET_FUNDER_LEASE_RENEW_INTERVAL_SECONDS,
        on_lost: Callable[[], None] | None = None,
    ) -> None:
        """Validate the funder and remember the claim's identity.

        Expiry arithmetic uses the monotonic clock, so a wall-clock jump cannot
        extend or shorten a claim; the wall clock timestamps the loss event for
        operators.
        """
        if not _FUNDER_PATTERN.fullmatch(funder):
            raise ValueError(
                "Polymarket funder must be '0x' followed by 40 hex characters; "
                f"got a {len(funder)}-character value"
            )
        if not owner:
            raise ValueError("Polymarket funder lease owner must be a non-empty string")
        self.funder_tail = funder[-4:]
        self.key = f"{POLYMARKET_FUNDER_LEASE_KEY_PREFIX}{funder.lower()}"
        self.owner = owner
        self._funder = funder
        self._backend = backend
        self._ttl_seconds = POLYMARKET_FUNDER_LEASE_TTL_SECONDS
        self._renew_interval_seconds = renew_interval_seconds
        self._clock: Callable[[], float] = time.time
        self._monotonic: Callable[[], float] = time.monotonic
        self._on_lost = on_lost
        self._held = False
        self._last_success = 0.0
        self._thread: StartedThread | None = None
        self._stop = threading.Event()

    @property
    def held(self) -> bool:
        """Whether this engine currently owns the funder (acquired and not lost)."""
        return self._held

    def acquire(self) -> None:
        """Take the funder lease and start renewing it; a no-op while already held.

        ``False`` from the store means a live peer holds the key; there is no
        retry and no degraded mode, because starting anyway is the exact
        double-engine state this lease exists to prevent.
        """
        if self._held:
            return
        spawn_thread = require_thread_spawner()
        if not self._backend.try_claim(self.key, owner=self.owner, ttl_seconds=self._ttl_seconds):
            raise PolymarketFunderInUseError(self._funder, held_by_peer=True)
        self._held = True
        self._last_success = self._monotonic()
        self._stop = threading.Event()
        self._thread = spawn_thread(self._renew_loop, f"polymarket-funder-lease-{self.funder_tail}")

    def assert_held(self) -> None:
        """Raise unless this engine still owns the funder claim.

        The startup sweep calls this before it cancels the funder's open orders; no
        caller exists yet.
        """
        if not self._held:
            raise PolymarketFunderInUseError(self._funder, held_by_peer=False)

    def release(self) -> None:
        """Stop renewing and drop this holder's claim; idempotent and atexit-safe.

        The join is bounded: a store call that hangs must not hang a worker's
        shutdown. If the renew thread is still in flight after the bound, this
        does NOT release -- a release racing that tick could be undone by the
        tick's own re-claim -- and leaves the claim to its TTL instead.
        """
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=POLYMARKET_FUNDER_LEASE_RELEASE_JOIN_SECONDS)
            if thread.is_alive():
                logger.warning(
                    "polymarket_funder_lease_release_deferred",
                    extra={
                        "funder_tail": self.funder_tail,
                        "owner": self.owner,
                        "reason": "renew_tick_in_flight",
                    },
                )
                return
            self._thread = None
        if not self._held:
            return
        self._backend.release_claim(self.key, owner=self.owner)
        self._held = False
        logger.info(
            "polymarket_funder_lease_released",
            extra={"funder_tail": self.funder_tail, "owner": self.owner},
        )

    def _renew_loop(self) -> None:
        while not self._stop.wait(self._renew_interval_seconds):
            self._renew_once()

    def _renew_once(self) -> None:
        """One renewal tick: release, re-claim, and decide whether the funder is still ours."""
        if not self._held:
            return
        # Checked BEFORE releasing: after a full TTL the claim has certainly
        # lapsed, so a successful re-claim here would steal a funder a peer
        # legitimately took during the outage (``try_claim`` never re-wins a
        # live claim, but it does win an expired one).
        if self._monotonic() - self._last_success >= self._ttl_seconds:
            self._mark_lost(reason="ttl_elapsed_before_renew")
            return
        # A release first, because ``try_claim`` never re-wins a live claim
        # for a new call. A peer can win the gap, hence the ``False`` arm.
        released = attempt(
            "polymarket_funder_lease.release_claim",
            partial(self._backend.release_claim, self.key, owner=self.owner),
        )
        if released.failure is not None:
            # The claim may still be live (release may not have reached the
            # store), so this is NOT proof of loss. The TTL is the proof.
            self._log_renew_failure("release_claim", released.failure.error_type)
            return
        claimed = attempt(
            "polymarket_funder_lease.try_claim",
            partial(
                self._backend.try_claim, self.key, owner=self.owner, ttl_seconds=self._ttl_seconds
            ),
        )
        if claimed.failure is not None:
            self._log_renew_failure("try_claim", claimed.failure.error_type)
            # The release returned, so this holder's claim is definitely gone.
            # Waiting for the TTL would only pretend to hold a funder we lost.
            self._mark_lost(reason="reclaim_failed_after_release")
            return
        renewed = claimed.unwrap()
        if not renewed:
            self._mark_lost(reason="peer_won_renew_gap")
            return
        self._last_success = self._monotonic()

    def _log_renew_failure(self, failed_call: str, error_type: str) -> None:
        logger.warning(
            "polymarket_funder_lease_renew_failed",
            extra={
                "funder_tail": self.funder_tail,
                "owner": self.owner,
                "failed_call": failed_call,
                "error_type": error_type,
            },
        )

    def _mark_lost(self, *, reason: str) -> None:
        # After a loss ``_held`` is False, so ``release`` never calls the store: the
        # claim is no longer this holder's.
        self._held = False
        self._stop.set()
        logger.error(
            "polymarket_funder_lease_lost",
            extra={
                "funder_tail": self.funder_tail,
                "owner": self.owner,
                "reason": reason,
                "held_seconds": self._monotonic() - self._last_success,
                "lost_at": self._clock(),
            },
        )
        # A holder that supervises the engine stops it here: an engine that lost
        # its funder must not keep trading it.
        if self._on_lost is not None:
            self._on_lost()


class AdoptedPolymarketFunderLease(PolymarketFunderLease):
    """The funder lease a sandboxed engine child adopts from its trusted parent.

    A user-submitted live Polymarket engine runs in a sandboxed child whose environment carries
    no ``POSTGRES_DSN`` and no Key Vault URL, so the child cannot open the coordination store.
    The credentialed parent takes the funder lease before it spawns the child, keeps renewing
    it, and releases it when the child exits; the child receives only the owner id and holds
    this stand-in. It never touches the store: acquire, renew and release are the parent's.
    """

    def __init__(self, funder: str, owner: str) -> None:
        # ``self`` is the backend so the base class has one; the methods below
        # raise, because nothing in this process may reach the store.
        super().__init__(self, funder, owner)
        self._held = True

    def acquire(self) -> None:
        """The parent already holds the claim; nothing to take."""

    def release(self) -> None:
        """The parent releases the claim when the child exits."""

    def try_claim(self, key: str, *, owner: str, ttl_seconds: int) -> bool:
        raise RuntimeError("an adopted funder lease never claims; its parent holds the claim")

    def release_claim(self, key: str, *, owner: str) -> None:
        raise RuntimeError("an adopted funder lease never releases; its parent holds the claim")


@contextmanager
def hold_polymarket_funder_lease(
    funder: str, backend: CoordinationClaims | None, *, on_lost: Callable[[], None] | None = None
) -> Iterator[str]:
    """Hold the funder lease in this (credentialed) process for the ``with`` body.

    Yields the owner id to hand the sandboxed child. Raises
    :class:`PolymarketFunderInUseError` before the body runs when a peer holds the
    funder, and releases the claim however the body ends. ``on_lost`` runs when the
    claim is lost mid-body; the caller uses it to stop the engine that was trading
    the funder.
    """
    owner = uuid.uuid4().hex
    lease = build_polymarket_funder_lease(backend, funder, owner=owner, on_lost=on_lost)
    lease.acquire()
    try:
        yield owner
    finally:
        lease.release()


def adopted_polymarket_funder_lease(funder: str) -> PolymarketFunderLease | None:
    """The lease a sandboxed engine child adopts from its parent, or ``None`` outside one.

    The parent's owner id arrives in the env var the parent-held registry declares; the
    child never touches the store. ``None`` means this process claims the funder itself
    through :func:`build_polymarket_funder_lease`.
    """
    adopted_owner = (read_process_env(VENUE_FUNDER_LEASE_OWNER_ENV) or "").strip()
    if not adopted_owner:
        return None
    return AdoptedPolymarketFunderLease(funder, adopted_owner)


def build_polymarket_funder_lease(
    backend: CoordinationClaims | None,
    funder: str,
    owner: str,
    *,
    on_lost: Callable[[], None] | None = None,
) -> PolymarketFunderLease:
    """The funder lease over the coordination store; raises when ``backend`` is ``None``.

    No store means no way to keep a second engine out, so this fails loudly
    rather than hand back a lease that always "wins".
    """
    if backend is None:
        raise RuntimeError(
            "No coordination store is configured, so the one-live-engine-per-funder lease "
            "cannot be taken; refusing to start a live Polymarket engine."
        )
    return PolymarketFunderLease(backend, funder, owner, on_lost=on_lost)


@dataclass(frozen=True)
class AtomicLeaseGrant:
    """Immutable server-issued holder token returned by an atomic proxy-lease claim or renew."""

    funder: str
    holder_id: str
    holder_generation: int
    ttl_seconds: float


class AtomicLeaseBackend(Protocol):
    """Server-side atomic claim/renew/release backend (no release-before-reclaim gap)."""

    def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant: ...

    def renew_lease(
        self,
        funder: str,
        *,
        holder_id: str,
        holder_generation: int,
    ) -> AtomicLeaseGrant | None: ...

    def release_lease(
        self,
        funder: str,
        *,
        holder_id: str,
        holder_generation: int,
    ) -> bool: ...


def _is_transient_renew_error(exc: RuntimeError | OSError | ValueError) -> bool:
    """Return True only for retryable transport/5xx/429 errors, never auth/contract denials."""
    if isinstance(
        exc,
        (
            ValueError,
            PermissionError,
            PolymarketFunderInUseError,
            PolymarketFunderNotConfiguredError,
        ),
    ):
        return False
    if isinstance(exc, OSError):
        return True
    match = _RENEW_HTTP_STATUS_RE.search(str(exc))
    if match is not None:
        status_code = int(match.group(1) or match.group(2))
        return status_code in _TRANSIENT_RENEW_HTTP_STATUS_CODES
    return True


@dataclass(frozen=True)
class AtomicLeaseTiming:
    """Renewal cadence, transient-error backoff, and pre-expiry termination margin."""

    renew_interval_seconds: float = POLYMARKET_FUNDER_LEASE_RENEW_INTERVAL_SECONDS
    termination_margin_seconds: float = 15.0
    retry_backoff_base_seconds: float = 1.0
    retry_backoff_max_seconds: float = 10.0


_DEFAULT_ATOMIC_LEASE_TIMING = AtomicLeaseTiming()


class AtomicPolymarketFunderLease:
    """Server-backed renewable lease with atomic renewal, fencing generation, and bounded loss.

    Unlike the legacy release+reclaim renewal path, every renewal executes atomically for
    ``(holder_id, holder_generation)``. Authority denials, credential rotations, quarantines,
    and non-retryable errors immediately transition the lease to lost and trigger ``on_lost``.
    Transient transport or upstream 5xx/429 errors are retried with bounded backoff strictly
    while remaining lease TTL exceeds ``termination_margin_seconds``; if renewal does not
    succeed before that margin, the lease transitions to lost and triggers ``on_lost`` before
    lease expiry so no stale holder can overlap a successor.
    """

    def __init__(
        self,
        backend: AtomicLeaseBackend,
        funder: str,
        holder_id: str,
        *,
        timing: AtomicLeaseTiming = _DEFAULT_ATOMIC_LEASE_TIMING,
        on_lost: Callable[[], None] | None = None,
    ) -> None:
        if not _FUNDER_PATTERN.fullmatch(funder):
            raise ValueError(
                "Polymarket funder must be '0x' followed by 40 hex characters; "
                f"got a {len(funder)}-character value"
            )
        if not holder_id:
            raise ValueError("Polymarket atomic lease holder_id must be a non-empty string")
        if timing.renew_interval_seconds <= 0:
            raise ValueError("Polymarket atomic lease renew_interval_seconds must be > 0")
        if timing.termination_margin_seconds < 0:
            raise ValueError("Polymarket atomic lease termination_margin_seconds must be >= 0")
        if timing.retry_backoff_base_seconds <= 0:
            raise ValueError("Polymarket atomic lease retry_backoff_base_seconds must be > 0")
        if timing.retry_backoff_max_seconds < timing.retry_backoff_base_seconds:
            raise ValueError(
                "Polymarket atomic lease retry_backoff_max_seconds must be >= "
                "retry_backoff_base_seconds"
            )
        self.funder_tail = funder[-4:]
        self.holder_id = holder_id
        self._funder = funder.lower()
        self._backend = backend
        self._renew_interval_seconds = timing.renew_interval_seconds
        self._termination_margin_seconds = timing.termination_margin_seconds
        self._retry_backoff_base_seconds = timing.retry_backoff_base_seconds
        self._retry_backoff_max_seconds = timing.retry_backoff_max_seconds
        self._monotonic: Callable[[], float] = time.monotonic
        self._on_lost = on_lost
        self._state_lock = threading.RLock()
        self._held = False
        self._releasing = False
        self._generation = 0
        self._expires_at_monotonic = 0.0
        self._consecutive_transient_errors = 0
        self._last_transient_error: str | None = None
        self._loss_reason: str | None = None
        self._thread: StartedThread | None = None
        self._stop = threading.Event()

    @property
    def held(self) -> bool:
        with self._state_lock:
            return self._held and not self._releasing

    @property
    def holder_generation(self) -> int:
        with self._state_lock:
            return self._generation

    @property
    def loss_reason(self) -> str | None:
        """Reason the lease transitioned to lost, or ``None`` while held or cleanly released."""
        with self._state_lock:
            return self._loss_reason

    def acquire(self) -> AtomicLeaseGrant:
        with self._state_lock:
            if self._releasing:
                raise PolymarketFunderInUseError(self._funder, held_by_peer=False)
            if self._held:
                remaining = max(0.0, self._expires_at_monotonic - self._monotonic())
                return AtomicLeaseGrant(
                    funder=self._funder,
                    holder_id=self.holder_id,
                    holder_generation=self._generation,
                    ttl_seconds=remaining,
                )
        spawn_thread = require_thread_spawner()
        claim_started = self._monotonic()
        grant = self._backend.claim_lease(self._funder, holder_id=self.holder_id)
        if grant.holder_generation < 1 or grant.ttl_seconds <= self._termination_margin_seconds:
            raise PolymarketFunderInUseError(self._funder, held_by_peer=True)
        with self._state_lock:
            self._generation = grant.holder_generation
            self._expires_at_monotonic = claim_started + grant.ttl_seconds
            self._consecutive_transient_errors = 0
            self._last_transient_error = None
            self._loss_reason = None
            self._held = True
            self._releasing = False
            self._stop = threading.Event()
            self._thread = spawn_thread(
                self._renew_loop, f"polymarket-atomic-lease-{self.funder_tail}"
            )
        return grant

    def assert_held(self) -> None:
        with self._state_lock:
            if not self._held or self._releasing:
                raise PolymarketFunderInUseError(
                    self._funder, held_by_peer=False, reason=self._loss_reason
                )
            if self._monotonic() >= self._expires_at_monotonic - self._termination_margin_seconds:
                reason = (
                    f"renew_expiry_margin_reached:{self._last_transient_error}"
                    if self._last_transient_error is not None
                    else "expiry_margin_reached"
                )
                raise PolymarketFunderInUseError(self._funder, held_by_peer=False, reason=reason)

    def release(self) -> None:
        with self._state_lock:
            self._releasing = True
            self._stop.set()
            thread = self._thread
            generation = self._generation
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=POLYMARKET_FUNDER_LEASE_RELEASE_JOIN_SECONDS)
            if thread.is_alive():
                logger.warning(
                    "polymarket_atomic_lease_release_deferred",
                    extra={
                        "funder_tail": self.funder_tail,
                        "holder_id": self.holder_id,
                        "holder_generation": generation,
                    },
                )
                return
        with self._state_lock:
            if self._thread is thread:
                self._thread = None
            if not self._held:
                self._releasing = False
                return
            generation = self._generation
            self._held = False
            self._releasing = False
        self._backend.release_lease(
            self._funder,
            holder_id=self.holder_id,
            holder_generation=generation,
        )

    def _next_wait_seconds(self) -> float:
        with self._state_lock:
            safe_remaining = (
                self._expires_at_monotonic - self._termination_margin_seconds - self._monotonic()
            )
            consecutive_errors = self._consecutive_transient_errors
        if safe_remaining <= 0.0:
            return 0.0
        if consecutive_errors > 0:
            backoff = min(
                self._retry_backoff_base_seconds * (2 ** min(consecutive_errors - 1, 10)),
                self._retry_backoff_max_seconds,
                self._renew_interval_seconds,
            )
            return min(backoff, safe_remaining)
        return min(self._renew_interval_seconds, safe_remaining * 0.5)

    def _renew_loop(self) -> None:
        while True:
            with self._state_lock:
                if not self._held or self._releasing:
                    return
                stop_event = self._stop
            if stop_event.wait(self._next_wait_seconds()):
                return
            self._renew_once()

    def _renew_once(self) -> None:
        with self._state_lock:
            if not self._held or self._releasing:
                return
            now = self._monotonic()
            generation = self._generation
            expired = now >= self._expires_at_monotonic - self._termination_margin_seconds
            last_transient = self._last_transient_error
        if expired:
            reason = (
                f"renew_expiry_margin_reached:{last_transient}"
                if last_transient is not None
                else "expiry_margin_reached"
            )
            self._mark_lost(reason)
            return
        renew_exc: RuntimeError | OSError | ValueError | None = None
        grant: AtomicLeaseGrant | None = None
        try:
            grant = self._backend.renew_lease(
                self._funder,
                holder_id=self.holder_id,
                holder_generation=generation,
            )
        except (RuntimeError, OSError, ValueError) as exc:
            renew_exc = exc
        if renew_exc is not None:
            self._handle_renew_error(renew_exc, generation=generation)
            return
        if (
            grant is None
            or grant.holder_generation != generation
            or grant.ttl_seconds <= self._termination_margin_seconds
        ):
            self._mark_lost("renew_denied")
            return
        new_expires_at = now + grant.ttl_seconds
        with self._state_lock:
            if self._releasing or not self._held or self._generation != generation:
                return
            if self._monotonic() < new_expires_at - self._termination_margin_seconds:
                self._expires_at_monotonic = new_expires_at
                self._consecutive_transient_errors = 0
                self._last_transient_error = None
                return
        self._mark_lost("expiry_margin_reached")

    def _handle_renew_error(
        self,
        exc: RuntimeError | OSError | ValueError,
        *,
        generation: int,
    ) -> None:
        error_type = type(exc).__name__
        if not _is_transient_renew_error(exc):
            with self._state_lock:
                if self._releasing or not self._held:
                    return
            logger.error(
                "polymarket_atomic_lease_renew_error",
                extra={
                    "funder_tail": self.funder_tail,
                    "holder_id": self.holder_id,
                    "holder_generation": generation,
                    "error_type": error_type,
                },
            )
            self._mark_lost(f"renew_error:{error_type}")
            return

        with self._state_lock:
            if self._releasing or not self._held or self._generation != generation:
                return
            now = self._monotonic()
            remaining_ttl = max(0.0, self._expires_at_monotonic - now)
            safe_remaining = remaining_ttl - self._termination_margin_seconds
            self._consecutive_transient_errors += 1
            self._last_transient_error = error_type
            attempt_count = self._consecutive_transient_errors

        if safe_remaining <= 0.0:
            logger.error(
                "polymarket_atomic_lease_renew_exhausted",
                extra={
                    "funder_tail": self.funder_tail,
                    "holder_id": self.holder_id,
                    "holder_generation": generation,
                    "error_type": error_type,
                    "consecutive_failures": attempt_count,
                    "remaining_ttl_seconds": round(remaining_ttl, 3),
                    "termination_margin_seconds": self._termination_margin_seconds,
                },
            )
            self._mark_lost(f"renew_expiry_margin_reached:{error_type}")
            return

        retry_in = self._next_wait_seconds()
        logger.warning(
            "polymarket_atomic_lease_renew_transient_error",
            extra={
                "funder_tail": self.funder_tail,
                "holder_id": self.holder_id,
                "holder_generation": generation,
                "error_type": error_type,
                "consecutive_failures": attempt_count,
                "remaining_ttl_seconds": round(remaining_ttl, 3),
                "margin_remaining_seconds": round(safe_remaining, 3),
                "retry_in_seconds": round(retry_in, 3),
            },
        )

    def _loss_detail(self, reason: str) -> str:
        if reason.startswith("renew_expiry_margin_reached:"):
            return (
                "Polymarket funder lease renewal failed transiently until the pre-expiry "
                "termination margin was reached; terminating holder cleanly before lease "
                "expiry"
            )
        if reason == "expiry_margin_reached":
            return (
                "Polymarket funder lease reached its pre-expiry termination margin without "
                "renewal; terminating holder cleanly before lease expiry"
            )
        if reason == "renew_denied":
            return (
                "Polymarket funder lease renewal was denied by lease authority; "
                "terminating holder immediately"
            )
        return (
            f"Polymarket funder lease renewal failed with non-retryable error ({reason}); "
            "terminating holder immediately"
        )

    def _mark_lost(self, reason: str) -> None:
        with self._state_lock:
            if self._releasing or not self._held:
                return
            self._held = False
            self._loss_reason = reason
            self._stop.set()
            generation = self._generation
            consecutive_errors = self._consecutive_transient_errors
            remaining_ttl = max(0.0, self._expires_at_monotonic - self._monotonic())
        logger.error(
            "polymarket_atomic_lease_lost",
            extra={
                "funder_tail": self.funder_tail,
                "holder_id": self.holder_id,
                "holder_generation": generation,
                "reason": reason,
                "detail": self._loss_detail(reason),
                "consecutive_transient_errors": consecutive_errors,
                "remaining_ttl_seconds": round(remaining_ttl, 3),
            },
        )
        if self._on_lost is not None:
            self._on_lost()
