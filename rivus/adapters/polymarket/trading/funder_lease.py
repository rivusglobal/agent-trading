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
import math
import re
import socket
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Protocol, runtime_checkable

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
_LEASE_RENEW_HTTP_STATUS_RE = re.compile(
    r"\b(?:lease_renew_http_|http[\s_:]|status[\s_:=])(\d{3})\b",
    re.IGNORECASE,
)
_LEASE_RENEW_TRANSPORT_ERROR_RE = re.compile(r"^lease_renew_http_error:([A-Za-z][A-Za-z0-9_]*)$")
_TRANSIENT_TRANSPORT_ERROR_NAMES = frozenset(
    {
        "TimeoutException",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "NetworkError",
        "ConnectError",
        "ReadError",
        "WriteError",
        "CloseError",
        "RemoteProtocolError",
        "ProxyError",
        "TransportError",
        "Timeout",
        "ConnectionError",
        "ConnectTimeoutError",
        "ReadTimeoutError",
    }
)
_TRANSIENT_TRANSPORT_MODULES = ("httpx", "httpcore", "requests", "urllib3")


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


class TransientLeaseRenewError(RuntimeError):
    """Retryable upstream/transport error during atomic Polymarket funder lease renewal.

    Backends (such as HTTP proxy-lease clients) may raise this typed error for
    retryable failures (HTTP 408/429/5xx, network/timeout transport failures)
    so :class:`AtomicPolymarketFunderLease` retries with bounded backoff until
    its pre-expiry termination margin without relying on message parsing.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        if status_code is not None and (
            isinstance(status_code, bool) or not isinstance(status_code, int)
        ):
            raise TypeError("TransientLeaseRenewError status_code must be an int or None")
        self.status_code = status_code
        super().__init__(message)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_valid_generation(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


@runtime_checkable
class _HasStatusCodeAttr(Protocol):
    status_code: object


@runtime_checkable
class _HasHttpStatusAttr(Protocol):
    http_status: object


@runtime_checkable
class _HasStatusAttr(Protocol):
    status: object


@runtime_checkable
class _HasResponseAttr(Protocol):
    response: object


def _parse_structured_status(value: object) -> tuple[bool, int | None]:
    if value is None:
        return (False, None)
    if isinstance(value, bool) or not isinstance(value, int):
        return (True, None)
    return (True, value)


def _extract_structured_http_status(exc: BaseException) -> tuple[bool, int | None]:
    """Extract structured HTTP status from an exception or its response, rejecting bool."""
    if isinstance(exc, _HasStatusCodeAttr):
        found, code = _parse_structured_status(exc.status_code)
        if found:
            return (True, code)
    if isinstance(exc, _HasHttpStatusAttr):
        found, code = _parse_structured_status(exc.http_status)
        if found:
            return (True, code)
    if isinstance(exc, _HasResponseAttr) and exc.response is not None:
        response = exc.response
        if isinstance(response, _HasStatusCodeAttr):
            found, code = _parse_structured_status(response.status_code)
            if found:
                return (True, code)
        if isinstance(response, _HasStatusAttr):
            found, code = _parse_structured_status(response.status)
            if found:
                return (True, code)
    return (False, None)


def _is_transient_transport_exception(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, socket.gaierror)):
        return True
    module = type(exc).__module__
    root_module = module.split(".", 1)[0]
    return (
        root_module in _TRANSIENT_TRANSPORT_MODULES
        and type(exc).__name__ in _TRANSIENT_TRANSPORT_ERROR_NAMES
    )


def _is_transient_runtime_error_message(message: str) -> bool:
    stripped = message.strip()
    transport_match = _LEASE_RENEW_TRANSPORT_ERROR_RE.fullmatch(stripped)
    if transport_match is not None:
        return transport_match.group(1) in _TRANSIENT_TRANSPORT_ERROR_NAMES
    status_matches = _LEASE_RENEW_HTTP_STATUS_RE.findall(stripped)
    if status_matches:
        return all(int(code) in _TRANSIENT_RENEW_HTTP_STATUS_CODES for code in status_matches)
    return False


def _is_single_exception_transient(exc: BaseException) -> bool:
    has_status, status_code = _extract_structured_http_status(exc)
    if has_status:
        return status_code in _TRANSIENT_RENEW_HTTP_STATUS_CODES
    if isinstance(exc, TransientLeaseRenewError):
        return True
    if _is_transient_transport_exception(exc):
        return True
    if type(exc) is RuntimeError:
        return _is_transient_runtime_error_message(str(exc))
    return False


def _is_transient_renew_error(exc: BaseException) -> bool:
    """Strict fail-closed allowlist for retryable lease-renewal errors.

    Every exception in the active chain (``__cause__``, or ``__context__`` when not
    suppressed) must individually pass the transient allowlist; any unknown or
    non-retryable link fails closed (returns ``False``).
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None:
        ident = id(current)
        if ident in seen:
            return False
        seen.add(ident)
        if not _is_single_exception_transient(current):
            return False
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None
    return True


@dataclass(frozen=True)
class _RenewErrorClassification:
    error_type: str
    transient: bool


def _classify_renew_error(exc: BaseException) -> _RenewErrorClassification:
    return _RenewErrorClassification(
        error_type=type(exc).__name__,
        transient=_is_transient_renew_error(exc),
    )


@dataclass(frozen=True)
class AtomicLeaseTiming:
    """Renewal cadence, transient-error backoff, and pre-expiry termination margin."""

    renew_interval_seconds: float = POLYMARKET_FUNDER_LEASE_RENEW_INTERVAL_SECONDS
    termination_margin_seconds: float = 15.0
    retry_backoff_base_seconds: float = 1.0
    retry_backoff_max_seconds: float = 10.0

    def __post_init__(self) -> None:
        if not _is_finite_number(self.renew_interval_seconds) or self.renew_interval_seconds <= 0:
            raise ValueError(
                "Polymarket atomic lease renew_interval_seconds must be finite and > 0"
            )
        if (
            not _is_finite_number(self.termination_margin_seconds)
            or self.termination_margin_seconds < 0
        ):
            raise ValueError(
                "Polymarket atomic lease termination_margin_seconds must be finite and >= 0"
            )
        if (
            not _is_finite_number(self.retry_backoff_base_seconds)
            or self.retry_backoff_base_seconds <= 0
        ):
            raise ValueError(
                "Polymarket atomic lease retry_backoff_base_seconds must be finite and > 0"
            )
        if (
            not _is_finite_number(self.retry_backoff_max_seconds)
            or self.retry_backoff_max_seconds < self.retry_backoff_base_seconds
        ):
            raise ValueError(
                "Polymarket atomic lease retry_backoff_max_seconds must be finite and >= "
                "retry_backoff_base_seconds"
            )


_DEFAULT_ATOMIC_LEASE_TIMING = AtomicLeaseTiming()


class AtomicPolymarketFunderLease:
    """Server-backed renewable lease with atomic renewal, fencing generation, and bounded loss.

    Unlike the legacy release+reclaim renewal path, every renewal executes atomically for
    ``(holder_id, holder_generation)``. Authority denials, credential rotations, quarantines,
    and non-retryable or unexpected errors immediately transition the lease to lost and trigger
    ``on_lost``. Transient transport or upstream 408/429/5xx errors are retried with bounded
    backoff strictly while remaining lease TTL exceeds ``termination_margin_seconds``. An
    independent monotonic deadline watchdog enforces the pre-expiry margin even if a renewal
    call hangs, so no stale holder can overlap a successor.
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
        if (
            not _is_finite_number(timing.renew_interval_seconds)
            or timing.renew_interval_seconds <= 0
        ):
            raise ValueError(
                "Polymarket atomic lease renew_interval_seconds must be finite and > 0"
            )
        if (
            not _is_finite_number(timing.termination_margin_seconds)
            or timing.termination_margin_seconds < 0
        ):
            raise ValueError(
                "Polymarket atomic lease termination_margin_seconds must be finite and >= 0"
            )
        if (
            not _is_finite_number(timing.retry_backoff_base_seconds)
            or timing.retry_backoff_base_seconds <= 0
        ):
            raise ValueError(
                "Polymarket atomic lease retry_backoff_base_seconds must be finite and > 0"
            )
        if (
            not _is_finite_number(timing.retry_backoff_max_seconds)
            or timing.retry_backoff_max_seconds < timing.retry_backoff_base_seconds
        ):
            raise ValueError(
                "Polymarket atomic lease retry_backoff_max_seconds must be finite and >= "
                "retry_backoff_base_seconds"
            )
        self.funder_tail = funder[-4:]
        self.holder_id = holder_id
        self._funder = funder.lower()
        self._backend = backend
        self._renew_interval_seconds = float(timing.renew_interval_seconds)
        self._termination_margin_seconds = float(timing.termination_margin_seconds)
        self._retry_backoff_base_seconds = float(timing.retry_backoff_base_seconds)
        self._retry_backoff_max_seconds = float(timing.retry_backoff_max_seconds)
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
        self._watchdog_thread: StartedThread | None = None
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

    def _is_valid_grant(
        self,
        grant: AtomicLeaseGrant | None,
        *,
        expected_generation: int | None = None,
    ) -> bool:
        if grant is None:
            return False
        if not isinstance(grant.funder, str) or grant.funder.strip().lower() != self._funder:
            return False
        if not isinstance(grant.holder_id, str) or grant.holder_id != self.holder_id:
            return False
        if not _is_valid_generation(grant.holder_generation):
            return False
        if expected_generation is not None and grant.holder_generation != expected_generation:
            return False
        return (
            _is_finite_number(grant.ttl_seconds)
            and grant.ttl_seconds > self._termination_margin_seconds
        )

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
        if not self._is_valid_grant(grant) or not _is_finite_number(claim_started):
            raise PolymarketFunderInUseError(self._funder, held_by_peer=True)
        expires_at = claim_started + float(grant.ttl_seconds)
        after_claim = self._monotonic()
        if (
            not _is_finite_number(expires_at)
            or not _is_finite_number(after_claim)
            or after_claim >= expires_at - self._termination_margin_seconds
        ):
            raise PolymarketFunderInUseError(self._funder, held_by_peer=True)
        with self._state_lock:
            generation = grant.holder_generation
            stop_event = threading.Event()
            self._generation = generation
            self._expires_at_monotonic = expires_at
            self._consecutive_transient_errors = 0
            self._last_transient_error = None
            self._loss_reason = None
            self._held = True
            self._releasing = False
            self._stop = stop_event
            self._thread = spawn_thread(
                partial(self._renew_loop, generation, stop_event),
                f"polymarket-atomic-lease-{self.funder_tail}",
            )
            self._watchdog_thread = spawn_thread(
                partial(self._deadline_watchdog_loop, generation, stop_event),
                f"polymarket-atomic-lease-watchdog-{self.funder_tail}",
            )
        return grant

    def assert_held(self) -> None:
        with self._state_lock:
            if not self._held or self._releasing:
                raise PolymarketFunderInUseError(
                    self._funder, held_by_peer=False, reason=self._loss_reason
                )
            now = self._monotonic()
            if (
                not _is_finite_number(now)
                or not _is_finite_number(self._expires_at_monotonic)
                or now >= self._expires_at_monotonic - self._termination_margin_seconds
            ):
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
            watchdog = self._watchdog_thread
            generation = self._generation
        current = threading.current_thread()
        if watchdog is not None and watchdog is not current:
            watchdog.join(timeout=POLYMARKET_FUNDER_LEASE_RELEASE_JOIN_SECONDS)
        if thread is not None and thread is not current:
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
            if self._watchdog_thread is watchdog:
                self._watchdog_thread = None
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

    def _next_wait_seconds(self, *, generation: int | None = None) -> float:
        with self._state_lock:
            if generation is not None and self._generation != generation:
                return 0.0
            now = self._monotonic()
            if not _is_finite_number(now) or not _is_finite_number(self._expires_at_monotonic):
                return 0.0
            safe_remaining = self._expires_at_monotonic - self._termination_margin_seconds - now
            consecutive_errors = self._consecutive_transient_errors
        if not _is_finite_number(safe_remaining) or safe_remaining <= 0.0:
            return 0.0
        if consecutive_errors > 0:
            backoff = min(
                self._retry_backoff_base_seconds * (2 ** min(consecutive_errors - 1, 10)),
                self._retry_backoff_max_seconds,
                self._renew_interval_seconds,
            )
            return min(backoff, safe_remaining)
        return min(self._renew_interval_seconds, safe_remaining * 0.5)

    def _renew_loop(self, generation: int, stop_event: threading.Event) -> None:
        try:
            while True:
                with self._state_lock:
                    if not self._held or self._releasing or self._generation != generation:
                        return
                if stop_event.wait(self._next_wait_seconds(generation=generation)):
                    return
                self._renew_once(expected_generation=generation)
        except Exception as exc:
            error_type = type(exc).__name__
            logger.exception(
                "polymarket_atomic_lease_renew_loop_error",
                exc_info=None,
                extra={
                    "funder_tail": self.funder_tail,
                    "holder_id": self.holder_id,
                    "holder_generation": generation,
                    "error_type": error_type,
                },
            )
            self._mark_lost(f"renew_loop_error:{error_type}", generation=generation)
        finally:
            self._mark_lost("renew_loop_exited", generation=generation)

    def _deadline_watchdog_loop(self, generation: int, stop_event: threading.Event) -> None:
        try:
            while True:
                with self._state_lock:
                    if not self._held or self._releasing or self._generation != generation:
                        return
                    now = self._monotonic()
                    safe_remaining = (
                        self._expires_at_monotonic - self._termination_margin_seconds - now
                        if _is_finite_number(now) and _is_finite_number(self._expires_at_monotonic)
                        else 0.0
                    )
                    last_transient = self._last_transient_error
                if not _is_finite_number(safe_remaining) or safe_remaining <= 0.0:
                    reason = (
                        f"renew_expiry_margin_reached:{last_transient}"
                        if last_transient is not None
                        else "expiry_margin_reached"
                    )
                    self._mark_lost(reason, generation=generation)
                    return
                if stop_event.wait(safe_remaining):
                    return
        except Exception as exc:
            error_type = type(exc).__name__
            logger.exception(
                "polymarket_atomic_lease_watchdog_error",
                exc_info=None,
                extra={
                    "funder_tail": self.funder_tail,
                    "holder_id": self.holder_id,
                    "holder_generation": generation,
                    "error_type": error_type,
                },
            )
            self._mark_lost(f"watchdog_error:{error_type}", generation=generation)
        finally:
            self._mark_lost("watchdog_exited", generation=generation)

    def _renew_once(self, *, expected_generation: int | None = None) -> None:
        with self._state_lock:
            if not self._held or self._releasing:
                return
            if expected_generation is not None and self._generation != expected_generation:
                return
            now = self._monotonic()
            generation = self._generation
            expired = (
                not _is_finite_number(now)
                or not _is_finite_number(self._expires_at_monotonic)
                or now >= self._expires_at_monotonic - self._termination_margin_seconds
            )
            last_transient = self._last_transient_error
        if expired:
            reason = (
                f"renew_expiry_margin_reached:{last_transient}"
                if last_transient is not None
                else "expiry_margin_reached"
            )
            self._mark_lost(reason, generation=generation)
            return

        grant: AtomicLeaseGrant | None = None
        renew_failure: _RenewErrorClassification | None = None
        try:
            grant = self._backend.renew_lease(
                self._funder,
                holder_id=self.holder_id,
                holder_generation=generation,
            )
        except Exception as exc:
            renew_failure = _classify_renew_error(exc)
            if not renew_failure.transient:
                logger.exception(
                    "polymarket_atomic_lease_renew_exception",
                    exc_info=None,
                    extra={
                        "funder_tail": self.funder_tail,
                        "holder_id": self.holder_id,
                        "holder_generation": generation,
                        "error_type": renew_failure.error_type,
                    },
                )
        if renew_failure is not None:
            self._handle_renew_error(renew_failure, generation=generation)
            return
        if not self._is_valid_grant(grant, expected_generation=generation):
            self._mark_lost("renew_denied", generation=generation)
            return
        assert grant is not None
        new_expires_at = now + float(grant.ttl_seconds)
        with self._state_lock:
            if self._releasing or not self._held or self._generation != generation:
                return
            after_renew = self._monotonic()
            if (
                _is_finite_number(new_expires_at)
                and _is_finite_number(after_renew)
                and after_renew < new_expires_at - self._termination_margin_seconds
            ):
                self._expires_at_monotonic = new_expires_at
                self._consecutive_transient_errors = 0
                self._last_transient_error = None
                return
        self._mark_lost("expiry_margin_reached", generation=generation)

    def _handle_renew_error(
        self,
        failure: _RenewErrorClassification,
        *,
        generation: int,
    ) -> None:
        error_type = failure.error_type
        if not failure.transient:
            with self._state_lock:
                if self._releasing or not self._held or self._generation != generation:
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
            self._mark_lost(f"renew_error:{error_type}", generation=generation)
            return

        with self._state_lock:
            if self._releasing or not self._held or self._generation != generation:
                return
            now = self._monotonic()
            remaining_ttl = (
                max(0.0, self._expires_at_monotonic - now)
                if _is_finite_number(now) and _is_finite_number(self._expires_at_monotonic)
                else 0.0
            )
            safe_remaining = remaining_ttl - self._termination_margin_seconds
            self._consecutive_transient_errors += 1
            self._last_transient_error = error_type
            attempt_count = self._consecutive_transient_errors

        if not _is_finite_number(safe_remaining) or safe_remaining <= 0.0:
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
            self._mark_lost(f"renew_expiry_margin_reached:{error_type}", generation=generation)
            return

        retry_in = self._next_wait_seconds(generation=generation)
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

    def _mark_lost(self, reason: str, *, generation: int) -> None:
        with self._state_lock:
            if self._releasing or not self._held or self._generation != generation:
                return
            self._held = False
            self._loss_reason = reason
            self._stop.set()
            consecutive_errors = self._consecutive_transient_errors
            expires_at = self._expires_at_monotonic
        try:
            now = self._monotonic()
        except Exception as exc:
            logger.exception(
                "polymarket_atomic_lease_clock_error",
                exc_info=None,
                extra={
                    "funder_tail": self.funder_tail,
                    "holder_id": self.holder_id,
                    "holder_generation": generation,
                    "error_type": type(exc).__name__,
                },
            )
            now = float("nan")
        remaining_ttl = (
            max(0.0, expires_at - now)
            if _is_finite_number(now) and _is_finite_number(expires_at)
            else 0.0
        )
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
