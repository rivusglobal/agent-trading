"""Generic store-backed fetch coalescing, so concurrent processes needing one key run one live
fetch instead of stampeding the venue.

``fetch_claim`` is a TTL-bounded conditional-write claim on the shared store
(``coordination_backend_hook``): a crashed holder frees it when the TTL lapses (hence not a
Postgres advisory lock). ``coalesce_fetch`` polls a bounded window so losers observe the
winner's write. Callers own their ``pk``/``sk`` namespace (bar callers must keep
``pk="bar-backfill-lock"``) and supply ``invalidate_local_view``.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from typing import Any, Callable, Final, Generic, Iterator, TypeVar

from rivus.core.infra.failures.capture import log_emitter, log_failure, log_failure_value
from rivus.core.market_data.backend_hook import require_coordination_backend_factory
from rivus.core.market_data.coordination_errors import CoordinationKeyCollisionError
from rivus.core.market_data.fetch.types import CoalesceFetchSteps

logger = logging.getLogger(__name__)

# Claim TTL — prevents a crashed holder from blocking forever.
_FETCH_CLAIM_TTL_SECS: Final[int] = 600  # 10 minutes

# Coalescing wait for a losing caller: how often to re-check whether a peer's
# live fetch has landed, and how long to wait before giving up. One poll past
# the TTL, so a waiter outlasts a slow or dead holder and takes the claim over.
_FETCH_CLAIM_POLL_INTERVAL_SECONDS: Final[float] = 2.0
_FETCH_CLAIM_MAX_WAIT_SECONDS: Final[float] = (
    _FETCH_CLAIM_TTL_SECS + _FETCH_CLAIM_POLL_INTERVAL_SECONDS
)

_T = TypeVar("_T")


class ClaimOutcome(StrEnum):
    """Why a :func:`fetch_claim` call did or did not hand over the claim.

    ``STORE_UNREACHABLE`` fails at once instead of burning the peer-wait budget;
    ``ACQUIRED`` also covers no durable store.
    """

    ACQUIRED = "acquired"
    HELD_BY_PEER = "held_by_peer"
    STORE_UNREACHABLE = "store_unreachable"


class FetchClaimUnavailableError(RuntimeError):
    """The claim for ``(pk, sk)`` could not be taken because the claim store did not answer. The
    fetch is NOT made; the caller sees the failure (a run never spends vendor quota without
    holding the claim)."""

    def __init__(self, pk: str, sk: str, detail: str) -> None:
        super().__init__(f"fetch claim {pk}/{sk} unavailable: {detail}")
        self.pk = pk
        self.sk = sk


class FetchClaimHeldError(FetchClaimUnavailableError):
    """A peer kept holding the claim past the wait budget. Nothing was fetched; the peer's claim
    expires within ``resume_after``, so asking again then either finds its data or takes the
    claim."""

    def __init__(self, pk: str, sk: str, waited_seconds: float) -> None:
        super().__init__(pk, sk, f"held by a peer after waiting {waited_seconds:g}s")
        self.resume_after = timedelta(seconds=_FETCH_CLAIM_TTL_SECS)


def _acquire_claim(
    make_backend: Callable[[str], Any], pk: str, sk: str, owner: str
) -> tuple[Any, bool | None]:
    """The claim backend and whether ``owner`` won the claim (``None`` backend: no store)."""
    backend = make_backend(pk)
    won = (
        None
        if backend is None
        else backend.try_claim(sk, owner=owner, ttl_seconds=_FETCH_CLAIM_TTL_SECS)
    )
    return backend, won


@contextmanager
def fetch_claim(pk: str, sk: str) -> Iterator[ClaimOutcome]:
    """Claim ``(pk, sk)`` on the shared store; the caller must not mutate unless ``ACQUIRED``.

    The claim expires after ``_FETCH_CLAIM_TTL_SECS`` and is released on exit. A ``None``
    ``coordination_backend`` means no durable store is configured (local single process): the
    claim is always acquired. A store that cannot answer yields ``STORE_UNREACHABLE``. A
    ``CoordinationKeyCollisionError`` is a namespace BUG and propagates: reporting it as an
    outage would silently skip the guarded work forever.
    """
    make_backend = require_coordination_backend_factory()
    # Distinguishes THIS holder from a peer that takes the claim over after
    # our TTL lapses, so the release below cannot delete the peer's claim.
    owner = uuid.uuid4().hex
    # Backend CONSTRUCTION is inside the try, not before it, so a client that
    # cannot be constructed (bad endpoint, missing credentials) resolves to
    # STORE_UNREACHABLE rather than escaping through `coalesce_fetch`.
    # No `yield` inside this try: the caller's `with` body runs at the yield,
    # so catching around it would swallow the CALLER's exception and then try
    # to yield a second time.
    claim = log_failure_value(
        "fetch_claim.acquire",
        lambda: _acquire_claim(make_backend, pk, sk, owner),
        log_emitter(logger, "fetch_claim_store_unreachable", {"pk": pk, "sk": sk}, logging.WARNING),
        propagate=(CoordinationKeyCollisionError,),
    )
    if claim is None:
        yield ClaimOutcome.STORE_UNREACHABLE
        return
    backend, won = claim

    if backend is None:
        # No durable store configured at all (local single-process dev): the
        # pre-existing "claim always acquired" contract.
        yield ClaimOutcome.ACQUIRED
        return
    if not won:
        yield ClaimOutcome.HELD_BY_PEER
        return

    try:
        yield ClaimOutcome.ACQUIRED
    finally:
        log_failure(
            "fetch_claim.release",
            lambda: backend.release_claim(sk, owner=owner),
            log_emitter(
                logger, "fetch_claim_release_failed", {"pk": pk, "sk": sk}, logging.WARNING
            ),
        )


class FetchDisposition(StrEnum):
    """How a `coalesce_fetch` call was resolved.

    A call that cannot take the claim within its wait budget raises
    :class:`FetchClaimHeldError` (a peer holds it) or :class:`FetchClaimUnavailableError` (the
    claim store is down); there is no ungated fetch.
    """

    PEER_RESOLVED = "peer_resolved"
    FETCHED_AND_PERSISTED = "fetched_and_persisted"


@dataclass(frozen=True)
class CoalesceFetchResult(Generic[_T]):
    """Typed outcome of one `coalesce_fetch` call -- see `FetchDisposition`."""

    disposition: FetchDisposition
    value: _T | None


def coalesce_fetch(
    pk: str,
    sk: str,
    steps: CoalesceFetchSteps[_T],
    *,
    max_wait_seconds: float = _FETCH_CLAIM_MAX_WAIT_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> CoalesceFetchResult[_T]:
    """Gate a live fetch behind :func:`fetch_claim` so callers of one ``(pk, sk)`` coalesce.

    ``still_needed()`` re-derives from durable state whether a fetch is required; ``fetch()`` does
    only the live fetch (plus local hot-cache materialization); ``writeback(result)`` persists and
    runs ONLY while the claim is held. ``invalidate_local_view()`` runs before each decisive
    re-check (under the claim, and when the wait is spent) so a peer's write in another process is
    seen; it has no default on purpose.

    Returns a :class:`CoalesceFetchResult` (see :class:`FetchDisposition`).

    ``max_wait_seconds`` bounds a losing caller's wait (default: module constant); ``0`` means
    one non-blocking attempt.

    Raises:
        FetchClaimUnavailableError: the claim could not be taken in time, or immediately when the
            claim store is unreachable (never fetch unclaimed).
    """
    still_needed = steps.still_needed
    fetch = steps.fetch
    writeback = steps.writeback
    invalidate_local_view = steps.invalidate_local_view

    def _fetch_holding_claim() -> CoalesceFetchResult[_T]:
        invalidate_local_view()
        if not still_needed():
            return CoalesceFetchResult(disposition=FetchDisposition.PEER_RESOLVED, value=None)
        result = fetch()
        writeback(result)
        return CoalesceFetchResult(disposition=FetchDisposition.FETCHED_AND_PERSISTED, value=result)

    def _peer_resolved() -> CoalesceFetchResult[_T]:
        return CoalesceFetchResult(disposition=FetchDisposition.PEER_RESOLVED, value=None)

    if not still_needed():
        return _peer_resolved()
    deadline = time.monotonic() + max_wait_seconds
    store_unreachable = False
    while True:
        with fetch_claim(pk, sk) as outcome:
            if not isinstance(outcome, ClaimOutcome):
                raise TypeError(
                    f"fetch_claim yielded {outcome!r}, not a ClaimOutcome. A test double "
                    "still yielding bool would be read as 'never acquired' and silently "
                    "burn the whole poll budget — update it to yield ClaimOutcome."
                )
            if outcome is ClaimOutcome.ACQUIRED:
                return _fetch_holding_claim()
            store_unreachable = outcome is ClaimOutcome.STORE_UNREACHABLE
        if store_unreachable:
            break
        if not still_needed():
            return _peer_resolved()
        if time.monotonic() >= deadline:
            break
        sleep(_FETCH_CLAIM_POLL_INTERVAL_SECONDS)
    if store_unreachable:
        raise FetchClaimUnavailableError(pk, sk, "claim store unreachable")
    # Wait spent: read what the holder stored, past any local cache, then make one more
    # non-blocking attempt so a winner still gets a durable write-back.
    invalidate_local_view()
    if not still_needed():
        return _peer_resolved()
    with fetch_claim(pk, sk) as outcome:
        if outcome is ClaimOutcome.ACQUIRED:
            return _fetch_holding_claim()
        store_unreachable = outcome is ClaimOutcome.STORE_UNREACHABLE
    if store_unreachable:
        raise FetchClaimUnavailableError(pk, sk, "claim store unreachable")
    raise FetchClaimHeldError(pk, sk, max_wait_seconds)
