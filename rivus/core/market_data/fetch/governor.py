"""Per-venue outbound request pacing for the prepare/backfill stage.

Outbound venue load is bounded by RATE, never by a count: every request passes one
per-venue token bucket. For clients with their own limiter it is a coarser second
pace; for every other bucket (e.g. the threaded prediction-market trade fan-out) it is
the ONLY pacing.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Final, Mapping

from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.infra.process.state import ProcessCache
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    GENERIC_US_EQUITY_PREFIX,
    us_equity_instrument_prefixes,
)
from rivus.core.market_data.constant import ASHARE_INSTRUMENT_PREFIXES
from rivus.core.market_data.errors.unclassifiable_instrument_error import (
    UnclassifiableInstrumentError,
)
from rivus.core.market_data.fetch.pacer import TokenBucketRateLimiter
from rivus.core.market_data.fetch.request_bucket import (
    DEFAULT_RETRY_POLICY,
    BarListing,
    RequestBucket,
    RequestBucketPolicy,
)
from rivus.core.market_data.fetch.retry import VenueRetryPolicy

# The generic US-equity umbrella prefix ``us_equity:`` (distinct from the concrete
# per-source prefixes in ``us_equity_instrument_prefixes()``): a caller may prewarm a
# bare ``us_equity:SYMBOL``, which the live-backfill path fans out across the
# concrete sources. The prefix is ``us_equity_bar_source.GENERIC_US_EQUITY_PREFIX``.

# The buckets that belong to no venue package. A venue's own buckets are declared in its venue
# descriptor (``VenueDescriptor.request_buckets``). ``US_EQUITY_BUCKET`` and ``ASHARE_BUCKET`` are
# the bar-prewarm buckets of the equity sources; ``FIELD_INGESTION_BUCKET`` is the field
# platform's own vendor set (ORATS, Tiingo, SEC XBRL/filings, Polygon fundamentals,
# shares-outstanding, ETF premium) -- one shared bucket rather than one per vendor: the
# field-ingestion executor issues its vendor calls strictly sequentially (one
# ``ctx.run_source()`` per plan entry, never concurrently), and several of those vendors already
# self-throttle per-instance (e.g. SEC's own 10 req/s fair-access throttle in
# ``sec_xbrl_client.py``), so this governor's role there is the job-level RATE ceiling (requests
# per second, never a request count), not fine-grained per-vendor pacing.
#   * US_EQUITY 10/s and ASHARE 10/s are conservative aggregate ceilings across the free-tier
#     equity sources (yfinance/tiingo/twelvedata/mootdx/tencent).
#   * FIELD_INGESTION 5/s: a conservative aggregate ceiling shared by every field-ingestion
#     vendor, charged once per plan entry (roughly once per logical fetch) by
#     ``rivus.application.market_data.fields.ingestion.executor.run_ingestion_plan``. Half of SEC's
# own
#     already-enforced 10 req/s fair-access throttle, so this never competes with that
#     per-instance limiter.
# Each rate is at or below the source's documented public REST limit, and because every real
# fetch already costs tens of milliseconds of network round-trip, a correctly-behaving job spaces
# itself well under these ceilings and is NEVER artificially delayed.
US_EQUITY_BUCKET: Final[RequestBucket] = RequestBucket("us_equity")
ASHARE_BUCKET: Final[RequestBucket] = RequestBucket("ashare")
FIELD_INGESTION_BUCKET: Final[RequestBucket] = RequestBucket("field_ingestion")

_FRAMEWORK_BUCKETS: Final[tuple[RequestBucketPolicy, ...]] = (
    RequestBucketPolicy(
        US_EQUITY_BUCKET, 10.0, DEFAULT_RETRY_POLICY, BarListing.CATALOG_ROW, False
    ),
    RequestBucketPolicy(ASHARE_BUCKET, 10.0, DEFAULT_RETRY_POLICY, BarListing.CATALOG_ROW, False),
    RequestBucketPolicy(FIELD_INGESTION_BUCKET, 5.0, DEFAULT_RETRY_POLICY, None, False),
)


def request_bucket_policies() -> tuple[RequestBucketPolicy, ...]:
    """Every request bucket of this process: each venue's (installed descriptors), then the
    framework's own. Pacing is by RATE, never a count; retry schedules are declared beside the
    rates so the component that knows a source's real limit has a say in how long to wait when it
    throttles."""
    return (*require_venue_descriptors().request_buckets(), *_FRAMEWORK_BUCKETS)


def _policy(bucket: RequestBucket) -> RequestBucketPolicy:
    for policy in request_bucket_policies():
        if policy.bucket == bucket:
            return policy
    raise ValueError(f"no request bucket {bucket!r} is configured")


def bucket_requests_per_second() -> dict[RequestBucket, float]:
    return {policy.bucket: policy.requests_per_second for policy in request_bucket_policies()}


def resolution_lookup_bucket() -> RequestBucket:
    """The bucket that paces venue-resolution lookups; exactly one bucket declares it."""
    declared = [p.bucket for p in request_bucket_policies() if p.resolution_lookups]
    if len(declared) != 1:
        raise ValueError(f"exactly one bucket must pace resolution lookups, got {declared}")
    return declared[0]


def bar_prewarm_buckets() -> tuple[RequestBucket, ...]:
    """The buckets ``bucket_for_instrument`` can return, in declaration order."""
    return tuple(p.bucket for p in request_bucket_policies() if p.bar_listing is not None)


def bar_listing(bucket: RequestBucket) -> BarListing:
    """Where the listing lifecycle of ``bucket``'s instruments lives; fails loud for a bucket that
    is not a bar-prewarm bucket."""
    listing = _policy(bucket).bar_listing
    if listing is None:
        raise ValueError(f"request bucket {bucket!r} is not a bar-prewarm bucket")
    return listing


# Process-scoped per-bucket pacers, one token bucket per bucket for the lifetime of the
# process. A :class:`JobRequestGovernor` cannot cover the un-governed lazy
# backfill path (``bar_provider._try_backfill`` passes ``governor=None``): there
# is no job to scope one to, and a paper/live engine — the one job class with NO
# deadline (``rivus.application.compute.workers.job.deadlines.ACTIVE_DEADLINE_SECONDS`` is None for
# engines) — outlives any per-job object. Crypto venue clients carry their own
# ``TokenBucketRateLimiter``, but ``us_equity_bar_source``/``ashare_bar_source``
# carry none, so on that path those vendors were hit entirely unpaced.
#
# Consumed by :meth:`PrefixRoutingBarSource.fetch_window` — the one place every
# routed fetch (lazy backfill, engine gap-reconcile, engine warmup, server ML
# probe, ml_cli) both names its bucket and sits on the real outbound request.
# Deliberately NOT wired into :meth:`JobRequestGovernor.charge`: the design retains
# the governor's own ``_pace`` bucket unchanged, and the two in series at the
# same rate converge to the same steady-state rate.
#
# ponytail: process-scoped. Two engine processes on one host still issue 2x rate
# to the same venue; per-host pacing would need a shared token store.
_PROCESS_BUCKET_PACERS: Final[ProcessCache[RequestBucket, TokenBucketRateLimiter]] = ProcessCache(
    "rivus.core.market_data.fetch.governor._PROCESS_BUCKET_PACERS"
)
_PROCESS_BUCKET_PACERS_LOCK: Final[threading.Lock] = threading.Lock()


def process_pacer_for_bucket(bucket: RequestBucket) -> TokenBucketRateLimiter:
    """The process-wide token bucket pacing outbound calls to ``bucket``."""
    with _PROCESS_BUCKET_PACERS_LOCK:
        pacer = _PROCESS_BUCKET_PACERS.get(bucket)
        if pacer is None:
            rate = bucket_requests_per_second().get(bucket)
            if rate is None:
                raise ValueError(f"no configured request rate for bucket {bucket!r}")
            pacer = TokenBucketRateLimiter(rate=rate, burst=int(rate))
            _PROCESS_BUCKET_PACERS[bucket] = pacer
        return pacer


def retry_policy_for_bucket(bucket: RequestBucket) -> VenueRetryPolicy:
    """The bounded-retry policy for ``bucket``. Fails loud on an unregistered bucket."""
    return _policy(bucket).retry_policy


class _BarBucketPrefixRegistry:
    """Thread-safe container holding registered bar-prewarm request bucket prefixes."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.entries: tuple[tuple[str, RequestBucket], ...] = ()


_BAR_BUCKET_PREFIX_REGISTRY = _BarBucketPrefixRegistry()


def register_bar_bucket_prefix(prefix: str, bucket: RequestBucket) -> None:
    """Register an additional instrument venue prefix onto a bar-prewarm request bucket."""
    cleaned = prefix.strip().rstrip(":")
    if not cleaned or ":" in cleaned:
        raise ValueError(
            f"bar bucket prefix must be a single non-empty venue prefix, got {prefix!r}"
        )
    with _BAR_BUCKET_PREFIX_REGISTRY.lock:
        updated = dict(_BAR_BUCKET_PREFIX_REGISTRY.entries)
        updated[cleaned] = bucket
        _BAR_BUCKET_PREFIX_REGISTRY.entries = tuple(sorted(updated.items()))


def unregister_bar_bucket_prefix(prefix: str) -> None:
    """Remove a previously registered bar-prewarm bucket prefix (idempotent)."""
    cleaned = prefix.strip().rstrip(":")
    with _BAR_BUCKET_PREFIX_REGISTRY.lock:
        updated = dict(_BAR_BUCKET_PREFIX_REGISTRY.entries)
        updated.pop(cleaned, None)
        _BAR_BUCKET_PREFIX_REGISTRY.entries = tuple(sorted(updated.items()))


def bar_bucket_of(instrument_id: str) -> RequestBucket | None:
    """The bar-prewarm request bucket of an instrument id by prefix, ``None`` when no bar venue
    claims it (no prefix, an unknown prefix, or a prediction-family prefix).
    """
    prefix, separator, _feedcode = instrument_id.partition(":")
    if not separator:
        return None
    for registered_prefix, bucket in _BAR_BUCKET_PREFIX_REGISTRY.entries:
        if registered_prefix == prefix:
            return bucket
    if (venue := require_venue_descriptors().bar_fetch_venue_for_prefix(prefix)) is not None:
        return require_venue_descriptors().request_bucket(venue)
    if prefix in us_equity_instrument_prefixes() or prefix == GENERIC_US_EQUITY_PREFIX:
        return US_EQUITY_BUCKET
    if prefix in ASHARE_INSTRUMENT_PREFIXES:
        return ASHARE_BUCKET
    return None


def bucket_for_instrument(instrument_id: str) -> RequestBucket:
    """Classify a bar-prewarm instrument id to its request bucket by prefix.

    Fails loud with ``UnclassifiableInstrumentError`` (a ``ValueError``) on an unknown
    prefix, including prediction-family prefixes, which use the prediction prewarm path.
    """
    bucket = bar_bucket_of(instrument_id)
    if bucket is not None:
        return bucket
    prefix, separator, _feedcode = instrument_id.partition(":")
    if not separator:
        raise UnclassifiableInstrumentError(
            f"bucket_for_instrument requires a prefixed instrument id, got {instrument_id!r}"
        )
    raise UnclassifiableInstrumentError(
        f"bucket_for_instrument cannot classify prefix {prefix!r} of {instrument_id!r} to a "
        "known bar-prewarm bucket (crypto/us_equity/ashare)"
    )


class JobRequestGovernor:
    """Per-venue token-bucket pacing for prepare-stage fetches, one per job.

    One limiter per venue, built eagerly (no init race, venues never block each other),
    with one second of burst. Thread-safe; call :meth:`charge` immediately before each
    vendor call. Rates are read at construction, so venue descriptors must be installed.
    """

    def __init__(
        self,
        *,
        rates: Callable[[], Mapping[RequestBucket, float]] = bucket_requests_per_second,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._limiters: dict[RequestBucket, TokenBucketRateLimiter] = {
            bucket: TokenBucketRateLimiter(
                rate=rate,
                # One second of burst headroom, matching the previous hand-rolled
                # bucket's `capacity = rate`. Every configured rate is integral.
                burst=max(1, int(rate)),
                clock=clock,
                sleep=sleep,
            )
            for bucket, rate in rates().items()
        }

    def charge(self, bucket: RequestBucket) -> None:
        """Pace one real external API call. Fails loud on an unpaced bucket."""
        if bucket not in self._limiters:
            raise ValueError(f"no configured request rate for bucket {bucket!r}")
        self._limiters[bucket].wait()
