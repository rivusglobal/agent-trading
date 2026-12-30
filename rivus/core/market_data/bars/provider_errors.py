"""Bar provider protocol, domain error hierarchy, constants, and shared pure helpers."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Final, List, NoReturn, Protocol, Sequence, runtime_checkable

import pyarrow as pa

from rivus.core.infra.process.env_hook import read_process_env
from rivus.core.market_data.backend_hook import require_coordination_backend_factory
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bars.ashare_volume_rebase import RequestBudgetExhaustedError
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.market_data.bars.coverage_holes import HoleKind
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.bars.sources.ashare_bar_source import ASHARE_INSTRUMENT_PREFIX
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    GENERIC_US_EQUITY_PREFIX,
    TIINGO_IEX,
    TIINGO_PAID_PLAN_CONFIRMED,
    YFINANCE_EQUITY,
    us_equity_instrument_prefixes,
    us_equity_source_by_prefix,
)
from rivus.core.market_data.bars.timestamp_convention import DailyStampClass
from rivus.core.market_data.cache.shared_bar_cache_guard import guard_bar_cache_root
from rivus.core.market_data.client import Bar as MarketDataBar
from rivus.core.market_data.clients.constant import ASHARE_HISTORY_COUNT
from rivus.core.market_data.clients.symbology import ASHARE_VENUE
from rivus.core.market_data.equity_adjustment_resync import (
    DAILY_FREQUENCY,
    is_equity_daily_instrument,
    is_us_equity_instrument,
)
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fetch.errors import (
    TransientVenueError,
    VenueRateLimitError,
)
from rivus.core.market_data.hooks.cloud_probe_hook import require_cloud_is_gcp
from rivus.core.market_data.hooks.http_transport_errors_hook import require_http_transport_errors
from rivus.core.market_data.rate_limit_cooldown import CooldownBranch, rate_limit_cooldown_pk
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.market_data.series.vendor_pin import read_series_vendor, serving_vendor_ids
from rivus.core.research.features.bar.types import BarWriteStatus
from rivus.core.research.features.rate_limit_cooldown_store import RateLimitCooldownStore
from rivus.core.research.features.types import LiveBackfillCandidateFailure, StoredBarSeries

if TYPE_CHECKING:
    from rivus.core.market_data.fetch.governor import JobRequestGovernor

BAR_PROVIDER_LOGGER_NAME: Final[str] = "rivus.core.market_data.bars.provider"
logger = logging.getLogger(BAR_PROVIDER_LOGGER_NAME)

_LOCAL_SHARD_READ_ERRORS = (OSError, ValueError, pa.ArrowException)

#: Cap for vendor/exception text interpolated into a raised message (``safe_log_text`` default is
#: 64).
_LOG_DETAIL_MAX_CHARS = 512

# Instruments ensured at once by one prewarm outside an ingestion run. Each instrument's remedies
# are I/O: a cold-store copy, a vendor fetch (paced by the governor's per-venue pacer) and a
# write-back, so a large universe is far too slow serially.
_PREWARM_PARALLEL_INSTRUMENTS: Final[int] = 8

# Monthly shards of one series copied at once: a daily series from 2010 is ~200 small objects, and
# one at a time is too slow for a large universe. Times the instrument
# width it must not exceed ``BLOB_HTTP_POOL_MAXSIZE``.
_PREWARM_PARALLEL_SHARDS: Final[int] = 16

_BAR_CONSOLIDATED_PREFIX = "bar/consolidated/"
ASHARE_INSTRUMENT_ID_PREFIX = f"{ASHARE_VENUE}:"
_ASHARE_SHARD_KEY = re.compile(rf"^{ASHARE_VENUE}_(?P<code>\d{{6}})_(?P<suffix>SH|SZ|BJ)_1d_")
_GCP_PREFLIGHT_DATA_BUCKET_ENV = "GCP_PREFLIGHT_DATA_BUCKET"
_RIVUS_DATA_ROOT_ENV = "RIVUS_DATA_ROOT"

# Bar-convention read-side gate rollout control. OFF by default because many
# `bar/consolidated/` objects in production storage carry no convention
# marker at all: enforcing the gate before those objects are
# remediated would hard-fail reads across a large fraction of the historical
# dataset. This is a TEMPORARY rollout toggle, not a permanent escape hatch and
# not a silent fallback — while it is off, every shard served without a verified
# convention emits `bar_convention_gate_disabled_unverified_shard_served`, every
# time. Turning it on is the explicit final step of the remediation runbook
# (report -> stamp-verified -> quarantine -> re-seed -> enable), documented in the
# bar timestamp convention runbook.
_BAR_CONVENTION_GATE_ENV = "RIVUS_BAR_CONVENTION_GATE_ENABLED"

_DEFAULT_LIVE_BACKFILL_DAYS = 365 * 3
_US_EQUITY_INTRADAY_BACKFILL_DAYS_BY_FREQUENCY = {
    "1m": 7,
    "2m": 59,
    "5m": 59,
    "15m": 59,
    "30m": 59,
    "1h": 729,
}
_US_EQUITY_INTRADAY_BACKFILL_DAYS_BY_SOURCE = {
    YFINANCE_EQUITY: _US_EQUITY_INTRADAY_BACKFILL_DAYS_BY_FREQUENCY,
}

# A-share daily bars come from Tencent, which serves up to ``ASHARE_HISTORY_COUNT``
# (~2000) daily rows per fetch — roughly 8 years of sessions. The generic
# ``_DEFAULT_LIVE_BACKFILL_DAYS`` (3 years) would throw away over half that real
# depth for A-share, so derive the lookback FROM the row cap rather than restating
# a second "8 years" magic number that could drift out of sync with it. A-share
# trades ~250 sessions/year (same order as US markets), so convert rows -> calendar
# days at ``365.25 / _ASHARE_TRADING_DAYS_PER_YEAR`` days per session. Tencent
# tolerates over-asking and trims to ``[start, end)`` (see the ``ASHARE_HISTORY_COUNT``
# comment), so the ``+ 1`` safety-margin day only widens the depth reached, never
# wastes available history — under-asking would leave real bars on the table.
_ASHARE_TRADING_DAYS_PER_YEAR = 250

# Shard columns whose NaN means "source did not carry it": the merge keeps
# the existing non-null value instead of letting the last row erase it.
_NULL_PRESERVING_BAR_COLUMNS = ("quote_volume", "base_volume", "vwap")

#: Emitted when a peer-resolved top-up's re-copy of the cold store into scratch copied
#: nothing, just before that instrument fails loud. Grep-countable failure counter.
BAR_PREWARM_PEER_RESOLVED_RECOPY_EMPTY_EVENT = "bar_prewarm_peer_resolved_recopy_empty"

BAR_WRITEBACK_STAMP_CLASS_REFUSED_EVENT = "bar_backfill_cold_store_writeback_stamp_class_refused"

#: Emitted when a head top-up is skipped because the ledger already proves the head empty.
BAR_PREWARM_HEAD_DEPTH_UNAVAILABLE_CACHED_EVENT = "bar_prewarm_head_depth_unavailable_cached"

#: Emitted when a well-formed hot-cache shard was found older than its
#: cold-store twin and was overwritten from the cold store. Grep-countable so
#: the size of the self-healing corpus is observable from logs alone.
BAR_COLD_STORE_STALE_SHARD_REFRESHED_EVENT = "bar_backfill_cold_store_stale_shard_refreshed"

#: Emitted when a superseded local hot-cache shard could not be merged with a newer verified
#: cold-store shard (e.g. legacy pre-cutover shard missing inline convention or ``source`` column,
#: or unclean local timestamps) and was replaced verbatim from the cold store.
BAR_COLD_STORE_INCOMPATIBLE_LOCAL_SHARD_REPLACED_EVENT = (
    "bar_backfill_cold_store_incompatible_local_shard_replaced"
)

_LEGACY_DAILY_STAMP_CLASSES: frozenset[DailyStampClass] = frozenset(
    {DailyStampClass.ET_MIDNIGHT, DailyStampClass.MIXED}
)

# Known vendor response-text shapes for "the wire-format symbol was rejected
# outright" (vs. rate-limited/transient/genuinely-empty). These are two
# US-equity vendors' exact 4xx bodies. Extend
# this tuple, never guess a generic substring, when a new vendor's
# invalid-symbol shape is confirmed.
_VENDOR_SYMBOL_REJECTED_ERROR_FRAGMENTS: Final[tuple[str, ...]] = (
    "invalid symbol",  # {"message":"invalid symbol: BRK-B"}
    # Twelve Data: "**symbol** or **figi** parameter is missing or invalid". Anchored to
    # the literal "symbol"/"figi" clause (not the generic "parameter is missing or
    # invalid" tail) so an unrelated bad-parameter rejection -- e.g. a bad apikey or
    # interval -- is never misclassified as a symbol-format rejection.
    "symbol** or **figi** parameter is missing or invalid",
)

_COOLDOWN_KINDS: Final[frozenset[HoleKind]] = frozenset({HoleKind.HEAD_TOPUP, HoleKind.COLD_MISS})
_WRAPPING_KINDS: Final[frozenset[HoleKind]] = frozenset({HoleKind.TAIL_TOPUP, HoleKind.GAP_TOPUP})
_HOLE_LABELS: Final[dict[HoleKind, str]] = {
    HoleKind.TAIL_TOPUP: "stale cold-store tail",
    HoleKind.GAP_TOPUP: "internal cold-store gap",
    HoleKind.HEAD_TOPUP: "shallow cold-store head",
    HoleKind.COLD_MISS: "cold-store miss",
}

# Write-back outcomes that leave the cold store without this run's bars.
_UNWRITTEN_STATUSES: Final[frozenset[BarWriteStatus]] = frozenset(
    {
        BarWriteStatus.SERIES_CONFLICT,
        BarWriteStatus.VENDOR_MISMATCH,
        BarWriteStatus.CONVENTION_REFUSED,
        BarWriteStatus.CAS_LOST,
        BarWriteStatus.WRITE_FAILED,
    }
)


@runtime_checkable
class BarProvider(Protocol):
    """Protocol for any object that can return historical bars per instrument."""

    def get_bars(self, instrument_id: str, lookback: int, frequency: str) -> List[Bar]:
        """Return the last (most recent) ``lookback`` bars for ``instrument_id`` at
        ``frequency``.
        """
        ...


class NoBarsAvailableError(RuntimeError):
    """Raised by :func:`_fetch_live_backfill_bars` when every candidate source
    returned an empty result (no bars) and none raised a real, non-transient
    exception.

    This is the genuine "no history reaches this far back" case (e.g. a
    staggered-listing instrument whose real history postdates the requested
    window start) and is distinct from a permanent misconfiguration (auth
    failure, malformed symbol, ...), which continues to raise the generic
    :class:`RuntimeError`. Subclasses :class:`RuntimeError` so existing
    callers doing ``except RuntimeError`` are unaffected.
    """


class TailHoleRefusedError(RuntimeError):
    """A tail top-up's first bar skips whole months after the stored newest bar."""


class LiveHoleFetchError(RuntimeError):
    """The live fetch of a stored tail or gap failed; ``__cause__`` is the vendor failure."""


class InternalGapUnfetchableError(RuntimeError):
    """No vendor has bars for a gap in the cold store: between two stored runs (the first may
    precede the window), or the tail of a delisted name after stored window bars. ``gap_windows``
    lists every such gap of the series; every other hole was filled."""

    def __init__(
        self,
        instrument_id: str,
        frequency: str,
        gap_start: datetime,
        gap_end: datetime,
        vendor_outcomes: str,
    ) -> None:
        super().__init__(
            f"prewarm_bar_cache: internal cold-store gap for {safe_log_text(instrument_id)} at "
            f"{safe_log_text(frequency)} ({gap_start.isoformat()} to {gap_end.isoformat()}) "
            f"and the live fetch failed: no vendor has bars: {vendor_outcomes}"
        )
        self.gap_windows: tuple[tuple[datetime, datetime], ...] = ((gap_start, gap_end),)


class VendorSymbolFormatRejectedError(RuntimeError):
    """Raised by :func:`_fetch_live_backfill_bars` when at least one candidate
    source returned a permanent 4xx symbol-invalid rejection (the vendor's own
    symbol validator rejecting the wire-format ticker outright) and none
    succeeded.

    Distinct from :class:`NoBarsAvailableError` (empty-but-well-formed) and
    from a generic permanent :class:`RuntimeError` (unclassified reason) --
    this is specifically "the wire-format symbol was wrong," a
    data-availability problem this codebase can fix (see
    ``us_equity_http_utils.py``'s per-vendor share-class normalization), not a
    real IC-below-threshold rejection. Subclasses :class:`RuntimeError` so
    existing callers doing ``except RuntimeError`` are unaffected.
    """


class VendorAccessDeniedError(RuntimeError):
    """Raised by :func:`_fetch_live_backfill_bars` when every real candidate failure was the
    vendor refusing the request itself (HTTP 401/403: credential or plan), never the symbol.

    A permanent, owner-actionable refusal: a retry cannot clear it. Subclasses
    :class:`RuntimeError` so callers catching ``RuntimeError`` are unaffected.
    """


class LiveBackfillRetriesExhaustedError(TransientVenueError):
    """Raised by :func:`_fetch_live_backfill_bars_with_retry` when every one of
    the venue's ``VenueRetryPolicy.max_attempts`` attempts all failed with a transient venue
    fault.

    Typed as a :class:`~rivus.core.market_data.fetch.errors.TransientVenueError`
    by construction, not by assumption: ``last_error`` is assigned in exactly
    one place — the ``except _transient_backfill_errors()`` clause — and the
    terminal raise is reachable only via that clause's ``break``. So a
    retry-exhaustion is ALWAYS a transient exhaustion, and this type asserts
    nothing that was not already guaranteed. It exists so a caller that wants
    to ask "was this a venue throttle?" can ask with an ``except`` clause
    instead of a forbidden substring match on the message (see
    :func:`_hole_closures`, which memoizes exactly this
    outcome as a rate-limit cooldown).

    Its message text is FROZEN character-for-character:
    ``rivus/application/research/campaigns/quota.py``'s ``_LIVE_BACKFILL_EXHAUSTED_ERROR_FRAGMENTS``
    matches ``"Live backfill failed for"`` on it -- together with this class's
    NAME, listed in ``TRANSIENT_VENUE_ERROR_CLASS_NAMES`` -- to drive
    campaign-level vendor suspension via ``is_vendor_rate_limit_exhaustion``.
    Renaming the class or changing the wording
    silently breaks that classifier; a cross-check test in
    ``tests/rivus/test_campaign_detail_read_model.py`` drives the real function
    and pins it.

    Subclasses :class:`RuntimeError` (through ``TransientVenueError``) so every
    existing ``except RuntimeError`` handler on this shared surface — the tail
    and gap closures' wraps, the cold-miss branch (and through it :func:`_try_backfill`), both
    resync paths — behaves exactly as before.
    """


class StaleEpochShardError(ValueError):
    """A shard was written in another ledger epoch than its series' current one."""


class RebasedHistoryIncompleteError(RuntimeError):
    """A re-based series' history could not be had whole from the vendor; nothing was written."""

    def __init__(
        self,
        message: str,
        *,
        instrument_id: str | None = None,
        suppressed_by_cooldown: bool = False,
    ) -> None:
        super().__init__(message)
        self.instrument_id = instrument_id
        self.suppressed_by_cooldown = suppressed_by_cooldown


class RebaseRefusedError(RebasedHistoryIncompleteError):
    """The series has re-based and the caller forbade rewriting it; nothing was written."""


@dataclass(frozen=True)
class _EnsureContext:
    """What every ensure remedy needs: the series, the venue governor and the first instant a bar
    can exist in the job's window (None for the windowless cold-miss fetch). ``delisted``: the
    window was clamped to the name's delisting date."""

    series: StoredBarSeries
    governor: "JobRequestGovernor | None"
    window_head: datetime | None
    delisted: bool = False
    bar_source: BarFetchSource | None = None
    materialize_hot_cache: bool = True


@dataclass(frozen=True)
class AShareResyncOptions:
    """Optional per-run overrides for :func:`resync_ashare_daily_history`."""

    reach_back: Mapping[str, datetime] | None = None
    bar_source: BarFetchSource | None = None


def _bar_convention_gate_enabled() -> bool:
    """True when the read-side convention gate refuses unverified shards."""
    return (read_process_env(_BAR_CONVENTION_GATE_ENV) or "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def _as_utc(ts: datetime) -> datetime:
    """Normalize a datetime to UTC-aware."""
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _ashare_live_backfill_days() -> int:
    """Live-backfill lookback for A-share daily bars, derived from the row cap.

    Computed lazily (rather than at module import) so that
    ``rivus.adapters.tencent.bars`` — which imports
    ``us_equity_http_utils`` — is only loaded on first A-share use. A module-level
    import here created a cycle: adapter → us_equity_http_utils → models.bar →
    rivus.core → fields → bar_provider → ashare_adapter (partially
    initialized), which broke fresh-interpreter imports of
    ``rivus.entry.wiring.symbol_enrichment`` and the market-data adapters.
    """
    return int(ASHARE_HISTORY_COUNT * 365.25 / _ASHARE_TRADING_DAYS_PER_YEAR) + 1


# Transient (retryable) venue faults on the live-backfill fetch: venue HTTP
# 429 surfaces as ``VenueRateLimitError`` and 5xx as ``TransientVenueError``
# (both classified at the client; ``VenueRateLimitError`` subclasses
# ``TransientVenueError`` so this tuple still catches it), and a dropped
# connection or read timeout on any ``requests``-based bar source surfaces as
# ``requests`` ``ConnectionError``/``Timeout``. Everything else (HTTP 4xx, bad
# symbol, empty result) is permanent and is NOT retried.
def _transient_backfill_errors() -> tuple[type[BaseException], ...]:
    return (TransientVenueError, *require_http_transport_errors())


def _default_bar_root() -> Path:
    explicit = (read_process_env("RIVUS_BAR_CACHE_ROOT") or "").strip()
    if explicit:
        return guard_bar_cache_root(Path(explicit).expanduser())
    configured_root = read_process_env(_RIVUS_DATA_ROOT_ENV)
    data_root = "/data" if configured_root is None else configured_root
    return guard_bar_cache_root(Path(data_root).expanduser() / "bar")


def _is_gcp_cloud_backend() -> bool:
    return require_cloud_is_gcp()


def bar_backfill_claim_key(instrument_id: str, frequency: str) -> tuple[str, str]:
    """Shared `(pk, sk)` fetch-coalescing claim key for bar backfill.

    Every `coalesce_fetch`/`fetch_claim` call site for bar backfill must use
    this exact key shape so concurrent Batch containers and resync passes
    coalesce onto the same lock namespace instead of stampeding a live
    source independently.
    """
    pk = "bar-backfill-lock"
    return pk, f"{pk}/{instrument_id}/{frequency}"


def is_ashare_daily_instrument(instrument_id: str, frequency: str) -> bool:
    """Return True for an A-share instrument at the daily frequency.

    The A-share-scoped counterpart to :func:`is_equity_daily_instrument` (which
    correctly rejects A-share for its US-equity callers). Gates both the A-share
    live-backfill lookback and :func:`resync_ashare_daily_history`. A-share bars are
    Tencent-served qfq (front-adjusted) daily bars, so — unlike US equities — there
    is no adjustment-basis staleness to detect here (see
    :func:`resync_ashare_daily_history`).
    """
    if frequency != DAILY_FREQUENCY:
        return False
    prefix, separator, _feedcode = instrument_id.partition(":")
    if not separator:
        return False
    return prefix == ASHARE_INSTRUMENT_PREFIX


def _live_backfill_lookback_days(instrument_id: str, frequency: str) -> int:
    if is_ashare_daily_instrument(instrument_id, frequency):
        return _ashare_live_backfill_days()
    prefix, _separator, _feedcode = instrument_id.partition(":")
    source = us_equity_source_by_prefix().get(prefix)
    if source is not None:
        by_frequency = _US_EQUITY_INTRADAY_BACKFILL_DAYS_BY_SOURCE.get(source)
        if by_frequency is not None and frequency in by_frequency:
            return by_frequency[frequency]
    return _DEFAULT_LIVE_BACKFILL_DAYS


def _is_wire_format_symbol_rejection(
    candidate_instrument_id: str, failure: LiveBackfillCandidateFailure
) -> bool:
    """True when ``failure`` is a genuine wire-format ticker rejection rather than an HTTP 404
    for an unknown or delisted plain ticker.

    Twelve Data returns the same HTTP 404 body (``**symbol** or **figi** parameter is missing or
    invalid``) for both wire-format mismatches (e.g. ``BRK-B`` before dot normalization) and plain
    delisted tickers absent from its catalog (e.g. ``AFBI``, ``GTLS``). A non-404 rejection
    (HTTP 400 ``invalid symbol``) always counts; an HTTP 404 only counts when the ticker carries
    punctuation or non-ASCII characters (or is empty) that a vendor adapter could misformat.
    """
    if not failure.symbol_rejected:
        return False
    if not failure.unknown_symbol:
        return True
    _prefix, separator, symbol = candidate_instrument_id.partition(":")
    ticker = symbol if separator else candidate_instrument_id
    return not (ticker.isascii() and ticker.isalnum())


@dataclass
class _LiveBackfillFailureTally:
    """What the live-backfill candidate fan-out saw fail, for the exhausted-error classification."""

    failures: list[str] = field(default_factory=list)
    transient: bool = False
    rate_limited: bool = False
    real_exception: bool = False
    symbol_rejected: bool = False
    # Non-unimplemented failures that were not an access refusal: zero means every failure was one.
    real_not_access_denied: int = 0
    max_retry_after_seconds: float | None = None

    def record_failure(
        self, candidate_instrument_id: str, failure: LiveBackfillCandidateFailure
    ) -> None:
        # Unprovisioned sources (`source_not_implemented`) and plain HTTP 404 unknown/delisted or
        # plan-excluded symbols (`unknown_symbol` without wire-format rejection) mean this vendor
        # cannot serve the name, not a real operational fault: if every candidate either returned
        # empty or cannot serve the symbol, the fan-out collapses to `NoBarsAvailableError`.
        # Genuine wire-format rejections, auth refusals, 400/422 errors, and missing credentials on
        # gated sources still set `real_exception` and fail loudly.
        wire_symbol_rejected = _is_wire_format_symbol_rejection(candidate_instrument_id, failure)
        if not failure.source_not_implemented:
            self.real_not_access_denied += not failure.access_denied
            if wire_symbol_rejected or not failure.unknown_symbol:
                self.real_exception = True
            self.symbol_rejected = self.symbol_rejected or wire_symbol_rejected
        self.transient = self.transient or failure.transient
        if failure.rate_limited:
            self.rate_limited = True
            if failure.retry_after_seconds is not None:
                previous = self.max_retry_after_seconds
                self.max_retry_after_seconds = (
                    failure.retry_after_seconds
                    if previous is None
                    else max(previous, failure.retry_after_seconds)
                )
        self.failures.append(
            f"{safe_log_text(candidate_instrument_id)}: "
            f"{failure.label} {safe_log_text(failure.message, _LOG_DETAIL_MAX_CHARS)}"
        )

    def raise_exhausted(self, message: str) -> NoReturn:
        # A transient venue fault on any candidate (with none succeeding) is raised as
        # a retryable error so the governed retry layer can back off and try the whole
        # source fan-out again; a purely permanent/empty exhaustion is a hard failure.
        # A rate-limit fault on any candidate collapses to VenueRateLimitError (not the
        # plain TransientVenueError) so the retry layer gives the WHOLE fan-out the
        # long penalty-window schedule, carrying the max retry_after_seconds seen
        # across candidates.
        if self.rate_limited:
            raise VenueRateLimitError(message, retry_after_seconds=self.max_retry_after_seconds)
        if self.transient:
            raise TransientVenueError(message)
        if not self.real_exception:
            raise NoBarsAvailableError(message)
        if self.symbol_rejected:
            raise VendorSymbolFormatRejectedError(message)
        if self.real_not_access_denied == 0:
            raise VendorAccessDeniedError(message)
        raise RuntimeError(message)


def _keeps_the_series(
    candidate_instrument_id: str, frequency: str, failure: LiveBackfillCandidateFailure
) -> bool:
    """True when a failed daily Tiingo fetch must not let another vendor answer: the first write
    pins a series for good, and only "no source", a rejected symbol or HTTP 404 mean Tiingo
    cannot serve the name."""
    cannot_serve = (
        failure.source_not_implemented or failure.symbol_rejected or failure.unknown_symbol
    )
    vendor = candidate_instrument_id.partition(":")[0]
    return frequency == "1d" and vendor == TIINGO_IEX and not cannot_serve


def _live_backfill_instrument_candidates(instrument_id: str, frequency: str) -> tuple[str, ...]:
    prefix, separator, symbol = instrument_id.partition(":")
    if not separator:
        return (instrument_id,)
    if prefix == GENERIC_US_EQUITY_PREFIX:
        # A series never mixes vendors: once its ledger pin names a vendor, every later fetch
        # (tail top-up, gap fill) uses that vendor only. A first request walks the vendor order
        # and the write pins the vendor that returned the bars (``_claim_serving_vendor``).
        return serving_vendor_ids(SeriesId(instrument_id, frequency))
    # A vendor-named prefix is a PROVENANCE CLAIM about the stored bytes, not a
    # routing hint: bars keyed `tiingo_iex:SPY` must have come from Tiingo. The
    # writeback keys the cold-store shard on the REQUESTED instrument_id
    # (`_write_cold_store_backfill`), and `_fetch_live_backfill_bars` returns a
    # bare bar list that carries no record of which candidate served it -- so
    # fanning a pinned prefix out across other vendors silently relabels one
    # vendor's bars as another's. That is what wrote yfinance bars (stamped at
    # ET midnight) into `tiingo_iex_*` shards, under a
    # `start-aligned-1` marker vouching for them, for every instrument in the
    # daily worldview backfill.
    #
    # A missing credential merely made it fire daily; ANY Tiingo outage,
    # rate-limit, or symbol rejection produced the same corruption. So the fix
    # is to delete the substitution rather than to plumb provenance through the
    # return type: with no fan-out there is no code path on which the returned
    # bars came from a vendor other than the one the key names.
    #
    # Callers that genuinely want any-vendor data ask for the generic
    # `us_equity:` prefix above. Those bytes are stored under the generic key
    # with the serving vendor recorded as data, never under another
    # vendor's prefix and never under `tiingo_iex:` just because the catalog
    # row names Tiingo.
    return (instrument_id,)


def _serving_vendor(requested: str, bars: list[MarketDataBar]) -> str | None:
    """Vendor prefix that served ``bars`` fetched for the generic id ``requested``.

    None for every other id: a vendor pin, crypto, A-share and prediction-market ids carry their
    venue in the key and their shards hold no ``source`` column. Raises when the bars of a
    generic request do not name a US-equity vendor of the requested symbol, since the
    serving vendor is recorded data and is never guessed.
    """
    prefix, _separator, symbol = requested.partition(":")
    if prefix != GENERIC_US_EQUITY_PREFIX:
        return None
    served_ids = {bar.instrument_id for bar in bars}
    if len(served_ids) != 1:
        raise ValueError(
            f"bars fetched for {safe_log_text(requested)} name several instrument ids: "
            f"{safe_log_text(','.join(sorted(served_ids)))}"
        )
    served_prefix, separator, served_symbol = bars[0].instrument_id.partition(":")
    if not (
        separator and served_prefix in us_equity_instrument_prefixes() and served_symbol == symbol
    ):
        raise ValueError(
            f"bars fetched for {safe_log_text(requested)} name no US equity vendor: "
            f"{safe_log_text(bars[0].instrument_id)}"
        )
    return served_prefix


def _recorded_serving_vendor(instrument_id: str, frequency: str) -> str | None:
    """The vendor the ledger pin of a generic series names, None when it has no pin yet.

    A ledger read failure is NOT treated as "no pin": it propagates, because a vendor refusal
    must stay loud and a silent fallback could serve another vendor's data (deliberate: it fails
    the bar fetch after the vendor call succeeded).
    """
    return read_series_vendor(SeriesId(instrument_id, frequency))


def _basis_resync_applies(instrument_id: str, frequency: str) -> bool:
    """Series whose vendor restates history, so a re-basis must full-invalidate, never splice.

    US-equity bars (split-adjusted; intraday only once TIINGO_PAID_PLAN_CONFIRMED, as a restate
    refetches the whole history) and A-share daily bars (Tencent qfq, front-adjusted on every
    ex-dividend date). One predicate for the detector call site.
    """
    if TIINGO_PAID_PLAN_CONFIRMED and is_us_equity_instrument(instrument_id):
        return True
    return is_equity_daily_instrument(instrument_id, frequency) or is_ashare_daily_instrument(
        instrument_id, frequency
    )


def _rate_limit_cooldown_backend(
    branch: CooldownBranch,
) -> RateLimitCooldownStore | None:
    """Return the store backend holding ``branch``'s cooldown rows, or ``None``.

    Routed through the shared store adapter, exactly like :func:`fetch_claim`.
    ``None`` means
    no durable store is configured at all: a single local process, no stampede
    to dampen, therefore no cooldown store — the pre-existing degradation, not
    a fallback.

    The backend is partition-scoped, so the per-branch ``pk`` is
    bound here and the callers pass only the ``sk``. Constructing a backend
    issues no network call, so nothing here is caught: an unusable store
    configuration is an environment defect that must fail loud. Only the
    callers' actual read/write calls are wrapped.
    """
    return require_coordination_backend_factory()(rate_limit_cooldown_pk(branch))


def _attach_prewarm_branch(exc: BaseException, branch: HoleKind) -> None:
    """Tag ``exc`` with the branch that produced it, WITHOUT changing its type.

    ``rivus/application/compute/workers/runner.py``'s failure handler can only read attributes off
    the caught exception — it has no visibility into this module's own log
    calls, so a log-call-only ``extra={"branch": ...}`` never reaches the final
    ``compute_ic_prewarm_failed`` CloudWatch record. This plain
    attribute is the carrier that does.

    Deliberately a bare attribute set, not a new exception subclass per
    branch: the head branch's ``except NoBarsAvailableError`` /
    ``except TransientVenueError`` dispatch (see
    ``_hole_closures``) depends on the ORIGINAL exception
    type surviving unchanged, and every other branch's callers make the same
    assumption about their own caught types. Wrapping would break that; tagging
    does not.
    """
    vars(exc)["branch"] = branch


def _stored_failure_detail(exc: BaseException) -> str:
    return f"{stored_class_name(exc)}: {exc}"


def _validate_request_date_map(
    instruments: Sequence[str],
    window: tuple[datetime, datetime] | None,
    date_map: Mapping[str, date | None],
    *,
    field_name: str,
    noun: str,
) -> None:
    missing = [i for i in instruments if i not in date_map]
    if missing:
        raise RuntimeError(
            f"{field_name} has no entry for instruments: "
            f"{safe_log_text(str(missing), _LOG_DETAIL_MAX_CHARS)}"
        )
    if window is None and any(date_map[i] is not None for i in instruments):
        raise ValueError(f"{field_name} carries a {noun} date but window is None")


__all__ = [
    "ASHARE_INSTRUMENT_ID_PREFIX",
    "AShareResyncOptions",
    "BAR_COLD_STORE_INCOMPATIBLE_LOCAL_SHARD_REPLACED_EVENT",
    "BAR_COLD_STORE_STALE_SHARD_REFRESHED_EVENT",
    "BAR_PREWARM_HEAD_DEPTH_UNAVAILABLE_CACHED_EVENT",
    "BAR_PREWARM_PEER_RESOLVED_RECOPY_EMPTY_EVENT",
    "BAR_WRITEBACK_STAMP_CLASS_REFUSED_EVENT",
    "BarProvider",
    "InternalGapUnfetchableError",
    "LiveBackfillRetriesExhaustedError",
    "LiveHoleFetchError",
    "NoBarsAvailableError",
    "RebasedHistoryIncompleteError",
    "RequestBudgetExhaustedError",
    "StaleEpochShardError",
    "TailHoleRefusedError",
    "VendorAccessDeniedError",
    "VendorSymbolFormatRejectedError",
    "_ASHARE_SHARD_KEY",
    "_ASHARE_TRADING_DAYS_PER_YEAR",
    "_BAR_CONSOLIDATED_PREFIX",
    "_BAR_CONVENTION_GATE_ENV",
    "_COOLDOWN_KINDS",
    "_DEFAULT_LIVE_BACKFILL_DAYS",
    "_EnsureContext",
    "_GCP_PREFLIGHT_DATA_BUCKET_ENV",
    "_HOLE_LABELS",
    "_LEGACY_DAILY_STAMP_CLASSES",
    "_LOCAL_SHARD_READ_ERRORS",
    "_LOG_DETAIL_MAX_CHARS",
    "_LiveBackfillFailureTally",
    "_NULL_PRESERVING_BAR_COLUMNS",
    "_PREWARM_PARALLEL_INSTRUMENTS",
    "_PREWARM_PARALLEL_SHARDS",
    "_RIVUS_DATA_ROOT_ENV",
    "_UNWRITTEN_STATUSES",
    "_US_EQUITY_INTRADAY_BACKFILL_DAYS_BY_FREQUENCY",
    "_US_EQUITY_INTRADAY_BACKFILL_DAYS_BY_SOURCE",
    "_VENDOR_SYMBOL_REJECTED_ERROR_FRAGMENTS",
    "_WRAPPING_KINDS",
    "_as_utc",
    "_ashare_live_backfill_days",
    "_attach_prewarm_branch",
    "_bar_convention_gate_enabled",
    "_basis_resync_applies",
    "_default_bar_root",
    "_is_gcp_cloud_backend",
    "_is_wire_format_symbol_rejection",
    "_keeps_the_series",
    "_live_backfill_instrument_candidates",
    "_live_backfill_lookback_days",
    "_rate_limit_cooldown_backend",
    "_recorded_serving_vendor",
    "_serving_vendor",
    "_stored_failure_detail",
    "_transient_backfill_errors",
    "_validate_request_date_map",
    "bar_backfill_claim_key",
    "is_ashare_daily_instrument",
]
