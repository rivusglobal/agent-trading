"""Small value types and enums of ``rivus.core.market_data.closure``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Mapping

from rivus.core.contracts.constant import FeedId
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.infra.numeric_coerce import to_int
from rivus.core.infra.storage.block_field import enum_value, optional_stored_text


@dataclass(frozen=True)
class BarRequirement:
    """A single ``instrument × frequency`` bar need, carrying BOTH of its windows.

    Two DISTINCT windows live here, and conflating them is exactly what this shape
    exists to make impossible:

    ``start``/``end`` — the REPLAY span
        UTC, half-open ``[start, end)``. The window the backtest executor's
        simulate loop reads and the alpha-eval child replays. This is also what
        the prediction-market trade-derived prewarm bounds its per-contract fetch against
        (``contract_fetch_window(spec, req.start, req.end)``): a contract's tape is
        bounded by the contract's own life, never widened by strategy warmup.

    ``prewarm_start``/``prewarm_end`` — the PREWARM FETCH span
        UTC. The window the trusted parent fetches into the net-isolated child's
        scratch bar cache: the replay span extended BACKWARD by however much
        warmup history the declaring job needs at this requirement's frequency.

        * backtest/tune/paper supply the strategy's per-frequency
          declaration, resolved by
          :func:`rivus.core.market_data.warmup.resolve_warmup_bars_by_frequency` and
          applied by
          :func:`rivus.core.backtesting.funding_requirements.resolve_backtest_prewarm_window`;
        * alpha-eval declares no warmup — it evaluates alpha families, not
          registered strategies, and holds no strategy object — so its prewarm
          span EQUALS its replay span.

        ``prewarm_end == end`` on every path except one: an independent-batch
        child requiring flat-at-boundary evidence extends a REFERENCE
        instrument's ``prewarm_end`` one bar past ``end`` (see
        :func:`~rivus.core.backtesting.funding_requirements.resolve_backtest_prewarm_window`'s
        ``instrument_id`` parameter) so the parent's prewarm covers the exact
        boundary bar ``BacktestExecutor.prepare`` fetches separately from the
        normal exclusive ``[start, end)`` replay. The end is carried explicitly
        anyway so a consumer reads one whole window from one place instead of
        pairing a prewarm start with a replay end.

    Both windows are resolved at CLOSURE CONSTRUCTION time, so a prewarm executor
    needs nothing but the requirement to know what to fetch — no ``RivusConfig``, no
    strategy instance, and no second resolver call inside its loop. For a plain
    crypto/equity instrument the cold-store copy is itself windowless (it
    over-copies full history); the prewarm span is what bounds the cold-store-MISS
    live backfill, where an unbounded window would otherwise fetch the 3-year
    ``now``-relative default.
    """

    instrument_id: str
    frequency: str
    start: datetime
    end: datetime
    prewarm_start: datetime
    prewarm_end: datetime


class DataManifestStatus(StrEnum):
    """Status of a staged-data fingerprint, per source and overall.

    ``AVAILABLE``   every hashed source was fingerprinted from its staged bytes.
    ``PARTIAL``     at least one declared source cannot be fingerprinted (reason named).
    ``NOT_STAGED``  the parent staged nothing to fingerprint (reason named).
    ``UNAVAILABLE`` legacy: the stamp was written before any fingerprint existed.
    """

    AVAILABLE = "available"
    PARTIAL = "partial"
    NOT_STAGED = "not_staged"
    UNAVAILABLE = "unavailable"


class ClosureObjectKind(StrEnum):
    """What a staged object is. Each kind has exactly one filename shape in ``closure_object``."""

    NBA_GAME_BARS = "nba_game_bars"
    NBA_GAME_GAMESTATE = "nba_game_gamestate"
    SPORTS_GAME_BARS = "sports_game_bars"
    SPORTS_GAME_GAMESTATE = "sports_game_gamestate"

    @property
    def delayed_by_feed(self) -> FeedId | None:
        """The feed whose publication delay the PARENT bakes into the staged object, else None.

        The delay is applied once, at staging, so the child (tenant code included) only ever holds
        point-in-time-safe rows. The registered venues declare which kinds a feed delays; a kind no
        venue declares is staged at its own stamps and a run cannot declare a delay for it.
        """
        return require_venue_descriptors().closure_kind_feed(self.value)

    def require_delay_feed(self) -> FeedId:
        """The delaying feed of a kind that must have one; raises when no venue declares it."""
        feed = self.delayed_by_feed
        if feed is None:
            raise ValueError(f"closure object kind {self.value!r} has no delaying feed")
        return feed


@dataclass(frozen=True)
class ClosureObjectRequirement:
    """A single stored object: ``kind`` of ``instrument_id`` at ``frequency``.

    The path it lives at, in the durable store and in the child's staging root, is
    owned by :mod:`rivus.core.market_data.closure.object`, never spelled here.
    """

    kind: ClosureObjectKind
    instrument_id: str
    frequency: str

    @property
    def key(self) -> str:
        """Stable human-readable identity, used in errors and declaration markers."""
        return f"{self.kind.value}:{self.instrument_id}@{self.frequency}"


class SkipCause(StrEnum):
    """Why an instrument was skipped (standing order 13): the fixed cause class of a skip reason.

    Every cause is a per-instrument data failure, and each records the same way: the instrument is
    excluded, counted, logged and stamped on the result metadata, never repaired.
    ``INVALID_VENDOR_BARS`` is the one cause with its own, tighter cap: a fetched batch that breaks
    an OHLC invariant is refused at the fetch seam (the bytes are never written, filled or refetched
    from another vendor), and that instrument is skipped for the job. Because one malformed row is
    evidence about the VENDOR rather than about one instrument's history, more than a small share
    of the universe skipped for this cause fails the job
    (``rivus.core.market_data.closure.invalid_vendor_bars``). A vendor outage is not skipped away:
    it fails many instruments, so the skip threshold ends the run. A missing bar head is not about
    one instrument and stays loud, so it has no cause here.
    """

    NO_BARS = "no_bars"
    NO_CATALOG_ROW = "no_catalog_row"
    THIN_BARS = "thin_bars"
    SYMBOL_REJECTED = "symbol_rejected"
    INSTRUMENT_UNCLASSIFIABLE = "instrument_unclassifiable"
    FETCH_FAILED = "fetch_failed"
    GAMESTATE_SEED_FAILED = "gamestate_seed_failed"
    NO_CONTRACT_SPEC = "no_contract_spec"
    PREWARM_GAP = "prewarm_gap"
    BARS_OUTSIDE_WINDOW = "bars_outside_window"
    INVALID_VENDOR_BARS = "invalid_vendor_bars"
    # Re-based history the vendor cannot serve whole: old and new price bases are never spliced.
    SERIES_CONFLICT = "series_conflict"


class FetchFailureKind(StrEnum):
    """Why a fetch failed, a closed set safe to show the job owner (never the vendor's text)."""

    RATE_LIMITED = "rate_limited"
    QUOTA_EXHAUSTED = "quota_exhausted"
    AUTH = "auth"
    UNKNOWN_SYMBOL = "unknown_symbol"
    VENUE_REJECTED = "venue_rejected"
    VENUE_UNAVAILABLE = "venue_unavailable"
    VENUE_ERROR = "venue_error"


class StagedDataReason(StrEnum):
    NOTHING_STAGED = "nothing_staged"
    READ_FROM_SHARED_STORAGE_AT_SIMULATE = "read_from_shared_storage_at_simulate"
    TOO_MANY_FILES_TO_HASH = "too_many_files_to_hash"
    TOO_MANY_BYTES_TO_HASH = "too_many_bytes_to_hash"
    STAGED_BUT_NOT_FINGERPRINTED = "staged_but_not_fingerprinted"  # staged, non-empty, unhashed
    PRE_FINGERPRINT_PATH = "pre_fingerprint_path"  # caller cannot produce a fingerprint
    IN_PROCESS_NO_STAGING = (
        "in_process_no_parent_staging_step"  # in-process run: no parent staging step
    )


class StagedDataSource(StrEnum):
    """Value is the scratch subdirectory (relative to the scratch root) for staged sources."""

    BARS = "bar_cache"  # bars plus their sidecars/markers/declarations
    FUNDING = "funding_cache"
    PERP_FUNDING = "perp_funding"
    SIGNALS = "signal_cache"  # alpha-signal parquets
    MODELS = "model_cache"  # ML model artifact subtree
    RESOLUTIONS = (
        "artifacts/resolution"  # venue resolutions (the rest of artifacts/ is child output)
    )
    BASKET_CACHE = "basket_cache"  # staged only on the child-scratch basket path; not hashed
    FIELD_CACHE = "field_cache"  # run-private field store the child reads; staged, not hashed
    BASKETS = "baskets"  # read from shared storage at simulate time, never staged
    EXTERNAL_FIELDS = "external_fields"  # declared, but nothing was staged into field_cache


@dataclass(frozen=True)
class SourceManifest:
    """``sha256`` is set iff ``status`` is AVAILABLE; ``reason`` iff it is not."""

    source: StagedDataSource
    status: DataManifestStatus
    file_count: int
    total_bytes: int
    sha256: str | None
    reason: StagedDataReason | None

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source.value,
            "status": self.status.value,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "sha256": self.sha256,
            "reason": None if self.reason is None else self.reason.value,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> SourceManifest:  # summary-row boundary
        raw_reason = data["reason"]
        return cls(
            source=enum_value(StagedDataSource)(data["source"]),
            status=enum_value(DataManifestStatus)(data["status"]),
            file_count=to_int(data["file_count"]),
            total_bytes=to_int(data["total_bytes"]),
            sha256=optional_stored_text(data["sha256"]),
            reason=None if raw_reason is None else enum_value(StagedDataReason)(raw_reason),
        )
