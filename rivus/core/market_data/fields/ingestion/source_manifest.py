"""``IngestionSource`` manifest: the one typed declaration site for a vendor ingestion
source; ``source_registry.py``, ``cli.py``, ``field_prewarm.py`` and the scheduler
builtin derive from it.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from typing import TYPE_CHECKING, Callable, Mapping, Sequence, TypeVar, cast

from rivus.core.market_data.bars.ensure.fetcher import Fetcher
from rivus.core.market_data.catalog.canonical import (
    CanonicalInstrument,
    canonical_field_instrument_id,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.ingest_mark import IngestMark
from rivus.core.market_data.catalog.schema import AccessScope, AssetClass
from rivus.core.market_data.catalog.types import IngestFrequency
from rivus.core.market_data.closure.adapters import ClosureAdapters
from rivus.core.market_data.fields.field.row_coverage import read_row_coverage
from rivus.core.market_data.fields.field.store import FieldStore
from rivus.core.market_data.fields.ingestion.field.producer_lease import FieldProducerLease
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import FieldSeriesWriteMode
from rivus.core.market_data.fields.ingestion.request_types import RequestBudget, RequestKey
from rivus.core.market_data.fields.ingestion.types import (
    CaptureWindowUtc,
    IngestionFamily,
    RefreshPolicy,
)
from rivus.core.market_data.fields.ingestion.wallet.follow_connectors import WalletFollowConnectors

_T = TypeVar("_T")

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend


class IngestionShape(StrEnum):
    """How a source's fetch is parameterized.

    ``WINDOW`` — fetched over an explicit ``[start, end]`` date range; the
    vendor exposes real historical history that can be re-requested.
    ``AS_OF`` — fetched as a point-in-time snapshot with no retroactive
    history: the vendor only ever serves "as of now", so there is nothing to
    backfill. Every current ``AS_OF`` source is therefore ``DAILY_ONLY`` — but
    that is a consequence of what those vendors offer, NOT an enforced
    invariant: ``IngestionSource`` has no cross-field validation, so an
    ``AS_OF`` source blocked on an unprovisioned credential would legitimately
    be ``MANUAL_ONLY``.
    ``LOCAL_MIGRATION`` — reads a local legacy artifact rather than calling a
    vendor at all; a one-time conversion, so never scheduled.
    """

    WINDOW = "window"
    AS_OF = "as_of"
    LOCAL_MIGRATION = "local_migration"


class SchedulePolicy(StrEnum):
    """Which of the two scheduled run modes a source participates in.

    ``BACKFILL_AND_DAILY`` — appears in both an explicit-window BACKFILL run
    and the incremental DAILY run.
    ``DAILY_ONLY`` — point-in-time sources with no backfillable history; appear
    only in DAILY mode. Every ``IngestionShape.AS_OF`` source is DAILY_ONLY
    today, though nothing in code enforces the pairing.
    ``MANUAL_ONLY`` — never appears in either scheduled mode. Several distinct
    reasons put a source here, and they are NOT interchangeable:
      * its vendor credential is not provisioned, so scheduling it would
        dispatch a guaranteed ``CredentialsNotConfiguredError`` on the daily
        cron across the whole catalog (the deferral the FMP and Intrinio jobs
        document on themselves);
      * its client is still a ``NotImplementedError`` stub and/or its vendor
        signup is an open business decision (ORATS);
      * it reads a LOCAL archive rather than making a live per-day vendor
        call, so a DAILY run has nothing to fetch: a one-time conversion, an
        operator-run backfill off an already-ingested tick archive, or a
        vendor CDN archive that lags real time by too much to be useful
        daily. These carry ``daily_max_window_days=0``.

    Do NOT bulk-promote ``MANUAL_ONLY`` sources to ``BACKFILL_AND_DAILY``.
    Promotion is per-source and requires the specific blocker above to be
    cleared first — for a credential deferral that means the secret is actually
    provisioned, which is an operator action, not a code change.
    """

    BACKFILL_AND_DAILY = "backfill_and_daily"
    DAILY_ONLY = "daily_only"
    MANUAL_ONLY = "manual_only"


class ClientKey(StrEnum):
    """Keys into :class:`SharedClientPool`.

    Today there is one shared-instance client: SEC EDGAR, whose 10
    req/s fair-access throttle and multi-megabyte ticker map make sharing one
    instance across both SEC sources within a run mandatory.
    """

    SEC_EDGAR = "sec_edgar"
    # The run's one request-capped bls.gov GET, shared by all macro_release_bls entries.
    BLS_GET = "bls_get"
    SEC_13F_ZIPS = "sec_13f_zips"
    # Cold-store + packaged CUSIP crosswalk merged once per run for sec_13f.
    SEC_CUSIP_CROSSWALK = "sec_cusip_crosswalk"
    # The run's one SEC limiter: SEC_EDGAR's client and the 13F ZIP fetch both pass it.
    SEC_REQUEST_LIMITER = "sec_request_limiter"
    # Shared Tushare Pro HTTP client across the four A-share non-OHLCV sources.
    TUSHARE = "tushare"
    # Shared rate-limited Polygon HTTP clients (5 req/min rolling window across entries in a run).
    POLYGON_FINANCIALS = "polygon_financials"
    POLYGON_REFERENCE = "polygon_reference"
    # Shared swap index-price HTTP client (caches instrument uly map + rate limiter).
    SWAP_INDEX_PRICE = "swap_index_price"
    # Shared FINRA short-interest client (caches whole-market settlement snapshots per run).
    FINRA_SHORT_INTEREST = "finra_short_interest"


@dataclass(frozen=True)
class CatalogCoverage:
    """Which catalog instruments a source's vendor can actually serve.

    A property of the SOURCE, never of a worldview's ``data_fields``. One uniform shape
    for every source (asset-class set plus listed-only flag): over-fetch is accepted, and
    an instrument the source cannot serve is handled by the per-instrument
    :class:`~rivus.core.market_data.fields.ingestion.errors.SourceCannotServeInstrumentError`
    disposition (which ``check_field_coverage`` surfaces), not by pre-filtering or a
    predictor.

    ``asset_classes`` is EMPTY for a source whose instrument vocabulary is not
    catalog-canonical and which is therefore never catalog-scheduled. A source requested
    as ``<venue>_perp:<BASE>-USDT-SWAP`` is canonicalized to the bare symbol at the
    ``write_field_series``/``write_availability`` boundary, so it is NOT such a case.
    Required-but-empty keeps manual sources from being a structural special case.

    ``listed_only`` excludes instruments whose ``delisting_date`` is strictly before the
    run's as-of date (``None`` means still listed).
    """

    asset_classes: frozenset[AssetClass]
    listed_only: bool
    # When set, scope is further intersected with the instruments whose catalog
    # ingest mark contains this frequency; None leaves the source's scope unchanged.
    requires_ingest_mark: IngestFrequency | None = None
    # When set, a mark whose id is not in the catalog of ``asset_classes`` is another source's
    # business: logged and skipped, never counted against the stale-mark limit.
    own_marks_only: bool = False
    # Classes within ``asset_classes`` whose listed instruments on ``unmarked_exchange`` are
    # admitted without an ingest mark even when ``requires_ingest_mark`` is set.
    unmarked_asset_classes: frozenset[AssetClass] = frozenset()
    unmarked_exchange: str | None = None
    # Catalog instrument access scopes this source resolves over. Defaults to PUBLIC so
    # sources operating on public catalog symbols never pull non-public rows unless they
    # explicitly opt in; PUBLIC sources may never declare non-public instrument scopes.
    instrument_access_scopes: frozenset[AccessScope] = frozenset({AccessScope.PUBLIC})

    def __post_init__(self) -> None:
        if not self.unmarked_asset_classes <= self.asset_classes:
            extra = sorted(ac.value for ac in self.unmarked_asset_classes - self.asset_classes)
            raise ValueError(f"unmarked_asset_classes must be a subset of asset_classes: {extra}")
        if self.unmarked_asset_classes and self.unmarked_exchange is None:
            raise ValueError("unmarked_asset_classes requires unmarked_exchange")
        if not self.instrument_access_scopes:
            raise ValueError("instrument_access_scopes must be non-empty")


@dataclass(frozen=True)
class VendorCredential:
    """One vendor credential (or required non-secret header) a source needs.

    ``is_secret`` is ``False`` only for ``SEC_XBRL_USER_AGENT`` — a required
    request header under SEC's fair-access policy, not a credential — which is
    still provisioned through the same secrets-loader mechanism as a real
    secret.
    """

    env_var: str
    secret_group: str
    secret_json_field: str
    is_secret: bool = True


@dataclass(frozen=True)
class IngestionRequest:
    """One fetch request: an instrument batch over a window or as-of date.

    Exactly one of ``window``/``as_of`` is populated, matching the owning
    source's :class:`IngestionShape` — ``WINDOW`` sources read ``window``,
    ``AS_OF`` sources read ``as_of``, ``LOCAL_MIGRATION`` sources read neither.
    """

    instruments: tuple[str, ...]
    window: tuple[date, date] | None
    as_of: date | None


@dataclass(frozen=True)
class SharedClientPool:
    """Construct-once-per-run cache for clients that must not be duplicated.

    A ``@dataclass(frozen=True)`` can still hold a private mutable field: the
    frozen-ness prevents reassigning the attribute, not mutating the dict it
    points to — exactly the semantics needed here (construct at most once per
    pool instance, never truly-immutable data). One pool is built per
    executor run so a run's SEC calls share one client and the next,
    unrelated run gets a fresh one.
    """

    _cache: dict[ClientKey, object] = field(default_factory=dict, repr=False, compare=False)
    # Entries may run on worker threads (entry lifecycle), so construct-once
    # is locked. Re-entrant: a factory may get another pooled client (the EDGAR client takes
    # the pooled SEC limiter).
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    def get(self, key: ClientKey, factory: Callable[[], _T]) -> _T:
        with self._lock:
            if key not in self._cache:
                self._cache[key] = factory()
            return cast(_T, self._cache[key])


@dataclass(frozen=True)
class IngestionContext:
    """Everything a source's runner needs besides the request itself."""

    store: FieldStore
    catalog: FieldCatalogStore
    clients: SharedClientPool
    ports: IngestionPorts
    # Only a ``bar_store`` source reads it; the manual CLI sets it unless ``--execute``.
    # Defaulted so every other construction site (the scheduled run included) is unchanged.
    dry_run: bool = False
    # ``INSERT_MISSING`` for the CLI's ``--insert-missing``, ``PREPEND_OLDER`` for prewarm's
    # older-history fetch; the scheduled run keeps the default. A source that honours it passes
    # it into its job scope.
    write_mode: FieldSeriesWriteMode = FieldSeriesWriteMode.APPEND_NEWER
    # Operator events a source wants kept past its Batch task's stdout (which Log
    # Analytics does not ingest). The run copies them into the run summary; ``replace`` keeps
    # this same list, so entries run on a derived context still append to it.
    events: list[dict[str, object]] = field(default_factory=list)

    def run_source(self, source: IngestionSource, request: IngestionRequest) -> IngestionOutcome:
        """Run ``source`` on ``request`` through the runner the entry point injected for it."""
        return self.ports.runners[source.client](request, self)


@dataclass(frozen=True)
class IngestionOutcome:
    """What one ``ctx.run_source(source, request)`` call produced.

    ``observations_written`` counts the (field, instrument) pairs that now have
    at least one real observation after this call; zero means the fetch
    produced nothing for anything requested — the signal
    ``executor.run_ingestion_plan`` uses to write an ``UNAVAILABLE`` row for a
    DAILY-mode zero-coverage seed.
    """

    client: str
    field_names: tuple[str, ...]
    instruments_ingested: tuple[str, ...]
    observations_written: int


IngestionRunner = Callable[[IngestionRequest, IngestionContext], IngestionOutcome]


@dataclass(frozen=True)
class IngestionPorts:
    """The collaborators the entry point builds and injects into every ingestion run.

    ``runners`` maps ``IngestionSource.client`` to the vendor job that runs it, so a manifest
    never imports its job. The two listers resolve the catalog's instruments and ingest marks,
    and ``build_producer_lease`` takes the one-writer lease on a produced field. ``closure`` is
    the venue construction closure materialization calls. ``nport_basket_fetcher``
    builds the on-demand N-PORT basket ensurer for a backend.
    """

    runners: Mapping[str, IngestionRunner]
    instrument_lister: Callable[[AssetClass], Sequence[CanonicalInstrument]]
    mark_lister: Callable[[], Sequence[IngestMark]]
    build_producer_lease: Callable[[str, str], FieldProducerLease]
    wallet_follow: WalletFollowConnectors
    closure: ClosureAdapters
    nport_basket_fetcher: Callable[["StorageBackend"], Fetcher]


@dataclass(frozen=True)
class IngestionSource:
    """The single typed declaration of one vendor ingestion source.

    ``field_definitions`` is a module-level-computed tuple (called once at
    import time in the owning ``<vendor>_job.py`` module), not a callable.
    ``daily_max_window_days`` bounds how wide a DAILY-mode window
    :func:`~rivus.application.market_data.fields.ingestion.plan.resolve_ingestion_plan`
    may resolve for this source (prevents a sparse field's staleness from
    pinning open an unbounded fetch); it is unused (but still required, so a
    ``MANUAL_ONLY``/``LOCAL_MIGRATION`` source is not a structural special
    case) for sources that never appear in DAILY mode.
    ``seed_lookback_days`` is ``None`` for a source that must never seed a
    zero-coverage instrument.
    ``family`` is the one concurrent daily job the source runs in; it has
    no default, so a new source must pick a family or fail at import.
    ``coverage`` declares which catalog instruments this source's vendor can
    serve (see :class:`CatalogCoverage`); it has no default, so a new source
    must declare its scope or fail at import.
    ``request_key`` declares what ``IngestionRequest.instruments`` this source's ``run``
    accepts (:class:`RequestKey`); field prewarm dispatches only ``CATALOG_INSTRUMENT``
    sources. No default, so a new source must pick or fail at import.
    ``seed_start`` replaces ``seed_lookback_days`` with a fixed date when the
    source's history must start at a floor rather than roll with today.
    ``measured_after`` is the date what the source can serve last changed (``None``:
    never); see ``ingestion_plan._is_unavailable_recheck_due``.
    ``request_budget`` bounds and paces one DAILY run's requests (:class:`RequestBudget`).
    ``refresh`` is the cadence-aware due-ness rule of a scheduled source; every
    ``BACKFILL_AND_DAILY``/``DAILY_ONLY`` source in the registry declares one (checked at
    registry import). ``None``: the legacy observation-date planning, unchanged.
    ``owned_scope`` is the fixed instrument set of a ``SOURCE_OWNED`` scheduled source.
    ``repair_max_window_days`` widens the clamped DAILY window of an instrument whose
    ``checked_at`` is missing or older than ``daily_max_window_days`` (repair);
    ``None``: never widened.
    ``intraday``: several rows per day, so the newest stored day is still incomplete and a
    DAILY window starts the day before it instead of the day after it.
    ``current_fetch_field_ids`` is ``(field, fetch_field_id)`` for a source whose job never
    appends to a series stored under another id; such a series is stale until rebuilt.
    """

    client: str
    shape: IngestionShape
    schedule: SchedulePolicy
    family: IngestionFamily
    coverage: CatalogCoverage
    request_key: RequestKey
    field_definitions: tuple[FieldDefinition, ...]
    credentials: tuple[VendorCredential, ...]
    shared_client: ClientKey | None
    seed_lookback_days: int | None
    daily_max_window_days: int
    cli_name: str
    description: str
    # Defaulted because only a source whose coverage is known to have changed sets it. An
    # UNAVAILABLE row whose ``checked_at`` precedes this date was measured under the older
    # coverage and is re-attempted at the next DAILY run.
    measured_after: date | None = None
    # Fixed first date of a zero-coverage seed window ``[seed_start, today]``;
    # mutually exclusive with ``seed_lookback_days`` (the rolling alternative).
    seed_start: date | None = None
    # Per-run request ceiling and pace for a source on a key with small, unconfirmed
    # caps; ``None``: unbudgeted, the other sources' behaviour.
    request_budget: RequestBudget | None = None
    refresh: RefreshPolicy | None = None
    # Writes the bar cold store (not the FieldStore). The manual CLI then dry-runs
    # unless ``--execute``; only the scheduled daily run writes implicitly.
    bar_store: bool = False
    # The oldest date an older-history fetch may ask this source for; ``None`` = no floor.
    history_floor: date | None = None
    # One call downloads every instrument's data, so older history is asked in one batch.
    whole_market_download: bool = False
    # False: an older-history fetch is never asked of this source; the declaration says why.
    serves_older_rows: bool = True
    # Repair ceiling (days) for a DAILY window of an instrument that went unchecked for longer
    # than ``daily_max_window_days`` could cover; ``None``: no repair, the plain clamp.
    repair_max_window_days: int | None = None
    intraday: bool = False
    # This source's ``ingest --insert-missing`` history backfill writes only with ``--execute``.
    # Operator-run only: prewarm never starts it.
    dry_run_backfill: bool = False
    # True for a ``dry_run_backfill`` source whose manual CLI and MCP ``run_ingestion_source``
    # runs stay dry-run by default (and plan per-instrument/scope entries) even when scheduled under
    # ``SchedulePolicy.BACKFILL_AND_DAILY``.
    always_dry_run_manual: bool = False
    # Fields the source holds a value for on every day. A run reading a day a stored series lacks
    # fetches it with ``INSERT_MISSING``; a day the source cannot serve fails the run.
    dense_fields: frozenset[str] = frozenset()
    # The source's own request keys (``RequestKey.SOURCE_OWNED``), in the bare canonical form.
    # Non-empty: a scheduled run plans exactly these, in place of expanding ``coverage`` over the
    # catalog; ``coverage.asset_classes`` still gates whether the run includes the source.
    owned_scope: tuple[str, ...] = ()
    # The run lists its own request keys inside the window (e.g. games), so a manual run
    # needs no instruments; ``instruments`` then only narrows it.
    lists_own_instruments: bool = False
    # True when ``owned_scope`` names broadcast (market-wide) series keys in ``FieldStore``
    # and ``FieldCatalog`` rather than trading-universe instruments or discovery tokens.
    broadcast_scope: bool = False
    # Optional per-field narrowing of ``owned_scope`` when a broadcast source's fields live on
    # disjoint subsets of ``owned_scope`` (e.g. ``macro_is_unscheduled`` on ``macro_fomc`` only).
    broadcast_scope_by_field: tuple[tuple[str, tuple[str, ...]], ...] = ()
    current_fetch_field_ids: tuple[tuple[str, str], ...] = ()
    # Scheduled UTC capture slots (e.g. Wed/Fri/Sat 21:30Z) valid only on BACKFILL_AND_DAILY.
    capture_windows: tuple[CaptureWindowUtc, ...] = ()
    access_scope: AccessScope = AccessScope.PUBLIC

    @property
    def stores_older_rows(self) -> bool:
        """Whether this source's job writes rows older than a stored series (its write mode)."""
        return (
            self.shape is IngestionShape.WINDOW
            and self.request_key is RequestKey.CATALOG_INSTRUMENT
            and not self.bar_store
            and self.serves_older_rows
        )

    def broadcast_scope_for_field(self, field_name: str) -> tuple[str, ...]:
        """Broadcast series keys for ``field_name``, or ``()`` if not broadcast by this source."""
        if not self.broadcast_scope or not any(
            defn.name == field_name for defn in self.field_definitions
        ):
            return ()
        for scoped_field, keys in self.broadcast_scope_by_field:
            if scoped_field == field_name:
                return keys
        return self.owned_scope

    def __post_init__(self) -> None:
        if (
            self.repair_max_window_days is not None
            and self.repair_max_window_days <= self.daily_max_window_days
        ):
            raise ValueError(
                f"IngestionSource {self.client!r} repair_max_window_days "
                f"({self.repair_max_window_days}) must exceed daily_max_window_days "
                f"({self.daily_max_window_days})"
            )
        if self.owned_scope and self.request_key is not RequestKey.SOURCE_OWNED:
            raise ValueError(
                f"IngestionSource {self.client!r} declares owned_scope but its request_key is "
                f"{self.request_key}, not SOURCE_OWNED"
            )
        if self.broadcast_scope and (
            self.request_key is not RequestKey.SOURCE_OWNED or not self.owned_scope
        ):
            raise ValueError(
                f"IngestionSource {self.client!r} declares broadcast_scope without "
                "RequestKey.SOURCE_OWNED and non-empty owned_scope"
            )
        if self.broadcast_scope_by_field:
            if not self.broadcast_scope:
                raise ValueError(
                    f"IngestionSource {self.client!r} declares broadcast_scope_by_field "
                    "without broadcast_scope=True"
                )
            declared_fields = {defn.name for defn in self.field_definitions}
            owned_set = set(self.owned_scope)
            seen_fields: set[str] = set()
            for field_name, keys in self.broadcast_scope_by_field:
                if field_name in seen_fields:
                    raise ValueError(
                        f"IngestionSource {self.client!r} duplicates {field_name!r} in "
                        "broadcast_scope_by_field"
                    )
                if field_name not in declared_fields:
                    raise ValueError(
                        f"IngestionSource {self.client!r} broadcast_scope_by_field names "
                        f"undeclared field {field_name!r}"
                    )
                if not keys or any(k not in owned_set for k in keys):
                    raise ValueError(
                        f"IngestionSource {self.client!r} broadcast_scope_by_field[{field_name!r}] "
                        f"must be a non-empty subset of owned_scope {self.owned_scope!r}, "
                        f"got {keys!r}"
                    )
                seen_fields.add(field_name)
        if self.seed_start is not None and self.seed_lookback_days is not None:
            raise ValueError(
                f"IngestionSource {self.client!r} declares both seed_start and "
                "seed_lookback_days; they are mutually exclusive"
            )
        if self.dense_fields and self.seed_lookback_days is None:
            raise ValueError(
                f"IngestionSource {self.client!r} declares dense_fields without seed_lookback_days"
            )
        if self.capture_windows and self.schedule is not SchedulePolicy.BACKFILL_AND_DAILY:
            raise ValueError(
                f"IngestionSource {self.client!r} declares capture_windows requires "
                f"BACKFILL_AND_DAILY schedule, got {self.schedule}"
            )
        self._validate_access_scope()

    def _validate_access_scope(self) -> None:
        mismatched = [
            defn.name
            for defn in self.field_definitions
            if defn.access_scope is not self.access_scope
        ]
        if mismatched:
            raise ValueError(
                f"IngestionSource {self.client!r} (access_scope={self.access_scope.value}) "
                f"cannot declare mismatched field access_scope on {mismatched!r}"
            )
        allowed_instrument_scopes = frozenset({AccessScope.PUBLIC, self.access_scope})
        disallowed_scopes = sorted(
            scope.value
            for scope in self.coverage.instrument_access_scopes - allowed_instrument_scopes
        )
        if disallowed_scopes:
            raise ValueError(
                f"IngestionSource {self.client!r} (access_scope={self.access_scope.value}) "
                f"cannot declare coverage instrument_access_scopes {disallowed_scopes!r}"
            )


def windowed_job_scope(
    source_name: str,
    request: IngestionRequest,
    ctx: IngestionContext,
    *,
    write_mode: FieldSeriesWriteMode,
) -> FieldJobScope:
    """The job scope of a ``WINDOW`` source's run; raises when ``request`` carries no window.

    ``write_mode`` is explicit because only some sources honour ``ctx.write_mode``; the others
    pass ``APPEND_NEWER``.
    """
    if request.window is None:
        raise ValueError(f"{source_name} ingestion requires an explicit window")
    start, end = request.window
    return FieldJobScope(
        store=ctx.store,
        catalog=ctx.catalog,
        instruments=list(request.instruments),
        start=start,
        end=end,
        write_mode=write_mode,
    )


def build_ingestion_outcome(
    catalog: FieldCatalogStore,
    *,
    client: str,
    field_names: tuple[str, ...],
    instruments: tuple[str, ...],
) -> IngestionOutcome:
    """Build an :class:`IngestionOutcome` by reading back what a run just wrote.

    Shared by every ``<vendor>_job.py`` ``_run`` adapter: each adapter calls its
    existing, separately-tested ``run_*_job`` (which returns nothing — it
    writes directly), then this helper reads the catalog's now-current rows for
    ``field_names`` x ``instruments``, with their ledger days, to report what is now there.
    ``observations_written`` counts (field, instrument) pairs with a non-``None``
    ``latest_obs`` after the call — zero means the fetch produced nothing for
    anything requested, which is the exact signal
    :func:`~rivus.application.market_data.fields.ingestion.executor.run_ingestion_plan`
    needs to decide whether a DAILY-mode zero-coverage seed found real data.
    """
    found = [
        (instrument_id, row)
        for field_name in field_names
        for instrument_id in instruments
        if (
            row := catalog.get_availability(
                field_name, canonical_field_instrument_id(instrument_id), client
            )
        )
        is not None
    ]
    with_data = [
        instrument_id
        for (instrument_id, _), covered in zip(
            found,
            read_row_coverage([row for _, row in found], use_read_storage_names=False),
            strict=True,
        )
        if covered.latest_obs is not None
    ]
    return IngestionOutcome(
        client=client,
        field_names=field_names,
        instruments_ingested=tuple(sorted(set(with_data))),
        observations_written=len(with_data),
    )
