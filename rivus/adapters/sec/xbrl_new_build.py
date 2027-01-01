"""The next method's own job: build its series beside the old ones and keep them current.

One state per company says whether its series reach its newest 10-K or 10-Q. A company is built
again when EDGAR's daily index shows a newer filing, and every night while it has failed or SEC's
figures do not hold its newest filing yet. Each build takes the whole history and adds only rows
the series lacks. Nothing here reads or writes an old series.
"""

from __future__ import annotations

import functools
import json
import logging
import math
import time
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Protocol

from rivus.adapters.sec.constant import (
    XBRL_FUNDAMENTALS_METHOD_ID,
    XBRL_NEW_FETCH_FIELD_ID,
    XBRL_NEW_INDEX_OVERLAP_DAYS,
    XBRL_NEW_INDEX_STATE_FILE,
    XBRL_NEW_SERIES,
    XBRL_NEW_STATE_DIRNAME,
)
from rivus.adapters.sec.submission_filings import CikSubmissionsSweep, SubmissionsPageClient
from rivus.adapters.sec.symbol_ledger import FilerWindow
from rivus.adapters.sec.types import SecFactEntry, SecFilingArrays
from rivus.adapters.sec.xbrl_client import SecXbrlClient
from rivus.adapters.sec.xbrl_filing_cal import FilingEnrichmentRequest
from rivus.adapters.sec.xbrl_filing_facts import (
    FilingTagSpec,
    OmittedFilingRequest,
    fetch_omitted_filing_facts,
)
from rivus.adapters.sec.xbrl_filing_shares import (
    CachedFilingDocumentsClient,
    SecFilingDocumentsClient,
)
from rivus.adapters.sec.xbrl_fundamentals import (
    FUNDAMENTAL_FILING_TAG_SPEC,
    FundamentalHolderFacts,
    company_metadata_from_submissions,
    cover_shares_between,
    fundamental_facts_from_companyfacts,
    fundamental_periods_between,
    latest_company_metadata,
)
from rivus.adapters.sec.xbrl_job import (
    _ACCEPTED_FORMS,
    _EMPTY_ACCEPTANCE,
    _XBRL_FIELD_TO_RECORD_ATTR,
    XBRL_HISTORY_START,
    _HolderFacts,
    _merge_facts,
    _resolve_acceptance_times,
    field_observations,
    pit_exclusion_for_field,
    resolve_filers,
)
from rivus.adapters.sec.xbrl_new_method import (
    _FILING_TAG_SPEC,
    _CikShareFallback,
    _facts_from_companyfacts,
    _latest_pit_refusals,
    _records_between,
)
from rivus.adapters.sec.xbrl_outcomes import sec_xbrl_outcomes_dir
from rivus.adapters.sec.xbrl_source import xbrl_field_definitions
from rivus.core.market_data.catalog.canonical import canonical_field_instrument_id
from rivus.core.market_data.catalog.field_client_availability import FieldPitExclusion
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.coverage_ledger import field_series_key
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fields.field.store import FieldStore, FieldStoreLocation
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    orphan_field_days,
    record_checked_through,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_SEC_XBRL,
    SOURCE_ISOLATED_ERRORS,
)
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.writer import (
    FieldSeriesWriteMode,
    read_full_series,
    write_field_series,
)
from rivus.core.market_data.fields.ingestion.sec.fundamentals_store import (
    SecFundamentalsStore,
    sec_fundamentals_dir,
)
from rivus.core.market_data.fields.ingestion.sec.types import SecFormType, SecXbrlRecord
from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.market_data.paths import instrument_file_name

logger = logging.getLogger(__name__)

_PERIODIC_FORMS = frozenset({SecFormType.QUARTERLY_REPORT, SecFormType.ANNUAL_REPORT})
# One company's fault is recorded and the rest go on; the old series are another job's.
_COMPANY_ERRORS: tuple[type[Exception], ...] = (
    *SOURCE_ISOLATED_ERRORS,
    TypeError,
    AttributeError,
    ArithmeticError,
)
_COMBINED_FILING_TAG_SPEC = FilingTagSpec(
    tag_unit_key={
        **_FILING_TAG_SPEC.tag_unit_key,
        **FUNDAMENTAL_FILING_TAG_SPEC.tag_unit_key,
    },
    instant_tags=_FILING_TAG_SPEC.instant_tags | FUNDAMENTAL_FILING_TAG_SPEC.instant_tags,
    cover_shares_tag=_FILING_TAG_SPEC.cover_shares_tag,
)
_BUILD_METHOD = f"{''.join(XBRL_NEW_FETCH_FIELD_ID.values())}|{XBRL_FUNDAMENTALS_METHOD_ID}"


class XbrlBuildStatus(StrEnum):
    BUILT = "built"
    BLOCKED = "cannot_build"
    BEHIND = "filing_not_in_sec_figures"
    FAILED = "failed"


@dataclass(frozen=True)
class CompanyState:
    """``reasons`` names, per old field name, why its new series could not be built."""

    instrument_id: str
    status: XbrlBuildStatus
    newest_filing: date | None
    reasons: Mapping[str, str]
    method: str = _BUILD_METHOD


class FiledEvent(Protocol):
    @property
    def cik(self) -> int: ...
    @property
    def form(self) -> SecFormType: ...
    @property
    def filed(self) -> date: ...


class FilingFeed(Protocol):
    def events_between(self, start: date, end: date) -> Iterable[FiledEvent]: ...


def new_series_store(store: FieldStore) -> FieldStore:
    """``store``'s root with the storage names defined in memory only, never in the catalog."""
    definitions = {
        XBRL_NEW_SERIES[d.name]: d.model_copy(update={"name": XBRL_NEW_SERIES[d.name]})
        for d in xbrl_field_definitions()
        if d.name in XBRL_NEW_SERIES
    }
    return FieldStore(definitions, location=FieldStoreLocation(root=store.root, storage_names={}))


def _state_dir(store: FieldStore) -> Path:
    return sec_xbrl_outcomes_dir(store.root).parent / XBRL_NEW_STATE_DIRNAME


def _state_path(store: FieldStore, instrument_id: str) -> Path:
    return _state_dir(store) / f"{instrument_file_name(instrument_id)}.json"


def _write_json(path: Path, payload: object) -> None:
    require_local_file_io().atomic_write_bytes(path, json.dumps(payload).encode("utf-8"))


def read_company_state(store: FieldStore, instrument_id: str) -> CompanyState | None:
    path = _state_path(store, instrument_id)
    if not path.is_file():
        return None
    raw = json.loads(require_local_file_io().read_bytes(path))
    newest = raw["newest_filing"]
    return CompanyState(
        instrument_id=raw["instrument_id"],
        status=XbrlBuildStatus(raw["status"]),
        newest_filing=None if newest is None else date.fromisoformat(newest),
        reasons=raw["reasons"],
        method=raw["method"],
    )


def _write_state(store: FieldStore, state: CompanyState) -> None:
    newest = None if state.newest_filing is None else state.newest_filing.isoformat()
    _write_json(_state_path(store, state.instrument_id), {**asdict(state), "newest_filing": newest})


def stored_names(catalog: FieldCatalogStore, instruments: Collection[str]) -> list[str]:
    """Every company the daily job has recorded one of the changing fields for."""
    wanted = {canonical_field_instrument_id(i) for i in instruments}
    names = {
        canonical_field_instrument_id(row.instrument_id)
        for field_name in XBRL_NEW_SERIES
        for row in catalog.list_availabilities_for_field(field_name)
        if row.client == CLIENT_SEC_XBRL
    }
    return sorted(names & wanted if wanted else names)


def _newest_covered_periodic(arrays: SecFilingArrays, window: FilerWindow) -> date | None:
    newest: date | None = None
    for form, raw_day in zip(arrays["form"], arrays["filingDate"], strict=True):
        if form not in _PERIODIC_FORMS:
            continue
        day = date.fromisoformat(raw_day)
        if window.covers(day) and (newest is None or day > newest):
            newest = day
    return newest


def _newest_periodic_filing(
    client: SubmissionsPageClient,
    windows: tuple[FilerWindow, ...],
    sweeps: dict[int, CikSubmissionsSweep] | None = None,
) -> date | None:
    filed: list[date] = []
    for window in windows:
        for cik in window.ciks:
            if sweeps is not None:
                sweep = sweeps.setdefault(cik, CikSubmissionsSweep(client, cik))
                filings = sweep.submissions()["filings"]
            else:
                sweep = None
                filings = client.fetch_submissions(cik)["filings"]
            hit = _newest_covered_periodic(filings["recent"], window)
            if hit is None:
                for page_ref in filings["files"]:
                    page_from = date.fromisoformat(page_ref["filingFrom"])
                    page_to = date.fromisoformat(page_ref["filingTo"])
                    if window.filed_before is not None and page_from >= window.filed_before:
                        continue
                    if window.filed_from is not None and page_to < window.filed_from:
                        continue
                    page = (
                        sweep.page(page_ref["name"])
                        if sweep is not None
                        else client.fetch_submissions_page(page_ref["name"])
                    )
                    hit = _newest_covered_periodic(page, window)
                    if hit is not None:
                        break
            if hit is not None:
                filed.append(hit)
    return max(filed, default=None)


@dataclass(frozen=True)
class _FetchedCompanyFacts:
    """Single-fetch per-holder payloads shared between ``_m2`` and ``sec_fundamentals``."""

    holders: list[_HolderFacts]
    fundamental_holders: list[FundamentalHolderFacts]
    missing_ciks: list[int]


def _filer_facts_combined(
    client: SecXbrlClient,
    window: FilerWindow,
    bounds: tuple[date, date],
    all_sweeps: dict[int, CikSubmissionsSweep],
    *,
    instrument_id: str = "",
) -> tuple[_HolderFacts, FundamentalHolderFacts, list[int]]:
    """Fetch one holder's companyfacts once and build both ``_m2`` and 17-field inputs."""
    start, end = bounds
    m2_found: list[dict[str, list[SecFactEntry]]] = []
    fund_found: list[dict[str, list[SecFactEntry]]] = []
    missing: list[int] = []
    submissions_client = client if isinstance(client, SubmissionsPageClient) else None
    docs_client = client if isinstance(client, SecFilingDocumentsClient) else None
    window_sweeps: dict[int, CikSubmissionsSweep] = (
        {cik: all_sweeps[cik] for cik in window.ciks if cik in all_sweeps}
        if submissions_client is not None
        else {}
    )

    for cik in window.ciks:
        companyfacts = client.fetch_companyfacts(cik)
        if companyfacts is None:
            missing.append(cik)
            continue
        if submissions_client is not None:
            sweep = all_sweeps.setdefault(cik, CikSubmissionsSweep(submissions_client, cik))
            window_sweeps[cik] = sweep
        else:
            sweep = None
        cik_docs_client = (
            CachedFilingDocumentsClient(docs_client) if docs_client is not None else None
        )
        omitted_facts = (
            fetch_omitted_filing_facts(
                cik_docs_client,
                cik=cik,
                companyfacts=companyfacts,
                request=OmittedFilingRequest(
                    window=window,
                    start=start,
                    end=end,
                    accepted_forms=_ACCEPTED_FORMS,
                    tags=_COMBINED_FILING_TAG_SPEC,
                ),
                submissions_sweep=sweep,
            )
            if cik_docs_client is not None
            else None
        )
        m2_found.append(
            _facts_from_companyfacts(
                companyfacts,
                omitted_facts,
                _CikShareFallback(cik_docs_client, cik, window, bounds, sweep),
            )
        )
        cik_meta = company_metadata_from_submissions(
            submissions_client, (cik,), sweeps=window_sweeps
        )
        enrichment_req = (
            FilingEnrichmentRequest(
                cik=cik,
                window=window,
                start=start,
                end=end,
                accepted_forms=_ACCEPTED_FORMS,
                instrument_id=instrument_id,
                sic=None if cik_meta is None else cik_meta.sic,
            )
            if cik_docs_client is not None
            else None
        )
        fund_found.append(
            fundamental_facts_from_companyfacts(
                companyfacts,
                omitted_facts=omitted_facts,
                enrichment_client=cik_docs_client,
                enrichment_request=enrichment_req,
                submissions_sweep=sweep,
            )
        )

    if not m2_found:
        return (
            _HolderFacts(window=window, facts=None, acceptance_by_accn=_EMPTY_ACCEPTANCE),
            FundamentalHolderFacts(window=window, facts=None, acceptance_by_accn=_EMPTY_ACCEPTANCE),
            missing,
        )

    m2_merged = functools.reduce(_merge_facts, m2_found)
    fund_merged = functools.reduce(_merge_facts, fund_found)
    combined_for_accns: dict[str, list[SecFactEntry]] = {
        **{f"m2:{tag}": entries for tag, entries in m2_merged.items()},
        **{f"fund:{tag}": entries for tag, entries in fund_merged.items()},
    }
    acceptance_by_accn: Mapping[str, datetime] = (
        _resolve_acceptance_times(
            submissions_client, window, combined_for_accns, window_sweeps, bounds
        )
        if submissions_client is not None
        else _EMPTY_ACCEPTANCE
    )
    company_metadata = company_metadata_from_submissions(
        submissions_client, window.ciks, sweeps=window_sweeps
    )
    return (
        _HolderFacts(window=window, facts=m2_merged, acceptance_by_accn=acceptance_by_accn),
        FundamentalHolderFacts(
            window=window,
            facts=fund_merged,
            acceptance_by_accn=acceptance_by_accn,
            company_metadata=company_metadata,
        ),
        missing,
    )


def _holder_facts(
    client: SecXbrlClient,
    windows: tuple[FilerWindow, ...],
    bounds: tuple[date, date],
    sweeps: dict[int, CikSubmissionsSweep] | None = None,
    *,
    instrument_id: str = "",
) -> _FetchedCompanyFacts:
    """Single-fetch companyfacts and submissions across every holder in ``windows``."""
    shared_sweeps = sweeps if sweeps is not None else {}
    fetched = [
        _filer_facts_combined(client, window, bounds, shared_sweeps, instrument_id=instrument_id)
        for window in windows
    ]
    return _FetchedCompanyFacts(
        holders=[m2_holder for m2_holder, _, _ in fetched],
        fundamental_holders=[fund_holder for _, fund_holder, _ in fetched],
        missing_ciks=[cik for _, _, missing in fetched for cik in missing],
    )


@dataclass(frozen=True)
class _Built:
    """What one build of one company yields, before it is written."""

    records: list[SecXbrlRecord]
    holders: list[_HolderFacts]
    refusals: Mapping[str, tuple[date, datetime]]
    newest_filing: date | None

    def holds_filing(self, filed: date) -> bool:
        return any(
            date.fromisoformat(entry["filed"]) >= filed
            for holder in self.holders
            if holder.facts is not None
            for entries in holder.facts.values()
            for entry in entries
        )

    def shortfall(self, field_name: str) -> tuple[XbrlBuildStatus, str] | None:
        """Why the field's series does not reach the newest filing; ``None`` when it does."""
        if self.newest_filing is None:
            return XbrlBuildStatus.BLOCKED, "no 10-K or 10-Q on file"
        attr = _XBRL_FIELD_TO_RECORD_ATTR[field_name]
        if any(
            getattr(r, attr) is not None and r.filing_date >= self.newest_filing
            for r in self.records
        ):
            return None
        refused = self.refusals.get(attr)
        if refused is not None and refused[0] >= self.newest_filing:
            return XbrlBuildStatus.BLOCKED, f"filing of {refused[0]} refused: restated year"
        if not self.holds_filing(self.newest_filing):
            return XbrlBuildStatus.BEHIND, f"filing of {self.newest_filing} not in SEC's figures"
        return XbrlBuildStatus.BLOCKED, f"no value in the filing of {self.newest_filing}"


@dataclass(frozen=True)
class _SeriesWrite:
    field_name: str
    instrument_id: str
    observations: list[FieldObservation]
    pit_exclusion: FieldPitExclusion | None


def _write_series(store: FieldStore, catalog: FieldCatalogStore, write: _SeriesWrite) -> None:
    instrument_id, observations = write.instrument_id, write.observations
    series = XBRL_NEW_SERIES[write.field_name]
    label = XBRL_NEW_FETCH_FIELD_ID[write.field_name]
    row = catalog.get_availability(series, instrument_id, CLIENT_SEC_XBRL)
    if observations and row is not None and row.fetch_field_id == label:
        write_field_series(
            store, instrument_id, series, observations, FieldSeriesWriteMode.INSERT_MISSING
        )
    elif observations:
        store.replace_series(instrument_id, series, observations)
    elif row is not None and row.fetch_field_id != label:
        store.remove_series(instrument_id, series)
        orphan_field_days(field_series_key(series, canonical_field_instrument_id(instrument_id)))
    stored = read_full_series(store, instrument_id, series)
    write_availability(
        catalog,
        AvailabilityWrite(
            field_name=series,
            instrument_id=instrument_id,
            client=CLIENT_SEC_XBRL,
            earliest_obs=stored[0].timestamp.date() if stored else None,
            latest_obs=stored[-1].timestamp.date() if stored else None,
            status=AvailabilityStatus.CACHED if stored else AvailabilityStatus.UNAVAILABLE,
            fetch_field_id=label,
            pit_exclusion=write.pit_exclusion,
        ),
    )


def _checked(
    catalog: FieldCatalogStore,
    instrument_id: str,
    through: date,
    *,
    unbuilt: Collection[str] = (),
    newest_filing: date | None = None,
) -> None:
    """Mark proven check reach only for built series or verified newest-filing PIT refusals."""
    canonical_id = canonical_field_instrument_id(instrument_id)
    proven: list[str] = []
    for field_name, series in XBRL_NEW_SERIES.items():
        if field_name not in unbuilt:
            proven.append(series)
            continue
        if newest_filing is None:
            continue
        row = catalog.get_availability(series, canonical_id, CLIENT_SEC_XBRL)
        if (
            row is not None
            and row.pit_exclusion is not None
            and row.pit_exclusion.latest_filing_date >= newest_filing
        ):
            proven.append(series)
    if not proven:
        return
    record_checked_through(
        catalog,
        field_names=tuple(proven),
        client=CLIENT_SEC_XBRL,
        instrument_id=instrument_id,
        through=through,
    )


def _build_company(
    client: SecXbrlClient,
    store: FieldStore,
    catalog: FieldCatalogStore,
    instrument_id: str,
) -> CompanyState:
    if not isinstance(client, SubmissionsPageClient):
        raise TypeError("the new method's job needs a client that reads submissions")
    now_utc = datetime.now(timezone.utc)
    today = now_utc.date()
    windows = resolve_filers(client, instrument_id)
    sweeps: dict[int, CikSubmissionsSweep] = {}
    newest = _newest_periodic_filing(client, windows, sweeps)
    fetched = _holder_facts(
        client, windows, (XBRL_HISTORY_START, today), sweeps, instrument_id=instrument_id
    )
    records = _records_between(fetched.holders, instrument_id, XBRL_HISTORY_START, today)
    if records is None:
        reasons = {name: "SEC has no companyfacts for this filer" for name in XBRL_NEW_SERIES}
        return CompanyState(instrument_id, XbrlBuildStatus.BLOCKED, newest, reasons)
    periods, splits = fundamental_periods_between(
        fetched.fundamental_holders, instrument_id, XBRL_HISTORY_START, today
    )
    if periods:
        fundamentals_store = SecFundamentalsStore(sec_fundamentals_dir(store.root))
        fundamentals_store.write(
            instrument_id,
            periods,
            splits,
            metadata=latest_company_metadata(fetched.fundamental_holders),
            cover_shares=cover_shares_between(fetched.fundamental_holders),
        )
    else:
        logger.info(
            "sec_xbrl_fundamentals_no_periods",
            extra={"instrument_id": instrument_id},
        )
    refusals = _latest_pit_refusals(fetched.holders, instrument_id, XBRL_HISTORY_START, today)
    built = _Built(records, fetched.holders, refusals, newest)
    shortfalls: dict[str, tuple[XbrlBuildStatus, str]] = {}
    for field_name in XBRL_NEW_SERIES:
        observations = field_observations(records, field_name)
        latest = observations[-1].timestamp if observations else None
        pit_exclusion = pit_exclusion_for_field(refusals, field_name, latest, now_utc)
        write = _SeriesWrite(field_name, instrument_id, observations, pit_exclusion)
        _write_series(store, catalog, write)
        shortfall = built.shortfall(field_name)
        if shortfall is not None:
            shortfalls[field_name] = shortfall
    _checked(catalog, instrument_id, today, unbuilt=shortfalls, newest_filing=newest)
    statuses = {status for status, _ in shortfalls.values()}
    status = (
        XbrlBuildStatus.BEHIND
        if XbrlBuildStatus.BEHIND in statuses
        else XbrlBuildStatus.BLOCKED
        if statuses
        else XbrlBuildStatus.BUILT
    )
    return CompanyState(
        instrument_id, status, newest, {name: why for name, (_, why) in shortfalls.items()}
    )


def _validate_max_runtime_seconds(max_runtime_seconds: float | None) -> None:
    if max_runtime_seconds is None:
        return
    if isinstance(max_runtime_seconds, bool) or not isinstance(max_runtime_seconds, (int, float)):
        raise TypeError(
            "max_runtime_seconds must be a finite positive number or None, "
            f"got {type(max_runtime_seconds).__name__}"
        )
    if not math.isfinite(max_runtime_seconds) or max_runtime_seconds <= 0:
        raise ValueError(
            f"max_runtime_seconds must be a finite positive number, got {max_runtime_seconds!r}"
        )


@dataclass(frozen=True)
class XbrlBuildOptions:
    """Optional instrument scope and soft runtime budget for :func:`build_new_series`."""

    instruments: Iterable[str] = ()
    max_runtime_seconds: float | None = None
    clock: Callable[[], float] = time.monotonic

    def __post_init__(self) -> None:
        if isinstance(self.instruments, (str, bytes, bytearray)):
            raise TypeError(
                "instruments must be an iterable of instrument IDs, not "
                f"{type(self.instruments).__name__}"
            )
        object.__setattr__(self, "instruments", frozenset(self.instruments))
        _validate_max_runtime_seconds(self.max_runtime_seconds)


class _DuePriority(IntEnum):
    NEW_FILING = 0
    NEVER_BUILT = 1
    BEHIND_RETRY = 2
    METHOD_REBUILD = 3
    FAILED_RETRY = 4


@dataclass(frozen=True)
class _DueWork:
    instrument_id: str
    state: CompanyState | None
    priority: _DuePriority
    filed: date | None

    def sort_key(self) -> tuple[int, int, str]:
        if self.priority is _DuePriority.NEW_FILING:
            assert self.filed is not None
            return (int(self.priority), -self.filed.toordinal(), self.instrument_id)
        if self.priority is _DuePriority.BEHIND_RETRY:
            newest = None if self.state is None else self.state.newest_filing
            ordinal = 0 if newest is None else -newest.toordinal()
            return (int(self.priority), ordinal, self.instrument_id)
        return (int(self.priority), 0, self.instrument_id)


def _due_priority(state: CompanyState | None, filed: date | None) -> _DuePriority | None:
    if filed is not None and (
        state is None or state.newest_filing is None or filed > state.newest_filing
    ):
        return _DuePriority.NEW_FILING
    if state is None or not state.method:
        return _DuePriority.NEVER_BUILT
    if state.status is XbrlBuildStatus.BEHIND:
        return _DuePriority.BEHIND_RETRY
    if state.status is XbrlBuildStatus.FAILED:
        return _DuePriority.FAILED_RETRY
    if state.method != CompanyState.method:
        return _DuePriority.METHOD_REBUILD
    return None


def _is_due(state: CompanyState | None, filed: date | None) -> bool:
    return _due_priority(state, filed) is not None


@dataclass(frozen=True)
class XbrlBuild:
    instrument_id: str
    status: XbrlBuildStatus
    error_type: str | None = None


@dataclass(frozen=True)
class XbrlRun:
    """The companies a run built or tried to build; ``not_due`` had nothing new or no filer."""

    builds: list[XbrlBuild]
    not_due: int
    deferred: tuple[str, ...] = ()

    @property
    def failed(self) -> list[XbrlBuild]:
        return [b for b in self.builds if b.status is XbrlBuildStatus.FAILED]

    @property
    def stopped_early(self) -> bool:
        return bool(self.deferred)


@dataclass(frozen=True)
class _BuildContext:
    client: SecXbrlClient
    store: FieldStore
    new_store: FieldStore
    catalog: FieldCatalogStore
    today: date


@dataclass(frozen=True)
class _PlanResult:
    due: list[_DueWork]
    builds: list[XbrlBuild]
    not_due: int


def _newest_by_cik(feed: FilingFeed, start: date, end: date) -> dict[int, date]:
    filed: dict[int, date] = {}
    for event in feed.events_between(start, end):
        if event.form in _PERIODIC_FORMS:
            filed[event.cik] = max(event.filed, filed.get(event.cik, event.filed))
    return filed


def _record_cannot_serve(
    store: FieldStore, instrument_id: str, exc: SourceCannotServeInstrumentError
) -> None:
    # Not a failure and not a try, so it cannot hide one. No method has built it,
    # so it is due as soon as the ledger has its filer.
    reasons = {name: exc.reason for name in XBRL_NEW_SERIES}
    state = CompanyState(instrument_id, XbrlBuildStatus.BLOCKED, None, reasons, method="")
    _write_state(store, state)


def _record_company_failure(
    store: FieldStore,
    instrument_id: str,
    state: CompanyState | None,
    exc: Exception,
    filed: date | None = None,
) -> XbrlBuild:
    error = stored_class_name(exc)
    logger.exception(
        "sec_xbrl_new_series_build_failed",
        extra={"instrument_id": instrument_id, "error_type": error},
    )
    old_newest = None if state is None else state.newest_filing
    newest = max((d for d in (old_newest, filed) if d is not None), default=None)
    reasons = {name: error for name in XBRL_NEW_SERIES}
    failed_state = CompanyState(instrument_id, XbrlBuildStatus.FAILED, newest, reasons)
    _write_state(store, failed_state)
    build = XbrlBuild(instrument_id, XbrlBuildStatus.FAILED, error)
    logger.info(
        "sec_xbrl_new_series_build",
        extra={"instrument_id": instrument_id, "status": build.status.value},
    )
    return build


def _plan_due_work(
    ctx: _BuildContext,
    filed_by_cik: Mapping[int, date],
    names: Iterable[str],
) -> _PlanResult:
    due: list[_DueWork] = []
    builds: list[XbrlBuild] = []
    not_due = 0
    for instrument_id in names:
        state = read_company_state(ctx.store, instrument_id)
        try:
            ciks = [
                cik for window in resolve_filers(ctx.client, instrument_id) for cik in window.ciks
            ]
        except SourceCannotServeInstrumentError as exc:
            _record_cannot_serve(ctx.store, instrument_id, exc)
            not_due += 1
            continue
        except _COMPANY_ERRORS as exc:
            builds.append(_record_company_failure(ctx.store, instrument_id, state, exc))
            continue
        filed = max((filed_by_cik[c] for c in ciks if c in filed_by_cik), default=None)
        priority = _due_priority(state, filed)
        if priority is None:
            # Today's index may not be published yet, so only the days before are checked.
            assert state is not None
            _checked(
                ctx.catalog,
                instrument_id,
                ctx.today - timedelta(days=1),
                unbuilt=state.reasons,
                newest_filing=state.newest_filing,
            )
            not_due += 1
            continue
        due.append(_DueWork(instrument_id, state, priority, filed))
    due.sort(key=lambda item: item.sort_key())
    return _PlanResult(due=due, builds=builds, not_due=not_due)


def _execute_due_company(ctx: _BuildContext, item: _DueWork) -> XbrlBuild | None:
    try:
        state = _build_company(ctx.client, ctx.new_store, ctx.catalog, item.instrument_id)
    except SourceCannotServeInstrumentError as exc:
        _record_cannot_serve(ctx.store, item.instrument_id, exc)
        return None
    except _COMPANY_ERRORS as exc:
        return _record_company_failure(
            ctx.store, item.instrument_id, item.state, exc, filed=item.filed
        )
    _write_state(ctx.store, state)
    build = XbrlBuild(item.instrument_id, state.status)
    logger.info(
        "sec_xbrl_new_series_build",
        extra={"instrument_id": item.instrument_id, "status": build.status.value},
    )
    return build


def build_new_series(
    client: SecXbrlClient,
    store: FieldStore,
    catalog: FieldCatalogStore,
    feed: FilingFeed,
    instruments: Iterable[str] | XbrlBuildOptions = (),
) -> XbrlRun:
    """Build due companies prioritized by freshness, with an optional soft runtime budget.

    ``instruments`` may be an iterable of instrument IDs (empty means every stored one)
    or an :class:`XbrlBuildOptions` configuring instrument scope and ``max_runtime_seconds``.
    """
    options = (
        instruments
        if isinstance(instruments, XbrlBuildOptions)
        else XbrlBuildOptions(instruments=instruments)
    )
    scoped_instruments = frozenset(options.instruments)
    start = options.clock() if options.max_runtime_seconds is not None else 0.0
    # A broken ticker file would otherwise read as "no filer" for every company.
    if not client.ticker_cik_map():
        raise RuntimeError("SEC's ticker file lists no company")
    today = datetime.now(timezone.utc).date()
    index_path = _state_dir(store) / XBRL_NEW_INDEX_STATE_FILE
    newest_day = (
        date.fromisoformat(json.loads(require_local_file_io().read_bytes(index_path)))
        if index_path.is_file()
        else today
    )
    filed_by_cik = _newest_by_cik(
        feed, newest_day - timedelta(days=XBRL_NEW_INDEX_OVERLAP_DAYS), today
    )
    ctx = _BuildContext(
        client=client,
        store=store,
        new_store=new_series_store(store),
        catalog=catalog,
        today=today,
    )
    plan = _plan_due_work(ctx, filed_by_cik, stored_names(catalog, scoped_instruments))
    builds = list(plan.builds)
    not_due = plan.not_due
    remaining: list[_DueWork] = []
    for idx, item in enumerate(plan.due):
        if options.max_runtime_seconds is not None:
            elapsed = options.clock() - start
            if elapsed >= options.max_runtime_seconds:
                remaining = plan.due[idx:]
                logger.warning(
                    "xbrl_new_build_budget_reached",
                    extra={
                        "processed": len(builds),
                        "deferred": len(remaining),
                        "elapsed_seconds": round(elapsed, 3),
                        "max_runtime_seconds": options.max_runtime_seconds,
                    },
                )
                break
        build = _execute_due_company(ctx, item)
        if build is None:
            not_due += 1
        else:
            builds.append(build)
    deferred = tuple(item.instrument_id for item in remaining)
    deferred_new_filing = any(item.priority is _DuePriority.NEW_FILING for item in remaining)
    if not scoped_instruments and not deferred_new_filing:
        _write_json(index_path, today.isoformat())
    return XbrlRun(builds, not_due, deferred=deferred)
