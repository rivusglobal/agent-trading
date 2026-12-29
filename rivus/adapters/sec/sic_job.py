"""SEC EDGAR numeric SIC industry-classification ingestion job (QUARTERLY / FFILL).

Reads each filer's point-in-time 4-digit ``<ASSIGNED-SIC>`` code from each periodic statement
filing's ``.hdr.sgml`` header on SEC EDGAR (``10-Q``, ``10-K``, ``20-F``) and emits three
numeric hierarchy fields suitable for ``indneutralize(x, field(...))``:

- ``sic_subindustry``: 4-digit SIC code (e.g. ``3571``)
- ``sic_industry``: 3-digit SIC industry group (``code // 10``, e.g. ``357``)
- ``sic_sector``: 2-digit SIC major group (``code // 100``, e.g. ``35``)

Observations are stamped at each periodic filing's ``acceptanceDateTime`` within the requested
window, matching the registrant's ``<CIK>`` within its own ``<FILER>`` block (never falling back
to a co-filer or to the mutable top-level ``submissions["sic"]``) and partitioned by dated
``FilerWindow`` so recycled tickers receive each registrant's own SIC code over its tenure.
Shares the run's single throttled EDGAR client and submissions LRU cache.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Protocol, runtime_checkable

from rivus.adapters.sec.constant import (
    SEC_SIC_FETCH_FIELD_ID,
    SEC_SIC_FIELD_NAMES,
    SIC_INDUSTRY,
    SIC_SECTOR,
    SIC_SUBINDUSTRY,
)
from rivus.adapters.sec.filings_job import parse_submissions_page, parse_submissions_recent
from rivus.adapters.sec.sic_source import sec_sic_field_definitions
from rivus.adapters.sec.submission_filings import overflow_pages_for_window
from rivus.adapters.sec.symbol_ledger import FilerWindow
from rivus.adapters.sec.types import SecFilingArrays, SecSubmissions
from rivus.adapters.sec.xbrl_client import shared_sec_edgar_client
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import CLIENT_SEC_SIC
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import write_field_series
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
    windowed_job_scope,
)

logger = logging.getLogger(__name__)

_PERIODIC_FORMS: frozenset[str] = frozenset({"10-Q", "10-K", "20-F"})
_MIN_VALID_SIC = 100
_MAX_VALID_SIC = 9999
_PERIODIC_LOOKBACK_DAYS = 400
_FILER_OPEN_RE = re.compile(r"<FILER>", re.IGNORECASE)
_FILER_CLOSE_RE = re.compile(r"</FILER>", re.IGNORECASE)
_COMPANY_DATA_OPEN_RE = re.compile(r"<COMPANY-DATA>", re.IGNORECASE)
_COMPANY_DATA_CLOSE_RE = re.compile(r"</COMPANY-DATA>", re.IGNORECASE)
_CIK_TAG_RE = re.compile(r"<CIK>([^\r\n<]*)", re.IGNORECASE)
_ASSIGNED_SIC_TAG_RE = re.compile(r"<ASSIGNED-SIC>([^\r\n<]*)", re.IGNORECASE)


@dataclass(frozen=True)
class SicHierarchy:
    """Three-level numeric SIC classification parsed from a 4-digit SEC SIC code."""

    sector: int
    industry: int
    subindustry: int

    def value_for_field(self, field_name: str) -> float:
        if field_name == SIC_SECTOR:
            return float(self.sector)
        if field_name == SIC_INDUSTRY:
            return float(self.industry)
        if field_name == SIC_SUBINDUSTRY:
            return float(self.subindustry)
        raise KeyError(f"Unknown SIC field: {field_name!r}")


@runtime_checkable
class SecSicClient(Protocol):
    """Minimal EDGAR boundary required by :func:`run_sec_sic_job`."""

    def filers(self, symbol: str) -> tuple[FilerWindow, ...]:
        """Every dated registrant holding ``symbol``; raises ``KeyError`` if unknown."""
        ...

    def fetch_submissions(self, cik: int) -> SecSubmissions:
        """Main submissions JSON for ``cik`` (carries ``filings``)."""
        ...

    def fetch_submissions_page(self, document_name: str) -> SecFilingArrays:
        """One overflow page named in ``filings.files``."""
        ...

    def fetch_filing_header(self, cik: int, accession: str) -> str | None:
        """EDGAR ``{accession}.hdr.sgml`` header for ``cik``, or ``None`` if absent."""
        ...


def parse_sic_hierarchy(raw_sic: str | None) -> SicHierarchy | None:
    """Parse an EDGAR ``sic`` string into ``(sector, industry, subindustry)`` or ``None``.

    Accepts 4-digit strings (including leading zeros like ``"0100"``) representing codes
    in ``[100, 9999]``. Rejects empty strings, ``None``, ``"0000"``, and non-digits.
    """
    if raw_sic is None:
        return None
    cleaned = raw_sic.strip()
    if not cleaned or not cleaned.isascii() or not cleaned.isdigit():
        return None
    code = int(cleaned)
    if not (_MIN_VALID_SIC <= code <= _MAX_VALID_SIC):
        return None
    return SicHierarchy(sector=code // 100, industry=code // 10, subindustry=code)


def _iter_tag_blocks(
    text: str, open_re: re.Pattern[str], close_re: re.Pattern[str]
) -> Iterator[str]:
    """Yield substrings strictly between non-overlapping ``open_re`` and ``close_re`` in O(N)."""
    pos = 0
    while True:
        open_match = open_re.search(text, pos)
        if open_match is None:
            return
        close_match = close_re.search(text, open_match.end())
        if close_match is None:
            return
        yield text[open_match.end() : close_match.start()]
        pos = close_match.end()


def parse_filer_sic_from_header(header_text: str, cik: int) -> SicHierarchy | None:
    """Extract ``cik``'s point-in-time SIC hierarchy from an EDGAR ``.hdr.sgml`` header.

    Iterates ``<FILER>...</FILER>`` blocks (case-insensitive, linear-time), scoping to
    ``<COMPANY-DATA>...</COMPANY-DATA>`` when present and never crossing ``</FILER>``.
    Returns ``None`` when no block matches ``cik`` or when the matching block lacks a valid
    ``<ASSIGNED-SIC>``; never falls back to another filer.
    """
    if isinstance(cik, bool) or cik <= 0:
        return None
    for filer_block in _iter_tag_blocks(header_text, _FILER_OPEN_RE, _FILER_CLOSE_RE):
        scope = next(
            _iter_tag_blocks(filer_block, _COMPANY_DATA_OPEN_RE, _COMPANY_DATA_CLOSE_RE),
            filer_block,
        )
        cik_match = _CIK_TAG_RE.search(scope)
        if cik_match is None:
            continue
        raw_cik = cik_match.group(1).strip()
        if not raw_cik or not raw_cik.isascii() or not raw_cik.isdigit():
            continue
        if int(raw_cik) != cik:
            continue
        sic_match = _ASSIGNED_SIC_TAG_RE.search(scope)
        if sic_match is None:
            return None
        return parse_sic_hierarchy(sic_match.group(1))
    return None


def _periodic_filings(
    client: SecSicClient,
    document: SecSubmissions,
    instrument_id: str,
    window: FilerWindow,
    date_range: tuple[date, date],
) -> list[tuple[datetime, str]]:
    """Return deduplicated, ascending ``(accepted_at, accession)`` pairs in ``date_range``."""
    start, end = date_range
    records = parse_submissions_recent(document, instrument_id)
    for page_name in overflow_pages_for_window(document["filings"]["files"], start, end):
        records.extend(
            parse_submissions_page(client.fetch_submissions_page(page_name), instrument_id)
        )
    by_accession: dict[str, datetime] = {}
    for record in records:
        if (
            record.form in _PERIODIC_FORMS
            and start <= record.filing_date <= end
            and window.covers(record.filing_date)
        ):
            existing = by_accession.get(record.accession)
            if existing is None or record.accepted_at < existing:
                by_accession[record.accession] = record.accepted_at
    return sorted((accepted_at, accession) for accession, accepted_at in by_accession.items())


def _has_any_periodic_filing(
    client: SecSicClient,
    document: SecSubmissions,
    end: date,
) -> bool:
    if any(form in _PERIODIC_FORMS for form in document["filings"]["recent"]["form"]):
        return True
    lookback_start = end - timedelta(days=_PERIODIC_LOOKBACK_DAYS)
    newest_first = sorted(
        document["filings"]["files"],
        key=lambda entry: entry["filingTo"],
        reverse=True,
    )
    for page_name in overflow_pages_for_window(newest_first, lookback_start, end):
        if any(
            form in _PERIODIC_FORMS for form in client.fetch_submissions_page(page_name)["form"]
        ):
            return True
    return False


def _sic_timeline_for_instrument(
    client: SecSicClient,
    windows: tuple[FilerWindow, ...],
    instrument_id: str,
    start: date,
    end: date,
) -> tuple[bool, list[tuple[datetime, SicHierarchy]]]:
    """Return ``(has_any_valid_sic, sorted [(accepted_at, hierarchy), ...])``."""
    by_date: dict[datetime, SicHierarchy] = {}
    had_in_window_filings = False
    had_any_periodic_filings = False
    for window in windows:
        # Each registrant's own header SIC over its own filings; the successor wins a shared date.
        for cik in window.ciks:
            document = client.fetch_submissions(cik)
            filings = _periodic_filings(client, document, instrument_id, window, (start, end))
            if filings:
                had_in_window_filings = True
            elif not had_any_periodic_filings and _has_any_periodic_filing(client, document, end):
                had_any_periodic_filings = True
            for accepted_at, accession in filings:
                header_text = client.fetch_filing_header(cik, accession)
                hierarchy = (
                    None if header_text is None else parse_filer_sic_from_header(header_text, cik)
                )
                if hierarchy is None:
                    logger.info(
                        "sec_sic_header_missing_or_no_sic",
                        extra={
                            "instrument_id": instrument_id,
                            "cik": cik,
                            "accession": accession,
                        },
                    )
                    continue
                by_date[accepted_at] = hierarchy
    has_valid_sic = bool(by_date) or (not had_in_window_filings and had_any_periodic_filings)
    return has_valid_sic, sorted(by_date.items())


def _resolve_filers(client: SecSicClient, instrument_id: str) -> tuple[FilerWindow, ...]:
    try:
        return client.filers(instrument_id)
    except KeyError as exc:
        raise SourceCannotServeInstrumentError(
            client=CLIENT_SEC_SIC,
            instrument_id=instrument_id,
            reason="SEC symbol ledger has no filer for this symbol",
        ) from exc


def run_sec_sic_job(
    *,
    client: SecSicClient,
    scope: FieldJobScope,
) -> None:
    """Run SEC SIC hierarchy ingestion over ``scope``."""
    register_definitions(scope.catalog, sec_sic_field_definitions())

    unmapped: list[SourceCannotServeInstrumentError] = []
    for instrument_id in scope.instruments:
        try:
            windows = _resolve_filers(client, instrument_id)
        except SourceCannotServeInstrumentError as exc:
            if len(scope.instruments) == 1:
                raise
            unmapped.append(exc)
            logger.warning("sec_sic_job_instrument_skipped", extra={"instrument_id": instrument_id})
            continue

        has_valid_sic, timeline = _sic_timeline_for_instrument(
            client, windows, instrument_id, scope.start, scope.end
        )
        if not has_valid_sic:
            error = SourceCannotServeInstrumentError(
                client=CLIENT_SEC_SIC,
                instrument_id=instrument_id,
                reason="SEC EDGAR periodic filing headers have no valid numeric SIC code",
            )
            if len(scope.instruments) == 1:
                raise error
            unmapped.append(error)
            logger.warning("sec_sic_job_instrument_no_sic", extra={"instrument_id": instrument_id})
            continue

        logger.info(
            "sec_sic_job_fetched",
            extra={
                "instrument_id": instrument_id,
                "cik": windows[-1].cik,
                "observations": len(timeline),
                "start": scope.start.isoformat(),
                "end": scope.end.isoformat(),
            },
        )
        for field_name in SEC_SIC_FIELD_NAMES:
            observations = [
                FieldObservation(
                    timestamp=accepted_at,
                    value=hierarchy.value_for_field(field_name),
                )
                for accepted_at, hierarchy in timeline
            ]
            earliest_ts, latest_ts = write_field_series(
                scope.store, instrument_id, field_name, observations, scope.write_mode
            )
            write_availability(
                scope.catalog,
                AvailabilityWrite(
                    field_name=field_name,
                    instrument_id=instrument_id,
                    client=CLIENT_SEC_SIC,
                    earliest_obs=earliest_ts.date() if earliest_ts else None,
                    latest_obs=latest_ts.date() if latest_ts else None,
                    status=(
                        AvailabilityStatus.UNAVAILABLE
                        if latest_ts is None
                        else AvailabilityStatus.CACHED
                    ),
                    fetch_field_id=SEC_SIC_FETCH_FIELD_ID[field_name],
                ),
            )

    if unmapped:
        if len(unmapped) == len(scope.instruments):
            raise unmapped[0]
        logger.warning(
            "sec_sic_job_instruments_skipped",
            extra={
                "skipped_total": len(unmapped),
                "served_total": len(scope.instruments) - len(unmapped),
                "instrument_ids": [e.instrument_id for e in unmapped][:10],
            },
        )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam."""
    scope = windowed_job_scope("sec_sic", request, ctx, write_mode=ctx.write_mode)
    client = shared_sec_edgar_client(ctx.clients)
    run_sec_sic_job(client=client, scope=scope)
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_SEC_SIC,
        field_names=SEC_SIC_FIELD_NAMES,
        instruments=request.instruments,
    )
