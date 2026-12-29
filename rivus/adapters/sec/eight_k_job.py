"""SEC 8-K item events: ``(accession, item codes, acceptanceDateTime)`` per instrument.

The FieldStore holds floats, so one filing is one observation in each of three series: the item
bit mask and the two numeric halves of the accession number (see :mod:`.eight_k_source`).
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING

from rivus.adapters.sec.constant import (
    SEC_8K_ACCESSION_FILER,
    SEC_8K_ACCESSION_SEQUENCE,
    SEC_8K_FIELD_NAMES,
    SEC_8K_ITEM_CODES,
    SEC_8K_ITEM_MASK,
)
from rivus.adapters.sec.eight_k_source import sec_8k_field_definitions
from rivus.adapters.sec.filings_job import parse_submissions_page, parse_submissions_recent
from rivus.adapters.sec.submission_filings import overflow_pages_for_window
from rivus.adapters.sec.xbrl_client import shared_sec_edgar_client
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import CLIENT_SEC_8K_ITEMS
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import write_field_series
from rivus.core.market_data.fields.ingestion.sec.types import SecFilingRecord
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
    windowed_job_scope,
)

if TYPE_CHECKING:
    from rivus.adapters.sec.symbol_ledger import FilerWindow
    from rivus.adapters.sec.xbrl_client import HttpSecXbrlClient

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EightKReport:
    """Instruments the run stored no 8-K for, by reason."""

    no_cik: tuple[str, ...]
    no_8k: tuple[str, ...]


def _item_mask(filing: SecFilingRecord) -> float:
    unknown = [item for item in filing.items if item not in SEC_8K_ITEM_CODES]
    if unknown:
        raise ValueError(f"8-K {filing.accession} carries unknown item codes {unknown}")
    return float(sum(1 << SEC_8K_ITEM_CODES.index(item) for item in set(filing.items)))


def _values(filing: SecFilingRecord) -> dict[str, float]:
    filer, year, sequence = filing.accession.split("-")
    return {
        SEC_8K_ITEM_MASK: _item_mask(filing),
        SEC_8K_ACCESSION_FILER: float(int(filer)),
        SEC_8K_ACCESSION_SEQUENCE: float(int(year) * 1_000_000 + int(sequence)),
    }


def _stamped(filings: list[SecFilingRecord]) -> list[tuple[datetime, SecFilingRecord]]:
    """Strictly increasing stamps in ``(accepted_at, accession)`` order; no filing is dropped."""
    stamped: list[tuple[datetime, SecFilingRecord]] = []
    for filing in sorted(filings, key=lambda f: (f.accepted_at, f.accession)):
        stamp = filing.accepted_at
        if stamped and stamp <= stamped[-1][0]:
            stamp = stamped[-1][0] + timedelta(microseconds=1)
        stamped.append((stamp, filing))
    return stamped


def _eight_ks(
    client: HttpSecXbrlClient,
    instrument_id: str,
    windows: tuple[FilerWindow, ...],
    start: date,
    end: date,
) -> list[SecFilingRecord]:
    """Every 8-K filed in ``[start, end]`` by each holder of the symbol while it held it."""
    found: dict[str, SecFilingRecord] = {}
    for window in windows:
        first = max(start, window.filed_from or start)
        last = min(end, window.filed_before - timedelta(days=1) if window.filed_before else end)
        if first > last:
            continue
        for cik in (*window.predecessors, window.cik):
            document = client.fetch_submissions(cik)
            filings = parse_submissions_recent(document, instrument_id)
            for name in overflow_pages_for_window(document["filings"]["files"], first, last):
                page = client.fetch_submissions_page(name)
                filings.extend(parse_submissions_page(page, instrument_id))
            found.update(
                (f.accession, f)
                for f in filings
                if f.form == "8-K" and first <= f.filing_date <= last
            )
    return list(found.values())


def run_sec_8k_items_job(*, client: HttpSecXbrlClient, scope: FieldJobScope) -> EightKReport:
    """Write the three 8-K series for ``scope.instruments`` over ``[scope.start, scope.end]``.

    A symbol without a CIK raises when it is the only one requested, or when none has one;
    otherwise it gets ``UNAVAILABLE`` rows and is named in the report.
    """
    register_definitions(scope.catalog, sec_8k_field_definitions())

    no_cik: list[str] = []
    no_8k: list[str] = []
    for instrument_id in scope.instruments:
        filings: list[SecFilingRecord] = []
        try:
            windows = client.filers(instrument_id)
        except KeyError as exc:
            if len(scope.instruments) == 1:
                raise SourceCannotServeInstrumentError(
                    client=CLIENT_SEC_8K_ITEMS,
                    instrument_id=instrument_id,
                    reason="SEC symbol ledger has no filer for this symbol",
                ) from exc
            no_cik.append(instrument_id)
        else:
            # A daily window starts the day after the newest stored row, and more can be filed
            # on that day after the run that stored it. Stored rows are not appended twice.
            first = scope.start - timedelta(days=1)
            filings = _eight_ks(client, instrument_id, windows, first, scope.end)

        rows = [(stamp, _values(filing)) for stamp, filing in _stamped(filings)]
        for field_name in SEC_8K_FIELD_NAMES:
            earliest, latest = write_field_series(
                scope.store,
                instrument_id,
                field_name,
                [FieldObservation(timestamp=stamp, value=v[field_name]) for stamp, v in rows],
                scope.write_mode,
            )
            write_availability(
                scope.catalog,
                AvailabilityWrite(
                    field_name=field_name,
                    instrument_id=instrument_id,
                    client=CLIENT_SEC_8K_ITEMS,
                    earliest_obs=earliest.date() if earliest else None,
                    latest_obs=latest.date() if latest else None,
                    status=(
                        AvailabilityStatus.UNAVAILABLE
                        if latest is None
                        else AvailabilityStatus.CACHED
                    ),
                    fetch_field_id=field_name,
                ),
            )
        # Every field of an instrument gets the same filings, so the last ``latest`` speaks for all.
        if latest is None and instrument_id not in no_cik:
            no_8k.append(instrument_id)

    report = EightKReport(no_cik=tuple(no_cik), no_8k=tuple(no_8k))
    if len(no_cik) == len(scope.instruments):
        raise SourceCannotServeInstrumentError(
            client=CLIENT_SEC_8K_ITEMS,
            instrument_id=no_cik[0],
            reason=f"SEC symbol ledger has no filer for any of {len(no_cik)} symbols",
        )
    if no_cik or no_8k:
        logger.warning("sec_8k_items_unmatched", extra=asdict(report))
    return report


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    scope = windowed_job_scope(CLIENT_SEC_8K_ITEMS, request, ctx, write_mode=ctx.write_mode)
    report = run_sec_8k_items_job(client=shared_sec_edgar_client(ctx.clients), scope=scope)
    if report.no_cik or report.no_8k:
        ctx.events.append({"event": "sec_8k_items_unmatched", **asdict(report)})
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_SEC_8K_ITEMS,
        field_names=SEC_8K_FIELD_NAMES,
        instruments=request.instruments,
    )
