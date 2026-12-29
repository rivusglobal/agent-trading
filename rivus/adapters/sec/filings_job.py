"""SEC EDGAR filing-DATE ingestion job (date-shaped fields).

- ``sec_earnings_8k_filing_ordinal`` (EVENT / FFILL): filing date of each 8-K with Item 2.02,
  the earnings-announcement proxy (not reliably quarterly, hence EVENT).
- ``sec_statement_filing_ordinal`` (QUARTERLY / FFILL): filing date of each 10-Q/10-K.

One submissions fetch per instrument serves both. Statement dates come from EDGAR, not from
``sec_xbrl_job``/``tiingo_job`` (``sec_xbrl_job`` emits only validated periods, a subset).

Point in time: stamped at the filing's ``acceptanceDateTime`` (the dissemination instant), so a
filing accepted after the close is visible only to later bars; the window filter runs on
``filingDate`` (``sec_xbrl_job`` filters period ends). Only backward-looking dates exist
here: a "days until next earnings" field would be lookahead.

Values are the US-Eastern acceptance day as ``float(date.toordinal())`` (lossless); callers
derive elapsed days as ``int(current_timestamp.date().toordinal() - value)``.

``filings.recent`` holds only ~1000 filings (as little as 2-3 years), so every overflow page
in ``filings.files`` intersecting the window is fetched. Form matching is EXACT: amendments
(``/A``) are excluded; ``items`` is matched as a comma-separated token, never a substring.
Same-instant filings collapse to one observation (logged), since appends need strictly
increasing timestamps.
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import TYPE_CHECKING

from rivus.adapters.sec.constant import (
    SEC_EARNINGS_8K_FILING_ORDINAL,
    SEC_FILING_DATE_FIELD_NAMES,
    SEC_FILINGS_FETCH_FIELD_ID,
    SEC_STATEMENT_FILING_ORDINAL,
)
from rivus.adapters.sec.filings_source import sec_filings_field_definitions
from rivus.adapters.sec.submission_filings import overflow_pages_for_window
from rivus.adapters.sec.types import SecFilingArrays, SecSubmissions
from rivus.adapters.sec.xbrl_client import shared_sec_edgar_client
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import CLIENT_SEC_SUBMISSIONS
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.filing_observations import (
    acceptance_ordinal,
    acceptance_timestamp,
)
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
    from rivus.adapters.sec.submissions_client import SecSubmissionsClient
    from rivus.adapters.sec.symbol_ledger import FilerWindow

logger = logging.getLogger(__name__)


# EDGAR's exact form strings. Amendments carry a distinct "/A" form value and
# are excluded by exact matching (see module docstring).
_EARNINGS_FORM = "8-K"
_STATEMENT_FORMS: frozenset[str] = frozenset({"10-Q", "10-K"})

# The 8-K item number for "Results of Operations and Financial Condition".
_EARNINGS_ITEM = "2.02"


# Boundary adapters over the raw submissions JSON.
#
# The two endpoint shapes genuinely differ, so they get two named functions
# rather than one shape-sniffing function: the main document nests its parallel
# arrays under ``filings.recent``, while an overflow page carries them at the
# top level with no wrapper.
def _parse_filing_arrays(arrays: SecFilingArrays, instrument_id: str) -> list[SecFilingRecord]:
    """Index-iterate EDGAR's parallel filing arrays into typed records."""
    forms = arrays["form"]
    filing_dates = arrays["filingDate"]
    accepted = arrays["acceptanceDateTime"]
    items = arrays["items"]
    accessions = arrays["accessionNumber"]
    return [
        SecFilingRecord(
            instrument_id=instrument_id,
            form=forms[index],
            filing_date=date.fromisoformat(filing_dates[index]),
            accepted_at=acceptance_timestamp(accepted[index]),
            items=_parse_items(items[index]),
            accession=accessions[index],
        )
        for index in range(len(forms))
    ]


def _parse_items(raw: str) -> tuple[str, ...]:
    """Split EDGAR's comma-separated ``items`` string into stripped tokens."""
    return tuple(token.strip() for token in raw.split(",") if token.strip())


def parse_submissions_recent(document: SecSubmissions, instrument_id: str) -> list[SecFilingRecord]:
    """Parse the ~1000 most recent filings from a main submissions document."""
    return _parse_filing_arrays(document["filings"]["recent"], instrument_id)


def parse_submissions_page(page: SecFilingArrays, instrument_id: str) -> list[SecFilingRecord]:
    """Parse one overflow page (parallel arrays at the top level)."""
    return _parse_filing_arrays(page, instrument_id)


# ---------------------------------------------------------------------------
# Pure, typed selection over the parsed records.
# ---------------------------------------------------------------------------
def filter_earnings_8k_filings(
    records: list[SecFilingRecord], start: date, end: date
) -> list[datetime]:
    """Return the acceptance instants of in-window exact-form 8-Ks carrying Item 2.02.

    Ascending, duplicates preserved (:func:`dedup_acceptances` collapses them).
    """
    return sorted(
        record.accepted_at
        for record in records
        if record.form == _EARNINGS_FORM
        and _EARNINGS_ITEM in record.items
        and start <= record.filing_date <= end
    )


def filter_statement_filings(
    records: list[SecFilingRecord], start: date, end: date
) -> list[datetime]:
    """Return the acceptance instants of in-window exact-form 10-Q/10-K filings."""
    return sorted(
        record.accepted_at
        for record in records
        if record.form in _STATEMENT_FORMS and start <= record.filing_date <= end
    )


def dedup_acceptances(
    instants: list[datetime], *, instrument_id: str, field_name: str
) -> list[datetime]:
    """Collapse repeated acceptance instants to one, logging every collapse.

    Value-neutral: two filings accepted at one instant carry the same ordinal, so the
    collapse cannot change a value — it only satisfies the field store's
    strictly-increasing-timestamp append contract.
    """
    unique = sorted(set(instants))
    if len(unique) != len(instants):
        logger.info(
            "sec_filings_duplicate_acceptance",
            extra={
                "instrument_id": instrument_id,
                "field_name": field_name,
                "filings": len(instants),
                "distinct_instants": len(unique),
            },
        )
    return unique


def _observations_for_acceptances(instants: list[datetime]) -> list[FieldObservation]:
    """Build one FFILL observation per acceptance instant, ordinal-encoded."""
    return [
        FieldObservation(timestamp=instant, value=acceptance_ordinal(instant))
        for instant in instants
    ]


def _records_for_instrument(
    *,
    client: SecSubmissionsClient,
    instrument_id: str,
    windows: tuple[FilerWindow, ...],
    start: date,
    end: date,
) -> list[SecFilingRecord]:
    """Fetch and parse every filing row for ``instrument_id`` covering ``[start, end]``.

    Each holder's registrants, predecessors included, for what was filed while it held the
    symbol: ``filings.recent`` plus every overflow page intersecting the window.
    """
    records: list[SecFilingRecord] = []
    for window in windows:
        for cik in window.ciks:
            document = client.fetch_submissions(cik)
            filed = parse_submissions_recent(document, instrument_id)
            page_names = overflow_pages_for_window(document["filings"]["files"], start, end)
            for page_name in page_names:
                filed.extend(
                    parse_submissions_page(client.fetch_submissions_page(page_name), instrument_id)
                )
            records.extend(record for record in filed if window.covers(record.filing_date))
            logger.info(
                "sec_filings_job_fetched",
                extra={
                    "instrument_id": instrument_id,
                    "cik": cik,
                    "filings": len(filed),
                    "overflow_pages": len(page_names),
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                },
            )
    return records


def run_sec_filings_job(
    *,
    client: SecSubmissionsClient,
    scope: FieldJobScope,
) -> None:
    """Run SEC filing-date ingestion for ``scope.instruments`` over ``[scope.start, scope.end]``.

    Registers the two field definitions, then per instrument resolves its filers,
    fetches the submissions feed (paginating into the overflow pages the window
    needs), selects the Item-2.02 8-K dates and the 10-Q/10-K dates, and writes
    one ordinal-encoded series per field — every observation stamped with the
    SEC acceptance (availability) instant.
    """
    register_definitions(scope.catalog, sec_filings_field_definitions())

    unmapped: list[SourceCannotServeInstrumentError] = []
    for instrument_id in scope.instruments:
        # The ONE narrow reclassification: the SEC symbol ledger having no
        # entry for this symbol is a vendor-coverage fact, not a failure, and is
        # certain at catalog scale. Exactly this statement, exactly this
        # exception type — a network error, a 429, or a malformed payload from
        # any other call still propagates raw and aborts the run.
        try:
            windows = client.filers(instrument_id)
        except KeyError as exc:
            error = SourceCannotServeInstrumentError(
                client=CLIENT_SEC_SUBMISSIONS,
                instrument_id=instrument_id,
                reason="SEC symbol ledger has no filer for this symbol",
            )
            error.__cause__ = exc
            # A single-instrument entry raises: the executor records its UNAVAILABLE row.
            # In a batch the other tickers must still be ingested (standing order 13):
            # skip this one loudly. No ratio: unmapped symbols are certain at catalog
            # scale, so only "nothing mapped at all" fails (after the loop).
            if len(scope.instruments) == 1:
                raise error from exc
            unmapped.append(error)
            logger.warning(
                "sec_filings_job_instrument_skipped", extra={"instrument_id": instrument_id}
            )
            continue
        records = _records_for_instrument(
            client=client,
            instrument_id=instrument_id,
            windows=windows,
            start=scope.start,
            end=scope.end,
        )
        accepted_by_field = {
            SEC_EARNINGS_8K_FILING_ORDINAL: filter_earnings_8k_filings(
                records, scope.start, scope.end
            ),
            SEC_STATEMENT_FILING_ORDINAL: filter_statement_filings(records, scope.start, scope.end),
        }
        for field_name in SEC_FILING_DATE_FIELD_NAMES:
            accepted = dedup_acceptances(
                accepted_by_field[field_name], instrument_id=instrument_id, field_name=field_name
            )
            earliest_ts, latest_ts = write_field_series(
                scope.store,
                instrument_id,
                field_name,
                _observations_for_acceptances(accepted),
                scope.write_mode,
            )
            write_availability(
                scope.catalog,
                AvailabilityWrite(
                    field_name=field_name,
                    instrument_id=instrument_id,
                    client=CLIENT_SEC_SUBMISSIONS,
                    earliest_obs=earliest_ts.date() if earliest_ts else None,
                    latest_obs=latest_ts.date() if latest_ts else None,
                    status=(
                        AvailabilityStatus.UNAVAILABLE
                        if latest_ts is None
                        else AvailabilityStatus.CACHED
                    ),
                    fetch_field_id=SEC_FILINGS_FETCH_FIELD_ID[field_name],
                ),
            )

    if unmapped:
        if len(unmapped) == len(scope.instruments):
            raise unmapped[0]  # nothing usable: the executor fails the entry loudly
        logger.warning(
            "sec_filings_job_instruments_skipped",
            extra={
                "skipped_total": len(unmapped),
                "served_total": len(scope.instruments) - len(unmapped),
                "reason": "no SEC symbol ledger entry",
                "instrument_ids": [e.instrument_id for e in unmapped][:10],
            },
        )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam.

    Uses the shared EDGAR client from ``ctx.clients`` so all SEC sources share ONE throttle.
    """
    scope = windowed_job_scope("sec_filings", request, ctx, write_mode=ctx.write_mode)
    client = shared_sec_edgar_client(ctx.clients)
    run_sec_filings_job(
        client=client,
        scope=scope,
    )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_SEC_SUBMISSIONS,
        field_names=SEC_FILING_DATE_FIELD_NAMES,
        instruments=request.instruments,
    )
