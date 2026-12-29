"""SEC Form 13F institutional-ownership ingestion job (EVENT / FFILL).

13F is holder-keyed; consumption is symbol-keyed. The requested instruments are inverted to
a CUSIP set first (:func:`resolve_requested_cusips`), then ``INFOTABLE.tsv`` is streamed
keeping only those rows.

An instrument absent from a quarter writes NOTHING (never zero); one with no crosswalk row
raises, naming the ``cli polygon-crosswalk`` enrichment step.

Lookahead guard: each (instrument, quarter) is stamped at
``max(max FILING_DATE of the included accessions, quarter_end + 45 days)``.

A ``RESTATEMENT`` amendment supersedes every other accession of that (CIK, quarter);
``NEW HOLDINGS`` is additive. Supports pre-2024 calendar-quarter ZIPs (``2019q2``..``2023q4``),
the ``01jan2024-29feb2024`` transition window (``2023-12-31``), and the post-2024 rolling
3-month windows; quarters before ``SEC_13F_HISTORY_FLOOR`` (``2019-01-01``) raise
``NotImplementedError``.
"""

from __future__ import annotations

import io
import logging
import zipfile
from collections import defaultdict
from datetime import date, datetime, timedelta
from decimal import Decimal
from functools import partial
from pathlib import PurePosixPath
from typing import Callable, DefaultDict

from rivus.adapters.sec.constant import (
    SEC_13F_DELISTED_LAST_QUARTER_END,
    SEC_13F_FIELD_NAMES,
    SEC_13F_INSTITUTIONAL_HOLDER_COUNT,
    SEC_13F_INSTITUTIONAL_SHARES_HELD,
    SEC_13F_SHARES_FETCH_FIELD_ID,
)
from rivus.adapters.sec.crosswalk_overlay_store import OVERLAY_KEY
from rivus.adapters.sec.cusip_crosswalk import (
    CusipCrosswalk,
    load_cusip_crosswalk,
    resolve_cusip_to_instrument_id,
    resolve_ticker_to_cusips,
)
from rivus.adapters.sec.sec_13f_client import (
    AMENDMENT_TYPE_NEW_HOLDINGS,
    AMENDMENT_TYPE_RESTATEMENT,
    SUBMISSION_TYPE_13F_COMBO,
    SUBMISSION_TYPE_13F_HR,
    CoverPageRecord,
    InfoTableRow,
    SubmissionRecord,
    fetch_13f_bulk_zip,
    iter_infotable_rows,
    parse_coverpage_tsv,
    parse_submission_tsv,
)
from rivus.adapters.sec.sec_13f_source import sec_13f_field_definitions
from rivus.adapters.sec.sec_13f_zip_cache import Sec13fZipCache
from rivus.adapters.sec.xbrl_client import sec_request_limiter
from rivus.core.market_data.baskets.client import get_storage_backend
from rivus.core.market_data.catalog.canonical import canonical_us_equity_ticker
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_SEC_13F,
    SEC_13F_HISTORY_FLOOR,
)
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.filing_observations import (
    end_of_filing_day_timestamp,
)
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    write_field_series,
)
from rivus.core.market_data.fields.ingestion.publication_calendar import PublicationCalendar
from rivus.core.market_data.fields.ingestion.source_manifest import (
    ClientKey,
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
    windowed_job_scope,
)
from rivus.core.market_data.paths import s3_bucket_configured

logger = logging.getLogger(__name__)

_PREFIX = "us_equity:"

# Statutory 13F filing deadline: 45 calendar days after quarter-end. Also the
# lookahead-bias floor on the stamped observation timestamp (see module
# docstring's POINT-IN-TIME STAMPING section).
_FILING_DEADLINE_LAG_DAYS = 45

_MONTH_ABBR = (
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
    "oct",
    "nov",
    "dec",
)


def _authoritative_accessions(
    submissions: dict[str, SubmissionRecord],
    coverpages: dict[str, CoverPageRecord],
) -> dict[tuple[str, date], frozenset[str]]:
    """Return ``{(cik, quarter_end): authoritative_accession_numbers}``.

    Walks each ``(cik, quarter_end)`` group chronologically by ``(filing_date, accession_number)``:
    an original ``13F-HR`` / ``13F-COMBO`` or a ``RESTATEMENT`` replaces everything filed earlier,
    while a ``NEW HOLDINGS`` amendment adds to the active set.
    """
    groups = defaultdict(list)
    for accession_number, submission in submissions.items():
        groups[(submission.cik, submission.period_of_report)].append(accession_number)

    result: dict[tuple[str, date], frozenset[str]] = {}
    for key, accessions in groups.items():
        ordered = sorted(
            accessions,
            key=lambda acc: (submissions[acc].filing_date, acc),
        )
        keep: list[str] = []
        for acc in ordered:
            cover = coverpages.get(acc)
            amendment = cover.amendment_type.strip().upper() if cover is not None else ""
            if amendment == AMENDMENT_TYPE_RESTATEMENT:
                keep = [acc]
            elif amendment == AMENDMENT_TYPE_NEW_HOLDINGS:
                keep.append(acc)
            elif submissions[acc].submission_type in (
                SUBMISSION_TYPE_13F_HR,
                SUBMISSION_TYPE_13F_COMBO,
            ):
                keep = [acc]
        result[key] = frozenset(keep)
    return result


def resolve_requested_cusips(
    instruments: list[str], *, crosswalk: CusipCrosswalk | None = None
) -> frozenset[str]:
    """Invert ``instruments`` (catalog ``us_equity:<TICKER>`` ids) into the CUSIP
    filter set :func:`~rivus.adapters.sec.sec_13f_client.iter_infotable_rows`
    streams against.

    Raises
    ------
    KeyError
        A requested instrument has zero crosswalk rows (propagated from
        ``cusip_crosswalk.resolve_ticker_to_cusips``, naming ``cli
        polygon-crosswalk`` -- never silently dropped).
    """
    lookup = resolve_ticker_to_cusips if crosswalk is None else crosswalk.resolve_ticker_to_cusips
    all_cusips: set[str] = set()
    for instrument_id in instruments:
        ticker = canonical_us_equity_ticker(instrument_id.removeprefix(_PREFIX))
        all_cusips |= lookup(ticker)
    return frozenset(all_cusips)


def _after_delisting(ticker: str, quarter_end: date) -> bool:
    last = SEC_13F_DELISTED_LAST_QUARTER_END
    return ticker in last and quarter_end > last[ticker]


def _quarter_ends_in_window(start: date, end: date) -> list[date]:
    """Enumerate calendar quarter-end dates (Mar 31 / Jun 30 / Sep 30 / Dec 31)
    intersecting ``[start, end]``."""
    quarter_ends: list[date] = []
    year = start.year
    while date(year, 1, 1) <= end:
        for month, day in ((3, 31), (6, 30), (9, 30), (12, 31)):
            quarter_end = date(year, month, day)
            if start <= quarter_end <= end:
                quarter_ends.append(quarter_end)
        year += 1
    return sorted(quarter_ends)


_SEC_13F_TRANSITION_QUARTER_END = date(2023, 12, 31)
_SEC_13F_TRANSITION_WINDOW_TOKEN = "01jan2024-29feb2024"
_SEC_13F_ROLLING_WINDOW_START = date(2024, 1, 1)


def _sec_13f_window_token(quarter_end: date) -> str:
    """Return the SEC bulk-ZIP filename token covering ``quarter_end``'s filings.

    Pre-transition calendar quarters map to the following calendar quarter's ``YYYYqN``
    bulk ZIP; the transition quarter maps to ``01jan2024-29feb2024``; later quarters map
    to the rolling 3-month filing window starting in the quarter-end month.
    """
    if quarter_end < SEC_13F_HISTORY_FLOOR:
        raise NotImplementedError(
            f"SEC 13F bulk-ZIP window token for quarter_end={quarter_end.isoformat()} falls "
            f"before {SEC_13F_HISTORY_FLOOR.isoformat()} (SEC_13F_HISTORY_FLOOR)."
        )
    if quarter_end == _SEC_13F_TRANSITION_QUARTER_END:
        return _SEC_13F_TRANSITION_WINDOW_TOKEN
    if quarter_end < _SEC_13F_ROLLING_WINDOW_START:
        quarter = (quarter_end.month - 1) // 3 + 1
        filing_year = quarter_end.year + (1 if quarter == 4 else 0)
        filing_quarter = 1 if quarter == 4 else quarter + 1
        return f"{filing_year}q{filing_quarter}"
    start_month = quarter_end.month
    start_year = quarter_end.year
    end_month = start_month + 2
    end_year = start_year
    if end_month > 12:
        end_month -= 12
        end_year += 1
    end_day = _days_in_month(end_year, end_month)
    start_token = f"01{_MONTH_ABBR[start_month - 1]}{start_year}"
    end_token = f"{end_day}{_MONTH_ABBR[end_month - 1]}{end_year}"
    return f"{start_token}-{end_token}"


def _days_in_month(year: int, month: int) -> int:
    next_month = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    return (next_month - timedelta(days=1)).day


def _observation_timestamp(max_filing_date: date, quarter_end: date) -> datetime:
    floor_date = quarter_end + timedelta(days=_FILING_DEADLINE_LAG_DAYS)
    available_date = max(max_filing_date, floor_date)
    return end_of_filing_day_timestamp(available_date)


def _resolve_cusip_ticker(cusip: str, crosswalk: CusipCrosswalk | None) -> str:
    resolved = (
        resolve_cusip_to_instrument_id(cusip)
        if crosswalk is None
        else crosswalk.resolve_cusip_to_instrument_id(cusip)
    )
    return canonical_us_equity_ticker(resolved.removeprefix(_PREFIX))


def run_sec_13f_job(
    *,
    fetch_zip: Callable[[str], bytes],
    scope: FieldJobScope,
    as_of: date,
    crosswalk: CusipCrosswalk | None = None,
) -> None:
    """Run SEC Form 13F ingestion for ``scope.instruments`` over ``[scope.start, scope.end]``."""
    field_shares, field_holders = sec_13f_field_definitions()
    register_definitions(scope.catalog, [field_shares, field_holders])

    requested_cusips = (
        resolve_requested_cusips(scope.instruments)
        if crosswalk is None
        else resolve_requested_cusips(scope.instruments, crosswalk=crosswalk)
    )

    # (instrument_id, quarter_end) -> accumulated state.
    shares_by_key: DefaultDict[tuple[str, date], Decimal] = defaultdict(Decimal)
    holders_by_key = defaultdict(set)
    max_filing_date_by_key: dict[tuple[str, date], date] = {}

    for quarter_end in _quarter_ends_in_window(scope.start, scope.end):
        visible_on = PublicationCalendar.sec_13f_visible_date(quarter_end)
        if as_of < visible_on:
            # SEC has not published this quarter's bulk ZIP yet (window still open); do not
            # request it. A 404 on a published window still raises in the fetcher.
            logger.info(
                "sec_13f_quarter_not_yet_published",
                extra={
                    "quarter_end": quarter_end.isoformat(),
                    "visible_on": visible_on.isoformat(),
                },
            )
            continue
        window_token = _sec_13f_window_token(quarter_end)
        with zipfile.ZipFile(io.BytesIO(fetch_zip(window_token))) as archive:
            # Some windows (01jun2025-31aug2025) nest every file in a folder; normalize casing.
            members = {PurePosixPath(i.filename).name.upper(): i for i in archive.infolist()}
            with archive.open(members["SUBMISSION.TSV"]) as fh:
                submissions = parse_submission_tsv(io.TextIOWrapper(fh, encoding="utf-8"))
            with archive.open(members["COVERPAGE.TSV"]) as fh:
                coverpages = parse_coverpage_tsv(io.TextIOWrapper(fh, encoding="utf-8"))

            quarter_submissions = {
                acc: sub for acc, sub in submissions.items() if sub.period_of_report == quarter_end
            }
            authoritative = _authoritative_accessions(quarter_submissions, coverpages)
            accession_filter: frozenset[str] = frozenset().union(*authoritative.values())
            if not accession_filter:
                logger.warning(
                    "sec_13f_no_authoritative_accessions",
                    extra={"quarter_end": quarter_end.isoformat(), "window": window_token},
                )
                continue

            with archive.open(members["INFOTABLE.TSV"]) as fh:
                rows: list[InfoTableRow] = list(
                    iter_infotable_rows(
                        io.TextIOWrapper(fh, encoding="utf-8"),
                        cusip_filter=requested_cusips,
                        accession_filter=accession_filter,
                    )
                )

        for row in rows:
            # By ticker: prewarm asks with bare ids, the crosswalk answers ``us_equity:``.
            ticker = _resolve_cusip_ticker(row.cusip, crosswalk)
            if _after_delisting(ticker, quarter_end):
                continue
            key = (ticker, quarter_end)
            shares_by_key[key] += row.shares
            filing_date = quarter_submissions[row.accession_number].filing_date
            holders_by_key[key].add(quarter_submissions[row.accession_number].cik)
            if key not in max_filing_date_by_key or filing_date > max_filing_date_by_key[key]:
                max_filing_date_by_key[key] = filing_date

    for instrument_id in scope.instruments:
        shares_observations: list[FieldObservation] = []
        holder_observations: list[FieldObservation] = []
        ticker = canonical_us_equity_ticker(instrument_id.removeprefix(_PREFIX))
        for (candidate_ticker, quarter_end), shares_sum in sorted(
            shares_by_key.items(), key=lambda item: item[0][1]
        ):
            if candidate_ticker != ticker:
                continue
            key = (ticker, quarter_end)
            timestamp = _observation_timestamp(max_filing_date_by_key[key], quarter_end)
            shares_observations.append(
                FieldObservation(timestamp=timestamp, value=float(shares_sum))
            )
            holder_observations.append(
                FieldObservation(timestamp=timestamp, value=float(len(holders_by_key[key])))
            )

        if not shares_observations:
            logger.warning(
                "sec_13f_uncovered",
                extra={
                    "instrument_id": instrument_id,
                    "start": scope.start.isoformat(),
                    "end": scope.end.isoformat(),
                },
            )
            continue

        _write_field(
            scope,
            instrument_id=instrument_id,
            field_name=SEC_13F_INSTITUTIONAL_SHARES_HELD,
            observations=shares_observations,
        )
        _write_field(
            scope,
            instrument_id=instrument_id,
            field_name=SEC_13F_INSTITUTIONAL_HOLDER_COUNT,
            observations=holder_observations,
        )
        logger.info(
            "sec_13f_written",
            extra={"instrument_id": instrument_id, "observations": len(shares_observations)},
        )


def _write_field(
    scope: FieldJobScope,
    *,
    instrument_id: str,
    field_name: str,
    observations: list[FieldObservation],
) -> None:
    earliest_ts, latest_ts = write_field_series(
        scope.store, instrument_id, field_name, observations, scope.write_mode
    )
    write_availability(
        scope.catalog,
        AvailabilityWrite(
            field_name=field_name,
            instrument_id=instrument_id,
            client=CLIENT_SEC_13F,
            earliest_obs=earliest_ts.date() if earliest_ts else None,
            latest_obs=latest_ts.date() if latest_ts else None,
            status=(
                AvailabilityStatus.UNAVAILABLE if latest_ts is None else AvailabilityStatus.CACHED
            ),
            fetch_field_id=SEC_13F_SHARES_FETCH_FIELD_ID,
        ),
    )


def _load_runtime_crosswalk() -> CusipCrosswalk | None:
    if not s3_bucket_configured():
        return None
    backend = get_storage_backend()
    if not backend.exists(OVERLAY_KEY):
        return None
    return load_cusip_crosswalk(backend)


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam."""
    scope = windowed_job_scope("sec_13f", request, ctx, write_mode=ctx.write_mode)
    crosswalk = ctx.clients.get(ClientKey.SEC_CUSIP_CROSSWALK, _load_runtime_crosswalk)
    if len(request.instruments) == 1:
        # The ONE explicit rule for a ticker with no crosswalk row (the table is the packaged
        # N-PORT set plus the cold-store Polygon overlay; the catalog is ~5k instruments): a
        # recorded cannot-serve, not a FAILED entry. A multi-instrument (BACKFILL) entry keeps
        # raising the KeyError.
        (instrument_id,) = request.instruments
        try:
            if crosswalk is None:
                resolve_requested_cusips([instrument_id])
            else:
                resolve_requested_cusips([instrument_id], crosswalk=crosswalk)
        except KeyError as exc:
            raise SourceCannotServeInstrumentError(
                client=CLIENT_SEC_13F,
                instrument_id=instrument_id,
                reason="ticker has no row in the N-PORT CUSIP crosswalk",
            ) from exc
    run_sec_13f_job(
        fetch_zip=ctx.clients.get(
            ClientKey.SEC_13F_ZIPS,
            lambda: Sec13fZipCache(
                partial(fetch_13f_bulk_zip, limiter=sec_request_limiter(ctx.clients))
            ),
        ),
        scope=scope,
        as_of=date.today(),
        crosswalk=crosswalk,
    )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_SEC_13F,
        field_names=SEC_13F_FIELD_NAMES,
        instruments=request.instruments,
    )
