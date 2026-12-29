"""SEC Form 13F bulk-quarterly-dataset client: fetch and parse.

Parsers raise on unexpected shape. ``iter_infotable_rows`` streams: ``INFOTABLE.tsv``
is ~400MB per window. SEC's static host answers 403 without a ``User-Agent``.
"""

from __future__ import annotations

import csv
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from functools import partial
from typing import Iterator, TextIO

import requests

from rivus.adapters.sec.constant import HTTP_NOT_FOUND, SEC_13F_ZIP_BASE_DIRECTORIES
from rivus.adapters.sec.http_retry import get_with_transient_retry
from rivus.adapters.sec.xbrl_client import sec_user_agent
from rivus.core.market_data.fetch.pacer import TokenBucketRateLimiter
from rivus.core.market_data.fields.ingestion.errors import HttpStatusError
from rivus.core.market_data.fields.ingestion.vendor_decimal import parse_vendor_decimal

logger = logging.getLogger(__name__)

_HTTP_TIMEOUT_SECONDS = 120  # bulk ZIP is ~100MB; longer than the per-row FINRA/EDGAR calls.

_SUBMISSION_DATE_FORMAT = "%d-%b-%Y"

# The space is real, not a typo.
AMENDMENT_TYPE_RESTATEMENT = "RESTATEMENT"
AMENDMENT_TYPE_NEW_HOLDINGS = "NEW HOLDINGS"

SUBMISSION_TYPE_13F_HR = "13F-HR"
SUBMISSION_TYPE_13F_COMBO = "13F-COMBO"


@dataclass(frozen=True)
class SubmissionRecord:
    """One row of ``SUBMISSION.tsv``: one filer's accession for one quarter."""

    accession_number: str
    filing_date: date
    submission_type: str
    cik: str
    period_of_report: date


@dataclass(frozen=True)
class CoverPageRecord:
    """One row of ``COVERPAGE.tsv``: the amendment classification for an accession."""

    accession_number: str
    amendment_type: str  # "" when not an amendment.


@dataclass(frozen=True)
class InfoTableRow:
    """One row of ``INFOTABLE.tsv``: one filer's one holding in one filing."""

    accession_number: str
    cusip: str
    shares: Decimal


def _get(url: str) -> requests.Response:
    return requests.get(
        url, headers={"User-Agent": sec_user_agent()}, timeout=_HTTP_TIMEOUT_SECONDS
    )


def fetch_13f_bulk_zip(
    window: str,
    *,
    limiter: TokenBucketRateLimiter,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """Download one quarterly/window bulk ZIP.

    ``window`` is SEC's exact filename token (``"01mar2026-31may2026"``, ``"2013q2"``).
    Transient faults retry on the shared SEC schedule. The base directories are tried in
    order and only a 404 advances; any other non-200 raises.

    Raises
    ------
    ConnectionError
        The request failed; :class:`HttpStatusError` for a non-2xx status.
    """
    for directory in SEC_13F_ZIP_BASE_DIRECTORIES:
        url = f"{directory}/{window}_form13f.zip"
        # try/except confined to the HTTP boundary (indeterministic I/O) -- same
        # convention as finra_short_interest_client.py's _fetch_page.
        try:
            response = get_with_transient_retry(
                partial(_get, url), url, sleep, before_attempt=limiter.wait
            )
        except requests.RequestException as exc:
            raise ConnectionError(f"SEC 13F bulk ZIP request failed for {url}: {exc}") from exc

        if response.status_code == 200:
            logger.info(
                "sec_13f_bulk_zip_fetched",
                extra={"window": window, "directory": directory, "bytes": len(response.content)},
            )
            return response.content
        if response.status_code != HTTP_NOT_FOUND:
            raise HttpStatusError(
                f"SEC 13F bulk ZIP request failed with HTTP {response.status_code} for {url}: "
                f"{response.text[:240]}",
                http_status=response.status_code,
            )
        logger.info(
            "field_ingestion_13f_zip_candidate_miss",
            extra={"window": window, "directory": directory},
        )
    raise HttpStatusError(
        f"SEC 13F bulk ZIP request failed with HTTP {HTTP_NOT_FOUND} for window {window}; "
        f"directories tried: {', '.join(SEC_13F_ZIP_BASE_DIRECTORIES)}",
        http_status=HTTP_NOT_FOUND,
    )


def parse_submission_tsv(fh: TextIO) -> dict[str, SubmissionRecord]:
    """Parse ``SUBMISSION.tsv`` into ``{accession_number: SubmissionRecord}``."""
    reader = csv.DictReader(fh, delimiter="\t")
    records: dict[str, SubmissionRecord] = {}
    for row in reader:
        accession_number = row["ACCESSION_NUMBER"]
        records[accession_number] = SubmissionRecord(
            accession_number=accession_number,
            filing_date=datetime.strptime(row["FILING_DATE"], _SUBMISSION_DATE_FORMAT).date(),
            submission_type=row["SUBMISSIONTYPE"],
            cik=row["CIK"],
            period_of_report=datetime.strptime(
                row["PERIODOFREPORT"], _SUBMISSION_DATE_FORMAT
            ).date(),
        )
    return records


def parse_coverpage_tsv(fh: TextIO) -> dict[str, CoverPageRecord]:
    """Parse ``COVERPAGE.tsv`` into ``{accession_number: CoverPageRecord}``."""
    reader = csv.DictReader(fh, delimiter="\t")
    records: dict[str, CoverPageRecord] = {}
    for row in reader:
        accession_number = row["ACCESSION_NUMBER"]
        records[accession_number] = CoverPageRecord(
            accession_number=accession_number,
            amendment_type=row["AMENDMENTTYPE"],
        )
    return records


def iter_infotable_rows(
    fh: TextIO, *, cusip_filter: frozenset[str], accession_filter: frozenset[str]
) -> Iterator[InfoTableRow]:
    """Stream ``INFOTABLE.tsv``, yielding share holdings that pass both filters.

    Only ``SH`` rows without ``PUTCALL``: an option row states the underlying shares and a
    ``PRN`` row a principal amount, neither of which is stock held.
    Never materializes the table; other rows are skipped without logging.
    """
    reader = csv.reader(fh, delimiter="\t")
    header = next(reader)
    accession_idx = header.index("ACCESSION_NUMBER")
    cusip_idx = header.index("CUSIP")
    shares_idx = header.index("SSHPRNAMT")
    type_idx = header.index("SSHPRNAMTTYPE")
    put_call_idx = header.index("PUTCALL")
    for row in reader:
        accession_number = row[accession_idx]
        if accession_number not in accession_filter:
            continue
        cusip = row[cusip_idx]
        if cusip not in cusip_filter:
            continue
        if row[type_idx] != "SH" or row[put_call_idx]:
            continue
        yield InfoTableRow(
            accession_number=accession_number,
            cusip=cusip,
            # A malformed cell raises the typed, isolated MalformedVendorNumericError.
            shares=parse_vendor_decimal(row[shares_idx], field="SSHPRNAMT"),
        )
