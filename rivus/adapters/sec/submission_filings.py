"""The filings EDGAR's submissions feed lists for one calendar quarter.

``filings.recent`` holds only the ~1000 most recent filings; older ones live on paginated
overflow pages, each advertising the ``[filingFrom, filingTo]`` range it covers. Reading only
``filings.recent`` silently truncates history for any period outside that window.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Protocol, runtime_checkable

from rivus.adapters.sec.symbol_ledger import FilerWindow
from rivus.adapters.sec.types import SecFilingArrays, SecFilingPageRef, SecSubmissions
from rivus.adapters.sec.xbrl_client import HttpSecXbrlClient
from rivus.core.market_data.bars.sources.period_fetch_source import CachePeriod, PeriodGrain
from rivus.core.market_data.fields.ingestion.field.filing_observations import acceptance_timestamp


@runtime_checkable
class SubmissionsPageClient(Protocol):
    """Minimal submissions + overflow-page reader (satisfied by HttpSecXbrlClient)."""

    def fetch_submissions(self, cik: int) -> SecSubmissions: ...

    def fetch_submissions_page(self, document_name: str) -> SecFilingArrays: ...


class CikSubmissionsSweep:
    """Per-CIK in-memory sweep of the main submissions document and fetched overflow pages.

    Shared across omitted-filing recovery, dimensional-share fallback, and ``acceptanceDateTime``
    resolution so mega-filers with >32 overflow pages never suffer LRU eviction or duplicate
    SEC HTTP requests within a single CIK's ingestion.
    """

    def __init__(self, client: SubmissionsPageClient, cik: int) -> None:
        self._client = client
        self.cik = cik
        self._submissions: SecSubmissions | None = None
        self._pages: dict[str, SecFilingArrays] = {}

    def submissions(self) -> SecSubmissions:
        if self._submissions is None:
            self._submissions = self._client.fetch_submissions(self.cik)
        return self._submissions

    def page(self, document_name: str) -> SecFilingArrays:
        loaded = self._pages.get(document_name)
        if loaded is None:
            loaded = self._client.fetch_submissions_page(document_name)
            self._pages[document_name] = loaded
        return loaded

    def has_page(self, document_name: str) -> bool:
        return document_name in self._pages

    def cached_pages(self) -> tuple[SecFilingArrays, ...]:
        return tuple(self._pages.values())


@dataclass(frozen=True)
class SubmissionFiling:
    cik: int
    form: str
    filing_date: str
    accepted_at: datetime
    accession_number: str
    primary_document: str


def quarter_bounds(period: CachePeriod) -> tuple[date, date]:
    """The ``[start, end]`` calendar dates a QUARTER `CachePeriod` spans."""
    start_month = (period.index - 1) * 3 + 1
    end_month = start_month + 2
    start = date(period.year, start_month, 1)
    end = (
        date(period.year, 12, 31)
        if end_month == 12
        else date(period.year, end_month + 1, 1) - timedelta(days=1)
    )
    return start, end


def overflow_pages_for_window(pages: list[SecFilingPageRef], start: date, end: date) -> list[str]:
    """The name of each ``filings.files`` overflow page intersecting ``[start, end]``."""
    return [
        entry["name"]
        for entry in pages
        if date.fromisoformat(entry["filingFrom"]) <= end
        and date.fromisoformat(entry["filingTo"]) >= start
    ]


def _quarter_of(filing_date: str) -> CachePeriod:
    filed = date.fromisoformat(filing_date)
    return CachePeriod(grain=PeriodGrain.QUARTER, year=filed.year, index=(filed.month - 1) // 3 + 1)


def _filings_of(cik: int, arrays: SecFilingArrays) -> list[SubmissionFiling]:
    """One document's index-parallel arrays; a missing array raises ``KeyError``."""
    return [
        SubmissionFiling(
            cik,
            form,
            filing_date,
            acceptance_timestamp(accepted),
            accession_number,
            primary_document,
        )
        for form, filing_date, accepted, accession_number, primary_document in zip(
            arrays["form"],
            arrays["filingDate"],
            arrays["acceptanceDateTime"],
            arrays["accessionNumber"],
            arrays["primaryDocument"],
            strict=True,
        )
    ]


def quarter_filings(
    edgar: HttpSecXbrlClient, windows: tuple[FilerWindow, ...], period: CachePeriod
) -> list[SubmissionFiling]:
    """Every filing (any form) whose ``filingDate`` falls in the QUARTER ``period``.

    Each holder's registrants, predecessors included, for what was filed while it held the
    symbol; one accession is listed once. Bucketed by ``filingDate``: the date EDGAR published
    a filing is the date it became knowable.
    """
    start, end = quarter_bounds(period)
    found: dict[str, SubmissionFiling] = {}
    for window in windows:
        for cik in window.ciks:
            submissions = edgar.fetch_submissions(cik)
            filings = _filings_of(cik, submissions["filings"]["recent"])
            for page_name in overflow_pages_for_window(submissions["filings"]["files"], start, end):
                filings.extend(_filings_of(cik, edgar.fetch_submissions_page(page_name)))
            for filing in filings:
                if _quarter_of(filing.filing_date) == period and window.covers(
                    date.fromisoformat(filing.filing_date)
                ):
                    found[filing.accession_number] = filing
    return list(found.values())
