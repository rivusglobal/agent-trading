"""EDGAR's JSON documents, typed to the keys this package reads."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import NotRequired, TypedDict


class SecTickerEntry(TypedDict):
    """One row of ``company_tickers.json``."""

    ticker: str
    cik_str: int


class SecFactEntry(TypedDict):
    """One companyfacts observation; ``start`` is present on duration facts only."""

    start: NotRequired[str]
    end: str
    val: float
    filed: str
    form: str
    accn: NotRequired[str]


@dataclass(frozen=True)
class SecTrailingTotal:
    """A twelve-month flow, its last input's ISO filing date, and its UTC acceptance instant."""

    value: float
    filed: str
    accepted_at: datetime


class SecTagFacts(TypedDict):
    units: NotRequired[dict[str, list[SecFactEntry]]]


class SecCompanyFacts(TypedDict):
    """``facts`` is taxonomy (``us-gaap``) -> tag -> units."""

    facts: NotRequired[dict[str, dict[str, SecTagFacts]]]


class SecFilingArrays(TypedDict):
    """Index-parallel filing arrays: ``filings.recent``, and one overflow page."""

    form: list[str]
    filingDate: list[str]
    acceptanceDateTime: list[str]
    items: list[str]
    accessionNumber: list[str]
    primaryDocument: list[str]
    isXBRL: NotRequired[list[int]]
    isInlineXBRL: NotRequired[list[int]]


class SecFilingPageRef(TypedDict):
    """One ``filings.files`` entry naming an overflow page and the range it covers."""

    name: str
    filingFrom: str
    filingTo: str


class SecFilings(TypedDict):
    recent: SecFilingArrays
    files: list[SecFilingPageRef]


class SecSubmissions(TypedDict):
    """A CIK's main submissions document."""

    filings: SecFilings
    sic: NotRequired[str | None]
    sicDescription: NotRequired[str | None]
