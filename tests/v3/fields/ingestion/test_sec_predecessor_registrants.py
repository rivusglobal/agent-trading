"""A predecessor registrant's filings belong to the symbol's history in every SEC job."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, cast

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.sec import form4_client, xbrl_job
from rivus.adapters.sec.filings_job import _records_for_instrument, filter_statement_filings
from rivus.adapters.sec.sic_job import SecSicClient, _sic_timeline_for_instrument
from rivus.adapters.sec.submission_filings import quarter_filings
from rivus.adapters.sec.submissions_client import SecSubmissionsClient
from rivus.adapters.sec.symbol_ledger import FilerWindow, SecSymbolLedger
from rivus.adapters.sec.types import SecCompanyFacts
from rivus.adapters.sec.xbrl_client import HttpSecXbrlClient
from rivus.core.market_data.bars.sources.period_fetch_source import CachePeriod, PeriodGrain
from rivus.core.market_data.fields.ingestion.source_manifest import SharedClientPool

_OLD, _NEW = 1364742, 2012383
_WINDOWS = (FilerWindow(_NEW, (_OLD,), None, None),)


def _document(sic: str, filings: list[tuple[str, str]]) -> dict[str, Any]:
    return {
        "sic": sic,
        "filings": {
            "recent": {
                "form": [form for form, _ in filings],
                "filingDate": [day for _, day in filings],
                "acceptanceDateTime": [f"{day}T12:00:00.000Z" for _, day in filings],
                "items": ["" for _ in filings],
                "accessionNumber": [f"{sic}-{day.replace('-', '')}" for _, day in filings],
                "primaryDocument": ["d.htm" for _ in filings],
            },
            "files": [],
        },
    }


class _Edgar:
    documents = {
        _OLD: _document("6211", [("10-Q", "2024-08-06")]),
        _NEW: _document("6282", [("10-Q", "2024-11-06")]),
    }

    def fetch_submissions(self, cik: int) -> dict[str, Any]:
        return self.documents[cik]

    def fetch_filing_header(self, cik: int, accession: str) -> str | None:
        sic = self.documents[cik]["sic"]
        return (
            f"<SEC-HEADER>{accession}.hdr.sgml\n"
            f"<FILER>\n<COMPANY-DATA>\n<CIK>{cik:010d}\n<ASSIGNED-SIC>{sic}\n"
            "</COMPANY-DATA>\n</FILER>\n</SEC-HEADER>\n"
        )


def test_shipped_seed_joins_blk_predecessor_to_its_successor(tmp_path) -> None:
    ledger = SecSymbolLedger(LocalStorageBackend(tmp_path))
    ledger.observe({"BLK": _NEW}, date(2026, 12, 16))

    assert ledger.filers("BLK") == _WINDOWS


def test_submissions_jobs_read_predecessor_filings() -> None:
    both = [date(2024, 8, 6), date(2024, 11, 6)]

    _, timeline = _sic_timeline_for_instrument(
        cast(SecSicClient, _Edgar()), _WINDOWS, "BLK", date(2024, 1, 1), date(2024, 12, 31)
    )
    accepted = [datetime(d.year, d.month, d.day, 12, tzinfo=timezone.utc) for d in both]
    assert [(at, sic.subindustry) for at, sic in timeline] == list(
        zip(accepted, (6211, 6282), strict=True)
    )

    records = _records_for_instrument(
        client=cast(SecSubmissionsClient, _Edgar()),
        instrument_id="BLK",
        windows=_WINDOWS,
        start=date(2024, 1, 1),
        end=date(2024, 12, 31),
    )
    assert filter_statement_filings(records, date(2024, 1, 1), date(2024, 12, 31)) == accepted

    third = CachePeriod(grain=PeriodGrain.QUARTER, year=2024, index=3)
    (filing,) = quarter_filings(cast(HttpSecXbrlClient, _Edgar()), _WINDOWS, third)
    assert (filing.cik, filing.filing_date) == (_OLD, "2024-08-06")


def test_form4_keeps_only_filings_whose_issuer_is_the_symbol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Form4Edgar(_Edgar):
        documents = {
            _OLD: _document("6211", [("4", "2024-08-06"), ("4", "2024-08-07")]),
            _NEW: _document("6282", []),
        }

        def filers(self, symbol: str) -> tuple[FilerWindow, ...]:
            return _WINDOWS

        def fetch_raw_document(self, url: str) -> bytes:
            issuer = _OLD if "20240806" in url else 1464423  # PennyMac
            return (
                f"<ownershipDocument><issuer><issuerCik>{issuer:010d}</issuerCik></issuer>"
                "<reportingOwner><reportingOwnerId><rptOwnerCik>1</rptOwnerCik>"
                "</reportingOwnerId><reportingOwnerRelationship/></reportingOwner>"
                "<nonDerivativeTable><nonDerivativeTransaction>"
                "<transactionDate><value>2024-08-05</value></transactionDate>"
                "<transactionCoding><transactionCode>P</transactionCode></transactionCoding>"
                "<transactionAmounts><transactionShares><value>2</value></transactionShares>"
                "<transactionPricePerShare><value>3</value></transactionPricePerShare>"
                "<transactionAcquiredDisposedCode><value>A</value>"
                "</transactionAcquiredDisposedCode></transactionAmounts>"
                "</nonDerivativeTransaction></nonDerivativeTable></ownershipDocument>"
            ).encode()

    monkeypatch.setattr(form4_client, "shared_sec_edgar_client", lambda _: _Form4Edgar())
    client = form4_client.SecForm4Client(clients=cast(SharedClientPool, None))

    table = client.fetch_period("BLK", CachePeriod(grain=PeriodGrain.QUARTER, year=2024, index=3))

    assert table.column("filing_date").to_pylist() == ["2024-08-06"]


def test_available_to_common_income_names_a_period_but_is_no_value() -> None:
    fact = {"start": "2019-01-01", "end": "2019-03-31", "filed": "2019-05-01", "form": "10-Q"}
    companyfacts = {
        "facts": {
            "us-gaap": {
                "NetIncomeLossAvailableToCommonStockholdersBasic": {
                    "units": {"USD": [{**fact, "val": 100.0}]}
                },
                "WeightedAverageNumberOfSharesOutstandingBasic": {
                    "units": {"shares": [{**fact, "val": 50.0}]}
                },
            }
        }
    }
    facts = xbrl_job.filter_us_gaap_facts(cast(SecCompanyFacts, companyfacts))

    (record,) = xbrl_job._records_for_instrument(
        facts, "us_equity:EW", date(2019, 1, 1), date(2019, 12, 31)
    )

    assert (record.filing_date, record.shares_outstanding, record.roe) == (
        date(2019, 5, 1),
        50.0,
        None,
    )
