"""Offline regression tests and negative controls for SEC XBRL fixes.

Covers:
1. Archives ``*_htm.xml`` fallback for 10-Q/10-K accessions omitted from ``companyfacts``
   (combined-filer CIK isolation, overflow pages, prior-FY lookback, strict ``dims=0``, PIT).
2. Per-``(tag, filed, start, end)`` revenue totals with consolidated same-day tie-breaking
   (OXY / AEP flipping-order revenue tags while preserving GIS / PG / ETN consolidated max).
3. Per-period/filing ROE wholly-owned basis + ``(NetIncomeLoss, StockholdersEquityIncluding...)``
   pair (ES / PPL, strict PIT noncontrolling-interest checks).
4. ``_ttm_for_tag`` restated-year benchmark against latest ``filed <= year["filed"]`` and
   reconciled 10-K quarterly tables (BAC / DD / LII / HON Q1-Q2 vs post-10-K HON Q3 / lookahead).
5. Methodology ID bump coordination and fail-closed controls for LHX / MCD filer bugs.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from typing import cast

import pytest

from rivus.adapters.sec import xbrl_job
from rivus.adapters.sec.constant import (
    XBRL_BOOK_VALUE_PS,
    XBRL_CFO_PS,
    XBRL_FETCH_FIELD_ID,
    XBRL_FUNDAMENTAL_FIELD_NAMES,
    XBRL_ROE,
    XBRL_SALES_PS,
    XBRL_SHARES_OUTSTANDING,
)
from rivus.adapters.sec.symbol_ledger import FilerWindow
from rivus.adapters.sec.types import SecCompanyFacts, SecFactEntry, SecFilingArrays, SecSubmissions
from rivus.adapters.sec.xbrl_client import SecXbrlClient
from rivus.adapters.sec.xbrl_filing_facts import extract_undimensioned_filing_facts
from rivus.adapters.sec.xbrl_filing_shares import (
    FilingDescriptor,
    extract_filing_share_facts,
    resolve_consistent_share_value,
)

_REV = "Revenues"
_REV_CONTRACT = "RevenueFromContractWithCustomerExcludingAssessedTax"
_REV_GROSS = "RevenueFromContractWithCustomerIncludingAssessedTax"
_CFO = "NetCashProvidedByUsedInOperatingActivities"
_NI = "NetIncomeLoss"
_PL = "ProfitLoss"
_SE = "StockholdersEquity"
_SE_NCI = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
_NCI = "MinorityInterest"
_SHARES = "WeightedAverageNumberOfSharesOutstandingBasic"
_COVER = "EntityCommonStockSharesOutstanding"

_AEE_CIK = 1002910
_SUB_CIK = 18654


def _filing_arrays(
    rows: list[tuple[str, str, str, str]],
    *,
    is_xbrl: list[int] | None = None,
    is_inline: list[int] | None = None,
) -> SecFilingArrays:
    arrays: SecFilingArrays = {
        "form": [r[0] for r in rows],
        "filingDate": [r[1] for r in rows],
        "acceptanceDateTime": [f"{r[1]}T20:00:00.000Z" for r in rows],
        "items": ["" for _ in rows],
        "accessionNumber": [r[2] for r in rows],
        "primaryDocument": [r[3] for r in rows],
    }
    if is_xbrl is not None:
        arrays["isXBRL"] = is_xbrl
    if is_inline is not None:
        arrays["isInlineXBRL"] = is_inline
    return arrays


def _index_json(*filenames: str) -> bytes:
    payload = {"directory": {"item": [{"name": name} for name in filenames]}}
    return json.dumps(payload).encode("utf-8")


def _xbrl_doc(contexts_xml: str, facts_xml: str, *, extra_units: str = "") -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<xbrl xmlns="http://www.xbrl.org/2003/instance" '
        'xmlns:us-gaap="http://fasb.org/us-gaap/2026" '
        'xmlns:dei="http://xbrl.sec.gov/dei/2026" '
        'xmlns:iso4217="http://www.xbrl.org/2003/iso4217" '
        'xmlns:xbrldi="http://xbrl.org/2006/xbrldi" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        '<unit id="u_usd"><measure>iso4217:USD</measure></unit>'
        '<unit id="u_shares"><measure>shares</measure></unit>'
        f"{extra_units}"
        f"{contexts_xml}"
        f"{facts_xml}"
        "</xbrl>"
    ).encode()


def _dur_ctx(ctx_id: str, cik: int, start: str, end: str, *, segment: str = "") -> str:
    return (
        f'<context id="{ctx_id}">'
        f'<entity><identifier scheme="http://www.sec.gov/CIK">{cik:010d}</identifier>'
        f"{segment}</entity>"
        f"<period><startDate>{start}</startDate><endDate>{end}</endDate></period>"
        "</context>"
    )


def _inst_ctx(ctx_id: str, cik: int, instant: str, *, segment: str = "") -> str:
    return (
        f'<context id="{ctx_id}">'
        f'<entity><identifier scheme="http://www.sec.gov/CIK">{cik:010d}</identifier>'
        f"{segment}</entity>"
        f"<period><instant>{instant}</instant></period>"
        "</context>"
    )


class _FakeEdgarClient:
    def __init__(
        self,
        *,
        cik: int,
        companyfacts: SecCompanyFacts,
        submissions: SecSubmissions,
        window: FilerWindow | None = None,
    ) -> None:
        self._cik = cik
        self._companyfacts = companyfacts
        self._submissions = submissions
        self._overflow: dict[str, SecFilingArrays] = {}
        self._documents: dict[str, bytes] = {}
        self._window = window or FilerWindow(cik, (), None, None)
        self.submissions_calls = 0
        self.fetched_urls: list[str] = []

    def resolve_cik(self, symbol: str) -> int:
        return self._cik

    def filers(self, symbol: str) -> tuple[FilerWindow, ...]:
        return (self._window,)

    def fetch_companyfacts(self, cik: int) -> SecCompanyFacts | None:
        return self._companyfacts if cik == self._cik else None

    def fetch_submissions(self, cik: int) -> SecSubmissions:
        self.submissions_calls += 1
        return self._submissions

    def fetch_submissions_page(self, document_name: str) -> SecFilingArrays:
        return self._overflow[document_name]

    def fetch_raw_document(self, url: str) -> bytes:
        self.fetched_urls.append(url)
        return self._documents[url]


def _cf_entry(
    val: float,
    end: str,
    filed: str,
    *,
    start: str | None = None,
    form: str = "10-Q",
) -> SecFactEntry:
    entry: SecFactEntry = {"end": end, "val": val, "filed": filed, "form": form}
    if start is not None:
        entry["start"] = start
    return entry


def _cf_accn(entry: SecFactEntry, accn: str) -> SecFactEntry:
    return {**entry, "accn": accn}


# ---------------------------------------------------------------------------
# 1. Archives _htm.xml fallback for omitted 10-Q/10-K accessions (RC#1)
# ---------------------------------------------------------------------------


def test_combined_filer_xml_isolates_expected_cik_and_strictly_undimensioned_facts() -> None:
    dim_seg = (
        "<segment>"
        '<xbrldi:explicitMember dimension="us-gaap:StatementOperatingActivitiesSegmentAxis">'
        "us-gaap:SegmentContinuingOperationsMember</xbrldi:explicitMember>"
        "</segment>"
    )
    typed_seg = (
        "<segment>"
        '<xbrldi:typedMember dimension="us-gaap:DebtInstrumentAxis">'
        "<us-gaap:DebtInstrumentDomain>NoteA</us-gaap:DebtInstrumentDomain>"
        "</xbrldi:typedMember>"
        "</segment>"
    )
    xml = _xbrl_doc(
        contexts_xml=(
            _dur_ctx("p_9m26", _AEE_CIK, "2026-01-01", "2026-09-30")
            + _dur_ctx("p_3m26", _AEE_CIK, "2026-07-01", "2026-09-30")
            + _inst_ctx("p_bs26", _AEE_CIK, "2026-09-30")
            + _inst_ctx("p_cov", _AEE_CIK, "2026-11-02")
            + _dur_ctx("sub_9m26", _SUB_CIK, "2026-01-01", "2026-09-30")
            + _inst_ctx("sub_bs26", _SUB_CIK, "2026-09-30")
            + _dur_ctx("dim_9m26", _AEE_CIK, "2026-01-01", "2026-09-30", segment=dim_seg)
            + _dur_ctx("typed_9m26", _AEE_CIK, "2026-01-01", "2026-09-30", segment=typed_seg)
        ),
        facts_xml=(
            '<us-gaap:Revenues contextRef="p_9m26" unitRef="u_usd" decimals="-6">'
            "6200000000</us-gaap:Revenues>"
            # Negative USD flow is legitimate (loss / negative CFO).
            '<us-gaap:NetIncomeLoss contextRef="p_9m26" unitRef="u_usd" decimals="-6">'
            "-150000000</us-gaap:NetIncomeLoss>"
            '<us-gaap:StockholdersEquity contextRef="p_bs26" unitRef="u_usd" decimals="-6">'
            "12000000000</us-gaap:StockholdersEquity>"
            '<us-gaap:MinorityInterest contextRef="p_bs26" unitRef="u_usd" decimals="-6">'
            "0</us-gaap:MinorityInterest>"
            "<us-gaap:WeightedAverageNumberOfSharesOutstandingBasic "
            'contextRef="p_3m26" unitRef="u_shares" decimals="-6">'
            "268000000</us-gaap:WeightedAverageNumberOfSharesOutstandingBasic>"
            '<dei:EntityCommonStockSharesOutstanding contextRef="p_cov" unitRef="u_shares">'
            "268500000</dei:EntityCommonStockSharesOutstanding>"
            # Subsidiary CIK facts in the same combined 10-Q must be ignored.
            '<us-gaap:Revenues contextRef="sub_9m26" unitRef="u_usd">999000000</us-gaap:Revenues>'
            '<us-gaap:StockholdersEquity contextRef="sub_bs26" unitRef="u_usd">'
            "3000000000</us-gaap:StockholdersEquity>"
            # Dimensioned facts (explicit or typed) must be rejected (dims=0 only).
            '<us-gaap:Revenues contextRef="dim_9m26" unitRef="u_usd">777000000</us-gaap:Revenues>'
            '<us-gaap:Revenues contextRef="typed_9m26" unitRef="u_usd">888000000</us-gaap:Revenues>'
        ),
    )

    extracted = extract_undimensioned_filing_facts(
        xml,
        filing=FilingDescriptor(cik=_AEE_CIK, form="10-Q", filing_date="2026-11-06"),
        tags=xbrl_job._FILING_TAG_SPEC,
    )

    assert extracted[_REV] == [
        {
            "start": "2026-01-01",
            "end": "2026-09-30",
            "val": 6_200_000_000.0,
            "filed": "2026-11-06",
            "form": "10-Q",
        }
    ]
    assert extracted[_NI][0]["val"] == pytest.approx(-150_000_000.0)
    assert extracted[_SE] == [
        {"end": "2026-09-30", "val": 12_000_000_000.0, "filed": "2026-11-06", "form": "10-Q"}
    ]
    assert extracted[_NCI] == [
        {"end": "2026-09-30", "val": 0.0, "filed": "2026-11-06", "form": "10-Q"}
    ]
    assert extracted[_SHARES] == [
        {
            "start": "2026-07-01",
            "end": "2026-09-30",
            "val": 268_000_000.0,
            "filed": "2026-11-06",
            "form": "10-Q",
        }
    ]
    assert extracted[_COVER] == [
        {"end": "2026-11-02", "val": 268_500_000.0, "filed": "2026-11-06", "form": "10-Q"}
    ]


@pytest.mark.parametrize(
    "bad_xml",
    (
        b"<xbrl><unclosed></xbrl>",
        b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        b'<xbrl xmlns="http://www.xbrl.org/2003/instance">&xxe;</xbrl>',
        b'<?xml version="1.0"?><not_xbrl xmlns="http://www.xbrl.org/2003/instance"/>',
    ),
)
def test_malformed_xxe_or_wrong_root_xml_fails_closed(bad_xml: bytes) -> None:
    with pytest.raises(ValueError):
        extract_undimensioned_filing_facts(
            bad_xml,
            filing=FilingDescriptor(cik=_AEE_CIK, form="10-Q", filing_date="2026-11-06"),
            tags=xbrl_job._FILING_TAG_SPEC,
        )


def test_xml_negative_controls_reject_lookahead_wrong_units_scale_nil_and_conflicts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    xml = _xbrl_doc(
        extra_units='<unit id="u_eur"><measure>iso4217:EUR</measure></unit>',
        contexts_xml=(
            # Lookahead duration (endDate > filing_date)
            _dur_ctx("future_dur", _AEE_CIK, "2026-01-01", "2026-12-31")
            # Lookahead instant (instant > filing_date)
            + _inst_ctx("future_inst", _AEE_CIK, "2026-12-31")
            # Valid duration & instant
            + _dur_ctx("ok_dur", _AEE_CIK, "2026-07-01", "2026-09-30")
            + _inst_ctx("ok_inst", _AEE_CIK, "2026-09-30")
            # Forever context
            + f'<context id="forever"><entity><identifier scheme="http://www.sec.gov/CIK">'
            f"{_AEE_CIK:010d}</identifier></entity><period><forever/></period></context>"
        ),
        facts_xml=(
            # Lookahead dates rejected
            '<us-gaap:Revenues contextRef="future_dur" unitRef="u_usd">500</us-gaap:Revenues>'
            '<us-gaap:StockholdersEquity contextRef="future_inst" unitRef="u_usd">'
            "900</us-gaap:StockholdersEquity>"
            # Wrong currency rejected
            '<us-gaap:Revenues contextRef="ok_dur" unitRef="u_eur">500</us-gaap:Revenues>'
            # scale attr rejected
            '<us-gaap:Revenues contextRef="ok_dur" unitRef="u_usd" scale="6">'
            "500</us-gaap:Revenues>"
            # xsi:nil rejected
            '<us-gaap:Revenues contextRef="ok_dur" unitRef="u_usd" xsi:nil="true">'
            "500</us-gaap:Revenues>"
            # Instant context on duration flow rejected; duration context on instant equity rejected
            '<us-gaap:Revenues contextRef="ok_inst" unitRef="u_usd">500</us-gaap:Revenues>'
            '<us-gaap:StockholdersEquity contextRef="ok_dur" unitRef="u_usd">'
            "900</us-gaap:StockholdersEquity>"
            '<us-gaap:Revenues contextRef="forever" unitRef="u_usd">500</us-gaap:Revenues>'
            # Non-positive shares rejected
            "<us-gaap:WeightedAverageNumberOfSharesOutstandingBasic "
            'contextRef="ok_dur" unitRef="u_shares">'
            "0</us-gaap:WeightedAverageNumberOfSharesOutstandingBasic>"
            # Conflicting undimensioned share counts for same span refused and logged
            "<us-gaap:WeightedAverageNumberOfSharesOutstandingBasic "
            'contextRef="ok_dur" unitRef="u_shares">'
            "100000000</us-gaap:WeightedAverageNumberOfSharesOutstandingBasic>"
            "<us-gaap:WeightedAverageNumberOfSharesOutstandingBasic "
            'contextRef="ok_dur" unitRef="u_shares">'
            "105000000</us-gaap:WeightedAverageNumberOfSharesOutstandingBasic>"
        ),
    )

    with caplog.at_level(logging.WARNING):
        extracted = extract_undimensioned_filing_facts(
            xml,
            filing=FilingDescriptor(cik=_AEE_CIK, form="10-Q", filing_date="2026-11-06"),
            tags=xbrl_job._FILING_TAG_SPEC,
        )

    assert extracted[_REV] == []
    assert extracted[_SE] == []
    assert extracted[_SHARES] == []
    assert "sec_xbrl_filing_share_conflict" in caplog.messages


def test_omitted_prior_fy_10k_and_overflow_q3_10q_recover_full_ttm_and_respect_pit() -> None:
    # CLX + C combined scenario:
    # - FY26 10-K (filed 2026-08-07, before scope.start=2026-08-21) is on an overflow page
    #   and omitted from companyfacts.
    # - Q1 FY27 10-Q (filed 2026-11-02) is in companyfacts with accn (not refetched).
    # - Non-XBRL 10-K (isXBRL=0, isInlineXBRL=0) and 10-Q/A must be skipped.
    acc_q1_26 = "0000021076-25-000040"
    acc_fy26 = "0000021076-26-000020"
    acc_q1_27 = "0000021076-26-000035"
    cik = 21076

    companyfacts = cast(
        SecCompanyFacts,
        {
            "facts": {
                "us-gaap": {
                    _REV: {
                        "units": {
                            "USD": [
                                _cf_accn(
                                    _cf_entry(
                                        1_700e6, "2025-09-30", "2025-11-03", start="2025-07-01"
                                    ),
                                    acc_q1_26,
                                ),
                                _cf_accn(
                                    _cf_entry(
                                        1_700e6, "2025-09-30", "2026-11-02", start="2025-07-01"
                                    ),
                                    acc_q1_27,
                                ),
                                _cf_accn(
                                    _cf_entry(
                                        1_800e6, "2026-09-30", "2026-11-02", start="2026-07-01"
                                    ),
                                    acc_q1_27,
                                ),
                            ]
                        }
                    },
                    _CFO: {
                        "units": {
                            "USD": [
                                _cf_accn(
                                    _cf_entry(
                                        200e6, "2025-09-30", "2025-11-03", start="2025-07-01"
                                    ),
                                    acc_q1_26,
                                ),
                                _cf_accn(
                                    _cf_entry(
                                        200e6, "2025-09-30", "2026-11-02", start="2025-07-01"
                                    ),
                                    acc_q1_27,
                                ),
                                _cf_accn(
                                    _cf_entry(
                                        250e6, "2026-09-30", "2026-11-02", start="2026-07-01"
                                    ),
                                    acc_q1_27,
                                ),
                            ]
                        }
                    },
                    _NI: {
                        "units": {
                            "USD": [
                                _cf_accn(
                                    _cf_entry(
                                        150e6, "2025-09-30", "2025-11-03", start="2025-07-01"
                                    ),
                                    acc_q1_26,
                                ),
                                _cf_accn(
                                    _cf_entry(
                                        150e6, "2025-09-30", "2026-11-02", start="2025-07-01"
                                    ),
                                    acc_q1_27,
                                ),
                                _cf_accn(
                                    _cf_entry(
                                        180e6, "2026-09-30", "2026-11-02", start="2026-07-01"
                                    ),
                                    acc_q1_27,
                                ),
                            ]
                        }
                    },
                    _SE: {
                        "units": {
                            "USD": [
                                _cf_accn(_cf_entry(1_000e6, "2026-09-30", "2026-11-02"), acc_q1_27)
                            ]
                        }
                    },
                    _SHARES: {
                        "units": {
                            "shares": [
                                _cf_accn(
                                    _cf_entry(
                                        125e6, "2026-09-30", "2026-11-02", start="2026-07-01"
                                    ),
                                    acc_q1_27,
                                )
                            ]
                        }
                    },
                }
            }
        },
    )

    submissions: SecSubmissions = {
        "filings": {
            "recent": _filing_arrays(
                [
                    ("10-Q", "2026-11-02", acc_q1_27, "clx-20260930.htm"),
                    ("10-Q/A", "2026-11-05", "0000021076-26-000036", "clx-20260930a.htm"),
                ],
                is_xbrl=[1, 1],
                is_inline=[1, 1],
            ),
            "files": [
                {
                    "name": "CIK0000021076-submissions-001.json",
                    "filingFrom": "2025-01-01",
                    "filingTo": "2026-09-01",
                }
            ],
        }
    }
    overflow = {
        "CIK0000021076-submissions-001.json": _filing_arrays(
            [
                ("10-K", "2026-08-07", acc_fy26, "clx-20260630.htm"),
                ("10-Q", "2025-11-03", acc_q1_26, "clx-20250930.htm"),
                ("10-K", "2025-08-08", "0000021076-25-000010", "old-non-xbrl.htm"),
            ],
            is_xbrl=[1, 1, 0],
            is_inline=[1, 1, 0],
        )
    }

    fy26_xml = _xbrl_doc(
        contexts_xml=(
            _dur_ctx("fy26", cik, "2025-07-01", "2026-06-30")
            + _inst_ctx("bs26", cik, "2026-06-30")
            + _inst_ctx("cov26", cik, "2026-07-31")
        ),
        facts_xml=(
            '<us-gaap:Revenues contextRef="fy26" unitRef="u_usd">7000000000</us-gaap:Revenues>'
            "<us-gaap:NetCashProvidedByUsedInOperatingActivities "
            'contextRef="fy26" unitRef="u_usd">'
            "900000000</us-gaap:NetCashProvidedByUsedInOperatingActivities>"
            '<us-gaap:NetIncomeLoss contextRef="fy26" unitRef="u_usd">'
            "600000000</us-gaap:NetIncomeLoss>"
            '<us-gaap:StockholdersEquity contextRef="bs26" unitRef="u_usd">'
            "950000000</us-gaap:StockholdersEquity>"
            "<us-gaap:WeightedAverageNumberOfSharesOutstandingBasic "
            'contextRef="fy26" unitRef="u_shares">'
            "125000000</us-gaap:WeightedAverageNumberOfSharesOutstandingBasic>"
            '<dei:EntityCommonStockSharesOutstanding contextRef="cov26" unitRef="u_shares">'
            "124500000</dei:EntityCommonStockSharesOutstanding>"
        ),
    )

    base = f"https://www.sec.gov/Archives/edgar/data/{cik}"
    fy26_nodash = acc_fy26.replace("-", "")
    client = _FakeEdgarClient(cik=cik, companyfacts=companyfacts, submissions=submissions)
    client._overflow = overflow
    client._documents = {
        f"{base}/{fy26_nodash}/index.json": _index_json("clx-20260630_htm.xml"),
        f"{base}/{fy26_nodash}/clx-20260630_htm.xml": fy26_xml,
    }

    # Daily 120-day window starting AFTER FY26 10-K filing date must still recover prior FY26 10-K.
    records, _ = xbrl_job.instrument_records(
        cast(SecXbrlClient, client),
        client.filers("CLX"),
        "us_equity:CLX",
        date(2026, 8, 21),
        date(2026, 12, 19),
    )

    assert records is not None and len(records) == 1
    rec = records[0]
    assert rec.fiscal_period_end == date(2026, 9, 30)
    assert rec.filing_date == date(2026, 11, 2)
    assert rec.sales_ps == pytest.approx((7_000e6 + 1_800e6 - 1_700e6) / 125e6)
    assert rec.cfo_ps == pytest.approx((900e6 + 250e6 - 200e6) / 125e6)
    assert rec.roe == pytest.approx((600e6 + 180e6 - 150e6) / 1_000e6)
    assert rec.book_value_ps == pytest.approx(1_000e6 / 125e6)
    assert rec.shares_outstanding == pytest.approx(125e6)
    # Only the omitted FY26 10-K was fetched from Archives (never present/amended/non-XBRL filings).
    assert client.fetched_urls == [
        f"{base}/{fy26_nodash}/index.json",
        f"{base}/{fy26_nodash}/clx-20260630_htm.xml",
    ]


def test_filer_window_filed_before_prevents_fetching_post_window_omitted_filings() -> None:
    cik = 99999
    companyfacts = cast(SecCompanyFacts, {"facts": {"us-gaap": {}}})
    submissions: SecSubmissions = {
        "filings": {
            "recent": _filing_arrays(
                [("10-Q", "2026-11-06", "0000099999-26-000010", "after.htm")],
                is_xbrl=[1],
                is_inline=[1],
            ),
            "files": [],
        }
    }
    window = FilerWindow(cik=cik, predecessors=(), filed_from=None, filed_before=date(2026, 9, 1))
    client = _FakeEdgarClient(
        cik=cik, companyfacts=companyfacts, submissions=submissions, window=window
    )

    records, _ = xbrl_job.instrument_records(
        cast(SecXbrlClient, client),
        client.filers("OLD"),
        "us_equity:OLD",
        date(2026, 1, 1),
        date(2026, 12, 31),
    )

    assert records == []
    assert client.fetched_urls == []


# ---------------------------------------------------------------------------
# 2. _statement_facts per-tag revenue totals & consolidated tie-breaking (RC#3)
# ---------------------------------------------------------------------------


def test_flipping_order_between_revenue_tags_builds_oxy_ttm_without_dropping_prior_ytd() -> None:
    # Exact OXY Q3 2026 pattern:
    # - 9M25: RevFromContract ($16,554M) > Revenues ($16,481M)
    # - 9M26: Revenues ($19,862M) > RevFromContract ($19,701M)
    companyfacts = cast(
        SecCompanyFacts,
        {
            "facts": {
                "us-gaap": {
                    _REV: {
                        "units": {
                            "USD": [
                                _cf_entry(
                                    26_700e6,
                                    "2025-12-31",
                                    "2026-02-18",
                                    start="2025-01-01",
                                    form="10-K",
                                ),
                                _cf_entry(16_481e6, "2025-09-30", "2025-11-10", start="2025-01-01"),
                                _cf_entry(16_481e6, "2025-09-30", "2026-11-09", start="2025-01-01"),
                                _cf_entry(19_862e6, "2026-09-30", "2026-11-09", start="2026-01-01"),
                            ]
                        }
                    },
                    _REV_CONTRACT: {
                        "units": {
                            "USD": [
                                _cf_entry(
                                    26_800e6,
                                    "2025-12-31",
                                    "2026-02-18",
                                    start="2025-01-01",
                                    form="10-K",
                                ),
                                _cf_entry(16_554e6, "2025-09-30", "2025-11-10", start="2025-01-01"),
                                _cf_entry(16_554e6, "2025-09-30", "2026-11-09", start="2025-01-01"),
                                _cf_entry(19_701e6, "2026-09-30", "2026-11-09", start="2026-01-01"),
                            ]
                        }
                    },
                    _NI: {
                        "units": {
                            "USD": [
                                _cf_entry(
                                    2_000e6,
                                    "2025-12-31",
                                    "2026-02-18",
                                    start="2025-01-01",
                                    form="10-K",
                                ),
                                _cf_entry(1_500e6, "2025-09-30", "2025-11-10", start="2025-01-01"),
                                _cf_entry(1_500e6, "2025-09-30", "2026-11-09", start="2025-01-01"),
                                _cf_entry(1_800e6, "2026-09-30", "2026-11-09", start="2026-01-01"),
                            ]
                        }
                    },
                    _SHARES: {
                        "units": {
                            "shares": [
                                _cf_entry(1_000e6, "2026-09-30", "2026-11-09", start="2026-07-01")
                            ]
                        }
                    },
                }
            }
        },
    )

    facts = xbrl_job.filter_us_gaap_facts(companyfacts)
    rec = xbrl_job.build_period_record(facts, "us_equity:OXY", "2026-09-30")
    assert rec is not None
    assert rec.filing_date == date(2026, 11, 9)
    # Revenues TTM = 26,700 + 19,862 - 16,481 = 30,081M > RevFromContract TTM = 29,947M.
    assert rec.sales_ps == pytest.approx(30_081e6 / 1_000e6)


def test_net_revenue_beats_tax_inclusive_revenue_on_same_day_tie_even_when_smaller() -> None:
    companyfacts = cast(
        SecCompanyFacts,
        {
            "facts": {
                "us-gaap": {
                    _REV_CONTRACT: {
                        "units": {
                            "USD": [
                                _cf_entry(
                                    31_000e6,
                                    "2025-12-31",
                                    "2026-02-10",
                                    start="2025-01-01",
                                    form="10-K",
                                )
                            ]
                        }
                    },
                    _REV_GROSS: {
                        "units": {
                            "USD": [
                                _cf_entry(
                                    80_000e6,
                                    "2025-12-31",
                                    "2026-02-10",
                                    start="2025-01-01",
                                    form="10-K",
                                )
                            ]
                        }
                    },
                    _SHARES: {
                        "units": {
                            "shares": [
                                _cf_entry(
                                    1_000e6,
                                    "2025-12-31",
                                    "2026-02-10",
                                    start="2025-01-01",
                                    form="10-K",
                                )
                            ]
                        }
                    },
                }
            }
        },
    )
    facts = xbrl_job.filter_us_gaap_facts(companyfacts)
    rec = xbrl_job.build_period_record(facts, "us_equity:PM", "2025-12-31")
    assert rec is not None
    assert rec.sales_ps == pytest.approx(31.0)


# ---------------------------------------------------------------------------
# 3. ROE wholly-owned basis per period/filing & PPL symmetric pair (RC#4)
# ---------------------------------------------------------------------------


def test_es_historical_2011_nci_does_not_ban_2026_wholly_owned_profit_loss_roe() -> None:
    facts: dict[str, list[SecFactEntry]] = {
        _PL: [
            _cf_entry(300e6, "2011-06-30", "2011-08-05", start="2010-07-01"),
            _cf_entry(1_200e6, "2025-12-31", "2026-02-14", start="2025-01-01", form="10-K"),
        ],
        _SE: [
            _cf_entry(4_000e6, "2011-06-30", "2011-08-05"),
            _cf_entry(15_000e6, "2025-12-31", "2026-02-14", form="10-K"),
        ],
        _NCI: [_cf_entry(155e6, "2011-06-30", "2011-08-05")],
    }

    old_rec = xbrl_job.build_period_record(facts, "us_equity:ES", "2011-06-30")
    new_rec = xbrl_job.build_period_record(facts, "us_equity:ES", "2025-12-31")
    assert old_rec is None or old_rec.roe is None
    assert new_rec is not None
    assert new_rec.roe == pytest.approx(1_200e6 / 15_000e6)


@pytest.mark.parametrize("nci_entries", ([], [_cf_entry(0.0, "2025-12-31", "2026-02-16")]))
def test_ppl_wholly_owned_net_income_over_total_equity_builds_when_nci_absent_or_zero(
    nci_entries: list[SecFactEntry],
) -> None:
    facts: dict[str, list[SecFactEntry]] = {
        _NI: [_cf_entry(900e6, "2025-12-31", "2026-02-16", start="2025-01-01", form="10-K")],
        _SE_NCI: [_cf_entry(14_000e6, "2025-12-31", "2026-02-16", form="10-K")],
        _NCI: nci_entries,
    }
    rec = xbrl_job.build_period_record(facts, "us_equity:PPL", "2025-12-31")
    assert rec is not None
    assert rec.roe == pytest.approx(900e6 / 14_000e6)


def test_wholly_owned_roe_refused_when_current_or_comparative_filing_shows_nonzero_nci() -> None:
    # Non-zero MinorityInterest on the period refuses unadjusted (NetIncomeLoss, SE_NCI)
    # and instead derives exact same-filing parent equity (SE_NCI - MinorityInterest).
    facts_current_nci: dict[str, list[SecFactEntry]] = {
        _NI: [_cf_entry(900e6, "2025-12-31", "2026-02-16", start="2025-01-01", form="10-K")],
        _SE_NCI: [_cf_entry(14_000e6, "2025-12-31", "2026-02-16", form="10-K")],
        _NCI: [_cf_entry(250e6, "2025-12-31", "2026-02-16", form="10-K")],
    }
    rec = xbrl_job.build_period_record(facts_current_nci, "us_equity:MIX", "2025-12-31")
    assert rec is not None
    assert rec.roe == pytest.approx(900e6 / (14_000e6 - 250e6))

    # Comparative-only non-zero MinorityInterest still refuses wholly-owned (NetIncomeLoss, SE_NCI)
    # without inventing a current-period MinorityInterest figure.
    facts_comparative_nci: dict[str, list[SecFactEntry]] = {
        _NI: [_cf_entry(900e6, "2025-12-31", "2026-02-16", start="2025-01-01", form="10-K")],
        _SE_NCI: [_cf_entry(14_000e6, "2025-12-31", "2026-02-16", form="10-K")],
        _NCI: [_cf_entry(250e6, "2024-12-31", "2026-02-16", form="10-K")],
    }
    comp_rec = xbrl_job.build_period_record(facts_comparative_nci, "us_equity:COMP", "2025-12-31")
    assert comp_rec is None or comp_rec.roe is None

    # Non-zero MinorityInterest filed AFTER the period's filing date must NOT cause lookahead.
    facts_future_nci: dict[str, list[SecFactEntry]] = {
        _NI: [_cf_entry(900e6, "2025-12-31", "2026-02-16", start="2025-01-01", form="10-K")],
        _SE_NCI: [_cf_entry(14_000e6, "2025-12-31", "2026-02-16", form="10-K")],
        _NCI: [_cf_entry(250e6, "2025-12-31", "2027-02-16", form="10-K")],
    }
    pit_rec = xbrl_job.build_period_record(facts_future_nci, "us_equity:PIT", "2025-12-31")
    assert pit_rec is not None
    assert pit_rec.roe == pytest.approx(900e6 / 14_000e6)


# ---------------------------------------------------------------------------
# 4. _ttm_for_tag pre-10-K restatement checks & negative controls (RC#5A / 5B)
# ---------------------------------------------------------------------------


def test_dd_q1_direct_10k_restatement_builds_while_post_10k_restatement_still_refused() -> None:
    # DD: FY25 10-K (2026-02-17) already spun off Qnity and restated Q1 2025 rev to $1,612M.
    facts: dict[str, list[SecFactEntry]] = {
        _REV: [
            _cf_entry(3_066e6, "2025-03-31", "2025-05-02", start="2025-01-01"),
            _cf_entry(6_849e6, "2025-12-31", "2026-02-17", start="2025-01-01", form="10-K"),
            _cf_entry(1_612e6, "2025-03-31", "2026-02-17", start="2025-01-01", form="10-K"),
            _cf_entry(1_612e6, "2025-03-31", "2026-05-05", start="2025-01-01"),
            _cf_entry(1_720e6, "2026-03-31", "2026-05-05", start="2026-01-01"),
        ],
        _SHARES: [_cf_entry(400e6, "2026-03-31", "2026-05-05", start="2026-01-01")],
    }
    rec = xbrl_job.build_period_record(facts, "us_equity:DD", "2026-03-31")
    assert rec is not None
    assert rec.sales_ps == pytest.approx((6_849e6 + 1_720e6 - 1_612e6) / 400e6)


def test_lii_and_bac_10k_quarterly_table_restatement_builds_and_hon_q3_still_refused(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # FY25 10-K (2026-02-17) quarterly table already adopted new basis:
    # Q1 ($28.2B) + Q2 ($27.4B) + Q3 ($29.0B) + Q4 ($28.5B) = $113.1B.
    # Original 2025 10-Q 9M25 was $82.0B (2.5% diff vs $84.6B).
    fy25_table = [
        _cf_entry(27_000e6, "2025-03-31", "2025-05-01", start="2025-01-01"),
        _cf_entry(54_000e6, "2025-06-30", "2025-08-01", start="2025-01-01"),
        _cf_entry(82_000e6, "2025-09-30", "2025-11-01", start="2025-01-01"),
        _cf_entry(113_100e6, "2025-12-31", "2026-02-17", start="2025-01-01", form="10-K"),
        _cf_entry(28_200e6, "2025-03-31", "2026-02-17", start="2025-01-01", form="10-K"),
        _cf_entry(27_400e6, "2025-06-30", "2026-02-17", start="2025-04-01", form="10-K"),
        _cf_entry(29_000e6, "2025-09-30", "2026-02-17", start="2025-07-01", form="10-K"),
        _cf_entry(28_500e6, "2025-12-31", "2026-02-17", start="2025-10-01", form="10-K"),
        # Q2 2026 matches FY25 10-K Q1+Q2 ($55.6B)
        _cf_entry(55_600e6, "2025-06-30", "2026-07-31", start="2025-01-01"),
        _cf_entry(58_000e6, "2026-06-30", "2026-07-31", start="2026-01-01"),
        # Q3 2026 matches FY25 10-K Q1+Q2+Q3 ($84.6B)
        _cf_entry(84_600e6, "2025-09-30", "2026-10-30", start="2025-01-01"),
        _cf_entry(89_000e6, "2026-09-30", "2026-10-30", start="2026-01-01"),
    ]
    shares = [
        _cf_entry(1_000e6, "2026-06-30", "2026-07-31", start="2026-04-01"),
        _cf_entry(1_000e6, "2026-09-30", "2026-10-30", start="2026-07-01"),
    ]
    facts = {_REV: fy25_table, _SHARES: shares}

    q2_rec = xbrl_job.build_period_record(facts, "us_equity:BAC", "2026-06-30")
    q3_rec = xbrl_job.build_period_record(facts, "us_equity:BAC", "2026-09-30")
    assert q2_rec is not None
    assert q2_rec.sales_ps == pytest.approx((113_100e6 + 58_000e6 - 55_600e6) / 1_000e6)
    assert q3_rec is not None
    assert q3_rec.sales_ps == pytest.approx((113_100e6 + 89_000e6 - 84_600e6) / 1_000e6)

    # HON Q3 negative control: a SECOND post-10-K spin-off (-42.4% vs FY25 10-K quarterly table)
    # must STILL be refused even though Q2 matched the 10-K basis.
    hon_flows = [
        e for e in fy25_table if not (e["filed"] == "2026-10-30" and e["end"] == "2025-09-30")
    ]
    hon_flows.append(_cf_entry(48_700e6, "2025-09-30", "2026-10-30", start="2025-01-01"))
    caplog.set_level(logging.INFO)
    hon_q3 = xbrl_job.build_period_record(
        {_REV: hon_flows, _SHARES: shares}, "us_equity:HON", "2026-09-30"
    )
    assert hon_q3 is not None
    assert hon_q3.sales_ps is None
    assert "sec_xbrl_restated_year_refused" in caplog.messages


def test_ttm_negative_controls_reject_lookahead_restatement_and_unreconciled_10k_table() -> None:
    # Lookahead control: a restatement filed AFTER year["filed"] (in 2027 10-K or intervening 10-Q)
    # must NEVER retroactively validate a post-10-K spin-off comparative.
    shares = [_cf_entry(100e6, "2026-09-30", "2026-11-01", start="2026-07-01")]
    lookahead_facts: dict[str, list[SecFactEntry]] = {
        _REV: [
            _cf_entry(300e6, "2025-09-30", "2025-11-01", start="2025-01-01"),
            _cf_entry(400e6, "2025-12-31", "2026-02-15", start="2025-01-01", form="10-K"),
            # Intervening filing AFTER year["filed"] (2026-02-15) and BEFORE current (2026-11-01)
            _cf_entry(200e6, "2025-09-30", "2026-08-01", start="2025-01-01"),
            # Future 2027 10-K restating 9M25 to 200M
            _cf_entry(200e6, "2025-09-30", "2027-02-15", start="2025-01-01", form="10-K"),
            _cf_entry(200e6, "2025-09-30", "2026-11-01", start="2025-01-01"),
            _cf_entry(210e6, "2026-09-30", "2026-11-01", start="2026-01-01"),
        ],
        _SHARES: shares,
    }
    rec = xbrl_job.build_period_record(lookahead_facts, "us_equity:LA", "2026-09-30")
    assert rec is not None and rec.sales_ps is None

    # Unreconciled 10-K quarterly table (Q1+Q2+Q3+Q4 = 250M != year 400M) must be rejected.
    bad_table_facts: dict[str, list[SecFactEntry]] = {
        _REV: [
            _cf_entry(300e6, "2025-09-30", "2025-11-01", start="2025-01-01"),
            _cf_entry(400e6, "2025-12-31", "2026-02-15", start="2025-01-01", form="10-K"),
            _cf_entry(60e6, "2025-03-31", "2026-02-15", start="2025-01-01", form="10-K"),
            _cf_entry(70e6, "2025-06-30", "2026-02-15", start="2025-04-01", form="10-K"),
            _cf_entry(70e6, "2025-09-30", "2026-02-15", start="2025-07-01", form="10-K"),
            _cf_entry(50e6, "2025-12-31", "2026-02-15", start="2025-10-01", form="10-K"),
            _cf_entry(200e6, "2025-09-30", "2026-11-01", start="2025-01-01"),
            _cf_entry(210e6, "2026-09-30", "2026-11-01", start="2026-01-01"),
        ],
        _SHARES: shares,
    }
    bad_rec = xbrl_job.build_period_record(bad_table_facts, "us_equity:BAD", "2026-09-30")
    assert bad_rec is not None and bad_rec.sales_ps is None


def test_lhx_90d_fy_typo_and_mcd_missing_scale_remain_fail_closed() -> None:
    # LHX: FY25 tagged with Q4 start date (90d span) must NOT be treated as a fiscal year.
    lhx_facts: dict[str, list[SecFactEntry]] = {
        _REV: [
            _cf_entry(21_865e6, "2026-01-02", "2026-02-15", start="2025-10-04", form="10-K"),
            _cf_entry(16_000e6, "2025-10-03", "2025-10-30", start="2025-01-04"),
            _cf_entry(16_000e6, "2025-10-03", "2026-10-29", start="2025-01-04"),
            _cf_entry(16_800e6, "2026-10-02", "2026-10-29", start="2026-01-03"),
        ],
        _SHARES: [_cf_entry(190e6, "2026-10-02", "2026-10-29", start="2026-07-04")],
    }
    lhx_rec = xbrl_job.build_period_record(lhx_facts, "us_equity:LHX", "2026-10-02")
    assert lhx_rec is not None and lhx_rec.sales_ps is None

    # MCD: 706.6 shares (missing scale=6) vs 705,784,744 cover shares must stay refused.
    mcd_facts: dict[str, list[SecFactEntry]] = {
        _SHARES: [_cf_entry(706.6, "2026-09-30", "2026-11-06", start="2026-07-01")],
        _COVER: [_cf_entry(705_784_744.0, "2026-10-31", "2026-11-06")],
        _SE: [_cf_entry(-4_000e6, "2026-09-30", "2026-11-06")],
    }
    mcd_rec = xbrl_job.build_period_record(mcd_facts, "us_equity:MCD", "2026-09-30")
    assert mcd_rec is None or mcd_rec.shares_outstanding is None


# ---------------------------------------------------------------------------
# 5. Methodology bump coordination
# ---------------------------------------------------------------------------


def test_methodology_ids_bump_cleanly_over_both_main_and_pr9086() -> None:
    pr9086_ids = {
        XBRL_ROE: (
            "consolidated,first-filed:ttm:us-gaap:NetIncomeLoss|ProfitLoss"
            "/us-gaap:StockholdersEquity"
        ),
        XBRL_BOOK_VALUE_PS: (
            "consolidated,first-filed:us-gaap:StockholdersEquity"
            "/us-gaap:WeightedAverageNumberOfSharesOutstandingBasic+filing-ops-dim"
        ),
        XBRL_CFO_PS: (
            "consolidated,first-filed:ttm:us-gaap:NetCashProvidedByUsedInOperatingActivities"
            "/us-gaap:WeightedAverageNumberOfSharesOutstandingBasic+filing-ops-dim"
        ),
        XBRL_SALES_PS: (
            "consolidated,first-filed:ttm:net-of-excise:us-gaap:Revenues|"
            "RevenueFromContractWithCustomer"
            "/us-gaap:WeightedAverageNumberOfSharesOutstandingBasic+filing-ops-dim"
        ),
        XBRL_SHARES_OUTSTANDING: (
            "consolidated,first-filed:us-gaap:WeightedAverageNumberOfSharesOutstandingBasic"
            "+filing-ops-dim"
        ),
    }
    for field_name in XBRL_FUNDAMENTAL_FIELD_NAMES:
        assert XBRL_FETCH_FIELD_ID[field_name] != pr9086_ids[field_name]
    for share_field in (
        XBRL_BOOK_VALUE_PS,
        XBRL_CFO_PS,
        XBRL_SALES_PS,
        XBRL_SHARES_OUTSTANDING,
    ):
        assert "+filing-ops-dim" in XBRL_FETCH_FIELD_ID[share_field]


# ---------------------------------------------------------------------------
# 6. Share-rounding conflict resolution & FY - Q4 complement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cik", "exact_shares", "exact_dec", "rounded_shares", "rounded_dec"),
    (
        pytest.param(4904, "544431979", "0", "544400000", "-5", id="AEP"),
        pytest.param(1130310, "660750000", "0", "661000000", "-6", id="CNP"),
        pytest.param(65984, "470160658", "0", "470200000", "-5", id="ETR"),
        pytest.param(4904, "544431979", "INF", "544400000", "-5", id="AEP_INF"),
    ),
)
def test_share_rounding_conflict_resolves_to_highest_precision_across_extractors(
    cik: int,
    exact_shares: str,
    exact_dec: str,
    rounded_shares: str,
    rounded_dec: str,
) -> None:
    xml = _xbrl_doc(
        contexts_xml=_dur_ctx("q3_26", cik, "2026-07-01", "2026-09-30"),
        facts_xml=(
            f'<us-gaap:{_SHARES} contextRef="q3_26" unitRef="u_shares" '
            f'decimals="{rounded_dec}">{rounded_shares}</us-gaap:{_SHARES}>'
            f'<us-gaap:{_SHARES} contextRef="q3_26" unitRef="u_shares" '
            f'decimals="{exact_dec}">{exact_shares}</us-gaap:{_SHARES}>'
        ),
    )
    filing = FilingDescriptor(cik=cik, form="10-Q", filing_date="2026-10-28")
    expected = [
        {
            "start": "2026-07-01",
            "end": "2026-09-30",
            "val": float(exact_shares),
            "filed": "2026-10-28",
            "form": "10-Q",
        }
    ]
    assert (
        extract_undimensioned_filing_facts(xml, filing=filing, tags=xbrl_job._FILING_TAG_SPEC)[
            _SHARES
        ]
        == expected
    )
    assert (
        extract_filing_share_facts(xml, filing=filing, share_tags=(_SHARES,))[_SHARES] == expected
    )


@pytest.mark.parametrize(
    ("first", "second"),
    (
        # Outside 0.5 * 10**(-decimals_coarse) rounding tolerance
        (("544450001", 'decimals="0"'), ("544400000", 'decimals="-5"')),
        (("544431979", 'decimals="0"'), ("544500000", 'decimals="-5"')),
        (("544431979", 'decimals="INF"'), ("544431980", 'decimals="0"')),
        # Equal-precision distinct values (even within coarse step)
        (("544431979", 'decimals="0"'), ("544431980", 'decimals="0"')),
        (("544400000", 'decimals="-5"'), ("544410000", 'decimals="-5"')),
        (("544431979", 'decimals="INF"'), ("544431980", 'decimals="INF"')),
        # Missing decimals attribute on one distinct copy fails closed
        (("544431979", ""), ("544400000", 'decimals="-5"')),
    ),
)
def test_share_non_rounding_conflicts_fail_closed_across_extractors(
    first: tuple[str, str],
    second: tuple[str, str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    cik = 4904
    xml = _xbrl_doc(
        contexts_xml=_dur_ctx("q3_26", cik, "2026-07-01", "2026-09-30"),
        facts_xml=(
            f'<us-gaap:{_SHARES} contextRef="q3_26" unitRef="u_shares" {first[1]}>'
            f"{first[0]}</us-gaap:{_SHARES}>"
            f'<us-gaap:{_SHARES} contextRef="q3_26" unitRef="u_shares" {second[1]}>'
            f"{second[0]}</us-gaap:{_SHARES}>"
        ),
    )
    filing = FilingDescriptor(cik=cik, form="10-Q", filing_date="2026-10-28")
    with caplog.at_level(logging.WARNING):
        undim = extract_undimensioned_filing_facts(
            xml, filing=filing, tags=xbrl_job._FILING_TAG_SPEC
        )
        shares = extract_filing_share_facts(xml, filing=filing, share_tags=(_SHARES,))
    assert undim[_SHARES] == []
    assert shares[_SHARES] == []
    assert caplog.messages.count("sec_xbrl_filing_share_conflict") == 2


def test_resolve_consistent_share_value_guards_bool_non_int_and_extreme_decimals() -> None:
    assert resolve_consistent_share_value([(544_431_979.0, "0"), (544_400_000.0, "-5")]) == (
        544_431_979.0
    )
    assert resolve_consistent_share_value([(544_431_979.0, "INF"), (544_400_000.0, "-5")]) == (
        544_431_979.0
    )
    assert resolve_consistent_share_value([(10.015, "3"), (10.02, "2")]) == pytest.approx(10.015)
    assert resolve_consistent_share_value([(100.0, True), (101.0, "-5")]) is None
    assert resolve_consistent_share_value([(100.0, "abc"), (101.0, "-5")]) is None
    assert resolve_consistent_share_value([(100.0, "-400"), (101.0, "0")]) is None
    assert (
        resolve_consistent_share_value(
            [(544_431_979.0, "0"), (544_400_000.0, "-5"), (544_410_000.0, "-5")]
        )
        is None
    )


def test_lii_fy_minus_q4_complement_builds_roe_while_ambiguous_or_missing_fails_closed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # LII: FY25 10-K (2026-02-17) adopted LIFO->FIFO (FY25=$805.8M) and tags Q4_25 ($142.5M),
    # yielding 9M25=$663.3M vs Q3 2026 comparative $663.4M (0.012% diff), whereas Q3 2025 10-Q
    # reported $643.7M (2.44% diff > 2%).
    base_ni: list[SecFactEntry] = [
        _cf_entry(643.7e6, "2025-09-30", "2025-10-29", start="2025-01-01"),
        _cf_entry(805.8e6, "2025-12-31", "2026-02-17", start="2025-01-01", form="10-K"),
        _cf_entry(142.5e6, "2025-12-31", "2026-02-17", start="2025-10-01", form="10-K"),
        _cf_entry(663.4e6, "2025-09-30", "2026-10-28", start="2025-01-01"),
        _cf_entry(710.0e6, "2026-09-30", "2026-10-28", start="2026-01-01"),
    ]
    se_entries: list[SecFactEntry] = [
        _cf_entry(2_000.0e6, "2026-09-30", "2026-10-28"),
    ]
    rec = xbrl_job.build_period_record(
        {_NI: base_ni, _SE: se_entries}, "us_equity:LII", "2026-09-30"
    )
    assert rec is not None
    assert rec.roe == pytest.approx((805.8e6 + 710.0e6 - 663.4e6) / 2_000.0e6)

    # Without Q4_25 in FY25 10-K, Q3 2025 10-Q ($643.7M) vs $663.4M triggers refusal.
    without_q4 = [e for e in base_ni if e.get("start") != "2025-10-01"]
    with caplog.at_level(logging.INFO):
        no_q4_rec = xbrl_job.build_period_record(
            {_NI: without_q4, _SE: se_entries}, "us_equity:LII", "2026-09-30"
        )
    assert no_q4_rec is None or no_q4_rec.roe is None
    assert "sec_xbrl_restated_year_refused" in caplog.messages

    # Ambiguous Q4_25 in FY25 10-K (conflicting values on same span or overlapping remainder spans)
    # must fail closed.
    ambig_same_span = [
        *base_ni,
        _cf_entry(150.0e6, "2025-12-31", "2026-02-17", start="2025-10-01", form="10-K"),
    ]
    ambig_rec = xbrl_job.build_period_record(
        {_NI: ambig_same_span, _SE: se_entries}, "us_equity:LII_AMB1", "2026-09-30"
    )
    assert ambig_rec is None or ambig_rec.roe is None

    ambig_shifted_span = [
        *base_ni,
        _cf_entry(160.0e6, "2025-12-31", "2026-02-17", start="2025-10-02", form="10-K"),
    ]
    shifted_rec = xbrl_job.build_period_record(
        {_NI: ambig_shifted_span, _SE: se_entries}, "us_equity:LII_AMB2", "2026-09-30"
    )
    assert shifted_rec is None or shifted_rec.roe is None

    # Post-10-K restatement where FY - Q4 still differs from Q3 2026 comparative by >2% fails.
    post_10k_restated = [
        e for e in base_ni if not (e["filed"] == "2026-10-28" and e["end"] == "2025-09-30")
    ]
    post_10k_restated.append(_cf_entry(580.0e6, "2025-09-30", "2026-10-28", start="2025-01-01"))
    restated_rec = xbrl_job.build_period_record(
        {_NI: post_10k_restated, _SE: se_entries}, "us_equity:LII_POST", "2026-09-30"
    )
    assert restated_rec is None or restated_rec.roe is None

    # Cross-tag guard: FY on ProfitLoss must not subtract Q4 tagged only on NetIncomeLoss.
    cross_tag_facts: dict[str, list[SecFactEntry]] = {
        _PL: [_cf_entry(805.8e6, "2025-12-31", "2026-02-17", start="2025-01-01", form="10-K")],
        _NI: [
            _cf_entry(643.7e6, "2025-09-30", "2025-10-29", start="2025-01-01"),
            _cf_entry(142.5e6, "2025-12-31", "2026-02-17", start="2025-10-01", form="10-K"),
            _cf_entry(663.4e6, "2025-09-30", "2026-10-28", start="2025-01-01"),
            _cf_entry(710.0e6, "2026-09-30", "2026-10-28", start="2026-01-01"),
        ],
        _SE: se_entries,
    }
    cross_rec = xbrl_job.build_period_record(cross_tag_facts, "us_equity:LII_XTAG", "2026-09-30")
    assert cross_rec is None or cross_rec.roe is None
