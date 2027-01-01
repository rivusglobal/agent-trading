"""Regression tests for SEC XBRL pre-cutover fixes.

Covers:
1. Bug 1: Malformed omitted-filing XML skipped per filing with structured warning
   ``sec_xbrl_omitted_filing_xml_invalid`` without aborting valid ``companyfacts`` history;
   ``xbrl_new_build`` retains tracebacks on ``sec_xbrl_new_series_build_failed``.
2. Bug 2: Unreconciled ``year - Q4`` complement fallback evaluated only when ``direct`` is absent
   or differs from ``prior``, eliminating false refusals while preserving reconciled 10-K tables.
3. Bug 3: Direct ``@10-K-quarters`` entries verified against remainder sub-spans (and 1000x scale
   mismatches when remainders are absent), eliminating NVDA/WHR/CENX/PTN/DJCO/HALO/LCTX false
   refusals while preserving MIDD/BAC/QMCO/BGSF/LGND.
4. Version bump: ``XBRL_NEW_FETCH_FIELD_ID`` (``:v2``) and ``XBRL_FUNDAMENTALS_METHOD_ID``
   bump ``_BUILD_METHOD`` so v1 company states rebuild once.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import cast

import pytest

from rivus.adapters.sec import (
    xbrl_fundamentals,
    xbrl_job,
    xbrl_new_build,
    xbrl_new_method,
)
from rivus.adapters.sec.constant import (
    XBRL_CFO_PS,
    XBRL_FUNDAMENTAL_FIELD_NAMES,
    XBRL_FUNDAMENTALS_METHOD_ID,
    XBRL_NEW_FETCH_FIELD_ID,
    XBRL_ROE,
    XBRL_SALES_PS,
)
from rivus.adapters.sec.symbol_ledger import FilerWindow
from rivus.adapters.sec.types import SecCompanyFacts, SecFactEntry, SecFilingArrays, SecSubmissions
from rivus.adapters.sec.xbrl_client import SecXbrlClient
from rivus.adapters.sec.xbrl_filing_facts import OmittedFilingRequest, fetch_omitted_filing_facts
from rivus.adapters.sec.xbrl_new_build import (
    CompanyState,
    FiledEvent,
    XbrlBuildStatus,
    build_new_series,
)
from rivus.adapters.sec.xbrl_source import xbrl_field_definitions
from rivus.core.market_data.catalog.field_client_availability import FieldClientAvailability
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.store import FieldStore, FieldStoreLocation
from rivus.core.market_data.fields.ingestion.constant import CLIENT_SEC_XBRL
from rivus.core.market_data.fields.ingestion.sec.types import FundamentalPeriodType

_REV = "Revenues"
_CFO = "NetCashProvidedByUsedInOperatingActivities"
_NI = "NetIncomeLoss"
_SE = "StockholdersEquity"
_SHARES = "WeightedAverageNumberOfSharesOutstandingBasic"


def _entry(
    val: float,
    end: str,
    filed: str,
    *,
    start: str | None = None,
    form: str = "10-Q",
) -> SecFactEntry:
    row: SecFactEntry = {"end": end, "val": val, "filed": filed, "form": form}
    if start is not None:
        row["start"] = start
    return row


def _with_accn(entry: SecFactEntry, accn: str) -> SecFactEntry:
    return {**entry, "accn": accn}


def _filing_arrays(rows: list[tuple[str, str, str, str]]) -> SecFilingArrays:
    return {
        "form": [r[0] for r in rows],
        "filingDate": [r[1] for r in rows],
        "acceptanceDateTime": [f"{r[1]}T20:00:00.000Z" for r in rows],
        "items": ["" for _ in rows],
        "accessionNumber": [r[2] for r in rows],
        "primaryDocument": [r[3] for r in rows],
        "isXBRL": [1 for _ in rows],
        "isInlineXBRL": [1 for _ in rows],
    }


def _index_json(*filenames: str) -> bytes:
    payload = {"directory": {"item": [{"name": name} for name in filenames]}}
    return json.dumps(payload).encode("utf-8")


def _xbrl_doc(contexts_xml: str, facts_xml: str) -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<xbrl xmlns="http://www.xbrl.org/2003/instance" '
        'xmlns:us-gaap="http://fasb.org/us-gaap/2026" '
        'xmlns:dei="http://xbrl.sec.gov/dei/2026" '
        'xmlns:iso4217="http://www.xbrl.org/2003/iso4217">'
        '<unit id="u_usd"><measure>iso4217:USD</measure></unit>'
        '<unit id="u_shares"><measure>shares</measure></unit>'
        f"{contexts_xml}"
        f"{facts_xml}"
        "</xbrl>"
    ).encode()


def _dur_ctx(ctx_id: str, cik: int, start: str, end: str) -> str:
    return (
        f'<context id="{ctx_id}">'
        f'<entity><identifier scheme="http://www.sec.gov/CIK">{cik:010d}</identifier></entity>'
        f"<period><startDate>{start}</startDate><endDate>{end}</endDate></period>"
        "</context>"
    )


def _inst_ctx(ctx_id: str, cik: int, instant: str) -> str:
    return (
        f'<context id="{ctx_id}">'
        f'<entity><identifier scheme="http://www.sec.gov/CIK">{cik:010d}</identifier></entity>'
        f"<period><instant>{instant}</instant></period>"
        "</context>"
    )


class _FakeEdgarClient:
    def __init__(
        self,
        *,
        cik: int,
        symbol: str,
        companyfacts: SecCompanyFacts,
        submissions: SecSubmissions,
        documents: dict[str, bytes],
    ) -> None:
        self._cik = cik
        self._symbol = symbol
        self._companyfacts = companyfacts
        self._submissions = submissions
        self._documents = documents
        self._window = FilerWindow(cik, (), None, None)

    def ticker_cik_map(self) -> dict[str, int]:
        return {self._symbol: self._cik}

    def resolve_cik(self, symbol: str) -> int:
        return self._cik

    def filers(self, symbol: str) -> tuple[FilerWindow, ...]:
        return (self._window,)

    def fetch_companyfacts(self, cik: int) -> SecCompanyFacts | None:
        return self._companyfacts if cik == self._cik else None

    def fetch_submissions(self, cik: int) -> SecSubmissions:
        return self._submissions

    def fetch_submissions_page(self, document_name: str) -> SecFilingArrays:
        raise KeyError(document_name)

    def fetch_raw_document(self, url: str) -> bytes:
        return self._documents[url]


class _EmptyFeed:
    def events_between(self, start: date, end: date) -> Iterable[FiledEvent]:
        return ()


def _companyfacts_from_tag_map(
    usd_tags: dict[str, list[SecFactEntry]],
    shares: list[SecFactEntry],
) -> SecCompanyFacts:
    us_gaap: dict[str, object] = {
        tag: {"units": {"USD": entries}} for tag, entries in usd_tags.items()
    }
    us_gaap[_SHARES] = {"units": {"shares": shares}}
    return cast(SecCompanyFacts, {"facts": {"us-gaap": us_gaap}})


def _ttm_fundamental_value(
    companyfacts: SecCompanyFacts,
    period_end: date,
    attr: str,
) -> float | None:
    facts = xbrl_fundamentals.fundamental_facts_from_companyfacts(companyfacts)
    holder = xbrl_fundamentals.FundamentalHolderFacts(
        window=FilerWindow(1, (), None, None),
        facts=facts,
        acceptance_by_accn={},
    )
    periods, _ = xbrl_fundamentals.fundamental_periods_between(
        [holder], "us_equity:TEST", date(2009, 1, 1), date(2027, 12, 31)
    )
    if periods is None:
        return None
    matched = [
        p
        for p in periods
        if p.period_type is FundamentalPeriodType.TTM and p.fiscal_period_end == period_end
    ]
    if not matched:
        return None
    return cast(float | None, getattr(matched[-1], attr))


def test_malformed_omitted_filing_xml_skipped_with_warning_while_valid_history_builds(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cik = 1718224
    acc_fy24 = "0001477932-25-001001"
    acc_fy25_bad = "0001477932-26-001755"
    acc_q1_26_ok = "0001477932-26-002100"

    companyfacts = _companyfacts_from_tag_map(
        {
            _REV: [
                _with_accn(
                    _entry(120e6, "2024-12-31", "2025-03-31", start="2024-01-01", form="10-K"),
                    acc_fy24,
                )
            ],
            _CFO: [
                _with_accn(
                    _entry(24e6, "2024-12-31", "2025-03-31", start="2024-01-01", form="10-K"),
                    acc_fy24,
                )
            ],
            _NI: [
                _with_accn(
                    _entry(18e6, "2024-12-31", "2025-03-31", start="2024-01-01", form="10-K"),
                    acc_fy24,
                )
            ],
            _SE: [_with_accn(_entry(100e6, "2024-12-31", "2025-03-31", form="10-K"), acc_fy24)],
        },
        shares=[
            _with_accn(
                _entry(10e6, "2024-12-31", "2025-03-31", start="2024-01-01", form="10-K"),
                acc_fy24,
            )
        ],
    )
    submissions: SecSubmissions = {
        "filings": {
            "recent": _filing_arrays(
                [
                    ("10-Q", "2026-05-15", acc_q1_26_ok, "btbd_10q.htm"),
                    ("10-K", "2026-03-30", acc_fy25_bad, "btbd_10k.htm"),
                    ("10-K", "2025-03-31", acc_fy24, "btbd_2024_10k.htm"),
                ]
            ),
            "files": [],
        }
    }
    malformed_xml = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<xbrl xmlns="http://www.xbrl.org/2003/instance">'
        b"</cyd:CybersecurityRiskBoardOfDirectorsOversightTextBlock\n"
        b"<cyd:NextTag/></xbrl>"
    )
    valid_q1_xml = _xbrl_doc(
        contexts_xml=(
            _dur_ctx("q1_26", cik, "2026-01-01", "2026-03-31")
            + _inst_ctx("bs_q1_26", cik, "2026-03-31")
        ),
        facts_xml=(
            '<us-gaap:Revenues contextRef="q1_26" unitRef="u_usd">35000000</us-gaap:Revenues>'
            '<us-gaap:StockholdersEquity contextRef="bs_q1_26" unitRef="u_usd">'
            "110000000</us-gaap:StockholdersEquity>"
        ),
    )

    base = f"https://www.sec.gov/Archives/edgar/data/{cik}"
    bad_nodash = acc_fy25_bad.replace("-", "")
    ok_nodash = acc_q1_26_ok.replace("-", "")
    client = _FakeEdgarClient(
        cik=cik,
        symbol="BTBD",
        companyfacts=companyfacts,
        submissions=submissions,
        documents={
            f"{base}/{bad_nodash}/index.json": _index_json("btbd_10k_htm.xml"),
            f"{base}/{bad_nodash}/btbd_10k_htm.xml": malformed_xml,
            f"{base}/{ok_nodash}/index.json": _index_json("btbd_10q_htm.xml"),
            f"{base}/{ok_nodash}/btbd_10q_htm.xml": valid_q1_xml,
        },
    )

    with caplog.at_level(logging.WARNING):
        recovered = fetch_omitted_filing_facts(
            client,
            cik=cik,
            companyfacts=companyfacts,
            request=OmittedFilingRequest(
                start=date(2024, 1, 1),
                end=date(2026, 12, 31),
                window=client.filers("BTBD")[0],
                tags=xbrl_new_method._FILING_TAG_SPEC,
                accepted_forms=frozenset({"10-Q", "10-K"}),
            ),
        )

    warnings = [r for r in caplog.records if r.message == "sec_xbrl_omitted_filing_xml_invalid"]
    assert len(warnings) == 1
    assert warnings[0].__dict__["cik"] == cik
    assert warnings[0].__dict__["accession_number"] == acc_fy25_bad
    assert warnings[0].__dict__["filing_date"] == "2026-03-30"
    assert warnings[0].__dict__["instance_name"] == "btbd_10k_htm.xml"
    # Subsequent valid omitted filing is still recovered after skipping the malformed one.
    assert [e["val"] for e in recovered[_REV]] == [35_000_000.0]

    # Full instrument_records succeeds over valid companyfacts history rather than aborting.
    records, _, _ = xbrl_new_method.instrument_records_with_pit_refusals(
        cast(SecXbrlClient, client),
        client.filers("BTBD"),
        "us_equity:BTBD",
        date(2024, 1, 1),
        date(2026, 12, 31),
    )
    assert records is not None
    fy24 = [r for r in records if r.fiscal_period_end == date(2024, 12, 31)]
    assert len(fy24) == 1
    assert fy24[0].roe == pytest.approx(18e6 / 100e6)
    assert fy24[0].cfo_ps == pytest.approx(24e6 / 10e6)
    assert fy24[0].sales_ps == pytest.approx(120e6 / 10e6)


def test_xbrl_new_build_failure_log_preserves_traceback(
    tmp_path: Path,
    catalog: FieldCatalogStore,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = FieldStore(
        {d.name: d for d in xbrl_field_definitions()},
        location=FieldStoreLocation(root=tmp_path),
    )
    for name in XBRL_FUNDAMENTAL_FIELD_NAMES:
        catalog.put_availability(
            FieldClientAvailability(
                field_name=name,
                instrument_id="us_equity:BTBD",
                client=CLIENT_SEC_XBRL,
                preference_rank=1,
                status=AvailabilityStatus.CACHED,
                fetch_field_id="old",
            )
        )
    client = _FakeEdgarClient(
        cik=1718224,
        symbol="BTBD",
        companyfacts=cast(SecCompanyFacts, {"facts": {"us-gaap": {}}}),
        submissions={"filings": {"recent": _filing_arrays([]), "files": []}},
        documents={},
    )

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise TypeError("unexpected payload shape")

    monkeypatch.setattr(xbrl_new_build, "_holder_facts", _boom)

    with caplog.at_level(logging.ERROR):
        run = build_new_series(cast(SecXbrlClient, client), store, catalog, _EmptyFeed())

    assert [(b.instrument_id, b.status, b.error_type) for b in run.builds] == [
        ("BTBD", XbrlBuildStatus.FAILED, "TypeError")
    ]
    failed_logs = [r for r in caplog.records if r.message == "sec_xbrl_new_series_build_failed"]
    assert len(failed_logs) == 1
    assert failed_logs[0].exc_info is not None
    assert failed_logs[0].exc_info[0] is TypeError


@pytest.mark.parametrize(
    ("fy_val", "bogus_q4_val", "q3_prior_val", "q3_curr_val"),
    (
        # TSCO / NI / AMIX / AMSC / AZZ: full-year value mis-tagged on 90d Q4 span -> year-Q4 = 0.
        pytest.param(1_096.087e6, 1_096.087e6, 868.68e6, 920.0e6, id="tsco-full-year-in-q4"),
        # AGNC: historical year figure mis-tagged on Q4 -> year - Q4 = -594M vs direct -257M.
        pytest.param(155.0e6, 749.0e6, -257.0e6, -180.0e6, id="agnc-bogus-q4"),
    ),
)
def test_bogus_year_minus_q4_complement_ignored_when_direct_matches_prior(
    fy_val: float,
    bogus_q4_val: float,
    q3_prior_val: float,
    q3_curr_val: float,
) -> None:
    ni_entries = [
        _entry(q3_prior_val, "2025-09-30", "2025-11-05", start="2025-01-01"),
        _entry(fy_val, "2025-12-31", "2026-02-19", start="2025-01-01", form="10-K"),
        _entry(bogus_q4_val, "2025-12-31", "2026-02-19", start="2025-10-01", form="10-K"),
        _entry(q3_prior_val, "2025-09-30", "2026-11-05", start="2025-01-01"),
        _entry(q3_curr_val, "2026-09-30", "2026-11-05", start="2026-01-01"),
    ]
    se_entries = [_entry(2_000.0e6, "2026-09-30", "2026-11-05")]
    shares = [_entry(100.0e6, "2026-09-30", "2026-11-05", start="2026-07-01")]
    companyfacts = _companyfacts_from_tag_map({_NI: ni_entries, _SE: se_entries}, shares)
    expected_ttm = fy_val + q3_curr_val - q3_prior_val
    expected_roe = expected_ttm / 2_000.0e6

    old_rec = xbrl_job.build_period_record(
        xbrl_job.filter_us_gaap_facts(companyfacts), "us_equity:TSCO", "2026-09-30"
    )
    new_rec = xbrl_new_method.build_period_record(
        xbrl_new_method.filter_us_gaap_facts(companyfacts), "us_equity:TSCO", "2026-09-30"
    )
    fund_ni = _ttm_fundamental_value(companyfacts, date(2026, 9, 30), "net_profit")

    assert old_rec is not None and old_rec.roe == pytest.approx(expected_roe)
    assert new_rec is not None and new_rec.roe == pytest.approx(expected_roe)
    assert fund_ni == pytest.approx(expected_ttm)


def test_reconciled_10k_quarters_still_override_matching_corrupted_10q_bgsf_and_lgnd() -> None:
    # BGSF pattern: Q1 2024 10-Q and Q1 2025 comparative agree on a 1000x-corrupted figure,
    # while the FY24 10-K reports a fully reconciled quarterly table (-16466+2604+2640+999=-10223).
    ni_entries = [
        _entry(-16_466_000e3, "2024-03-31", "2024-05-08", start="2024-01-01"),
        _entry(-13_862_000e3, "2024-06-30", "2024-08-07", start="2024-01-01"),
        _entry(-10_223e3, "2024-12-31", "2025-03-10", start="2024-01-01", form="10-K"),
        _entry(-16_466e3, "2024-03-31", "2025-03-10", start="2024-01-01", form="10-K"),
        _entry(2_604e3, "2024-06-30", "2025-03-10", start="2024-04-01", form="10-K"),
        _entry(2_640e3, "2024-09-30", "2025-03-10", start="2024-07-01", form="10-K"),
        _entry(999e3, "2024-12-31", "2025-03-10", start="2024-10-01", form="10-K"),
        # Q1 2025 comparative matches corrupted Q1 2024 10-Q
        _entry(-16_466_000e3, "2024-03-31", "2025-05-08", start="2024-01-01"),
        _entry(-1_000e3, "2025-03-31", "2025-05-08", start="2025-01-01"),
        # Q2 2025 comparative matches corrupted Q2 2024 10-Q
        _entry(-13_862_000e3, "2024-06-30", "2025-08-07", start="2024-01-01"),
        _entry(-2_000e3, "2025-06-30", "2025-08-07", start="2025-01-01"),
    ]
    se_entries = [
        _entry(50_000e3, "2025-03-31", "2025-05-08"),
        _entry(50_000e3, "2025-06-30", "2025-08-07"),
    ]
    shares = [
        _entry(10e6, "2025-03-31", "2025-05-08", start="2025-01-01"),
        _entry(10e6, "2025-06-30", "2025-08-07", start="2025-04-01"),
    ]
    companyfacts = _companyfacts_from_tag_map({_NI: ni_entries, _SE: se_entries}, shares)
    new_facts = xbrl_new_method.filter_us_gaap_facts(companyfacts)

    for period_end in ("2025-03-31", "2025-06-30"):
        rec = xbrl_new_method.build_period_record(new_facts, "us_equity:BGSF", period_end)
        assert rec is None or rec.roe is None
        assert (
            _ttm_fundamental_value(companyfacts, date.fromisoformat(period_end), "net_profit")
            is None
        )


def test_misdated_standalone_q2_with_ytd_start_in_10k_is_rejected_nvda_and_cenx() -> None:
    # NVDA pattern: FY18 10-K has Q1..Q4 reconciling to $9,714M, plus a mis-dated Q2 ($2,230M)
    # tagged with 6M YTD start. Reconciled prefix_sums (Q1+Q2 = $4,167M) wins once direct fails.
    nvda_rev = [
        _entry(4_167e6, "2017-07-30", "2017-08-23", start="2017-01-30"),
        _entry(9_714e6, "2018-01-28", "2018-02-28", start="2017-01-30", form="10-K"),
        _entry(1_937e6, "2017-04-30", "2018-02-28", start="2017-01-30", form="10-K"),
        _entry(2_230e6, "2017-07-30", "2018-02-28", start="2017-05-01", form="10-K"),
        _entry(2_230e6, "2017-07-30", "2018-02-28", start="2017-01-30", form="10-K"),
        _entry(2_636e6, "2017-10-29", "2018-02-28", start="2017-07-31", form="10-K"),
        _entry(2_911e6, "2018-01-28", "2018-02-28", start="2017-10-30", form="10-K"),
        _entry(4_167e6, "2017-07-30", "2018-08-16", start="2017-01-30"),
        _entry(6_330e6, "2018-07-29", "2018-08-16", start="2018-01-29"),
    ]
    shares = [_entry(600e6, "2018-07-29", "2018-08-16", start="2018-04-30")]
    nvda_cf = _companyfacts_from_tag_map({_REV: nvda_rev}, shares)
    expected_nvda = 9_714e6 + 6_330e6 - 4_167e6

    nvda_rec = xbrl_new_method.build_period_record(
        xbrl_new_method.filter_us_gaap_facts(nvda_cf), "us_equity:NVDA", "2018-07-29"
    )
    assert nvda_rec is not None and nvda_rec.sales_ps == pytest.approx(expected_nvda / 600e6)
    assert _ttm_fundamental_value(nvda_cf, date(2018, 7, 29), "revenue") == pytest.approx(
        expected_nvda
    )

    # CENX pattern: mis-dated Q2 has YTD start and NO standalone Q2 starting Apr 1 -> prefix_sums
    # is empty, so rejected 10-K direct must fall back to matching Q2 10-Q (direct_10q == prior).
    cenx_rev = [
        _entry(550e6, "2019-06-30", "2019-08-06", start="2019-01-01"),
        _entry(1_100e6, "2019-12-31", "2020-02-25", start="2019-01-01", form="10-K"),
        _entry(300e6, "2019-03-31", "2020-02-25", start="2019-01-01", form="10-K"),
        _entry(250e6, "2019-06-30", "2020-02-25", start="2019-01-01", form="10-K"),
        _entry(280e6, "2019-09-30", "2020-02-25", start="2019-07-01", form="10-K"),
        _entry(270e6, "2019-12-31", "2020-02-25", start="2019-10-01", form="10-K"),
        _entry(550e6, "2019-06-30", "2020-08-06", start="2019-01-01"),
        _entry(480e6, "2020-06-30", "2020-08-06", start="2020-01-01"),
    ]
    cenx_shares = [_entry(100e6, "2020-06-30", "2020-08-06", start="2020-04-01")]
    cenx_cf = _companyfacts_from_tag_map({_REV: cenx_rev}, cenx_shares)
    expected_cenx = 1_100e6 + 480e6 - 550e6

    cenx_rec = xbrl_new_method.build_period_record(
        xbrl_new_method.filter_us_gaap_facts(cenx_cf), "us_equity:CENX", "2020-06-30"
    )
    assert cenx_rec is not None and cenx_rec.sales_ps == pytest.approx(expected_cenx / 100e6)
    assert _ttm_fundamental_value(cenx_cf, date(2020, 6, 30), "revenue") == pytest.approx(
        expected_cenx
    )


def test_swapped_year_non_reconciling_10k_table_rejected_halo_and_lctx() -> None:
    # HALO pattern: FY16 10-K swapped 2015/2016 quarterly footnote columns so sum(Qs) = $135.057M
    # != FY16 $146.691M. Both Q1 (direct) and Q2 (prefix_sums) fall back to direct_10q == prior.
    rev_entries = [
        _entry(35.0e6, "2016-03-31", "2016-05-09", start="2016-01-01"),
        _entry(72.0e6, "2016-06-30", "2016-08-09", start="2016-01-01"),
        _entry(146.691e6, "2016-12-31", "2017-02-28", start="2016-01-01", form="10-K"),
        _entry(30.0e6, "2016-03-31", "2017-02-28", start="2016-01-01", form="10-K"),
        _entry(33.0e6, "2016-06-30", "2017-02-28", start="2016-04-01", form="10-K"),
        _entry(35.057e6, "2016-09-30", "2017-02-28", start="2016-07-01", form="10-K"),
        _entry(37.0e6, "2016-12-31", "2017-02-28", start="2016-10-01", form="10-K"),
        _entry(35.0e6, "2016-03-31", "2017-05-09", start="2016-01-01"),
        _entry(40.0e6, "2017-03-31", "2017-05-09", start="2017-01-01"),
        _entry(72.0e6, "2016-06-30", "2017-08-09", start="2016-01-01"),
        _entry(82.0e6, "2017-06-30", "2017-08-09", start="2017-01-01"),
    ]
    shares = [
        _entry(100e6, "2017-03-31", "2017-05-09", start="2017-01-01"),
        _entry(100e6, "2017-06-30", "2017-08-09", start="2017-04-01"),
    ]
    companyfacts = _companyfacts_from_tag_map({_REV: rev_entries}, shares)
    new_facts = xbrl_new_method.filter_us_gaap_facts(companyfacts)

    q1_expected = 146.691e6 + 40.0e6 - 35.0e6
    q2_expected = 146.691e6 + 82.0e6 - 72.0e6
    q1_rec = xbrl_new_method.build_period_record(new_facts, "us_equity:HALO", "2017-03-31")
    q2_rec = xbrl_new_method.build_period_record(new_facts, "us_equity:HALO", "2017-06-30")
    assert q1_rec is not None and q1_rec.sales_ps == pytest.approx(q1_expected / 100e6)
    assert q2_rec is not None and q2_rec.sales_ps == pytest.approx(q2_expected / 100e6)
    assert _ttm_fundamental_value(companyfacts, date(2017, 3, 31), "revenue") == pytest.approx(
        q1_expected
    )
    assert _ttm_fundamental_value(companyfacts, date(2017, 6, 30), "revenue") == pytest.approx(
        q2_expected
    )


def test_1000x_scaled_10k_direct_rejected_while_1000x_corrupted_10q_stays_refused() -> None:
    # PTN pattern (with rem_sums): 10-K footnote quarters are in thousands while FY is in dollars.
    ptn_rev = [
        _entry(6_000_000.0, "2017-09-30", "2017-11-09", start="2017-07-01"),
        _entry(24_702_714.0, "2018-06-30", "2018-09-10", start="2017-07-01", form="10-K"),
        _entry(6_000.0, "2017-09-30", "2018-09-10", start="2017-07-01", form="10-K"),
        _entry(6_100.0, "2017-12-31", "2018-09-10", start="2017-10-01", form="10-K"),
        _entry(6_200.0, "2018-03-31", "2018-09-10", start="2018-01-01", form="10-K"),
        _entry(6_402.0, "2018-06-30", "2018-09-10", start="2018-04-01", form="10-K"),
        _entry(6_000_000.0, "2017-09-30", "2018-11-09", start="2017-07-01"),
        _entry(7_000_000.0, "2018-09-30", "2018-11-09", start="2018-07-01"),
    ]
    ptn_shares = [_entry(1_000_000.0, "2018-09-30", "2018-11-09", start="2018-07-01")]
    ptn_cf = _companyfacts_from_tag_map({_REV: ptn_rev}, ptn_shares)
    expected_ptn = 24_702_714.0 + 7_000_000.0 - 6_000_000.0

    ptn_rec = xbrl_new_method.build_period_record(
        xbrl_new_method.filter_us_gaap_facts(ptn_cf), "us_equity:PTN", "2018-09-30"
    )
    assert ptn_rec is not None and ptn_rec.sales_ps == pytest.approx(expected_ptn / 1_000_000.0)
    assert _ttm_fundamental_value(ptn_cf, date(2018, 9, 30), "revenue") == pytest.approx(
        expected_ptn
    )

    # DJCO pattern (rem_sums empty): lone 10-K Q1 entry is 1000x too small (-640 vs -640,000)
    # while direct_10q == prior == -640,000 sits on FY's scale (-2,500,000).
    djco_ni = [
        _entry(-640_000.0, "2013-12-31", "2014-02-13", start="2013-10-01"),
        _entry(-2_500_000.0, "2014-09-30", "2014-12-15", start="2013-10-01", form="10-K"),
        _entry(-640.0, "2013-12-31", "2014-12-15", start="2013-10-01", form="10-K"),
        _entry(-640_000.0, "2013-12-31", "2015-02-13", start="2013-10-01"),
        _entry(-500_000.0, "2014-12-31", "2015-02-13", start="2014-10-01"),
    ]
    djco_se = [_entry(50_000_000.0, "2014-12-31", "2015-02-13")]
    djco_shares = [_entry(1_000_000.0, "2014-12-31", "2015-02-13", start="2014-10-01")]
    djco_cf = _companyfacts_from_tag_map({_NI: djco_ni, _SE: djco_se}, djco_shares)
    expected_djco = -2_500_000.0 + (-500_000.0) - (-640_000.0)

    djco_rec = xbrl_new_method.build_period_record(
        xbrl_new_method.filter_us_gaap_facts(djco_cf), "us_equity:DJCO", "2014-12-31"
    )
    assert djco_rec is not None and djco_rec.roe == pytest.approx(expected_djco / 50_000_000.0)
    assert _ttm_fundamental_value(djco_cf, date(2014, 12, 31), "net_profit") == pytest.approx(
        expected_djco
    )

    # Negative control (rem_sums empty): when the 10-Q is 1000x corrupted (100M vs FY 400k) and
    # the lone 10-K direct Q1 (100k) is on FY's scale, the 10-K direct stays authoritative.
    bad_10q_ni = [
        _entry(100_000_000.0, "2024-03-31", "2024-05-08", start="2024-01-01"),
        _entry(400_000.0, "2024-12-31", "2025-03-01", start="2024-01-01", form="10-K"),
        _entry(100_000.0, "2024-03-31", "2025-03-01", start="2024-01-01", form="10-K"),
        _entry(100_000_000.0, "2024-03-31", "2025-05-08", start="2024-01-01"),
        _entry(120_000.0, "2025-03-31", "2025-05-08", start="2025-01-01"),
    ]
    bad_10q_se = [_entry(2_000_000.0, "2025-03-31", "2025-05-08")]
    bad_10q_shares = [_entry(1_000_000.0, "2025-03-31", "2025-05-08", start="2025-01-01")]
    bad_10q_cf = _companyfacts_from_tag_map({_NI: bad_10q_ni, _SE: bad_10q_se}, bad_10q_shares)

    bad_10q_rec = xbrl_new_method.build_period_record(
        xbrl_new_method.filter_us_gaap_facts(bad_10q_cf), "us_equity:BADQ", "2025-03-31"
    )
    assert bad_10q_rec is None or bad_10q_rec.roe is None
    assert _ttm_fundamental_value(bad_10q_cf, date(2025, 3, 31), "net_profit") is None


def test_qmco_post_10k_restatement_without_prior_10q_stays_refused() -> None:
    # QMCO pattern: FY24 10-K reported 9M CFO -$19.533M with no prior Q3 FY24 10-Q;
    # Q3 FY25 restated 9M CFO to -$20.727M (+11.8% of FY -$10.156M) -> must remain refused.
    cfo_entries = [
        _entry(-10.156e6, "2024-03-31", "2024-06-28", start="2023-04-01", form="10-K"),
        _entry(-19.533e6, "2023-12-31", "2024-06-28", start="2023-04-01", form="10-K"),
        _entry(-20.727e6, "2023-12-31", "2025-02-12", start="2023-04-01"),
        _entry(-15.000e6, "2024-12-31", "2025-02-12", start="2024-04-01"),
    ]
    shares = [_entry(5.0e6, "2024-12-31", "2025-02-12", start="2024-10-01")]
    companyfacts = _companyfacts_from_tag_map({_CFO: cfo_entries}, shares)

    rec = xbrl_new_method.build_period_record(
        xbrl_new_method.filter_us_gaap_facts(companyfacts), "us_equity:QMCO", "2024-12-31"
    )
    assert rec is None or rec.cfo_ps is None
    assert _ttm_fundamental_value(companyfacts, date(2024, 12, 31), "operating_cash_flow") is None


def test_xbrl_new_version_bump_marks_v1_company_state_due() -> None:
    for field_name in (XBRL_ROE, XBRL_CFO_PS, XBRL_SALES_PS):
        assert XBRL_NEW_FETCH_FIELD_ID[field_name].endswith(":v2")
    assert XBRL_FUNDAMENTALS_METHOD_ID == "sec_fundamentals:v3"

    v1_fetch_ids = "".join(val.removesuffix(":v2") for val in XBRL_NEW_FETCH_FIELD_ID.values())
    v1_method = f"{v1_fetch_ids}|sec_fundamentals:v1"
    assert xbrl_new_build._BUILD_METHOD != v1_method

    v1_state = CompanyState(
        instrument_id="us_equity:TSCO",
        status=XbrlBuildStatus.BUILT,
        newest_filing=date(2026, 11, 5),
        reasons={},
        method=v1_method,
    )
    v2_state = CompanyState(
        instrument_id="us_equity:TSCO",
        status=XbrlBuildStatus.BUILT,
        newest_filing=date(2026, 11, 5),
        reasons={},
    )
    assert xbrl_new_build._is_due(v1_state, None) is True
    assert xbrl_new_build._is_due(v2_state, None) is False
