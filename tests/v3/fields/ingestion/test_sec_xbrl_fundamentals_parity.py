"""Tests for SEC XBRL fundamentals parity: cover shares, dual-class shares/EPS,
segmented finance-arm debt, non-operating revenue guards, and fail-closed cross-period checks."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from rivus.adapters.sec.constant import XBRL_FUNDAMENTALS_METHOD_ID
from rivus.adapters.sec.symbol_ledger import FilerWindow
from rivus.adapters.sec.types import SecCompanyFacts, SecFactEntry, SecFilingArrays, SecSubmissions
from rivus.adapters.sec.xbrl_filing_cal import (
    FilingEnrichmentRequest,
    enrich_fundamental_raw_facts,
    extract_operating_revenues_adjustment,
    extract_segmented_balance_sheet_debt,
)
from rivus.adapters.sec.xbrl_filing_shares import (
    CachedFilingDocumentsClient,
    FilingDescriptor,
    extract_class_of_stock_filing_facts,
    target_share_class_from_instrument,
)
from rivus.adapters.sec.xbrl_fundamentals import (
    build_company_fundamentals,
    extract_cover_shares,
    extract_fundamental_periods,
    filter_fundamental_facts,
    finalize_fundamental_facts,
)
from rivus.adapters.sec.xbrl_new_build import _filer_facts_combined
from rivus.core.market_data.fields.ingestion.sec.fundamentals_store import (
    SecFundamentalsStore,
    select_cover_shares,
)
from rivus.core.market_data.fields.ingestion.sec.types import (
    FundamentalPeriodType,
    SecCompanyMetadata,
    SecCoverShareObservation,
    SecFundamentalPeriod,
    SecFundamentalsBundle,
    SecSplitEvent,
)
from rivus.core.market_data.fundamentals.company_analysis import (
    CheckState,
    CompanyAnalysisInput,
    DailyClosePoint,
    build_company_analysis,
)

_NS_DECL = (
    'xmlns:xbrli="http://www.xbrl.org/2003/instance" '
    'xmlns:xbrldi="http://xbrl.org/2006/xbrldi" '
    'xmlns:us-gaap="http://fasb.org/us-gaap/2026" '
    'xmlns:dei="http://xbrl.sec.gov/dei/2026" '
    'xmlns:srt="http://fasb.org/srt/2026" '
    'xmlns:iso4217="http://www.xbrl.org/2003/iso4217" '
    'xmlns:brka="http://berkshirehathaway.com/20260930" '
    'xmlns:cat="http://caterpillar.com/20260930" '
    'xmlns:f="http://ford.com/20260930" '
    'xmlns:gm="http://gm.com/20260930" '
    'xmlns:cvx="http://chevron.com/20260930" '
    'xmlns:goog="http://abc.xyz/20260930"'
)


def _utc(year: int, month: int, day: int, hour: int = 21) -> datetime:
    return datetime(year, month, day, hour, 0, tzinfo=timezone.utc)


def _inst(end: str, val: float, filed: str, *, form: str = "10-Q", accn: str = "") -> SecFactEntry:
    entry: SecFactEntry = {"end": end, "val": val, "filed": filed, "form": form}
    if accn:
        entry["accn"] = accn
    return entry


def _dur(
    period: tuple[str, str],
    val: float,
    filed: str,
    *,
    form: str = "10-Q",
    accn: str = "",
) -> SecFactEntry:
    start, end = period
    entry: SecFactEntry = {"start": start, "end": end, "val": val, "filed": filed, "form": form}
    if accn:
        entry["accn"] = accn
    return entry


def _companyfacts(
    us_gaap: dict[str, tuple[str, list[SecFactEntry]]],
    cover_shares: list[SecFactEntry] | None = None,
) -> SecCompanyFacts:
    body: SecCompanyFacts = {
        "facts": {
            "us-gaap": {tag: {"units": {unit: entries}} for tag, (unit, entries) in us_gaap.items()}
        }
    }
    if cover_shares is not None:
        body["facts"]["dei"] = {
            "EntityCommonStockSharesOutstanding": {"units": {"shares": cover_shares}}
        }
    return body


def _cal_xml(links: list[tuple[str, list[tuple[str, str, str]]]]) -> bytes:
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<link:linkbase xmlns:link="http://www.xbrl.org/2003/linkbase" '
        'xmlns:xlink="http://www.w3.org/1999/xlink">',
    ]
    for role, arcs in links:
        parts.append(f'<link:calculationLink xlink:type="extended" xlink:role="http://ex/{role}">')
        concepts = sorted({c for parent, child, _ in arcs for c in (parent, child)})
        for idx, concept in enumerate(concepts):
            parts.append(
                f'<link:loc xlink:type="locator" xlink:href="schema.xsd#{concept}" '
                f'xlink:label="loc_{idx}"/>'
            )
        label_of = {concept: f"loc_{idx}" for idx, concept in enumerate(concepts)}
        for parent, child, weight in arcs:
            parts.append(
                f'<link:calculationArc xlink:type="arc" '
                f'xlink:from="{label_of[parent]}" xlink:to="{label_of[child]}" weight="{weight}"/>'
            )
        parts.append("</link:calculationLink>")
    parts.append("</link:linkbase>")
    return "\n".join(parts).encode("utf-8")


# ---------------------------------------------------------------------------
# 1. Fail-closed cross-period debt in company_analysis
# ---------------------------------------------------------------------------


def test_company_analysis_refuses_stale_prior_year_debt_in_health_and_roce() -> None:
    fy25 = SecFundamentalPeriod(
        instrument_id="CAT",
        period_type=FundamentalPeriodType.TTM,
        form="10-K",
        fiscal_period_end=date(2025, 12, 31),
        filing_date=date(2026, 2, 13),
        accepted_at=_utc(2026, 2, 13),
        revenue=64_800e6,
        operating_profit=12_900e6,
        net_profit=10_790e6,
        diluted_eps=22.05,
        diluted_shares=489e6,
        operating_cash_flow=12_000e6,
        capital_spending=2_000e6,
        current_assets=45_000e6,
        total_assets=88_000e6,
        current_liabilities=31_000e6,
        total_liabilities=68_000e6,
        short_term_debt=5_514e6,
        long_term_debt=30_696e6,
        cash_and_short_term_investments=6_900e6,
        equity=20_000e6,
    )
    q3_26_missing_debt = SecFundamentalPeriod(
        instrument_id="CAT",
        period_type=FundamentalPeriodType.TTM,
        form="10-Q",
        fiscal_period_end=date(2026, 9, 30),
        filing_date=date(2026, 11, 4),
        accepted_at=_utc(2026, 11, 4),
        revenue=77_770e6,
        operating_profit=14_500e6,
        net_profit=11_830e6,
        diluted_eps=25.48,
        diluted_shares=464e6,
        operating_cash_flow=14_200e6,
        capital_spending=2_930e6,
        current_assets=47_000e6,
        total_assets=92_000e6,
        current_liabilities=33_000e6,
        total_liabilities=70_600e6,
        short_term_debt=None,
        long_term_debt=None,
        cash_and_short_term_investments=7_930e6,
        equity=21_400e6,
    )
    report = build_company_analysis(
        CompanyAnalysisInput(
            ticker="CAT",
            company_name="Caterpillar Inc.",
            bundle=SecFundamentalsBundle(
                periods=(fy25, q3_26_missing_debt),
                company_metadata=SecCompanyMetadata(sic="3531"),
            ),
            daily_closes=(DailyClosePoint(day=date(2026, 12, 31), close=567.74),),
            as_of=_utc(2026, 12, 31),
        )
    )
    checks_by_key = {chk.key: chk for area in report.areas for chk in area.checks}
    assert checks_by_key["net_debt_to_equity_under_40"].state is CheckState.MISSING
    assert checks_by_key["debt_to_equity_lower_5y"].state is CheckState.MISSING
    assert checks_by_key["cfo_above_20pct_debt"].state is CheckState.MISSING
    assert checks_by_key["roce_above_15"].state is CheckState.MISSING

    # Control: when Q3 2026 debt is populated, all debt-based checks compute cleanly.
    q3_26_with_debt = SecFundamentalPeriod(
        instrument_id="CAT",
        period_type=FundamentalPeriodType.TTM,
        form="10-Q",
        fiscal_period_end=date(2026, 9, 30),
        filing_date=date(2026, 11, 4),
        accepted_at=_utc(2026, 11, 4),
        revenue=77_770e6,
        operating_profit=14_500e6,
        net_profit=11_830e6,
        diluted_eps=25.48,
        diluted_shares=464e6,
        operating_cash_flow=14_200e6,
        capital_spending=2_930e6,
        current_assets=47_000e6,
        total_assets=92_000e6,
        current_liabilities=33_000e6,
        total_liabilities=70_600e6,
        short_term_debt=13_035e6,
        long_term_debt=32_166e6,
        cash_and_short_term_investments=7_930e6,
        equity=21_400e6,
    )
    complete = build_company_analysis(
        CompanyAnalysisInput(
            ticker="CAT",
            company_name="Caterpillar Inc.",
            bundle=SecFundamentalsBundle(
                periods=(fy25, q3_26_with_debt),
                company_metadata=SecCompanyMetadata(sic="3531"),
            ),
            daily_closes=(DailyClosePoint(day=date(2026, 12, 31), close=567.74),),
            as_of=_utc(2026, 12, 31),
        )
    )
    complete_checks = {chk.key: chk for area in complete.areas for chk in area.checks}
    assert complete_checks["net_debt_to_equity_under_40"].value == pytest.approx(
        (45_201e6 - 7_930e6) / 21_400e6, rel=1e-6
    )
    assert complete_checks["cfo_above_20pct_debt"].value == pytest.approx(
        14_200e6 / 45_201e6, rel=1e-6
    )
    assert complete_checks["roce_above_15"].value == pytest.approx(
        11_830e6 / (45_201e6 + 21_400e6), rel=1e-6
    )


# ---------------------------------------------------------------------------
# 2. Cover-page shares persistence on SecFundamentalsBundle + PIT/split reads
# ---------------------------------------------------------------------------


def test_cover_shares_persist_roundtrip_and_pit_split_adjust(tmp_path: Path) -> None:
    store = SecFundamentalsStore(tmp_path / "sec_fundamentals")
    period = SecFundamentalPeriod(
        instrument_id="LLY",
        period_type=FundamentalPeriodType.TTM,
        form="10-Q",
        fiscal_period_end=date(2026, 9, 30),
        filing_date=date(2026, 10, 29),
        accepted_at=_utc(2026, 10, 29),
        revenue=86_460e6,
        net_profit=27_580e6,
        diluted_eps=30.81,
        diluted_shares=893.4e6,
        equity=18_000e6,
    )
    pre_split = SecCoverShareObservation(
        as_of_date=date(2025, 10, 24),
        filing_date=date(2025, 10, 30),
        accepted_at=_utc(2025, 10, 30),
        shares=470_000_000.0,
    )
    post_split = SecCoverShareObservation(
        as_of_date=date(2026, 10, 26),
        filing_date=date(2026, 10, 29),
        accepted_at=_utc(2026, 10, 29),
        shares=940_745_031.0,
    )
    split = SecSplitEvent(
        split_accepted_at=_utc(2026, 5, 1),
        split_filing_date=date(2026, 5, 1),
        ratio=2.0,
    )
    store.write(
        "LLY",
        [period],
        [split],
        metadata=SecCompanyMetadata(sic="2834"),
        cover_shares=[pre_split, post_split],
    )

    bundle = store.read_bundle("LLY")
    assert bundle.cover_shares == (pre_split, post_split)

    # Pre-split cutoff sees only pre_split unadjusted.
    before = select_cover_shares(bundle, as_of=_utc(2026, 3, 1), split_adjusted=True)
    assert len(before) == 1
    assert before[0].shares == pytest.approx(470_000_000.0)

    # Post-split cutoff adjusts pre_split by 2x and leaves post_split as-filed.
    after = select_cover_shares(bundle, as_of=_utc(2026, 12, 31), split_adjusted=True)
    assert [obs.shares for obs in after] == pytest.approx([940_000_000.0, 940_745_031.0])

    # build_company_analysis uses bundle.cover_shares when inp.shares_on_cover is omitted.
    report = build_company_analysis(
        CompanyAnalysisInput(
            ticker="LLY",
            company_name="Eli Lilly",
            bundle=bundle,
            daily_closes=(DailyClosePoint(day=date(2026, 12, 31), close=1326.73),),
            as_of=_utc(2026, 12, 31),
        )
    )
    assert report.market_cap_share_basis == "cover_page_shares"
    assert report.market_cap == pytest.approx(1326.73 * 940_745_031.0, rel=1e-9)

    # Backwards compatibility: bundle written without cover_shares decodes to ().
    store.write("LEGACY", [period], metadata=SecCompanyMetadata(sic="2834"))
    assert store.read_bundle("LEGACY").cover_shares == ()


def test_extract_cover_shares_reads_dei_tag_pit() -> None:
    facts = filter_fundamental_facts(
        _companyfacts(
            {
                "Revenues": ("USD", [_dur(("2026-07-01", "2026-09-30"), 10e9, "2026-10-29")]),
            },
            cover_shares=[
                _inst("2026-10-26", 940_745_031.0, "2026-10-29", accn="0000059478-26-000108"),
                _inst("2026-11-05", 999.0, "2026-10-29", accn="0000059478-26-000108"),
            ],
        )
    )
    covers = extract_cover_shares(facts, {"0000059478-26-000108": _utc(2026, 10, 29, 14)})
    assert len(covers) == 1
    assert covers[0].as_of_date == date(2026, 10, 26)
    assert covers[0].filing_date == date(2026, 10, 29)
    assert covers[0].accepted_at == _utc(2026, 10, 29, 14)
    assert covers[0].shares == pytest.approx(940_745_031.0)


# ---------------------------------------------------------------------------
# 3. Dual-class StatementClassOfStockAxis extraction (BRK.B & equal-rights)
# ---------------------------------------------------------------------------


def _brk_q3_instance_xml() -> bytes:
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f"<xbrli:xbrl {_NS_DECL}>"
        '<xbrli:unit id="u_shares"><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unit>'
        '<xbrli:unit id="u_usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:unit id="u_eps"><xbrli:divide>'
        "<xbrli:unitNumerator><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unitNumerator>"
        "<xbrli:unitDenominator><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unitDenominator>"
        "</xbrli:divide></xbrli:unit>"
        '<xbrli:context id="c_cov_a"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0001067983</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementClassOfStockAxis">'
        "us-gaap:CommonClassAMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-10-28</xbrli:instant></xbrli:period>"
        "</xbrli:context>"
        '<xbrli:context id="c_cov_b"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0001067983</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementClassOfStockAxis">'
        "us-gaap:CommonClassBMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-10-28</xbrli:instant></xbrli:period>"
        "</xbrli:context>"
        '<xbrli:context id="c_q3_undim"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0001067983</xbrli:identifier>'
        "</xbrli:entity><xbrli:period>"
        "<xbrli:startDate>2026-07-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate>"
        "</xbrli:period></xbrli:context>"
        '<xbrli:context id="c_q3_eq_a"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0001067983</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementClassOfStockAxis">'
        "brka:EquivalentClassAMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period>"
        "<xbrli:startDate>2026-07-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate>"
        "</xbrli:period></xbrli:context>"
        '<xbrli:context id="c_q3_eq_b"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0001067983</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementClassOfStockAxis">'
        "brka:EquivalentClassBMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period>"
        "<xbrli:startDate>2026-07-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate>"
        "</xbrli:period></xbrli:context>"
        '<dei:EntityCommonStockSharesOutstanding contextRef="c_cov_a" unitRef="u_shares">'
        "480476</dei:EntityCommonStockSharesOutstanding>"
        '<dei:EntityCommonStockSharesOutstanding contextRef="c_cov_b" unitRef="u_shares">'
        "1403805594</dei:EntityCommonStockSharesOutstanding>"
        '<us-gaap:NetIncomeLoss contextRef="c_q3_undim" unitRef="u_usd">'
        "22112000000</us-gaap:NetIncomeLoss>"
        '<us-gaap:WeightedAverageNumberOfSharesOutstandingBasic contextRef="c_q3_eq_a" '
        'unitRef="u_shares">1426372</us-gaap:WeightedAverageNumberOfSharesOutstandingBasic>'
        '<us-gaap:WeightedAverageNumberOfSharesOutstandingBasic contextRef="c_q3_eq_b" '
        'unitRef="u_shares">2139557257</us-gaap:WeightedAverageNumberOfSharesOutstandingBasic>'
        '<us-gaap:EarningsPerShareBasic contextRef="c_q3_eq_a" unitRef="u_eps">'
        "15502</us-gaap:EarningsPerShareBasic>"
        '<us-gaap:EarningsPerShareBasic contextRef="c_q3_eq_b" unitRef="u_eps">'
        "10.33</us-gaap:EarningsPerShareBasic>"
        "</xbrli:xbrl>"
    ).encode("utf-8")


def test_class_of_stock_extracts_unequal_dual_class_brk_b_and_brk_a() -> None:
    assert target_share_class_from_instrument("us_equity:BRK-B") == "B"
    assert target_share_class_from_instrument("BRK.A") == "A"
    assert target_share_class_from_instrument("us_equity:GOOGL") is None

    filing = FilingDescriptor(
        cik=1067983,
        form="10-Q",
        filing_date="2026-11-09",
        accession_number="0001193125-26-452412",
    )
    xml = _brk_q3_instance_xml()

    brk_b = extract_class_of_stock_filing_facts(xml, filing=filing, instrument_id="us_equity:BRK-B")
    assert brk_b["EntityCommonStockSharesOutstanding"][0]["val"] == pytest.approx(2_124_519_594.0)
    assert brk_b["EntityCommonStockSharesOutstanding"][0]["end"] == "2026-10-28"
    assert brk_b["WeightedAverageNumberOfSharesOutstandingBasic"][0]["val"] == pytest.approx(
        2_139_557_257.0
    )
    assert brk_b["EarningsPerShareBasic"][0]["val"] == pytest.approx(10.33)

    # Zero-dilution Basic EPS promotes cleanly into diluted_eps and diluted_shares.
    raw = {
        **brk_b,
        "NetIncomeLoss": [
            _dur(("2026-07-01", "2026-09-30"), 22_112e6, "2026-11-09", accn=filing.accession_number)
        ],
        "Revenues": [
            _dur(("2026-07-01", "2026-09-30"), 95_000e6, "2026-11-09", accn=filing.accession_number)
        ],
    }
    finalized = finalize_fundamental_facts(raw)
    periods, _ = extract_fundamental_periods(
        finalized, "us_equity:BRK-B", date(2026, 1, 1), date(2026, 12, 31)
    )
    q3 = [p for p in periods if p.period_type is FundamentalPeriodType.QUARTERLY][0]
    assert q3.diluted_eps == pytest.approx(10.33)
    assert q3.diluted_shares == pytest.approx(2_139_557_257.0)

    # Class A instrument resolves onto Class A basis (1/1500 of Class B).
    brk_a = extract_class_of_stock_filing_facts(xml, filing=filing, instrument_id="us_equity:BRK-A")
    assert brk_a["EntityCommonStockSharesOutstanding"][0]["val"] == pytest.approx(
        480_476.0 + 1_403_805_594.0 / 1500.0, rel=1e-6
    )
    assert brk_a["EarningsPerShareBasic"][0]["val"] == pytest.approx(15502.0)


def test_class_of_stock_equal_economic_rights_sums_cover_and_rejects_voting_shell() -> None:
    filing = FilingDescriptor(
        cik=1652044, form="10-Q", filing_date="2026-10-29", accession_number="acc-goog"
    )
    xml_ok = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL}>'
        '<xbrli:unit id="s"><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="ca"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0001652044</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementClassOfStockAxis">'
        "us-gaap:CommonClassAMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-10-22</xbrli:instant></xbrli:period></xbrli:context>"
        '<xbrli:context id="cb"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0001652044</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementClassOfStockAxis">'
        "us-gaap:CommonClassBMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-10-22</xbrli:instant></xbrli:period></xbrli:context>"
        '<xbrli:context id="cc"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0001652044</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementClassOfStockAxis">'
        "goog:CapitalClassCMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-10-22</xbrli:instant></xbrli:period></xbrli:context>"
        '<xbrli:context id="q"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0001652044</xbrli:identifier>'
        "</xbrli:entity><xbrli:period>"
        "<xbrli:startDate>2026-07-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate>"
        "</xbrli:period></xbrli:context>"
        '<us-gaap:WeightedAverageNumberOfSharesOutstandingBasic contextRef="q" unitRef="s">'
        "12200000000</us-gaap:WeightedAverageNumberOfSharesOutstandingBasic>"
        '<dei:EntityCommonStockSharesOutstanding contextRef="ca" unitRef="s">'
        "5800000000</dei:EntityCommonStockSharesOutstanding>"
        '<dei:EntityCommonStockSharesOutstanding contextRef="cb" unitRef="s">'
        "860000000</dei:EntityCommonStockSharesOutstanding>"
        '<dei:EntityCommonStockSharesOutstanding contextRef="cc" unitRef="s">'
        "5500000000</dei:EntityCommonStockSharesOutstanding>"
        "</xbrli:xbrl>"
    ).encode("utf-8")
    out = extract_class_of_stock_filing_facts(
        xml_ok, filing=filing, instrument_id="us_equity:GOOGL"
    )
    assert out["EntityCommonStockSharesOutstanding"][0]["val"] == pytest.approx(12_160_000_000.0)

    # Non-economic voting shell inflating cover sum > 1.25x basic shares fails closed.
    xml_inflated = xml_ok.replace(b"5500000000", b"15000000000")
    out_bad = extract_class_of_stock_filing_facts(
        xml_inflated, filing=filing, instrument_id="us_equity:RKT"
    )
    assert out_bad["EntityCommonStockSharesOutstanding"] == []


def _class_xml(
    cik: int,
    period: tuple[str, str, str],
    ni: float,
    classes: list[tuple[str, int, int, float, int | None]],
) -> bytes:
    """Build a StatementClassOfStockAxis XBRL instance for ``(member, cover, basic, eps, dil)``."""
    start, end, cover_date = period
    cik_str = f"{cik:010d}"
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<xbrli:xbrl {_NS_DECL} xmlns:v="http://www.visa.com/20260930">',
        '<xbrli:unit id="s"><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unit>',
        '<xbrli:unit id="u"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>',
        '<xbrli:unit id="e"><xbrli:divide>'
        "<xbrli:unitNumerator><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unitNumerator>"
        "<xbrli:unitDenominator><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unitDenominator>"
        "</xbrli:divide></xbrli:unit>",
        f'<xbrli:context id="undim"><xbrli:entity>'
        f'<xbrli:identifier scheme="http://www.sec.gov/CIK">{cik_str}</xbrli:identifier>'
        f"</xbrli:entity><xbrli:period><xbrli:startDate>{start}</xbrli:startDate>"
        f"<xbrli:endDate>{end}</xbrli:endDate></xbrli:period></xbrli:context>",
        f'<us-gaap:NetIncomeLoss contextRef="undim" unitRef="u">{ni:.0f}</us-gaap:NetIncomeLoss>',
    ]
    for idx, (member, cover, basic, eps, dil) in enumerate(classes):
        parts.append(
            f'<xbrli:context id="ci{idx}"><xbrli:entity>'
            f'<xbrli:identifier scheme="http://www.sec.gov/CIK">{cik_str}</xbrli:identifier>'
            '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementClassOfStockAxis">'
            f"{member}</xbrldi:explicitMember></xbrli:segment></xbrli:entity>"
            f"<xbrli:period><xbrli:instant>{cover_date}</xbrli:instant></xbrli:period>"
            "</xbrli:context>"
        )
        parts.append(
            f'<xbrli:context id="cd{idx}"><xbrli:entity>'
            f'<xbrli:identifier scheme="http://www.sec.gov/CIK">{cik_str}</xbrli:identifier>'
            '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementClassOfStockAxis">'
            f"{member}</xbrldi:explicitMember></xbrli:segment></xbrli:entity>"
            f"<xbrli:period><xbrli:startDate>{start}</xbrli:startDate>"
            f"<xbrli:endDate>{end}</xbrli:endDate></xbrli:period></xbrli:context>"
        )
        parts.append(
            f'<dei:EntityCommonStockSharesOutstanding contextRef="ci{idx}" unitRef="s">'
            f"{cover}</dei:EntityCommonStockSharesOutstanding>"
        )
        if basic > 0:
            parts.append(
                f'<us-gaap:WeightedAverageNumberOfSharesOutstandingBasic contextRef="cd{idx}" '
                f'unitRef="s">{basic}</us-gaap:WeightedAverageNumberOfSharesOutstandingBasic>'
            )
        if eps != 0.0:
            parts.append(
                f'<us-gaap:EarningsPerShareDiluted contextRef="cd{idx}" unitRef="e">'
                f"{eps}</us-gaap:EarningsPerShareDiluted>"
            )
        if dil is not None:
            parts.append(
                f'<us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding contextRef="cd{idx}" '
                f'unitRef="s">{dil}</us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding>'
            )
    parts.append("</xbrli:xbrl>")
    return "".join(parts).encode("utf-8")


def test_class_of_stock_dividend_tier_one_to_one_uses_plain_sum_hsy_and_tsn() -> None:
    """1:1 convertible classes with ~0.90-0.95 dividend-tier EPS ratios sum 1:1 (HSY & TSN)."""
    # HSY Q3 2026: Common gets +10% dividend over 1:1 Class B (EPS ratio ~0.934).
    hsy_filing = FilingDescriptor(
        cik=47111, form="10-Q", filing_date="2026-10-29", accession_number="acc-hsy"
    )
    hsy_xml = _class_xml(
        47111,
        ("2026-06-29", "2026-09-27", "2026-10-26"),
        568_450_000.0,
        [
            ("us-gaap:CommonStockMember", 146_366_875, 146_366_875, 2.88, 201_100_000),
            ("us-gaap:CommonClassBMember", 54_613_514, 54_613_514, 2.69, None),
        ],
    )
    hsy = extract_class_of_stock_filing_facts(
        hsy_xml, filing=hsy_filing, instrument_id="us_equity:HSY"
    )
    assert hsy["EntityCommonStockSharesOutstanding"][0]["val"] == pytest.approx(200_980_389.0)
    assert hsy["WeightedAverageNumberOfDilutedSharesOutstanding"][0]["val"] == pytest.approx(
        201_100_000.0
    )
    assert hsy["EarningsPerShareDiluted"][0]["val"] == pytest.approx(2.88)

    # TSN FY26: Class B dividend capped at 90% of Class A (EPS ratio ~0.901), with extra RSUs.
    tsn_filing = FilingDescriptor(
        cik=100493, form="10-K", filing_date="2026-11-16", accession_number="acc-tsn"
    )
    tsn_xml = _class_xml(
        100493,
        ("2025-09-28", "2026-10-03", "2026-10-31"),
        432_100_000.0,
        [
            ("us-gaap:CommonClassAMember", 274_521_161, 274_521_161, 1.28, 354_000_000),
            ("us-gaap:CommonClassBMember", 70_009_005, 70_009_005, 1.153, None),
        ],
    )
    tsn = extract_class_of_stock_filing_facts(
        tsn_xml, filing=tsn_filing, instrument_id="us_equity:TSN"
    )
    assert tsn["EntityCommonStockSharesOutstanding"][0]["val"] == pytest.approx(344_530_166.0)
    assert tsn["WeightedAverageNumberOfDilutedSharesOutstanding"][0]["val"] == pytest.approx(
        354_000_000.0
    )
    assert tsn["EarningsPerShareDiluted"][0]["val"] == pytest.approx(1.28)


def test_class_of_stock_if_converted_infers_erie_2400_to_1_and_blocks_rsu_trap() -> None:
    """ERIE Class B converts 2,400:1 via if-converted diluted shares; small RSUs never invent."""
    erie_filing = FilingDescriptor(
        cik=922621, form="10-Q", filing_date="2026-10-29", accession_number="acc-erie"
    )
    erie_xml = _class_xml(
        922621,
        ("2026-07-01", "2026-09-30", "2026-10-23"),
        181_989_000.0,
        [
            ("us-gaap:CommonClassAMember", 46_189_068, 46_189_049, 3.48, 52_300_931),
            ("us-gaap:CommonClassBMember", 2_542, 2_542, 586.0, 2_542),
        ],
    )
    erie = extract_class_of_stock_filing_facts(
        erie_xml, filing=erie_filing, instrument_id="us_equity:ERIE"
    )
    assert erie["EntityCommonStockSharesOutstanding"][0]["val"] == pytest.approx(52_289_868.0)
    assert erie["WeightedAverageNumberOfDilutedSharesOutstanding"][0]["val"] == pytest.approx(
        52_300_931.0
    )
    assert erie["EarningsPerShareDiluted"][0]["val"] == pytest.approx(3.48)

    # Adversarial RSU trap: tiny Class B count with dividend-tier EPS and 0.5% Class A RSUs
    # must stay 1:1 (never infer a phantom 500:1 conversion rate from RSUs).
    trap_xml = _class_xml(
        999001,
        ("2026-07-01", "2026-09-30", "2026-10-23"),
        200_000_000.0,
        [
            ("us-gaap:CommonClassAMember", 100_000_000, 100_000_000, 2.00, 100_500_000),
            ("us-gaap:CommonClassBMember", 1_000, 1_000, 1.84, None),
        ],
    )
    trap = extract_class_of_stock_filing_facts(
        trap_xml,
        filing=FilingDescriptor(
            cik=999001, form="10-Q", filing_date="2026-10-29", accession_number="acc-trap"
        ),
        instrument_id="us_equity:TRAP",
    )
    assert trap["EntityCommonStockSharesOutstanding"][0]["val"] == pytest.approx(100_001_000.0)


def test_class_of_stock_visa_preserves_dynamic_non_integer_rates_and_diluted_shares() -> None:
    """Visa B-1 (~1.5475), B-2 (~1.5075), and C (4.0) stay exact and diluted shares emit."""
    visa_filing = FilingDescriptor(
        cik=1403161, form="10-K", filing_date="2026-11-05", accession_number="acc-visa"
    )
    expected_cover = 1_724_473_215.0 + 2_180_148.0 * 1.5475 + 486_669.0 * 1.5075 + 9_080_220.0 * 4.0
    expected_equiv = (
        1_689_000_000.0 + 4_000_000.0 * 1.5475 + 73_000_000.0 * 1.5075 + 9_080_220.0 * 4.0
    )
    ni = expected_equiv * 12.32
    visa_xml = _class_xml(
        1403161,
        ("2025-10-01", "2026-09-30", "2026-10-29"),
        ni,
        [
            ("us-gaap:CommonClassAMember", 1_724_473_215, 1_689_000_000, 12.32, 1_845_000_000),
            ("v:CommonClassB1Member", 2_180_148, 4_000_000, 12.32 * 1.5475, None),
            ("v:CommonClassB2Member", 486_669, 73_000_000, 12.32 * 1.5075, None),
            ("us-gaap:CommonClassCMember", 9_080_220, 9_080_220, 12.32 * 4.0, None),
        ],
    )
    visa = extract_class_of_stock_filing_facts(
        visa_xml, filing=visa_filing, instrument_id="us_equity:V"
    )
    assert visa["EntityCommonStockSharesOutstanding"][0]["val"] == pytest.approx(
        expected_cover, rel=1e-6
    )
    assert visa["WeightedAverageNumberOfDilutedSharesOutstanding"][0]["val"] == pytest.approx(
        1_845_000_000.0
    )
    assert visa["EarningsPerShareDiluted"][0]["val"] == pytest.approx(12.32)


def test_class_of_stock_ares_and_stz_cover_shares_remain_exact() -> None:
    """ARES (4 classes, plain sum) and STZ (single-class cover sum) stay exact."""
    ares_xml = _class_xml(
        1176948,
        ("2026-07-01", "2026-09-30", "2026-11-02"),
        120_000_000.0,
        [
            ("us-gaap:CommonClassAMember", 224_138_030, 0, 0.0, None),
            ("us-gaap:NonvotingCommonStockMember", 3_489_911, 0, 0.0, None),
            ("us-gaap:CommonClassBMember", 1_000, 0, 0.0, None),
            ("us-gaap:CommonClassCMember", 102_689_992, 0, 0.0, None),
        ],
    )
    ares = extract_class_of_stock_filing_facts(
        ares_xml,
        filing=FilingDescriptor(
            cik=1176948, form="10-Q", filing_date="2026-11-06", accession_number="acc-ares"
        ),
        instrument_id="us_equity:ARES",
    )
    assert ares["EntityCommonStockSharesOutstanding"][0]["val"] == pytest.approx(330_318_933.0)

    stz_xml = _class_xml(
        16918,
        ("2026-06-01", "2026-08-31", "2026-09-30"),
        500_000_000.0,
        [
            ("us-gaap:CommonClassAMember", 169_224_220, 170_601_000, 2.93, 170_601_000),
        ],
    )
    stz = extract_class_of_stock_filing_facts(
        stz_xml,
        filing=FilingDescriptor(
            cik=16918, form="10-Q", filing_date="2026-10-07", accession_number="acc-stz"
        ),
        instrument_id="us_equity:STZ",
    )
    assert stz["EntityCommonStockSharesOutstanding"][0]["val"] == pytest.approx(169_224_220.0)
    assert stz["WeightedAverageNumberOfDilutedSharesOutstanding"][0]["val"] == pytest.approx(
        170_601_000.0
    )


def test_class_of_stock_refuses_loss_year_inference_sub_unit_negative_and_overflow() -> None:
    """Guardrails: no <1.0 or loss-year inference, no negative weights, no EPS overflow."""
    filing = FilingDescriptor(
        cik=999002, form="10-Q", filing_date="2026-10-29", accession_number="acc-guard"
    )
    # 1) Sub-unit implied conversion (0.5) with eps_ratio=2.0 must NOT emit 0.5 weight.
    sub_unit_xml = _class_xml(
        999002,
        ("2026-07-01", "2026-09-30", "2026-10-23"),
        105_000_000.0,
        [
            ("us-gaap:CommonClassAMember", 100_000_000, 100_000_000, 1.00, 105_000_000),
            ("us-gaap:CommonClassBMember", 10_000_000, 10_000_000, 2.00, None),
        ],
    )
    sub_unit = extract_class_of_stock_filing_facts(
        sub_unit_xml, filing=filing, instrument_id="us_equity:SUB"
    )
    assert sub_unit["EarningsPerShareDiluted"] == []
    assert sub_unit["WeightedAverageNumberOfDilutedSharesOutstanding"] == []

    # 2) Loss year (both EPS negative) must NOT infer a >1.0 conversion ratio from dil_target.
    loss_xml = _class_xml(
        999002,
        ("2026-07-01", "2026-09-30", "2026-10-23"),
        -300_000_000.0,
        [
            ("us-gaap:CommonClassAMember", 100_000_000, 100_000_000, -2.00, 150_000_000),
            ("us-gaap:CommonClassBMember", 10_000_000, 10_000_000, -4.00, None),
        ],
    )
    loss_out = extract_class_of_stock_filing_facts(
        loss_xml, filing=filing, instrument_id="us_equity:LOSS"
    )
    assert loss_out["WeightedAverageNumberOfDilutedSharesOutstanding"] == []

    # 3) Opposite-sign EPS must fail closed (never subtract Class B shares from Class A).
    opp_xml = _class_xml(
        999002,
        ("2026-07-01", "2026-09-30", "2026-10-23"),
        -180_000_000.0,
        [
            ("us-gaap:CommonClassAMember", 100_000_000, 100_000_000, -2.00, None),
            ("us-gaap:CommonClassBMember", 10_000_000, 10_000_000, 2.00, None),
        ],
    )
    opp_out = extract_class_of_stock_filing_facts(
        opp_xml, filing=filing, instrument_id="us_equity:OPP"
    )
    assert opp_out["EarningsPerShareDiluted"] == []
    assert opp_out["EntityCommonStockSharesOutstanding"][0]["val"] == pytest.approx(110_000_000.0)

    # 4) Extreme finite EPS (overflows ratio to inf) must fail closed without OverflowError.
    ovf_xml = _class_xml(
        999002,
        ("2026-07-01", "2026-09-30", "2026-10-23"),
        11_000_000.0,
        [
            ("us-gaap:CommonClassAMember", 100_000_000, 100_000_000, 0.10, None),
            ("us-gaap:CommonClassBMember", 10_000_000, 10_000_000, 1e308, None),
        ],
    )
    ovf_out = extract_class_of_stock_filing_facts(
        ovf_xml, filing=filing, instrument_id="us_equity:OVF"
    )
    assert ovf_out["EarningsPerShareDiluted"] == []

    # 5) Mixed 3-class: A=1.0, dividend-tier B=0.93 (->1.0), and unequal C=4.0 (->4.0).
    mixed_xml = _class_xml(
        999002,
        ("2026-07-01", "2026-09-30", "2026-10-23"),
        280_000_000.0,
        [
            ("us-gaap:CommonClassAMember", 90_000_000, 90_000_000, 2.00, 141_000_000),
            ("us-gaap:CommonClassBMember", 10_000_000, 10_000_000, 1.86, None),
            ("us-gaap:CommonClassCMember", 10_000_000, 10_000_000, 8.00, None),
        ],
    )
    mixed_out = extract_class_of_stock_filing_facts(
        mixed_xml, filing=filing, instrument_id="us_equity:MIX"
    )
    assert mixed_out["EntityCommonStockSharesOutstanding"][0]["val"] == pytest.approx(140_000_000.0)
    assert mixed_out["WeightedAverageNumberOfDilutedSharesOutstanding"][0]["val"] == pytest.approx(
        141_000_000.0
    )


def test_zero_dilution_basic_eps_fallback_refuses_diluted_company() -> None:
    accn = "acc-dil"
    raw = {
        "Revenues": [_dur(("2026-07-01", "2026-09-30"), 1_000e6, "2026-11-01", accn=accn)],
        "NetIncomeLoss": [_dur(("2026-07-01", "2026-09-30"), 100e6, "2026-11-01", accn=accn)],
        "WeightedAverageNumberOfSharesOutstandingBasic": [
            _dur(("2026-07-01", "2026-09-30"), 100e6, "2026-11-01", accn=accn)
        ],
        "WeightedAverageNumberOfDilutedSharesOutstanding": [
            _dur(("2026-07-01", "2026-09-30"), 110e6, "2026-11-01", accn=accn)
        ],
        "EarningsPerShareBasic": [
            _dur(("2026-07-01", "2026-09-30"), 1.00, "2026-11-01", accn=accn)
        ],
    }
    finalized = finalize_fundamental_facts(raw)
    periods, _ = extract_fundamental_periods(finalized, "DIL", date(2026, 1, 1), date(2026, 12, 31))
    q3 = [p for p in periods if p.period_type is FundamentalPeriodType.QUARTERLY][0]
    assert q3.diluted_eps is None


# ---------------------------------------------------------------------------
# 4. Debt: new noncurrent tags, mat12m fallback, and segmented-BS sum
# ---------------------------------------------------------------------------


def test_debt_new_noncurrent_tags_and_mat12m_fallback_no_bank_double_count() -> None:
    # Verify noncurrent debt tags used by industrial and software filers.
    de_facts = filter_fundamental_facts(
        _companyfacts(
            {
                "Revenues": (
                    "USD",
                    [_dur(("2025-11-02", "2026-11-01"), 50e9, "2026-12-17", form="10-K")],
                ),
                "DebtCurrent": ("USD", [_inst("2026-11-01", 15_102e6, "2026-12-17", form="10-K")]),
                "LongTermDebtAndFinanceLeasesNoncurrent": (
                    "USD",
                    [_inst("2026-11-01", 40_612e6, "2026-12-17", form="10-K")],
                ),
            }
        )
    )
    de_periods, _ = extract_fundamental_periods(
        de_facts, "DE", date(2025, 1, 1), date(2026, 12, 31)
    )
    de_fy = [p for p in de_periods if p.period_type is FundamentalPeriodType.ANNUAL][0]
    assert de_fy.short_term_debt == pytest.approx(15_102e6)
    assert de_fy.long_term_debt == pytest.approx(40_612e6)

    orcl_facts = filter_fundamental_facts(
        _companyfacts(
            {
                "Revenues": ("USD", [_dur(("2026-09-01", "2026-11-30"), 16e9, "2026-12-15")]),
                "NotesPayableCurrent": ("USD", [_inst("2026-11-30", 9_924e6, "2026-12-15")]),
                "LongTermNotesAndLoans": ("USD", [_inst("2026-11-30", 124_927e6, "2026-12-15")]),
            }
        )
    )
    orcl_periods, _ = extract_fundamental_periods(
        orcl_facts, "ORCL", date(2026, 1, 1), date(2026, 12, 31)
    )
    orcl_q = [p for p in orcl_periods if p.period_type is FundamentalPeriodType.QUARTERLY][0]
    assert orcl_q.short_term_debt == pytest.approx(9_924e6)
    assert orcl_q.long_term_debt == pytest.approx(124_927e6)

    # CAT FY25: ShortTermBorrowings + mat12m when strictly LongTermDebtNoncurrent is reported
    cat_fy25 = filter_fundamental_facts(
        _companyfacts(
            {
                "Revenues": (
                    "USD",
                    [_dur(("2025-01-01", "2025-12-31"), 64.8e9, "2026-02-13", form="10-K")],
                ),
                "LiabilitiesCurrent": (
                    "USD",
                    [_inst("2025-12-31", 31_000e6, "2026-02-13", form="10-K")],
                ),
                "ShortTermBorrowings": (
                    "USD",
                    [_inst("2025-12-31", 5_514e6, "2026-02-13", form="10-K")],
                ),
                "LongTermDebtNoncurrent": (
                    "USD",
                    [_inst("2025-12-31", 30_696e6, "2026-02-13", form="10-K")],
                ),
                "LongTermDebtMaturitiesRepaymentsOfPrincipalInNextTwelveMonths": (
                    "USD",
                    [_inst("2025-12-31", 7_120e6, "2026-02-13", form="10-K")],
                ),
            }
        )
    )
    cat_periods, _ = extract_fundamental_periods(
        cat_fy25, "CAT", date(2025, 1, 1), date(2026, 12, 31)
    )
    fy = [p for p in cat_periods if p.period_type is FundamentalPeriodType.ANNUAL][0]
    assert fy.short_term_debt == pytest.approx(12_634e6)
    assert fy.long_term_debt == pytest.approx(30_696e6)
    assert (fy.short_term_debt or 0.0) + (fy.long_term_debt or 0.0) == pytest.approx(43_330e6)

    # Bank using consolidated LongTermDebt (includes current maturities): NEVER add mat12m!
    bank_fy25 = filter_fundamental_facts(
        _companyfacts(
            {
                "Revenues": (
                    "USD",
                    [_dur(("2025-01-01", "2025-12-31"), 80e9, "2026-02-20", form="10-K")],
                ),
                "ShortTermBorrowings": (
                    "USD",
                    [_inst("2025-12-31", 51_878e6, "2026-02-20", form="10-K")],
                ),
                "LongTermDebt": (
                    "USD",
                    [_inst("2025-12-31", 315_827e6, "2026-02-20", form="10-K")],
                ),
                "LongTermDebtMaturitiesRepaymentsOfPrincipalInNextTwelveMonths": (
                    "USD",
                    [_inst("2025-12-31", 46_855e6, "2026-02-20", form="10-K")],
                ),
            }
        )
    )
    bank_periods, _ = extract_fundamental_periods(
        bank_fy25, "C", date(2025, 1, 1), date(2026, 12, 31)
    )
    bfy = [p for p in bank_periods if p.period_type is FundamentalPeriodType.ANNUAL][0]
    assert bfy.short_term_debt == pytest.approx(51_878e6)
    assert bfy.long_term_debt == pytest.approx(315_827e6)


def test_segmented_bs_debt_sums_cat_and_gm_while_excluding_vie_subdimensions() -> None:
    cat_cal = _cal_xml(
        [
            (
                "ConsolidatedStatementofFinancialPosition",
                [
                    ("us-gaap_LiabilitiesCurrent", "us-gaap_ShortTermBorrowings", "1.0"),
                    (
                        "us-gaap_LiabilitiesCurrent",
                        "us-gaap_LongTermDebtAndCapitalLeaseObligationsCurrent",
                        "1.0",
                    ),
                    (
                        "us-gaap_Liabilities",
                        "us-gaap_LongTermDebtAndCapitalLeaseObligations",
                        "1.0",
                    ),
                    ("us-gaap_Liabilities", "us-gaap_LiabilitiesCurrent", "1.0"),
                ],
            )
        ]
    )
    cat_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL}>'
        '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="fp"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000018230</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="srt:ProductOrServiceAxis">'
        "cat:FinancialProductsMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-09-30</xbrli:instant></xbrli:period></xbrli:context>"
        '<xbrli:context id="mpe"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000018230</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="srt:ProductOrServiceAxis">'
        "cat:MachineryPowerEnergyMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-09-30</xbrli:instant></xbrli:period></xbrli:context>"
        '<us-gaap:ShortTermBorrowings contextRef="fp" unitRef="usd">'
        "4855000000</us-gaap:ShortTermBorrowings>"
        '<us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent contextRef="mpe" unitRef="usd">'
        "36000000</us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent>"
        '<us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent contextRef="fp" unitRef="usd">'
        "8144000000</us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent>"
        '<us-gaap:LongTermDebtAndCapitalLeaseObligations contextRef="mpe" unitRef="usd">'
        "10614000000</us-gaap:LongTermDebtAndCapitalLeaseObligations>"
        '<us-gaap:LongTermDebtAndCapitalLeaseObligations contextRef="fp" unitRef="usd">'
        "21552000000</us-gaap:LongTermDebtAndCapitalLeaseObligations>"
        "</xbrli:xbrl>"
    ).encode("utf-8")
    cat_filing = FilingDescriptor(
        cik=18230, form="10-Q", filing_date="2026-11-04", accession_number="cat-q3"
    )
    cat_debt = extract_segmented_balance_sheet_debt(cat_cal, cat_xml, filing=cat_filing)
    assert cat_debt["ShortTermBorrowings"][0]["val"] == pytest.approx(4_855e6)
    assert cat_debt["LongTermDebtAndCapitalLeaseObligationsCurrent"][0]["val"] == pytest.approx(
        8_180e6
    )
    assert cat_debt["LongTermDebtAndCapitalLeaseObligations"][0]["val"] == pytest.approx(32_166e6)

    # GM: single-axis gm:BusinessGroupAxis sums Auto + GM Financial while rejecting multi-axis VIE.
    gm_cal = _cal_xml(
        [
            (
                "CONDENSEDCONSOLIDATEDBALANCESHEETS",
                [
                    ("us-gaap_LiabilitiesCurrent", "us-gaap_DebtCurrent", "1.0"),
                    (
                        "us-gaap_LiabilitiesNoncurrent",
                        "us-gaap_LongTermDebtAndCapitalLeaseObligations",
                        "1.0",
                    ),
                    ("us-gaap_Liabilities", "us-gaap_LiabilitiesCurrent", "1.0"),
                    ("us-gaap_Liabilities", "us-gaap_LiabilitiesNoncurrent", "1.0"),
                ],
            )
        ]
    )
    gm_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL}>'
        '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="auto"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0001467858</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="gm:BusinessGroupAxis">'
        "gm:AutomotiveMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-09-30</xbrli:instant></xbrli:period></xbrli:context>"
        '<xbrli:context id="gmf"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0001467858</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="gm:BusinessGroupAxis">'
        "gm:GmFinancialMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-09-30</xbrli:instant></xbrli:period></xbrli:context>"
        '<xbrli:context id="vie"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0001467858</xbrli:identifier>'
        "<xbrli:segment>"
        '<xbrldi:explicitMember dimension="srt:ConsolidatedEntitiesAxis">'
        "us-gaap:VariableInterestEntityPrimaryBeneficiaryMember</xbrldi:explicitMember>"
        '<xbrldi:explicitMember dimension="gm:BusinessGroupAxis">'
        "gm:GmFinancialMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-09-30</xbrli:instant></xbrli:period></xbrli:context>"
        '<us-gaap:DebtCurrent contextRef="auto" unitRef="usd">529000000</us-gaap:DebtCurrent>'
        '<us-gaap:DebtCurrent contextRef="gmf" unitRef="usd">42939000000</us-gaap:DebtCurrent>'
        '<us-gaap:DebtCurrent contextRef="vie" unitRef="usd">23802000000</us-gaap:DebtCurrent>'
        '<us-gaap:LongTermDebtAndCapitalLeaseObligations contextRef="auto" unitRef="usd">'
        "15270000000</us-gaap:LongTermDebtAndCapitalLeaseObligations>"
        '<us-gaap:LongTermDebtAndCapitalLeaseObligations contextRef="gmf" unitRef="usd">'
        "70005000000</us-gaap:LongTermDebtAndCapitalLeaseObligations>"
        '<us-gaap:LongTermDebtAndCapitalLeaseObligations contextRef="vie" unitRef="usd">'
        "25713000000</us-gaap:LongTermDebtAndCapitalLeaseObligations>"
        "</xbrli:xbrl>"
    ).encode("utf-8")
    gm_filing = FilingDescriptor(
        cik=1467858, form="10-Q", filing_date="2026-10-27", accession_number="gm-q3"
    )
    gm_debt = extract_segmented_balance_sheet_debt(gm_cal, gm_xml, filing=gm_filing)
    assert gm_debt["DebtCurrent"][0]["val"] == pytest.approx(43_468e6)
    assert gm_debt["LongTermDebtAndCapitalLeaseObligations"][0]["val"] == pytest.approx(85_275e6)


# ---------------------------------------------------------------------------
# 5. Revenue rollup guard: strip CVX/EOG non-operating items, preserve operating rollups
# ---------------------------------------------------------------------------


def test_revenue_rollup_strips_cvx_and_eog_nonoperating_preserves_operating_rollups() -> None:
    cvx_cal = _cal_xml(
        [
            (
                "CONSOLIDATEDSTATEMENTOFINCOME",
                [
                    (
                        "us-gaap_Revenues",
                        "us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax",
                        "1.0",
                    ),
                    ("us-gaap_Revenues", "cvx_EquityMethodInvestmentIncome", "1.0"),
                    ("us-gaap_Revenues", "cvx_NonoperatingIncomeLoss", "1.0"),
                ],
            )
        ]
    )
    cvx_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL}>'
        '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="c9m"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000093410</xbrli:identifier>'
        "</xbrli:entity><xbrli:period>"
        "<xbrli:startDate>2026-01-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate>"
        "</xbrli:period></xbrli:context>"
        '<us-gaap:Revenues contextRef="c9m" unitRef="usd">186460000000</us-gaap:Revenues>'
        '<cvx:EquityMethodInvestmentIncome contextRef="c9m" unitRef="usd">'
        "4970000000</cvx:EquityMethodInvestmentIncome>"
        '<cvx:NonoperatingIncomeLoss contextRef="c9m" unitRef="usd">'
        "1498000000</cvx:NonoperatingIncomeLoss>"
        "</xbrli:xbrl>"
    ).encode("utf-8")
    cvx_adj = extract_operating_revenues_adjustment(
        cvx_cal,
        cvx_xml,
        filing=FilingDescriptor(
            cik=93410, form="10-Q", filing_date="2026-11-05", accession_number="cvx-q3"
        ),
    )
    assert cvx_adj[("2026-01-01", "2026-09-30")] == pytest.approx(179_992e6)

    # EOG: strips GainLossOnDispositionOfAssets1 while keeping RevenueNotFromContractWithCustomer.
    eog_cal = _cal_xml(
        [
            (
                "IncomeStatement",
                [
                    (
                        "us-gaap_Revenues",
                        "us-gaap_RevenueFromContractWithCustomerIncludingAssessedTax",
                        "1.0",
                    ),
                    ("us-gaap_Revenues", "us-gaap_RevenueNotFromContractWithCustomer", "1.0"),
                    ("us-gaap_Revenues", "us-gaap_GainLossOnDispositionOfAssets1", "1.0"),
                ],
            )
        ]
    )
    eog_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL}>'
        '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="c9m"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000821189</xbrli:identifier>'
        "</xbrli:entity><xbrli:period>"
        "<xbrli:startDate>2026-01-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate>"
        "</xbrli:period></xbrli:context>"
        '<us-gaap:Revenues contextRef="c9m" unitRef="usd">24090000000</us-gaap:Revenues>'
        '<us-gaap:GainLossOnDispositionOfAssets1 contextRef="c9m" unitRef="usd">'
        "331000000</us-gaap:GainLossOnDispositionOfAssets1>"
        "</xbrli:xbrl>"
    ).encode("utf-8")
    eog_adj = extract_operating_revenues_adjustment(
        eog_cal,
        eog_xml,
        filing=FilingDescriptor(
            cik=821189, form="10-Q", filing_date="2026-11-05", accession_number="eog-q3"
        ),
    )
    assert eog_adj[("2026-01-01", "2026-09-30")] == pytest.approx(23_759e6)

    # Operating rollups (COP, OXY, XOM, KMI, GM, WMT): zero adjustment!
    for role, extra_child in [
        ("COP", "us-gaap_RevenueNotFromContractWithCustomer"),
        ("XOM", "us-gaap_RevenueNotFromContractWithCustomerExcludingInterestIncome"),
        ("WMT", "us-gaap_OtherIncome"),
    ]:
        clean_cal = _cal_xml(
            [
                (
                    role,
                    [
                        (
                            "us-gaap_Revenues",
                            "us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax",
                            "1.0",
                        ),
                        ("us-gaap_Revenues", extra_child, "1.0"),
                    ],
                )
            ]
        )
        assert (
            extract_operating_revenues_adjustment(
                clean_cal,
                cvx_xml,
                filing=FilingDescriptor(cik=93410, form="10-Q", filing_date="2026-11-05"),
            )
            == {}
        )


# ---------------------------------------------------------------------------
# 6. End-to-end enrichment orchestrator + method version bump
# ---------------------------------------------------------------------------


class _StubSecClient:
    def __init__(
        self,
        *,
        ticker_map: dict[str, int],
        companyfacts: dict[int, SecCompanyFacts],
        submissions: dict[int, SecSubmissions],
        docs: dict[str, bytes],
    ) -> None:
        self._ticker_map = ticker_map
        self._companyfacts = companyfacts
        self._submissions = submissions
        self._docs = docs
        self.raw_doc_calls: list[str] = []

    def ticker_cik_map(self) -> dict[str, int]:
        return dict(self._ticker_map)

    def resolve_cik(self, symbol: str) -> int:
        return self.filers(symbol)[-1].cik

    def filers(self, instrument_id: str) -> tuple[FilerWindow, ...]:
        sym = instrument_id.rsplit(":", 1)[-1]
        return (
            FilerWindow(
                cik=self._ticker_map[sym],
                predecessors=(),
                filed_from=None,
                filed_before=None,
            ),
        )

    def fetch_companyfacts(self, cik: int) -> SecCompanyFacts | None:
        return self._companyfacts.get(cik)

    def fetch_submissions(self, cik: int) -> SecSubmissions:
        return self._submissions[cik]

    def fetch_submissions_page(self, document_name: str) -> SecFilingArrays:
        raise KeyError(document_name)

    def fetch_raw_document(self, url: str) -> bytes:
        self.raw_doc_calls.append(url)
        return self._docs[url]


def test_build_company_fundamentals_end_to_end_brk_b_and_version_bump(tmp_path: Path) -> None:
    assert XBRL_FUNDAMENTALS_METHOD_ID == "sec_fundamentals:v3"
    accn = "0001193125-26-452412"
    nodash = accn.replace("-", "")
    base = f"https://www.sec.gov/Archives/edgar/data/1067983/{nodash}"
    cf = _companyfacts(
        {
            "Revenues": (
                "USD",
                [_dur(("2026-07-01", "2026-09-30"), 95_000e6, "2026-11-09", accn=accn)],
            ),
            "NetIncomeLoss": (
                "USD",
                [_dur(("2026-07-01", "2026-09-30"), 22_112e6, "2026-11-09", accn=accn)],
            ),
            "StockholdersEquity": (
                "USD",
                [_inst("2026-09-30", 761_370e6, "2026-11-09", accn=accn)],
            ),
        }
    )
    subs: SecSubmissions = {
        "sic": "6331",
        "sicDescription": "FIRE, MARINE & CASUALTY INSURANCE",
        "filings": {
            "recent": {
                "form": ["10-Q"],
                "filingDate": ["2026-11-09"],
                "acceptanceDateTime": ["2026-11-09T21:15:00.000Z"],
                "items": [""],
                "accessionNumber": [accn],
                "primaryDocument": ["brka-20260930.htm"],
            },
            "files": [],
        },
    }
    docs = {
        f"{base}/index.json": json.dumps(
            {"directory": {"item": [{"name": "brka-20260930_htm.xml"}]}}
        ).encode("utf-8"),
        f"{base}/brka-20260930_htm.xml": _brk_q3_instance_xml(),
    }
    client = _StubSecClient(
        ticker_map={"BRK-B": 1067983},
        companyfacts={1067983: cf},
        submissions={1067983: subs},
        docs=docs,
    )
    store = SecFundamentalsStore(tmp_path / "sec_fundamentals")
    results = build_company_fundamentals(
        client, store, ["us_equity:BRK-B"], start=date(2026, 1, 1), end=date(2026, 12, 31)
    )
    assert len(results) == 1
    assert results[0].status.value == "built"

    bundle = store.read_bundle("BRK-B")
    assert len(bundle.cover_shares) == 1
    assert bundle.cover_shares[0].as_of_date == date(2026, 10, 28)
    assert bundle.cover_shares[0].shares == pytest.approx(2_124_519_594.0)
    q3 = [p for p in bundle.periods if p.period_type is FundamentalPeriodType.QUARTERLY][0]
    assert q3.diluted_eps == pytest.approx(10.33)
    assert q3.diluted_shares == pytest.approx(2_139_557_257.0)


def test_enrich_skips_reit_and_preserves_reit_revenues() -> None:
    accn = "0000920522-26-000003"
    cf = _companyfacts(
        {
            "Revenues": (
                "USD",
                [
                    _dur(
                        ("2025-01-01", "2025-12-31"),
                        1_890e6,
                        "2026-02-20",
                        form="10-K",
                        accn=accn,
                    )
                ],
            ),
            "RevenueFromContractWithCustomerExcludingAssessedTax": (
                "USD",
                [
                    _dur(
                        ("2025-01-01", "2025-12-31"),
                        10e6,
                        "2026-02-20",
                        form="10-K",
                        accn=accn,
                    )
                ],
            ),
            "WeightedAverageNumberOfSharesOutstandingBasic": (
                "shares",
                [_dur(("2025-01-01", "2025-12-31"), 65e6, "2026-02-20", form="10-K", accn=accn)],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [_dur(("2025-01-01", "2025-12-31"), 6.50, "2026-02-20", form="10-K", accn=accn)],
            ),
            "DebtCurrent": (
                "USD",
                [_inst("2025-12-31", 400e6, "2026-02-20", form="10-K", accn=accn)],
            ),
            "LongTermDebt": (
                "USD",
                [_inst("2025-12-31", 6_000e6, "2026-02-20", form="10-K", accn=accn)],
            ),
        },
        cover_shares=[_inst("2026-02-15", 65e6, "2026-02-20", form="10-K", accn=accn)],
    )
    raw = {
        "Revenues": [
            _dur(("2025-01-01", "2025-12-31"), 1_890e6, "2026-02-20", form="10-K", accn=accn)
        ],
        "RevenueFromContractWithCustomerExcludingAssessedTax": [
            _dur(("2025-01-01", "2025-12-31"), 10e6, "2026-02-20", form="10-K", accn=accn)
        ],
        "WeightedAverageNumberOfSharesOutstandingBasic": [
            _dur(("2025-01-01", "2025-12-31"), 65e6, "2026-02-20", form="10-K", accn=accn)
        ],
        "EarningsPerShareDiluted": [
            _dur(("2025-01-01", "2025-12-31"), 6.50, "2026-02-20", form="10-K", accn=accn)
        ],
        "DebtCurrent": [_inst("2025-12-31", 400e6, "2026-02-20", form="10-K", accn=accn)],
        "LongTermDebt": [_inst("2025-12-31", 6_000e6, "2026-02-20", form="10-K", accn=accn)],
        "EntityCommonStockSharesOutstanding": [
            _inst("2026-02-15", 65e6, "2026-02-20", form="10-K", accn=accn)
        ],
    }
    # Client with zero docs: if REIT were not skipped, fetch_submissions would raise KeyError!
    empty_client = _StubSecClient(ticker_map={}, companyfacts={}, submissions={}, docs={})
    enriched = enrich_fundamental_raw_facts(
        empty_client,
        raw,
        cf,
        FilingEnrichmentRequest(
            cik=920522,
            window=FilerWindow(cik=920522, predecessors=(), filed_from=None, filed_before=None),
            start=date(2025, 1, 1),
            end=date(2026, 12, 31),
            accepted_forms=frozenset({"10-K", "10-Q"}),
            instrument_id="us_equity:ESS",
            sic="6798",
        ),
    )
    assert enriched["Revenues"][0]["val"] == pytest.approx(1_890e6)


def test_build_company_fundamentals_end_to_end_cat_debt_and_cvx_revenue(tmp_path: Path) -> None:
    cat_accn = "0000018230-26-000100"
    cat_base = f"https://www.sec.gov/Archives/edgar/data/18230/{cat_accn.replace('-', '')}"
    cat_cf = _companyfacts(
        {
            "Revenues": (
                "USD",
                [_dur(("2026-07-01", "2026-09-30"), 19_000e6, "2026-11-04", accn=cat_accn)],
            ),
            "NetIncomeLoss": (
                "USD",
                [_dur(("2026-07-01", "2026-09-30"), 3_000e6, "2026-11-04", accn=cat_accn)],
            ),
            "WeightedAverageNumberOfSharesOutstandingBasic": (
                "shares",
                [_dur(("2026-07-01", "2026-09-30"), 464e6, "2026-11-04", accn=cat_accn)],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [_dur(("2026-07-01", "2026-09-30"), 6.45, "2026-11-04", accn=cat_accn)],
            ),
            "LiabilitiesCurrent": (
                "USD",
                [_inst("2026-09-30", 33_000e6, "2026-11-04", accn=cat_accn)],
            ),
            "StockholdersEquity": (
                "USD",
                [_inst("2026-09-30", 21_400e6, "2026-11-04", accn=cat_accn)],
            ),
        },
        cover_shares=[_inst("2026-10-30", 464_000_000.0, "2026-11-04", accn=cat_accn)],
    )
    cat_cal = _cal_xml(
        [
            (
                "ConsolidatedStatementofFinancialPosition",
                [
                    ("us-gaap_LiabilitiesCurrent", "us-gaap_ShortTermBorrowings", "1.0"),
                    (
                        "us-gaap_LiabilitiesCurrent",
                        "us-gaap_LongTermDebtAndCapitalLeaseObligationsCurrent",
                        "1.0",
                    ),
                    (
                        "us-gaap_Liabilities",
                        "us-gaap_LongTermDebtAndCapitalLeaseObligations",
                        "1.0",
                    ),
                    ("us-gaap_Liabilities", "us-gaap_LiabilitiesCurrent", "1.0"),
                ],
            )
        ]
    )
    cat_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL}>'
        '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="fp"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000018230</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="srt:ProductOrServiceAxis">'
        "cat:FinancialProductsMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-09-30</xbrli:instant></xbrli:period></xbrli:context>"
        '<xbrli:context id="mpe"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000018230</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="srt:ProductOrServiceAxis">'
        "cat:MachineryPowerEnergyMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-09-30</xbrli:instant></xbrli:period></xbrli:context>"
        '<us-gaap:ShortTermBorrowings contextRef="fp" unitRef="usd">'
        "4855000000</us-gaap:ShortTermBorrowings>"
        '<us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent contextRef="mpe" unitRef="usd">'
        "36000000</us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent>"
        '<us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent contextRef="fp" unitRef="usd">'
        "8144000000</us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent>"
        '<us-gaap:LongTermDebtAndCapitalLeaseObligations contextRef="mpe" unitRef="usd">'
        "10614000000</us-gaap:LongTermDebtAndCapitalLeaseObligations>"
        '<us-gaap:LongTermDebtAndCapitalLeaseObligations contextRef="fp" unitRef="usd">'
        "21552000000</us-gaap:LongTermDebtAndCapitalLeaseObligations>"
        "</xbrli:xbrl>"
    ).encode("utf-8")

    cvx_accn = "0000093410-26-000100"
    cvx_base = f"https://www.sec.gov/Archives/edgar/data/93410/{cvx_accn.replace('-', '')}"
    cvx_cf = _companyfacts(
        {
            "Revenues": (
                "USD",
                [
                    _dur(
                        ("2025-01-01", "2025-12-31"),
                        233_330e6,
                        "2026-02-26",
                        form="10-K",
                        accn=cvx_accn,
                    )
                ],
            ),
            "RevenueFromContractWithCustomerExcludingAssessedTax": (
                "USD",
                [
                    _dur(
                        ("2025-01-01", "2025-12-31"),
                        225_780e6,
                        "2026-02-26",
                        form="10-K",
                        accn=cvx_accn,
                    )
                ],
            ),
            "WeightedAverageNumberOfSharesOutstandingBasic": (
                "shares",
                [
                    _dur(
                        ("2025-01-01", "2025-12-31"),
                        1_780e6,
                        "2026-02-26",
                        form="10-K",
                        accn=cvx_accn,
                    )
                ],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [
                    _dur(
                        ("2025-01-01", "2025-12-31"),
                        9.72,
                        "2026-02-26",
                        form="10-K",
                        accn=cvx_accn,
                    )
                ],
            ),
            "DebtCurrent": (
                "USD",
                [_inst("2025-12-31", 4_000e6, "2026-02-26", form="10-K", accn=cvx_accn)],
            ),
            "LongTermDebtNoncurrent": (
                "USD",
                [_inst("2025-12-31", 20_000e6, "2026-02-26", form="10-K", accn=cvx_accn)],
            ),
        },
        cover_shares=[
            _inst("2026-02-12", 1_770_000_000.0, "2026-02-26", form="10-K", accn=cvx_accn)
        ],
    )
    cvx_cal = _cal_xml(
        [
            (
                "CONSOLIDATEDSTATEMENTOFINCOME",
                [
                    (
                        "us-gaap_Revenues",
                        "us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax",
                        "1.0",
                    ),
                    ("us-gaap_Revenues", "cvx_EquityMethodInvestmentIncome", "1.0"),
                    ("us-gaap_Revenues", "cvx_NonoperatingIncomeLoss", "1.0"),
                ],
            )
        ]
    )
    cvx_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL}>'
        '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="fy"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000093410</xbrli:identifier>'
        "</xbrli:entity><xbrli:period>"
        "<xbrli:startDate>2025-01-01</xbrli:startDate><xbrli:endDate>2025-12-31</xbrli:endDate>"
        "</xbrli:period></xbrli:context>"
        '<us-gaap:Revenues contextRef="fy" unitRef="usd">233330000000</us-gaap:Revenues>'
        '<cvx:EquityMethodInvestmentIncome contextRef="fy" unitRef="usd">'
        "5500000000</cvx:EquityMethodInvestmentIncome>"
        '<cvx:NonoperatingIncomeLoss contextRef="fy" unitRef="usd">'
        "2050000000</cvx:NonoperatingIncomeLoss>"
        "</xbrli:xbrl>"
    ).encode("utf-8")

    subs: dict[int, SecSubmissions] = {
        18230: {
            "sic": "3531",
            "filings": {
                "recent": {
                    "form": ["10-Q"],
                    "filingDate": ["2026-11-04"],
                    "acceptanceDateTime": ["2026-11-04T20:00:00.000Z"],
                    "items": [""],
                    "accessionNumber": [cat_accn],
                    "primaryDocument": ["cat-20260930.htm"],
                },
                "files": [],
            },
        },
        93410: {
            "sic": "2911",
            "filings": {
                "recent": {
                    "form": ["10-K"],
                    "filingDate": ["2026-02-26"],
                    "acceptanceDateTime": ["2026-02-26T20:00:00.000Z"],
                    "items": [""],
                    "accessionNumber": [cvx_accn],
                    "primaryDocument": ["cvx-20251231.htm"],
                },
                "files": [],
            },
        },
    }
    docs = {
        f"{cat_base}/index.json": json.dumps(
            {
                "directory": {
                    "item": [{"name": "cat-20260930_htm.xml"}, {"name": "cat-20260930_cal.xml"}]
                }
            }
        ).encode("utf-8"),
        f"{cat_base}/cat-20260930_htm.xml": cat_xml,
        f"{cat_base}/cat-20260930_cal.xml": cat_cal,
        f"{cvx_base}/index.json": json.dumps(
            {
                "directory": {
                    "item": [{"name": "cvx-20251231_htm.xml"}, {"name": "cvx-20251231_cal.xml"}]
                }
            }
        ).encode("utf-8"),
        f"{cvx_base}/cvx-20251231_htm.xml": cvx_xml,
        f"{cvx_base}/cvx-20251231_cal.xml": cvx_cal,
    }
    client = _StubSecClient(
        ticker_map={"CAT": 18230, "CVX": 93410},
        companyfacts={18230: cat_cf, 93410: cvx_cf},
        submissions=subs,
        docs=docs,
    )
    store = SecFundamentalsStore(tmp_path / "sec_fundamentals")
    results = build_company_fundamentals(
        client,
        store,
        ["us_equity:CAT", "us_equity:CVX"],
        start=date(2025, 1, 1),
        end=date(2026, 12, 31),
    )
    assert [r.status.value for r in results] == ["built", "built"]

    cat_q3 = [
        p
        for p in store.read_bundle("CAT").periods
        if p.period_type is FundamentalPeriodType.QUARTERLY
    ][0]
    assert cat_q3.short_term_debt == pytest.approx(13_035e6)
    assert cat_q3.long_term_debt == pytest.approx(32_166e6)

    cvx_fy = [
        p for p in store.read_bundle("CVX").periods if p.period_type is FundamentalPeriodType.ANNUAL
    ][0]
    assert cvx_fy.revenue == pytest.approx(225_780e6)


# ---------------------------------------------------------------------------
# 7. Hardening regressions: review edge cases
# ---------------------------------------------------------------------------


def test_cover_shares_single_observation_and_malformed_metadata_rejected() -> None:
    single = SecCoverShareObservation(
        as_of_date=date(2026, 10, 26),
        filing_date=date(2026, 10, 29),
        accepted_at=_utc(2026, 10, 29),
        shares=500_000_000.0,
    )
    bundle = SecFundamentalsBundle(periods=(), cover_shares=(single,))
    assert select_cover_shares(bundle) == (single,)

    from rivus.core.market_data.fields.ingestion.sec.fundamentals_store import (
        _COVER_SHARES_KEY,
        _decode_cover_shares,
    )

    naive_payload = json.dumps(
        [
            {
                "as_of_date": "2026-10-26",
                "filing_date": "2026-10-29",
                "accepted_at": "2026-10-29T21:00:00",
                "shares": 100.0,
            }
        ]
    ).encode("utf-8")
    with pytest.raises(ValueError, match="UTC"):
        _decode_cover_shares({_COVER_SHARES_KEY: naive_payload})

    bool_payload = json.dumps(
        [
            {
                "as_of_date": "2026-10-26",
                "filing_date": "2026-10-29",
                "accepted_at": "2026-10-29T21:00:00+00:00",
                "shares": True,
            }
        ]
    ).encode("utf-8")
    with pytest.raises(TypeError, match="numeric"):
        _decode_cover_shares({_COVER_SHARES_KEY: bool_payload})

    for bad_payload in (b"{}", b"[123]"):
        with pytest.raises(TypeError, match="JSON list"):
            _decode_cover_shares({_COVER_SHARES_KEY: bad_payload})


def test_unclassified_reit_does_not_double_count_mat12m() -> None:
    reit_facts = filter_fundamental_facts(
        _companyfacts(
            {
                "Revenues": (
                    "USD",
                    [_dur(("2025-01-01", "2025-12-31"), 2_000e6, "2026-02-20", form="10-K")],
                ),
                "LongTermDebtAndCapitalLeaseObligations": (
                    "USD",
                    [_inst("2025-12-31", 10_000e6, "2026-02-20", form="10-K")],
                ),
                "LongTermDebtMaturitiesRepaymentsOfPrincipalInNextTwelveMonths": (
                    "USD",
                    [_inst("2025-12-31", 1_500e6, "2026-02-20", form="10-K")],
                ),
            }
        )
    )
    periods, _ = extract_fundamental_periods(
        reit_facts, "REIT", date(2025, 1, 1), date(2026, 12, 31)
    )
    fy = [p for p in periods if p.period_type is FundamentalPeriodType.ANNUAL][0]
    assert fy.short_term_debt is None
    assert fy.long_term_debt == pytest.approx(10_000e6)


def test_company_analysis_refuses_cross_period_net_debt_to_equity() -> None:
    fy25 = SecFundamentalPeriod(
        instrument_id="CAT",
        period_type=FundamentalPeriodType.TTM,
        form="10-K",
        fiscal_period_end=date(2025, 12, 31),
        filing_date=date(2026, 2, 13),
        accepted_at=_utc(2026, 2, 13),
        revenue=64_800e6,
        net_profit=10_790e6,
        diluted_eps=22.05,
        diluted_shares=489e6,
        short_term_debt=5_514e6,
        long_term_debt=30_696e6,
        cash_and_short_term_investments=6_900e6,
        equity=20_000e6,
    )
    q3_26 = SecFundamentalPeriod(
        instrument_id="CAT",
        period_type=FundamentalPeriodType.TTM,
        form="10-Q",
        fiscal_period_end=date(2026, 9, 30),
        filing_date=date(2026, 11, 4),
        accepted_at=_utc(2026, 11, 4),
        revenue=77_770e6,
        net_profit=11_830e6,
        diluted_eps=25.48,
        diluted_shares=464e6,
        short_term_debt=None,
        long_term_debt=None,
        cash_and_short_term_investments=None,
        equity=21_400e6,
    )
    report = build_company_analysis(
        CompanyAnalysisInput(
            ticker="CAT",
            company_name="Caterpillar Inc.",
            bundle=SecFundamentalsBundle(
                periods=(fy25, q3_26),
                company_metadata=SecCompanyMetadata(sic="3531"),
            ),
            daily_closes=(DailyClosePoint(day=date(2026, 12, 31), close=567.74),),
            as_of=_utc(2026, 12, 31),
        )
    )
    checks = {chk.key: chk for area in report.areas for chk in area.checks}
    assert checks["net_debt_to_equity_under_40"].state is CheckState.MISSING


def test_class_of_stock_rejects_zero_eps_voting_shell_and_non_class_member_regex() -> None:
    from rivus.adapters.sec.xbrl_filing_shares import _member_class_letter

    assert _member_class_letter("CommonClassAMember") == "A"
    assert _member_class_letter("EquivalentClassBMember") == "B"
    assert _member_class_letter("ClassCommonStockMember") == "COMMON"
    assert _member_class_letter("CommonClassMember") is None

    filing = FilingDescriptor(
        cik=999999, form="10-Q", filing_date="2026-11-05", accession_number="acc-upc"
    )
    xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL}>'
        '<xbrli:unit id="s"><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unit>'
        '<xbrli:unit id="u"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:unit id="e"><xbrli:divide>'
        "<xbrli:unitNumerator><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unitNumerator>"
        "<xbrli:unitDenominator><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unitDenominator>"
        "</xbrli:divide></xbrli:unit>"
        '<xbrli:context id="q"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000999999</xbrli:identifier>'
        "</xbrli:entity><xbrli:period>"
        "<xbrli:startDate>2026-07-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate>"
        "</xbrli:period></xbrli:context>"
        '<xbrli:context id="qa"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000999999</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementClassOfStockAxis">'
        "us-gaap:CommonClassAMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period>"
        "<xbrli:startDate>2026-07-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate>"
        "</xbrli:period></xbrli:context>"
        '<xbrli:context id="qb"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000999999</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementClassOfStockAxis">'
        "us-gaap:CommonClassBMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period>"
        "<xbrli:startDate>2026-07-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate>"
        "</xbrli:period></xbrli:context>"
        '<us-gaap:NetIncomeLoss contextRef="q" unitRef="u">200000000</us-gaap:NetIncomeLoss>'
        '<us-gaap:WeightedAverageNumberOfSharesOutstandingBasic contextRef="qa" unitRef="s">'
        "100000000</us-gaap:WeightedAverageNumberOfSharesOutstandingBasic>"
        '<us-gaap:WeightedAverageNumberOfSharesOutstandingBasic contextRef="qb" unitRef="s">'
        "100000000</us-gaap:WeightedAverageNumberOfSharesOutstandingBasic>"
        '<us-gaap:EarningsPerShareDiluted contextRef="qa" unitRef="e">'
        "2.00</us-gaap:EarningsPerShareDiluted>"
        '<us-gaap:EarningsPerShareDiluted contextRef="qb" unitRef="e">'
        "0.00</us-gaap:EarningsPerShareDiluted>"
        "</xbrli:xbrl>"
    ).encode("utf-8")
    out = extract_class_of_stock_filing_facts(xml, filing=filing, instrument_id="us_equity:UPC")
    assert out["EarningsPerShareDiluted"][0]["val"] == pytest.approx(2.00)
    assert out["WeightedAverageNumberOfSharesOutstandingBasic"][0]["val"] == pytest.approx(100e6)


def test_segmented_debt_excludes_domain_nets_eliminations_and_scopes_sides() -> None:
    cal = _cal_xml(
        [
            (
                "BalanceSheet",
                [
                    ("us-gaap_LiabilitiesCurrent", "us-gaap_LongTermDebtCurrent", "1.0"),
                    ("us-gaap_Liabilities", "us-gaap_LongTermDebtNoncurrent", "1.0"),
                    ("us-gaap_Liabilities", "us-gaap_LiabilitiesCurrent", "1.0"),
                ],
            )
        ]
    )
    xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL}>'
        '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="dom"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000018230</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementBusinessSegmentsAxis">'
        "us-gaap:SegmentDomain</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-09-30</xbrli:instant></xbrli:period></xbrli:context>"
        '<xbrli:context id="op"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000018230</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementBusinessSegmentsAxis">'
        "cat:OperatingSegmentsMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-09-30</xbrli:instant></xbrli:period></xbrli:context>"
        '<xbrli:context id="elim"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000018230</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementBusinessSegmentsAxis">'
        "cat:IntersegmentEliminationMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-09-30</xbrli:instant></xbrli:period></xbrli:context>"
        '<us-gaap:LongTermDebtCurrent contextRef="op" unitRef="usd">'
        "900000000</us-gaap:LongTermDebtCurrent>"
        '<us-gaap:LongTermDebtNoncurrent contextRef="dom" unitRef="usd">'
        "5000000000</us-gaap:LongTermDebtNoncurrent>"
        '<us-gaap:LongTermDebtNoncurrent contextRef="op" unitRef="usd">'
        "5800000000</us-gaap:LongTermDebtNoncurrent>"
        '<us-gaap:LongTermDebtNoncurrent contextRef="elim" unitRef="usd">'
        "-800000000</us-gaap:LongTermDebtNoncurrent>"
        "</xbrli:xbrl>"
    ).encode("utf-8")
    filing = FilingDescriptor(
        cik=18230, form="10-Q", filing_date="2026-11-04", accession_number="0000018230-26-000100"
    )
    lt_only = extract_segmented_balance_sheet_debt(
        cal, xml, filing=filing, include_short_term=False, include_long_term=True
    )
    assert "LongTermDebtCurrent" not in lt_only
    assert lt_only["LongTermDebtNoncurrent"][0]["val"] == pytest.approx(5_000e6)


def test_filer_facts_combined_single_fetch_omitted_filing_with_dual_class_and_skip_clean() -> None:
    cik = 1067983
    accn_prior = "0001193125-25-100001"
    accn_omitted = "0001193125-26-452412"
    base_omitted = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn_omitted.replace('-', '')}"
    omitted_xml = _brk_q3_instance_xml().replace(
        b"</xbrli:xbrl>",
        b'<us-gaap:Revenues contextRef="c_q3_undim" unitRef="u_usd">95000000000</us-gaap:Revenues>'
        b"</xbrli:xbrl>",
    )
    cf = _companyfacts(
        {
            "Revenues": (
                "USD",
                [
                    _dur(
                        ("2025-07-01", "2025-09-30"),
                        90_000e6,
                        "2025-11-08",
                        accn=accn_prior,
                    )
                ],
            ),
            "NetIncomeLoss": (
                "USD",
                [_dur(("2025-07-01", "2025-09-30"), 20_000e6, "2025-11-08", accn=accn_prior)],
            ),
            "WeightedAverageNumberOfSharesOutstandingBasic": (
                "shares",
                [_dur(("2025-07-01", "2025-09-30"), 2_150e6, "2025-11-08", accn=accn_prior)],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [_dur(("2025-07-01", "2025-09-30"), 9.30, "2025-11-08", accn=accn_prior)],
            ),
            "StockholdersEquity": (
                "USD",
                [_inst("2025-09-30", 700_000e6, "2025-11-08", accn=accn_prior)],
            ),
        },
        cover_shares=[_inst("2025-10-27", 2_140e6, "2025-11-08", accn=accn_prior)],
    )
    subs: SecSubmissions = {
        "sic": "6331",
        "filings": {
            "recent": {
                "form": ["10-Q", "10-Q"],
                "filingDate": ["2025-11-08", "2026-11-09"],
                "acceptanceDateTime": [
                    "2025-11-08T21:00:00.000Z",
                    "2026-11-09T21:15:00.000Z",
                ],
                "items": ["", ""],
                "accessionNumber": [accn_prior, accn_omitted],
                "primaryDocument": ["brka-20250930.htm", "brka-20260930.htm"],
                "isXBRL": [1, 1],
            },
            "files": [],
        },
    }
    docs = {
        f"{base_omitted}/index.json": json.dumps(
            {"directory": {"item": [{"name": "brka-20260930_htm.xml"}]}}
        ).encode("utf-8"),
        f"{base_omitted}/brka-20260930_htm.xml": omitted_xml,
    }
    client = _StubSecClient(
        ticker_map={"BRK-B": cik},
        companyfacts={cik: cf},
        submissions={cik: subs},
        docs=docs,
    )
    window = FilerWindow(cik=cik, predecessors=(), filed_from=None, filed_before=None)
    m2_holder, fund_holder, missing = _filer_facts_combined(
        client,
        window,
        (date(2025, 1, 1), date(2026, 12, 31)),
        {},
        instrument_id="us_equity:BRK-B",
    )
    assert missing == []
    assert client.raw_doc_calls == [
        f"{base_omitted}/index.json",
        f"{base_omitted}/brka-20260930_htm.xml",
    ]
    assert m2_holder.facts is not None and fund_holder.facts is not None
    omitted_revs = [e for e in fund_holder.facts["Revenues"] if e.get("accn") == accn_omitted]
    assert omitted_revs and omitted_revs[0]["val"] == pytest.approx(95_000e6)
    omitted_cover = [
        e
        for e in fund_holder.facts["EntityCommonStockSharesOutstanding"]
        if e.get("accn") == accn_omitted
    ]
    assert omitted_cover and omitted_cover[0]["val"] == pytest.approx(2_124_519_594.0)
    omitted_eps = [
        e for e in fund_holder.facts["EarningsPerShareBasic"] if e.get("accn") == accn_omitted
    ]
    assert omitted_eps and omitted_eps[0]["val"] == pytest.approx(10.33)


def test_filer_facts_combined_skips_unneeded_accession_without_sic_or_dei() -> None:
    cik = 77777
    accn_24 = "0000077777-25-000001"
    accn_25 = "0000077777-26-000001"
    base_25 = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn_25.replace('-', '')}"
    xml_25 = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL}>'
        '<xbrli:unit id="u"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:unit id="s"><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="fy25"><xbrli:entity>'
        f'<xbrli:identifier scheme="http://www.sec.gov/CIK">{cik:010d}</xbrli:identifier>'
        "</xbrli:entity><xbrli:period>"
        "<xbrli:startDate>2025-01-01</xbrli:startDate><xbrli:endDate>2025-12-31</xbrli:endDate>"
        "</xbrli:period></xbrli:context>"
        '<us-gaap:Revenues contextRef="fy25" unitRef="u">2400000000</us-gaap:Revenues>'
        '<us-gaap:NetIncomeLoss contextRef="fy25" unitRef="u">300000000</us-gaap:NetIncomeLoss>'
        '<us-gaap:WeightedAverageNumberOfSharesOutstandingBasic contextRef="fy25" unitRef="s">'
        "100000000</us-gaap:WeightedAverageNumberOfSharesOutstandingBasic>"
        "</xbrli:xbrl>"
    ).encode("utf-8")
    cf = _companyfacts(
        {
            "Revenues": (
                "USD",
                [
                    _dur(
                        ("2024-01-01", "2024-12-31"),
                        2_000e6,
                        "2025-02-20",
                        form="10-K",
                        accn=accn_24,
                    )
                ],
            ),
            "NetIncomeLoss": (
                "USD",
                [
                    _dur(
                        ("2024-01-01", "2024-12-31"), 200e6, "2025-02-20", form="10-K", accn=accn_24
                    )
                ],
            ),
            "WeightedAverageNumberOfSharesOutstandingBasic": (
                "shares",
                [
                    _dur(
                        ("2024-01-01", "2024-12-31"), 100e6, "2025-02-20", form="10-K", accn=accn_24
                    )
                ],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [_dur(("2024-01-01", "2024-12-31"), 2.0, "2025-02-20", form="10-K", accn=accn_24)],
            ),
        }
    )
    subs: SecSubmissions = {
        "filings": {
            "recent": {
                "form": ["10-K", "10-K"],
                "filingDate": ["2025-02-20", "2026-02-20"],
                "acceptanceDateTime": [
                    "2025-02-20T21:00:00.000Z",
                    "2026-02-20T21:00:00.000Z",
                ],
                "items": ["", ""],
                "accessionNumber": [accn_24, accn_25],
                "primaryDocument": [f"{accn_24}.htm", f"{accn_25}.htm"],
                "isXBRL": [1, 1],
            },
            "files": [],
        },
    }
    docs = {
        f"{base_25}/index.json": json.dumps(
            {"directory": {"item": [{"name": f"{accn_25}_htm.xml"}]}}
        ).encode("utf-8"),
        f"{base_25}/{accn_25}_htm.xml": xml_25,
    }
    client = _StubSecClient(
        ticker_map={"OMIT": cik},
        companyfacts={cik: cf},
        submissions={cik: subs},
        docs=docs,
    )
    window = FilerWindow(cik=cik, predecessors=(), filed_from=None, filed_before=None)
    _, fund_holder, _ = _filer_facts_combined(
        client, window, (date(2024, 1, 1), date(2026, 12, 31)), {}, instrument_id="OMIT"
    )
    assert client.raw_doc_calls == [f"{base_25}/index.json", f"{base_25}/{accn_25}_htm.xml"]
    assert fund_holder.facts is not None
    assert sorted(e["end"] for e in fund_holder.facts["Revenues"]) == ["2024-12-31", "2025-12-31"]


def test_cached_filing_documents_client_reuses_bytes_and_never_caches_errors() -> None:
    url_ok = "https://www.sec.gov/Archives/edgar/data/1/0001/index.json"
    url_flaky = "https://www.sec.gov/Archives/edgar/data/1/0001/flaky.xml"
    flaky_attempts = 0

    class _FlakyClient(_StubSecClient):
        def fetch_raw_document(self, url: str) -> bytes:
            nonlocal flaky_attempts
            self.raw_doc_calls.append(url)
            if url == url_flaky:
                flaky_attempts += 1
                if flaky_attempts == 1:
                    raise OSError("transient network error")
                return b"<recovered/>"
            return self._docs[url]

    inner = _FlakyClient(
        ticker_map={}, companyfacts={}, submissions={}, docs={url_ok: b'{"ok": true}'}
    )
    first_pass = CachedFilingDocumentsClient(inner)
    assert first_pass.fetch_raw_document(url_ok) == b'{"ok": true}'
    assert first_pass.fetch_raw_document(url_ok) == b'{"ok": true}'
    assert inner.raw_doc_calls == [url_ok]

    with pytest.raises(OSError, match="transient network error"):
        first_pass.fetch_raw_document(url_flaky)
    assert first_pass.fetch_raw_document(url_flaky) == b"<recovered/>"
    assert first_pass.fetch_raw_document(url_flaky) == b"<recovered/>"
    assert inner.raw_doc_calls == [url_ok, url_flaky, url_flaky]

    second_pass = CachedFilingDocumentsClient(inner)
    assert second_pass.fetch_raw_document(url_ok) == b'{"ok": true}'
    assert inner.raw_doc_calls == [url_ok, url_flaky, url_flaky, url_ok]


def test_gm_10k_ignores_footnote_including_current_maturities_and_sums_bs_debt() -> None:
    cik = 1467858
    accn_25 = "0001467858-26-000013"
    accn_24 = "0001467858-25-000032"
    base_25 = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn_25.replace('-', '')}"
    base_24 = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn_24.replace('-', '')}"

    gm_cal = _cal_xml(
        [
            (
                "CONSOLIDATEDBALANCESHEETS",
                [
                    ("us-gaap_LiabilitiesCurrent", "us-gaap_DebtCurrent", "1.0"),
                    (
                        "us-gaap_LiabilitiesNoncurrent",
                        "us-gaap_LongTermDebtAndCapitalLeaseObligations",
                        "1.0",
                    ),
                    ("us-gaap_Liabilities", "us-gaap_LiabilitiesCurrent", "1.0"),
                    ("us-gaap_Liabilities", "us-gaap_LiabilitiesNoncurrent", "1.0"),
                ],
            )
        ]
    )

    def _gm_10k_xml(end: str, amounts: tuple[int, int, int, int, int]) -> bytes:
        auto_st, gmf_st, auto_lt, gmf_lt, vie_lt = amounts
        return (
            f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL}>'
            '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
            '<xbrli:context id="auto"><xbrli:entity>'
            '<xbrli:identifier scheme="http://www.sec.gov/CIK">0001467858</xbrli:identifier>'
            '<xbrli:segment><xbrldi:explicitMember dimension="gm:BusinessGroupAxis">'
            "gm:AutomotiveMember</xbrldi:explicitMember></xbrli:segment>"
            f"</xbrli:entity><xbrli:period><xbrli:instant>{end}</xbrli:instant></xbrli:period></xbrli:context>"
            '<xbrli:context id="gmf"><xbrli:entity>'
            '<xbrli:identifier scheme="http://www.sec.gov/CIK">0001467858</xbrli:identifier>'
            '<xbrli:segment><xbrldi:explicitMember dimension="gm:BusinessGroupAxis">'
            "gm:GmFinancialMember</xbrldi:explicitMember></xbrli:segment>"
            f"</xbrli:entity><xbrli:period><xbrli:instant>{end}</xbrli:instant></xbrli:period></xbrli:context>"
            '<xbrli:context id="vie"><xbrli:entity>'
            '<xbrli:identifier scheme="http://www.sec.gov/CIK">0001467858</xbrli:identifier>'
            "<xbrli:segment>"
            '<xbrldi:explicitMember dimension="srt:ConsolidatedEntitiesAxis">'
            "us-gaap:VariableInterestEntityPrimaryBeneficiaryMember</xbrldi:explicitMember>"
            '<xbrldi:explicitMember dimension="gm:BusinessGroupAxis">'
            "gm:GmFinancialMember</xbrldi:explicitMember></xbrli:segment>"
            f"</xbrli:entity><xbrli:period><xbrli:instant>{end}</xbrli:instant></xbrli:period></xbrli:context>"
            f'<us-gaap:DebtCurrent contextRef="auto" unitRef="usd">{auto_st}</us-gaap:DebtCurrent>'
            f'<us-gaap:DebtCurrent contextRef="gmf" unitRef="usd">{gmf_st}</us-gaap:DebtCurrent>'
            '<us-gaap:LongTermDebtAndCapitalLeaseObligations contextRef="auto" unitRef="usd">'
            f"{auto_lt}</us-gaap:LongTermDebtAndCapitalLeaseObligations>"
            '<us-gaap:LongTermDebtAndCapitalLeaseObligations contextRef="gmf" unitRef="usd">'
            f"{gmf_lt}</us-gaap:LongTermDebtAndCapitalLeaseObligations>"
            '<us-gaap:LongTermDebtAndCapitalLeaseObligations contextRef="vie" unitRef="usd">'
            f"{vie_lt}</us-gaap:LongTermDebtAndCapitalLeaseObligations>"
            "</xbrli:xbrl>"
        ).encode("utf-8")

    # Note 13 footnote reports LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities
    # (131,574M FY25; 131,758M FY24) alongside segmented BS debt lines.
    cf = _companyfacts(
        {
            "Revenues": (
                "USD",
                [
                    _dur(
                        ("2024-01-01", "2024-12-31"),
                        187_442e6,
                        "2025-01-28",
                        form="10-K",
                        accn=accn_24,
                    ),
                    _dur(
                        ("2025-01-01", "2025-12-31"),
                        185_019e6,
                        "2026-01-27",
                        form="10-K",
                        accn=accn_25,
                    ),
                ],
            ),
            "WeightedAverageNumberOfSharesOutstandingBasic": (
                "shares",
                [
                    _dur(
                        ("2024-01-01", "2024-12-31"),
                        1_129e6,
                        "2025-01-28",
                        form="10-K",
                        accn=accn_24,
                    ),
                    _dur(
                        ("2025-01-01", "2025-12-31"),
                        973e6,
                        "2026-01-27",
                        form="10-K",
                        accn=accn_25,
                    ),
                ],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [
                    _dur(
                        ("2024-01-01", "2024-12-31"), 6.37, "2025-01-28", form="10-K", accn=accn_24
                    ),
                    _dur(
                        ("2025-01-01", "2025-12-31"), 3.27, "2026-01-27", form="10-K", accn=accn_25
                    ),
                ],
            ),
            "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities": (
                "USD",
                [
                    _inst("2024-12-31", 131_758e6, "2025-01-28", form="10-K", accn=accn_24),
                    _inst("2025-12-31", 131_574e6, "2026-01-27", form="10-K", accn=accn_25),
                ],
            ),
        },
        cover_shares=[
            _inst("2025-01-20", 1_000e6, "2025-01-28", form="10-K", accn=accn_24),
            _inst("2026-01-20", 950e6, "2026-01-27", form="10-K", accn=accn_25),
        ],
    )
    raw = {
        "Revenues": [
            _dur(("2024-01-01", "2024-12-31"), 187_442e6, "2025-01-28", form="10-K", accn=accn_24),
            _dur(("2025-01-01", "2025-12-31"), 185_019e6, "2026-01-27", form="10-K", accn=accn_25),
        ],
        "WeightedAverageNumberOfSharesOutstandingBasic": [
            _dur(("2024-01-01", "2024-12-31"), 1_129e6, "2025-01-28", form="10-K", accn=accn_24),
            _dur(("2025-01-01", "2025-12-31"), 973e6, "2026-01-27", form="10-K", accn=accn_25),
        ],
        "EarningsPerShareDiluted": [
            _dur(("2024-01-01", "2024-12-31"), 6.37, "2025-01-28", form="10-K", accn=accn_24),
            _dur(("2025-01-01", "2025-12-31"), 3.27, "2026-01-27", form="10-K", accn=accn_25),
        ],
        "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities": [
            _inst("2024-12-31", 131_758e6, "2025-01-28", form="10-K", accn=accn_24),
            _inst("2025-12-31", 131_574e6, "2026-01-27", form="10-K", accn=accn_25),
        ],
        "EntityCommonStockSharesOutstanding": [
            _inst("2025-01-20", 1_000e6, "2025-01-28", form="10-K", accn=accn_24),
            _inst("2026-01-20", 950e6, "2026-01-27", form="10-K", accn=accn_25),
        ],
    }
    subs: SecSubmissions = {
        "sic": "3711",
        "filings": {
            "recent": {
                "form": ["10-K", "10-K"],
                "filingDate": ["2025-01-28", "2026-01-27"],
                "acceptanceDateTime": [
                    "2025-01-28T13:00:00.000Z",
                    "2026-01-27T13:00:00.000Z",
                ],
                "items": ["", ""],
                "accessionNumber": [accn_24, accn_25],
                "primaryDocument": ["gm-20241231.htm", "gm-20251231.htm"],
                "isXBRL": [1, 1],
            },
            "files": [],
        },
    }
    docs = {
        f"{base_24}/index.json": json.dumps(
            {
                "directory": {
                    "item": [{"name": "gm-20241231_htm.xml"}, {"name": "gm-20241231_cal.xml"}]
                }
            }
        ).encode("utf-8"),
        f"{base_24}/gm-20241231_cal.xml": gm_cal,
        f"{base_24}/gm-20241231_htm.xml": _gm_10k_xml(
            "2024-12-31",
            (2_141_000_000, 37_291_000_000, 13_327_000_000, 76_973_000_000, 25_000_000_000),
        ),
        f"{base_25}/index.json": json.dumps(
            {
                "directory": {
                    "item": [{"name": "gm-20251231_htm.xml"}, {"name": "gm-20251231_cal.xml"}]
                }
            }
        ).encode("utf-8"),
        f"{base_25}/gm-20251231_cal.xml": gm_cal,
        f"{base_25}/gm-20251231_htm.xml": _gm_10k_xml(
            "2025-12-31",
            (656_000_000, 35_012_000_000, 15_591_000_000, 79_018_000_000, 26_000_000_000),
        ),
    }
    client = _StubSecClient(
        ticker_map={"GM": cik}, companyfacts={cik: cf}, submissions={cik: subs}, docs=docs
    )
    enriched = enrich_fundamental_raw_facts(
        client,
        raw,
        cf,
        FilingEnrichmentRequest(
            cik=cik,
            window=FilerWindow(cik=cik, predecessors=(), filed_from=None, filed_before=None),
            start=date(2024, 1, 1),
            end=date(2026, 1, 1),
            accepted_forms=frozenset({"10-K", "10-Q"}),
            instrument_id="us_equity:GM",
            sic="3711",
        ),
    )
    periods, _ = extract_fundamental_periods(
        finalize_fundamental_facts(enriched), "GM", date(2024, 1, 1), date(2026, 1, 1)
    )
    annual = {
        p.fiscal_period_end: p for p in periods if p.period_type is FundamentalPeriodType.ANNUAL
    }
    fy24 = annual[date(2024, 12, 31)]
    fy25 = annual[date(2025, 12, 31)]
    assert fy24.short_term_debt == pytest.approx(39_432e6)
    assert fy24.long_term_debt == pytest.approx(90_300e6)
    assert (fy24.short_term_debt or 0.0) + (fy24.long_term_debt or 0.0) == pytest.approx(129_732e6)
    assert fy25.short_term_debt == pytest.approx(35_668e6)
    assert fy25.long_term_debt == pytest.approx(94_609e6)
    assert (fy25.short_term_debt or 0.0) + (fy25.long_term_debt or 0.0) == pytest.approx(130_277e6)


def test_ford_segmented_bs_debt_fy24_fy25_exact() -> None:
    f_cal = _cal_xml(
        [
            (
                "CONSOLIDATEDBALANCESHEETS",
                [
                    ("us-gaap_LiabilitiesCurrent", "us-gaap_DebtCurrent", "1.0"),
                    (
                        "us-gaap_Liabilities",
                        "us-gaap_LongTermDebtAndCapitalLeaseObligations",
                        "1.0",
                    ),
                    ("us-gaap_Liabilities", "us-gaap_LiabilitiesCurrent", "1.0"),
                ],
            )
        ]
    )
    f_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL}>'
        '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="auto24"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000037996</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementBusinessSegmentsAxis">'
        "f:CompanyExcludingFordCreditMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2024-12-31</xbrli:instant></xbrli:period></xbrli:context>"
        '<xbrli:context id="fc24"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000037996</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementBusinessSegmentsAxis">'
        "f:FordCreditMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2024-12-31</xbrli:instant></xbrli:period></xbrli:context>"
        '<xbrli:context id="auto25"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000037996</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementBusinessSegmentsAxis">'
        "f:CompanyExcludingFordCreditMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2025-12-31</xbrli:instant></xbrli:period></xbrli:context>"
        '<xbrli:context id="fc25"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000037996</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementBusinessSegmentsAxis">'
        "f:FordCreditMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2025-12-31</xbrli:instant></xbrli:period></xbrli:context>"
        '<us-gaap:DebtCurrent contextRef="auto24" unitRef="usd">1756000000</us-gaap:DebtCurrent>'
        '<us-gaap:DebtCurrent contextRef="fc24" unitRef="usd">53193000000</us-gaap:DebtCurrent>'
        '<us-gaap:LongTermDebtAndCapitalLeaseObligations contextRef="auto24" unitRef="usd">'
        "18898000000</us-gaap:LongTermDebtAndCapitalLeaseObligations>"
        '<us-gaap:LongTermDebtAndCapitalLeaseObligations contextRef="fc24" unitRef="usd">'
        "84675000000</us-gaap:LongTermDebtAndCapitalLeaseObligations>"
        '<us-gaap:DebtCurrent contextRef="auto25" unitRef="usd">5550000000</us-gaap:DebtCurrent>'
        '<us-gaap:DebtCurrent contextRef="fc25" unitRef="usd">51752000000</us-gaap:DebtCurrent>'
        '<us-gaap:LongTermDebtAndCapitalLeaseObligations contextRef="auto25" unitRef="usd">'
        "16369000000</us-gaap:LongTermDebtAndCapitalLeaseObligations>"
        '<us-gaap:LongTermDebtAndCapitalLeaseObligations contextRef="fc25" unitRef="usd">'
        "89665000000</us-gaap:LongTermDebtAndCapitalLeaseObligations>"
        "</xbrli:xbrl>"
    ).encode("utf-8")
    f_debt = extract_segmented_balance_sheet_debt(
        f_cal,
        f_xml,
        filing=FilingDescriptor(
            cik=37996, form="10-K", filing_date="2026-02-11", accession_number="0000037996-26-15"
        ),
    )
    st_by_end = {e["end"]: e["val"] for e in f_debt["DebtCurrent"]}
    lt_by_end = {e["end"]: e["val"] for e in f_debt["LongTermDebtAndCapitalLeaseObligations"]}
    assert st_by_end["2024-12-31"] + lt_by_end["2024-12-31"] == pytest.approx(158_522e6)
    assert st_by_end["2025-12-31"] + lt_by_end["2025-12-31"] == pytest.approx(163_336e6)


def test_extension_bs_debt_tag_recovers_undimensioned_de_lt_and_rejects_ambiguous() -> None:
    cik = 315189
    accn_26 = "0001104659-26-138268"
    base_26 = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn_26.replace('-', '')}"
    de_cal = _cal_xml(
        [
            (
                "StatementConsolidatedBalanceSheets",
                [
                    ("us-gaap_Liabilities", "us-gaap_DebtCurrent", "1.0"),
                    ("us-gaap_Liabilities", "de_LongTermDebtAndFinanceLeasesNoncurrent", "1.0"),
                ],
            )
        ]
    )
    de_ns = 'xmlns:de="http://www.deere.com/20261101"'
    de_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL} {de_ns}>'
        '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="c25"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000315189</xbrli:identifier>'
        "</xbrli:entity><xbrli:period><xbrli:instant>2025-11-02</xbrli:instant></xbrli:period></xbrli:context>"
        '<xbrli:context id="c26"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000315189</xbrli:identifier>'
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-11-01</xbrli:instant></xbrli:period></xbrli:context>"
        '<de:LongTermDebtAndFinanceLeasesNoncurrent contextRef="c25" unitRef="usd">'
        "43544000000</de:LongTermDebtAndFinanceLeasesNoncurrent>"
        '<de:LongTermDebtAndFinanceLeasesNoncurrent contextRef="c26" unitRef="usd">'
        "40612000000</de:LongTermDebtAndFinanceLeasesNoncurrent>"
        '<de:LongTermDebtAndFinanceLeasesNoncurrent contextRef="c26" unitRef="usd">'
        "40612000000</de:LongTermDebtAndFinanceLeasesNoncurrent>"
        "</xbrli:xbrl>"
    ).encode("utf-8")
    filing = FilingDescriptor(
        cik=cik, form="10-K", filing_date="2026-12-17", accession_number=accn_26
    )

    # Without _cal.xml, extension tags are never extracted.
    assert extract_segmented_balance_sheet_debt(None, de_xml, filing=filing) == {}

    # Conflicting duplicate values for the same extension tag are rejected.
    conflict_xml = de_xml.replace(
        b"40612000000</de:LongTermDebtAndFinanceLeasesNoncurrent></xbrli:xbrl>",
        b"40999000000</de:LongTermDebtAndFinanceLeasesNoncurrent></xbrli:xbrl>",
    )
    conflict_out = extract_segmented_balance_sheet_debt(
        de_cal, conflict_xml, filing=filing, include_short_term=False, include_long_term=True
    )
    assert [e["end"] for e in conflict_out["LongTermDebtAndFinanceLeasesNoncurrent"]] == [
        "2025-11-02"
    ]

    # Standard us-gaap fact wins over an extension tag sharing the same local name.
    both_xml = de_xml.replace(
        b"</xbrli:xbrl>",
        b'<us-gaap:LongTermDebtAndFinanceLeasesNoncurrent contextRef="c26" unitRef="usd">'
        b"40100000000</us-gaap:LongTermDebtAndFinanceLeasesNoncurrent></xbrli:xbrl>",
    )
    both_out = extract_segmented_balance_sheet_debt(
        de_cal, both_xml, filing=filing, include_short_term=False, include_long_term=True
    )
    assert [e["end"] for e in both_out["LongTermDebtAndFinanceLeasesNoncurrent"]] == ["2025-11-02"]

    # Unbound prefix, DEI/SRT/prefixless cal arcs, non-1.0 weights, and <=0 values are rejected.
    spoof_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL} '
        'xmlns:evil="http://evil.example/2026" xmlns:de="http://www.deere.com/20261101">'
        '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="c"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000315189</xbrli:identifier>'
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-11-01</xbrli:instant></xbrli:period></xbrli:context>"
        '<evil:LongTermDebtAndFinanceLeasesNoncurrent contextRef="c" unitRef="usd">'
        "777000000</evil:LongTermDebtAndFinanceLeasesNoncurrent>"
        '<dei:LongTermDebtAndFinanceLeasesNoncurrent contextRef="c" unitRef="usd">'
        "888000000</dei:LongTermDebtAndFinanceLeasesNoncurrent>"
        '<srt:LongTermDebtAndFinanceLeasesNoncurrent contextRef="c" unitRef="usd">'
        "999000000</srt:LongTermDebtAndFinanceLeasesNoncurrent>"
        '<de:LongTermDebtAndFinanceLeasesNoncurrent contextRef="c" unitRef="usd">'
        "0</de:LongTermDebtAndFinanceLeasesNoncurrent>"
        '<de:LongTermNotesPayable contextRef="c" unitRef="usd">-100</de:LongTermNotesPayable>'
        "</xbrli:xbrl>"
    ).encode("utf-8")
    spoof_cal = _cal_xml(
        [
            (
                "StatementConsolidatedBalanceSheets",
                [
                    ("us-gaap_Liabilities", "de_LongTermDebtAndFinanceLeasesNoncurrent", "1.0"),
                    ("us-gaap_Liabilities", "dei_LongTermDebtAndFinanceLeasesNoncurrent", "1.0"),
                    ("us-gaap_Liabilities", "srt_LongTermDebtAndFinanceLeasesNoncurrent", "1.0"),
                    ("us-gaap_Liabilities", "LongTermDebtAndFinanceLeasesNoncurrent", "1.0"),
                    ("us-gaap_Liabilities", "de_LongTermNotesPayable", "0.5"),
                ],
            )
        ]
    )
    assert extract_segmented_balance_sheet_debt(spoof_cal, spoof_xml, filing=filing) == {}

    # Conflicting segmented us-gaap debt blocks fallback to an undimensioned extension tag.
    seg_conflict_cal = _cal_xml(
        [
            (
                "StatementConsolidatedBalanceSheets",
                [
                    (
                        "us-gaap_Liabilities",
                        "us-gaap_LongTermDebtAndFinanceLeasesNoncurrent",
                        "1.0",
                    ),
                    ("us-gaap_Liabilities", "de_LongTermDebtAndFinanceLeasesNoncurrent", "1.0"),
                ],
            )
        ]
    )
    seg_conflict_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL} {de_ns}>'
        '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="c"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000315189</xbrli:identifier>'
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-11-01</xbrli:instant></xbrli:period></xbrli:context>"
        '<xbrli:context id="s"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000315189</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementBusinessSegmentsAxis">'
        "cat:FinancialProductsMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-11-01</xbrli:instant></xbrli:period></xbrli:context>"
        '<us-gaap:LongTermDebtAndFinanceLeasesNoncurrent contextRef="s" unitRef="usd">'
        "100</us-gaap:LongTermDebtAndFinanceLeasesNoncurrent>"
        '<us-gaap:LongTermDebtAndFinanceLeasesNoncurrent contextRef="s" unitRef="usd">'
        "200</us-gaap:LongTermDebtAndFinanceLeasesNoncurrent>"
        '<de:LongTermDebtAndFinanceLeasesNoncurrent contextRef="c" unitRef="usd">'
        "999000000</de:LongTermDebtAndFinanceLeasesNoncurrent>"
        "</xbrli:xbrl>"
    ).encode("utf-8")
    assert (
        extract_segmented_balance_sheet_debt(seg_conflict_cal, seg_conflict_xml, filing=filing)
        == {}
    )

    # Multi-extension-prefix ambiguity on the same local name is rejected.
    multi_cal = _cal_xml(
        [
            (
                "StatementConsolidatedBalanceSheets",
                [
                    ("us-gaap_Liabilities", "de_LongTermDebtAndFinanceLeasesNoncurrent", "1.0"),
                    ("us-gaap_Liabilities", "alt_LongTermDebtAndFinanceLeasesNoncurrent", "1.0"),
                ],
            )
        ]
    )
    multi_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL} {de_ns} '
        'xmlns:alt="http://alt.example/20261101">'
        '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="c"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000315189</xbrli:identifier>'
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-11-01</xbrli:instant></xbrli:period></xbrli:context>"
        '<de:LongTermDebtAndFinanceLeasesNoncurrent contextRef="c" unitRef="usd">'
        "40612000000</de:LongTermDebtAndFinanceLeasesNoncurrent>"
        '<alt:LongTermDebtAndFinanceLeasesNoncurrent contextRef="c" unitRef="usd">'
        "40612000000</alt:LongTermDebtAndFinanceLeasesNoncurrent>"
        "</xbrli:xbrl>"
    ).encode("utf-8")
    assert extract_segmented_balance_sheet_debt(multi_cal, multi_xml, filing=filing) == {}

    # Extension short-term debt under LiabilitiesCurrent is also recovered cleanly.
    ext_st_cal = _cal_xml(
        [
            (
                "StatementConsolidatedBalanceSheets",
                [("us-gaap_LiabilitiesCurrent", "de_ShortTermBorrowings", "1.0")],
            )
        ]
    )
    ext_st_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL} {de_ns}>'
        '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="c"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000315189</xbrli:identifier>'
        "</xbrli:entity><xbrli:period><xbrli:instant>2026-11-01</xbrli:instant></xbrli:period></xbrli:context>"
        '<de:ShortTermBorrowings contextRef="c" unitRef="usd">1234000000</de:ShortTermBorrowings>'
        "</xbrli:xbrl>"
    ).encode("utf-8")
    ext_st_out = extract_segmented_balance_sheet_debt(
        ext_st_cal, ext_st_xml, filing=filing, include_short_term=True, include_long_term=False
    )
    assert ext_st_out["ShortTermBorrowings"][0]["val"] == pytest.approx(1_234e6)

    # End-to-end enrichment recovers DE FY26 LT debt alongside DebtCurrent.
    cf = _companyfacts(
        {
            "Revenues": (
                "USD",
                [
                    _dur(
                        ("2025-11-03", "2026-11-01"),
                        50_000e6,
                        "2026-12-17",
                        form="10-K",
                        accn=accn_26,
                    )
                ],
            ),
            "WeightedAverageNumberOfSharesOutstandingBasic": (
                "shares",
                [
                    _dur(
                        ("2025-11-03", "2026-11-01"), 270e6, "2026-12-17", form="10-K", accn=accn_26
                    )
                ],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [_dur(("2025-11-03", "2026-11-01"), 20.0, "2026-12-17", form="10-K", accn=accn_26)],
            ),
            "DebtCurrent": (
                "USD",
                [_inst("2026-11-01", 15_102e6, "2026-12-17", form="10-K", accn=accn_26)],
            ),
        },
        cover_shares=[_inst("2026-12-01", 270e6, "2026-12-17", form="10-K", accn=accn_26)],
    )
    raw = {
        "Revenues": [
            _dur(("2025-11-03", "2026-11-01"), 50_000e6, "2026-12-17", form="10-K", accn=accn_26)
        ],
        "WeightedAverageNumberOfSharesOutstandingBasic": [
            _dur(("2025-11-03", "2026-11-01"), 270e6, "2026-12-17", form="10-K", accn=accn_26)
        ],
        "EarningsPerShareDiluted": [
            _dur(("2025-11-03", "2026-11-01"), 20.0, "2026-12-17", form="10-K", accn=accn_26)
        ],
        "DebtCurrent": [_inst("2026-11-01", 15_102e6, "2026-12-17", form="10-K", accn=accn_26)],
        "EntityCommonStockSharesOutstanding": [
            _inst("2026-12-01", 270e6, "2026-12-17", form="10-K", accn=accn_26)
        ],
    }
    subs: SecSubmissions = {
        "sic": "3523",
        "filings": {
            "recent": {
                "form": ["10-K"],
                "filingDate": ["2026-12-17"],
                "acceptanceDateTime": ["2026-12-17T21:00:00.000Z"],
                "items": [""],
                "accessionNumber": [accn_26],
                "primaryDocument": ["de-20261101x10k.htm"],
                "isXBRL": [1],
            },
            "files": [],
        },
    }
    docs = {
        f"{base_26}/index.json": json.dumps(
            {
                "directory": {
                    "item": [{"name": "de-20261101x10k_htm.xml"}, {"name": "de-20261101_cal.xml"}]
                }
            }
        ).encode("utf-8"),
        f"{base_26}/de-20261101_cal.xml": de_cal,
        f"{base_26}/de-20261101x10k_htm.xml": de_xml,
    }
    client = _StubSecClient(
        ticker_map={"DE": cik}, companyfacts={cik: cf}, submissions={cik: subs}, docs=docs
    )
    enriched = enrich_fundamental_raw_facts(
        client,
        raw,
        cf,
        FilingEnrichmentRequest(
            cik=cik,
            window=FilerWindow(cik=cik, predecessors=(), filed_from=None, filed_before=None),
            start=date(2025, 1, 1),
            end=date(2026, 12, 31),
            accepted_forms=frozenset({"10-K", "10-Q"}),
            instrument_id="us_equity:DE",
            sic="3523",
        ),
    )
    periods, _ = extract_fundamental_periods(
        finalize_fundamental_facts(enriched), "DE", date(2025, 1, 1), date(2026, 12, 31)
    )
    fy26 = [p for p in periods if p.period_type is FundamentalPeriodType.ANNUAL][0]
    assert fy26.short_term_debt == pytest.approx(15_102e6)
    assert fy26.long_term_debt == pytest.approx(40_612e6)
    assert (fy26.short_term_debt or 0.0) + (fy26.long_term_debt or 0.0) == pytest.approx(55_714e6)


def test_pcar_and_asset_manager_unmapped_debt_structures_stay_empty() -> None:
    # PCAR: no _cal.xml, custom pcar:CommercialPaperAndBankLoans + mixed us-gaap:NotesPayable.
    pcar_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL} '
        'xmlns:pcar="http://paccar.com/20251231">'
        '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="c"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000075362</xbrli:identifier>'
        "</xbrli:entity><xbrli:period><xbrli:instant>2025-12-31</xbrli:instant></xbrli:period></xbrli:context>"
        '<pcar:CommercialPaperAndBankLoans contextRef="c" unitRef="usd">'
        "4989500000</pcar:CommercialPaperAndBankLoans>"
        '<us-gaap:NotesPayable contextRef="c" unitRef="usd">10646800000</us-gaap:NotesPayable>'
        "</xbrli:xbrl>"
    ).encode("utf-8")
    assert (
        extract_segmented_balance_sheet_debt(
            None,
            pcar_xml,
            filing=FilingDescriptor(
                cik=75362, form="10-K", filing_date="2026-02-18", accession_number="pcar-25"
            ),
        )
        == {}
    )

    # Asset manager (ARES-like): unclassified BS, LongTermDebt dimensioned on
    # ConsolidatedEntitiesAxis plus custom VIE tags (FundBorrowings, CollateralizedLoanObligations).
    ares_cal = _cal_xml(
        [
            (
                "ConsolidatedStatementsofFinancialCondition",
                [
                    ("us-gaap_Liabilities", "us-gaap_LongTermDebt", "1.0"),
                    ("us-gaap_Liabilities", "ares_FundBorrowings", "1.0"),
                    ("us-gaap_Liabilities", "ares_CollateralizedLoanObligations", "1.0"),
                ],
            )
        ]
    )
    ares_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><xbrli:xbrl {_NS_DECL} '
        'xmlns:ares="http://aresmgmt.com/20251231">'
        '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:context id="exvie"><xbrli:entity>'
        '<xbrli:identifier scheme="http://www.sec.gov/CIK">0001176948</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="srt:ConsolidatedEntitiesAxis">'
        "us-gaap:ConsolidatedEntityExcludingVieMember</xbrldi:explicitMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2025-12-31</xbrli:instant></xbrli:period></xbrli:context>"
        '<us-gaap:LongTermDebt contextRef="exvie" unitRef="usd">3941415000</us-gaap:LongTermDebt>'
        '<ares:FundBorrowings contextRef="exvie" unitRef="usd">2251780000</ares:FundBorrowings>'
        '<ares:CollateralizedLoanObligations contextRef="exvie" unitRef="usd">'
        "7359072000</ares:CollateralizedLoanObligations>"
        "</xbrli:xbrl>"
    ).encode("utf-8")
    assert (
        extract_segmented_balance_sheet_debt(
            ares_cal,
            ares_xml,
            filing=FilingDescriptor(
                cik=1176948, form="10-K", filing_date="2026-02-25", accession_number="ares-25"
            ),
        )
        == {}
    )
