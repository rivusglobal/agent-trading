"""Unit and fixture tests for deterministic standard company analysis."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rivus.core.market_data.fields.ingestion.sec.types import (
    FundamentalPeriodType,
    SecCompanyMetadata,
    SecFundamentalPeriod,
    SecFundamentalsBundle,
    SecSplitEvent,
)
from rivus.core.market_data.fundamentals.company_analysis import (
    COMPARISON_LINE_DISCLAIMER,
    NO_ADVICE_NOTICE,
    PAST_GROWTH_ONLY_NOTICE,
    AnalysisArea,
    AnalysisCheck,
    AnalysisStatus,
    CheckState,
    CompanyAnalysisInput,
    CompanyAnalysisReport,
    CompanyKind,
    DailyClosePoint,
    DrawdownHistoryModel,
    Form4TradeRecord,
    HeadlineBusinessBranch,
    HeadlinePriceBranch,
    Institutional13fObservation,
    MarkedDrawdown,
    MissingSourceNotice,
    OwnershipInputs,
    OwnershipSummary,
    PeerCompanyInput,
    PriceBridgeBranch,
    QuarterlyMetricKind,
    ShareCountObservation,
    ShortInterestObservation,
    _build_owners_and_history_areas,
    _cover_shares_at,
    _fmt_dm,
    _format_ownership_sentence,
    _format_price_copy,
    _Funds13fSummary,
    _PriceHeadlineState,
    _ShortSummary,
    assert_no_forbidden_language,
    build_company_analysis,
    classify_company_kind,
    has_forbidden_prose,
)

UTC = timezone.utc
DEFAULT_AS_OF = datetime(2026, 12, 24, 23, 59, tzinfo=UTC)


def _daily_series(
    start: date,
    end: date,
    fn,
) -> tuple[DailyClosePoint, ...]:
    points: list[DailyClosePoint] = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            points.append(DailyClosePoint(day=cur, close=round(float(fn(cur)), 4)))
        cur += timedelta(days=1)
    return tuple(points)


def _area(report: CompanyAnalysisReport, key: str) -> AnalysisArea:
    for area in report.areas:
        if area.key == key:
            return area
    raise KeyError(key)


def _check(report: CompanyAnalysisReport, area_key: str, check_key: str) -> AnalysisCheck:
    for chk in _area(report, area_key).checks:
        if chk.key == check_key:
            return chk
    raise KeyError((area_key, check_key))


def _assert_clean_report_invariants(report: CompanyAnalysisReport) -> None:
    assert report.no_advice_notice == NO_ADVICE_NOTICE
    assert report.past_growth_only_notice == PAST_GROWTH_ONLY_NOTICE
    assert not has_forbidden_prose(report.headline.headline, allowed_names=(report.company_name,))
    assert not has_forbidden_prose(report.headline.note, allowed_names=(report.company_name,))
    assert not has_forbidden_prose(report.owners.summary_text, allowed_names=(report.company_name,))
    assert any(n.source == "analyst_forecasts" for n in report.missing_sources)
    if report.price_chart.comparison_line_label is not None:
        assert COMPARISON_LINE_DISCLAIMER in report.price_chart.comparison_line_label
    for area in report.areas:
        if area.applicable and area.counted_count is not None and area.met_count is not None:
            counted = [c for c in area.checks if c.state in (CheckState.MET, CheckState.NOT_MET)]
            met = [c for c in counted if c.state is CheckState.MET]
            assert area.counted_count == len(counted)
            assert area.met_count == len(met)
        for chk in area.checks:
            if chk.value is not None:
                assert math.isfinite(chk.value)
    if report.price_bridge.parts and report.price_bridge.total_multiplier is not None:
        product = math.prod(p.multiplier for p in report.price_bridge.parts)
        assert product == pytest.approx(report.price_bridge.total_multiplier, rel=1e-3)


def _make_apple_fixture() -> CompanyAnalysisInput:
    """Realistic 10-year Apple fixture matching Design A & build-spec reference figures."""
    meta = SecCompanyMetadata(sic="3571", sic_description="Electronic Computers")
    splits = (
        SecSplitEvent(
            split_accepted_at=datetime(2020, 10, 30, 21, 0, tzinfo=UTC),
            split_filing_date=date(2020, 10, 30),
            ratio=4.0,
        ),
    )
    # 10 fiscal years FY2017..FY2026 (Sep fiscal year end); split-adjusted shares in 2026 basis.
    # FY2026: rev 446.9B, net profit 132.2B, total debt 80.1B (st 12.1 + lt 68.0), cash 56.7B
    # -> net debt = 23.4B (20.9% of 112.1B equity), ROCE = 132.2 / 192.2 = 68.8%.
    # Interest expense stops after FY2023 (None in FY2024..FY2026).
    annual_specs = [
        (2017, 229.2, 61.3, 48.4, 21.0, 18.5, 97.2, 74.2, 134.0, 0.60, 2.3),
        (2018, 265.6, 70.9, 59.5, 20.0, 20.7, 93.7, 66.3, 107.1, 0.68, 3.2),
        (2019, 260.2, 63.9, 55.3, 18.6, 16.2, 91.8, 100.6, 90.5, 0.75, 3.6),
        (2020, 274.5, 66.3, 57.4, 17.5, 13.8, 98.7, 90.9, 65.3, 0.80, 2.9),
        (2021, 365.8, 108.9, 94.7, 16.9, 15.6, 109.1, 62.6, 63.1, 0.85, 2.6),
        (2022, 394.3, 119.4, 99.8, 16.3, 21.1, 98.9, 48.3, 50.7, 0.90, 2.9),
        (2023, 383.3, 114.3, 97.0, 15.8, 15.8, 95.3, 61.6, 62.1, 0.94, 3.9),
        (2024, 391.0, 123.2, 101.2, 15.4, 20.8, 85.8, 65.2, 72.0, 0.98, None),
        (2025, 408.0, 129.0, 112.0, 15.1, 16.0, 76.0, 60.0, 92.0, 1.00, None),
        (2026, 446.9, 146.0, 132.2, 14.94, 12.1, 68.0, 56.7, 112.1, 1.04, None),
    ]
    periods: list[SecFundamentalPeriod] = []
    for fy, rev, op, np_, sh, st_d, lt_d, cash, eq, dps, interest in annual_specs:
        # Store pre-split raw figures prior to 2020-08-31 so PIT split adjustment is exercised!
        pre_split = fy < 2020
        sh_raw = (sh * 1e9) / 4.0 if pre_split else sh * 1e9
        dps_raw = dps * 4.0 if pre_split else dps
        eps_raw = (np_ / sh) * (4.0 if pre_split else 1.0)
        fend = date(fy, 9, 28)
        fdate = date(fy, 11, 2)
        acc = datetime(fy, 11, 2, 21, 0, tzinfo=UTC)
        for ptype in (FundamentalPeriodType.ANNUAL, FundamentalPeriodType.TTM):
            periods.append(
                SecFundamentalPeriod(
                    instrument_id="us_equity:AAPL",
                    period_type=ptype,
                    form="10-K",
                    fiscal_period_end=fend,
                    filing_date=fdate,
                    accepted_at=acc,
                    split_basis_verified=True,
                    revenue=rev * 1e9,
                    operating_profit=op * 1e9,
                    net_profit=np_ * 1e9,
                    diluted_eps=eps_raw,
                    diluted_shares=sh_raw,
                    interest_cost=None if interest is None else interest * 1e9,
                    operating_cash_flow=(np_ * 1.15) * 1e9,
                    capital_spending=(rev * 0.03) * 1e9,
                    current_assets=155.0 * 1e9,
                    total_assets=365.0 * 1e9,
                    current_liabilities=130.0 * 1e9,
                    total_liabilities=(365.0 - eq) * 1e9,
                    short_term_debt=st_d * 1e9,
                    long_term_debt=lt_d * 1e9,
                    cash_and_short_term_investments=cash * 1e9,
                    equity=eq * 1e9,
                    dividends_per_share=dps_raw,
                )
            )
    # 16 quarters (2022-12 .. 2026-09) so 12 YoY comparisons exist, with Q4 FY26 fastest growth.
    quarter_revs = {
        (2022, 12): 117.2,
        (2023, 3): 94.8,
        (2023, 6): 81.8,
        (2023, 9): 89.5,
        (2023, 12): 119.6,
        (2024, 3): 90.8,
        (2024, 6): 85.8,
        (2024, 9): 94.9,
        (2024, 12): 122.0,
        (2025, 3): 95.0,
        (2025, 6): 91.0,
        (2025, 9): 100.0,
        (2025, 12): 131.0,
        (2026, 3): 103.5,
        (2026, 6): 100.4,
        (2026, 9): 112.0,
    }
    for (yr, mo), qrev in sorted(quarter_revs.items()):
        fend = date(yr, mo, 28)
        fdate = fend + timedelta(days=34)
        periods.append(
            SecFundamentalPeriod(
                instrument_id="us_equity:AAPL",
                period_type=FundamentalPeriodType.QUARTERLY,
                form="10-Q" if mo != 9 else "10-K",
                fiscal_period_end=fend,
                filing_date=fdate,
                accepted_at=datetime(fdate.year, fdate.month, fdate.day, 21, 0, tzinfo=UTC),
                split_basis_verified=True,
                revenue=qrev * 1e9,
                operating_profit=qrev * 0.32 * 1e9,
                net_profit=qrev * 0.28 * 1e9,
                diluted_eps=(qrev * 0.28) / 15.0,
                diluted_shares=15.0e9,
            )
        )

    bundle = SecFundamentalsBundle(
        periods=tuple(periods),
        splits=splits,
        company_metadata=meta,
    )

    def _aapl_price(d: date) -> float:
        # Smooth rise from $38 in 2017 to $258 in Dec 2026 with two 20%+ drawdowns
        years = (d - date(2017, 1, 3)).days / 365.25
        base = 38.0 * (1.22**years)
        if date(2020, 2, 20) <= d <= date(2020, 5, 15):
            base *= 0.72
        if date(2022, 1, 4) <= d <= date(2023, 2, 1):
            base *= 0.74
        return base

    daily = _daily_series(date(2017, 1, 3), date(2026, 12, 23), _aapl_price)
    # Cover-page shares
    cover = (
        ShareCountObservation(
            shares=14.85e9,
            period_end=date(2026, 9, 28),
            filing_date=date(2026, 11, 2),
        ),
    )
    # Ownership: 8 distinct sellers (code S/D) + ignored F/M/A/G + 13F stock-only + FINRA short.
    form4 = tuple(
        Form4TradeRecord(
            reporting_owner_id=f"insider-{i}",
            transaction_date=date(2026, 4 + (i % 6), 10),
            filing_date=date(2026, 4 + (i % 6), 12),
            accepted_at=datetime(2026, 4 + (i % 6), 12, 21, 0, tzinfo=UTC),
            transaction_code="S",
            acquired_disposed_code="D",
            shares=140_000.0,
            price_per_share=254.7321428,
        )
        for i in range(8)
    ) + (
        # Non-open-market transactions that MUST be excluded
        Form4TradeRecord(
            reporting_owner_id="ceo-grant",
            transaction_date=date(2026, 10, 1),
            filing_date=date(2026, 10, 3),
            accepted_at=datetime(2026, 10, 3, 21, 0, tzinfo=UTC),
            transaction_code="A",
            acquired_disposed_code="A",
            shares=500_000.0,
            price_per_share=0.0,
        ),
        Form4TradeRecord(
            reporting_owner_id="cfo-tax-withhold",
            transaction_date=date(2026, 10, 2),
            filing_date=date(2026, 10, 4),
            accepted_at=datetime(2026, 10, 4, 21, 0, tzinfo=UTC),
            transaction_code="F",
            acquired_disposed_code="D",
            shares=200_000.0,
            price_per_share=255.0,
        ),
        Form4TradeRecord(
            reporting_owner_id="vp-option-exercise",
            transaction_date=date(2026, 10, 5),
            filing_date=date(2026, 10, 7),
            accepted_at=datetime(2026, 10, 7, 21, 0, tzinfo=UTC),
            transaction_code="M",
            acquired_disposed_code="A",
            shares=300_000.0,
            price_per_share=100.0,
        ),
        Form4TradeRecord(
            reporting_owner_id="director-gift",
            transaction_date=date(2026, 10, 6),
            filing_date=date(2026, 10, 8),
            accepted_at=datetime(2026, 10, 8, 21, 0, tzinfo=UTC),
            transaction_code="G",
            acquired_disposed_code="D",
            shares=50_000.0,
            price_per_share=255.0,
        ),
    )
    inst_13f = (
        Institutional13fObservation(
            quarter_end=date(2025, 9, 30),
            available_date=date(2025, 11, 14),
            shares_held=9.55e9,
            holder_count=3410,
            includes_options=False,
            split_adjusted=True,
        ),
        Institutional13fObservation(
            quarter_end=date(2026, 9, 30),
            available_date=date(2026, 11, 14),
            shares_held=9.6822e9,
            holder_count=3512,
            includes_options=False,
            split_adjusted=True,
        ),
    )
    short = (
        ShortInterestObservation(settlement_date=date(2025, 12, 15), short_shares=150e6),
        ShortInterestObservation(settlement_date=date(2026, 12, 15), short_shares=163.35e6),
    )
    peers = (
        _simple_peer(
            ("DELL", "Dell Technologies Inc.", "3571"),
            (95e9, 88e9, 4.5e9, 0.72e9, 130.0),
        ),
        _simple_peer(
            ("HPQ", "HP Inc.", "3571"),
            (55e9, 53e9, 3.1e9, 0.95e9, 36.0),
        ),
    )
    return CompanyAnalysisInput(
        ticker="AAPL",
        company_name="Apple Inc.",
        bundle=bundle,
        daily_closes=daily,
        price_source="Stored daily closes",
        as_of=DEFAULT_AS_OF,
        shares_on_cover=cover,
        peers=peers,
        ownership=OwnershipInputs(
            form4_trades=form4,
            institutional_13f=inst_13f,
            short_interest=short,
        ),
        dividend_payer_yields=(0.004, 0.008, 0.015, 0.025, 0.038, 0.045),
    )


def _simple_peer(
    identity: tuple[str, str, str],
    metrics: tuple[float, float, float, float, float],
    *,
    period_end: date = date(2026, 9, 30),
) -> PeerCompanyInput:
    ticker, name, sic = identity
    rev_now, rev_prev, net_profit, shares, close = metrics
    filing_date = period_end + timedelta(days=35)
    prev_end = date(period_end.year - 1, period_end.month, min(period_end.day, 28))
    prev_filing = prev_end + timedelta(days=35)
    meta = SecCompanyMetadata(sic=sic, sic_description="Peer SIC")
    p_prev = SecFundamentalPeriod(
        instrument_id=f"us_equity:{ticker}",
        period_type=FundamentalPeriodType.TTM,
        form="10-Q",
        fiscal_period_end=prev_end,
        filing_date=prev_filing,
        accepted_at=datetime(prev_filing.year, prev_filing.month, prev_filing.day, 21, tzinfo=UTC),
        split_basis_verified=True,
        revenue=rev_prev,
        net_profit=net_profit * 0.92,
        diluted_eps=(net_profit * 0.92) / shares,
        diluted_shares=shares,
    )
    p_now = SecFundamentalPeriod(
        instrument_id=f"us_equity:{ticker}",
        period_type=FundamentalPeriodType.TTM,
        form="10-Q",
        fiscal_period_end=period_end,
        filing_date=filing_date,
        accepted_at=datetime(filing_date.year, filing_date.month, filing_date.day, 21, tzinfo=UTC),
        split_basis_verified=True,
        revenue=rev_now,
        net_profit=net_profit,
        diluted_eps=net_profit / shares,
        diluted_shares=shares,
    )
    return PeerCompanyInput(
        ticker=ticker,
        company_name=name,
        bundle=SecFundamentalsBundle(
            periods=(p_prev, p_now),
            splits=(),
            company_metadata=meta,
        ),
        latest_close=close,
        price_date=date(2026, 12, 23),
    )


def _make_jpm_bank_fixture() -> CompanyAnalysisInput:
    """JPMorgan (SIC 6021) bank fixture with Q3 rolling TTM, B3 profit jump, and stale peer."""
    meta = SecCompanyMetadata(sic="6021", sic_description="National Commercial Banks")
    periods: list[SecFundamentalPeriod] = []
    # 10 annual Dec periods 2016..2025 + rolling 2026-09 TTM
    for idx, fy in enumerate(range(2016, 2026)):
        rev = (95.0 + idx * 9.0) * 1e9
        np_ = (24.0 + idx * 3.8) * 1e9
        sh = (3.6 - idx * 0.08) * 1e9
        eq = (254.0 + idx * 12.0) * 1e9
        dps = 1.88 + idx * 0.35
        fend = date(fy, 12, 31)
        fdate = date(fy + 1, 2, 18)
        acc = datetime(fdate.year, fdate.month, fdate.day, 21, tzinfo=UTC)
        for ptype in (FundamentalPeriodType.ANNUAL, FundamentalPeriodType.TTM):
            periods.append(
                SecFundamentalPeriod(
                    instrument_id="us_equity:JPM",
                    period_type=ptype,
                    form="10-K",
                    fiscal_period_end=fend,
                    filing_date=fdate,
                    accepted_at=acc,
                    split_basis_verified=True,
                    revenue=rev,
                    net_profit=np_,
                    diluted_eps=np_ / sh,
                    diluted_shares=sh,
                    total_assets=eq * 12.0,
                    total_liabilities=eq * 11.0,
                    equity=eq,
                    dividends_per_share=dps,
                )
            )
    # Latest rolling TTM to Sep 2026
    periods.append(
        SecFundamentalPeriod(
            instrument_id="us_equity:JPM",
            period_type=FundamentalPeriodType.TTM,
            form="10-Q",
            fiscal_period_end=date(2026, 9, 30),
            filing_date=date(2026, 11, 1),
            accepted_at=datetime(2026, 11, 1, 21, tzinfo=UTC),
            split_basis_verified=True,
            revenue=182.0 * 1e9,
            net_profit=61.0 * 1e9,
            diluted_eps=61.0 / 2.80,
            diluted_shares=2.80 * 1e9,
            total_assets=4_200.0 * 1e9,
            total_liabilities=3_840.0 * 1e9,
            equity=360.0 * 1e9,
            dividends_per_share=5.20,
        )
    )
    # 16 quarters with a single big profit jump in 2026-06 (triggers B3)
    for yr in (2023, 2024, 2025, 2026):
        for mo in (3, 6, 9, 12):
            if yr == 2026 and mo == 12:
                continue
            fend = date(yr, mo, 30 if mo in (6, 9) else 31)
            fdate = fend + timedelta(days=34)
            q_np = 13.0 * 1e9
            if yr == 2026 and mo == 6:
                q_np = 20.5 * 1e9  # +7.5B jump = dominant single-quarter share of trailing +8B gain
            elif yr == 2026 and mo in (3, 9):
                q_np = 13.2 * 1e9
            periods.append(
                SecFundamentalPeriod(
                    instrument_id="us_equity:JPM",
                    period_type=FundamentalPeriodType.QUARTERLY,
                    form="10-Q" if mo != 12 else "10-K",
                    fiscal_period_end=fend,
                    filing_date=fdate,
                    accepted_at=datetime(fdate.year, fdate.month, fdate.day, 21, tzinfo=UTC),
                    split_basis_verified=True,
                    revenue=45.0 * 1e9,
                    net_profit=q_np,
                    diluted_eps=q_np / 2.80e9,
                    diluted_shares=2.80e9,
                )
            )

    bundle = SecFundamentalsBundle(
        periods=tuple(periods),
        splits=(),
        company_metadata=meta,
    )
    daily = _daily_series(
        date(2017, 1, 3),
        date(2026, 12, 23),
        lambda d: 85.0 * (1.13 ** ((d - date(2017, 1, 3)).days / 365.25)),
    )
    peers = (
        _simple_peer(
            ("BAC", "Bank of America", "6021"),
            (104e9, 98e9, 27e9, 7.8e9, 44.0),
        ),
        _simple_peer(
            ("C", "Citigroup Inc.", "6021"),
            (80e9, 78e9, 13e9, 1.9e9, 70.0),
            period_end=date(2025, 12, 31),  # stale > 220 days
        ),
    )
    return CompanyAnalysisInput(
        ticker="JPM",
        company_name="JPMorgan Chase & Co.",
        bundle=bundle,
        daily_closes=daily,
        as_of=DEFAULT_AS_OF,
        peers=peers,
    )


def test_apple_fixture_design_a_and_seven_areas() -> None:
    report = build_company_analysis(_make_apple_fixture())
    _assert_clean_report_invariants(report)

    # Apple stopped reporting interest expense after FY2023 -> PARTIAL (one missing check)
    assert report.status is AnalysisStatus.PARTIAL
    assert report.company_kind is CompanyKind.GENERAL
    assert report.headline.business_branch is HeadlineBusinessBranch.B2_FASTEST_REVENUE
    assert report.yearly_table.phone_column_count == 5
    assert len(report.yearly_table.columns) == 10
    assert report.yearly_table.fiscal_year_end_month == "September"
    assert report.yearly_table.is_rolling_latest is False

    # Net debt 23.4B / 112.1B = 20.9% (<40% MET) and ROCE 132.2 / (80.1 + 112.1) = 68.8% (>15% MET)
    nd_chk = _check(report, "health", "net_debt_to_equity_under_40")
    assert nd_chk.state is CheckState.MET
    assert nd_chk.value == pytest.approx(23.4 / 112.1, rel=1e-3)

    roce_chk = _check(report, "profitability", "roce_above_15")
    assert roce_chk.state is CheckState.MET
    assert roce_chk.value == pytest.approx(132.2 / (80.1 + 112.1), rel=1e-3)

    # Interest expense stopped after FY2023 -> MISSING, never 0 or NOT_MET
    ic_chk = _check(report, "health", "interest_coverage_3x")
    assert ic_chk.state is CheckState.MISSING
    assert ic_chk.value is None

    # 4-part general price bridge reconciles to total price multiplier
    assert report.price_bridge.branch is PriceBridgeBranch.GENERAL_PE
    assert len(report.price_bridge.parts) == 4
    assert [p.name for p in report.price_bridge.parts] == [
        "revenue",
        "net margin",
        "from fewer shares",
        "P/E",
    ]

    # Form 4 open-market P/S only: 8 distinct sellers, ignoring A/F/M/G rows
    assert report.owners.insiders_available is True
    assert report.owners.insiders_sells is not None
    assert report.owners.insiders_sells.people_count == 8
    assert report.owners.insiders_sells.notional_usd == pytest.approx(285.3e6, rel=1e-3)
    assert report.owners.insiders_buys is not None
    assert report.owners.insiders_buys.people_count == 0

    # 13F stock-only (~65.2% of 14.85B cover shares) and FINRA short interest (~1.1%)
    assert report.owners.funds_available is True
    assert report.owners.funds_share_of_all == pytest.approx(0.652, abs=1e-3)
    assert report.owners.short_available is True
    assert report.owners.short_share_of_all == pytest.approx(0.011, abs=1e-3)

    # Historical drawdown statistics populated for both 10% and 20% thresholds
    assert len(report.drawdown_history.buckets) == 2
    assert report.drawdown_history.buckets[0].event_count >= 2
    assert report.drawdown_history.buckets[1].event_count >= 2


def test_jpmorgan_bank_branch_rolling_ttm_and_stale_peer() -> None:
    report = build_company_analysis(_make_jpm_bank_fixture())
    _assert_clean_report_invariants(report)

    assert report.company_kind is CompanyKind.BANK
    assert classify_company_kind("6021") is CompanyKind.BANK
    assert classify_company_kind("6311") is CompanyKind.INSURER
    assert classify_company_kind("6798") is CompanyKind.REIT

    # Rolling TTM column labeled "2026 to Sep"
    assert report.yearly_table.is_rolling_latest is True
    assert report.yearly_table.columns[-1].label == "2026 to Sep"

    # B3 single-quarter profit spike switches quarterly chart to net profit YoY ($B)
    assert report.headline.business_branch is HeadlineBusinessBranch.B3_ONE_QUARTER_PROFIT
    assert report.quarterly_band is not None
    assert report.quarterly_band.metric_kind is QuarterlyMetricKind.NET_PROFIT_YOY_USD

    # 3-part bank price bridge
    assert report.price_bridge.branch is PriceBridgeBranch.BANK_BOOK_RETURN
    assert [p.name for p in report.price_bridge.parts] == [
        "book value per share",
        "return on book value",
        "P/E",
    ]

    # Bank non-applicable health area and non-bank checks
    health = _area(report, "health")
    assert health.applicable is False
    assert all(c.state is CheckState.NOT_APPLICABLE for c in health.checks)
    assert _check(report, "profitability", "roce_above_15").state is CheckState.NOT_APPLICABLE
    assert (
        _check(report, "profitability", "cfo_above_net_profit").state is CheckState.NOT_APPLICABLE
    )
    assert _check(report, "dividend", "fcf_cover").state is CheckState.NOT_APPLICABLE

    # Stale Citigroup peer flagged in left_out_reason
    citi = next(p for p in report.peers if p.ticker == "C")
    assert citi.left_out_reason is not None and "No recent" in citi.left_out_reason


def test_nvidia_multi_split_verified_vs_unverified_refusal() -> None:
    """Verified 4:1 and 10:1 splits adjust cleanly; unverified splits refuse per-share checks."""
    meta = SecCompanyMetadata(sic="3674", sic_description="Semiconductors")
    splits = (
        SecSplitEvent(
            split_accepted_at=datetime(2021, 8, 20, 21, 0, tzinfo=UTC),
            split_filing_date=date(2021, 8, 20),
            ratio=4.0,
        ),
        SecSplitEvent(
            split_accepted_at=datetime(2024, 8, 28, 21, 0, tzinfo=UTC),
            split_filing_date=date(2024, 8, 28),
            ratio=10.0,
        ),
    )

    def _build_nvda(*, verified: bool) -> CompanyAnalysisReport:
        periods: list[SecFundamentalPeriod] = []
        for idx, fy in enumerate(range(2021, 2027)):
            fend = date(fy, 1, 28)
            fdate = date(fy, 2, 26)
            acc = datetime(fdate.year, fdate.month, fdate.day, 21, tzinfo=UTC)
            factor = 1.0
            for sp in splits:
                if acc < sp.split_accepted_at:
                    factor *= sp.ratio
            rev = (16.7 * (1.5**idx)) * 1e9
            np_ = rev * 0.45
            sh_adj = 24.5e9
            eps_adj = np_ / sh_adj
            dps_adj = 0.016 + idx * 0.004
            for ptype in (FundamentalPeriodType.ANNUAL, FundamentalPeriodType.TTM):
                periods.append(
                    SecFundamentalPeriod(
                        instrument_id="us_equity:NVDA",
                        period_type=ptype,
                        form="10-K",
                        fiscal_period_end=fend,
                        filing_date=fdate,
                        accepted_at=datetime(fdate.year, fdate.month, fdate.day, 21, tzinfo=UTC),
                        split_basis_verified=verified,
                        revenue=rev,
                        operating_profit=rev * 0.52,
                        net_profit=np_,
                        diluted_eps=eps_adj * factor,
                        diluted_shares=sh_adj / factor,
                        operating_cash_flow=np_ * 1.1,
                        capital_spending=rev * 0.04,
                        current_assets=60e9,
                        total_assets=100e9,
                        current_liabilities=15e9,
                        total_liabilities=30e9,
                        short_term_debt=1e9,
                        long_term_debt=8e9,
                        cash_and_short_term_investments=35e9,
                        equity=70e9,
                        dividends_per_share=dps_adj * factor,
                    )
                )
        daily = _daily_series(
            date(2021, 1, 4),
            date(2026, 12, 23),
            lambda d: 13.0 * (1.6 ** ((d - date(2021, 1, 4)).days / 365.25)),
        )
        return build_company_analysis(
            CompanyAnalysisInput(
                ticker="NVDA",
                company_name="NVIDIA Corporation",
                bundle=SecFundamentalsBundle(
                    periods=tuple(periods),
                    splits=splits,
                    company_metadata=meta,
                ),
                daily_closes=daily,
                as_of=DEFAULT_AS_OF,
            )
        )

    verified_rep = _build_nvda(verified=True)
    _assert_clean_report_invariants(verified_rep)
    assert _check(verified_rep, "growth", "eps_5y").state is CheckState.MET
    assert _check(verified_rep, "growth", "shares_not_rising_1y").state is CheckState.MET
    assert verified_rep.price_bridge.branch is PriceBridgeBranch.GENERAL_PE

    unverified_rep = _build_nvda(verified=False)
    _assert_clean_report_invariants(unverified_rep)
    assert _check(unverified_rep, "growth", "eps_5y").state is CheckState.MISSING
    assert _check(unverified_rep, "growth", "shares_not_rising_1y").state is CheckState.MISSING
    assert unverified_rep.price_bridge.branch is PriceBridgeBranch.UNAVAILABLE


def test_coca_cola_missing_total_liabilities_and_fcf_cover() -> None:
    """KO: missing total_liabilities -> MISSING (not 0/NOT_MET); 10y dividend paid, FCF < div."""
    meta = SecCompanyMetadata(sic="2080", sic_description="Beverages")
    periods: list[SecFundamentalPeriod] = []
    for idx, fy in enumerate(range(2015, 2027)):
        fend = date(fy, 12, 31)
        fdate = date(fy + 1, 2, 20) if fy < 2026 else date(2026, 11, 2)
        if fy == 2026:
            fend = date(2026, 9, 30)
        for ptype in (FundamentalPeriodType.ANNUAL, FundamentalPeriodType.TTM):
            if fy == 2026 and ptype is FundamentalPeriodType.ANNUAL:
                continue
            periods.append(
                SecFundamentalPeriod(
                    instrument_id="us_equity:KO",
                    period_type=ptype,
                    form="10-K" if fy < 2026 else "10-Q",
                    fiscal_period_end=fend,
                    filing_date=fdate,
                    accepted_at=datetime(fdate.year, fdate.month, fdate.day, 21, tzinfo=UTC),
                    split_basis_verified=True,
                    revenue=(35.0 + idx * 1.4) * 1e9,
                    operating_profit=(10.0 + idx * 0.5) * 1e9,
                    net_profit=(8.0 + idx * 0.4) * 1e9,
                    diluted_eps=(8.0 + idx * 0.4) / 4.3,
                    diluted_shares=4.3e9,
                    interest_cost=1.5e9,
                    operating_cash_flow=8.5e9,
                    capital_spending=2.0e9,  # FCF = 6.5B < dividends (2.04 * 4.3B = 8.77B)
                    current_assets=26.0e9,
                    total_assets=98.0e9,
                    current_liabilities=23.0e9,
                    total_liabilities=None,  # Missing in filing!
                    short_term_debt=4.0e9,
                    long_term_debt=39.0e9,
                    cash_and_short_term_investments=14.0e9,
                    equity=27.0e9,
                    dividends_per_share=1.48 + idx * 0.06,
                )
            )
    daily = _daily_series(
        date(2017, 1, 3),
        date(2026, 12, 23),
        lambda d: 42.0 + 25.0 * ((d - date(2017, 1, 3)).days / 3650.0),
    )
    report = build_company_analysis(
        CompanyAnalysisInput(
            ticker="KO",
            company_name="The Coca-Cola Company",
            bundle=SecFundamentalsBundle(
                periods=tuple(periods),
                splits=(),
                company_metadata=meta,
            ),
            daily_closes=daily,
            as_of=DEFAULT_AS_OF,
        )
    )
    _assert_clean_report_invariants(report)
    assert _check(report, "health", "current_assets_gt_long_term_liabilities").state is (
        CheckState.MISSING
    )
    assert _check(report, "dividend", "paid_10y").state is CheckState.MET
    assert _check(report, "dividend", "no_cut_10y").state is CheckState.MET
    assert _check(report, "dividend", "higher_10y").state is CheckState.MET
    assert _check(report, "dividend", "fcf_cover").state is CheckState.NOT_MET


def test_tesla_non_dividend_and_stopped_debt_tag() -> None:
    """TSLA: no dividend -> paid_10y NOT_MET & others N/A; stopped LT debt -> MISSING."""
    meta = SecCompanyMetadata(sic="3711", sic_description="Motor Vehicles")
    periods: list[SecFundamentalPeriod] = []
    for idx, fy in enumerate(range(2020, 2027)):
        fend = date(fy, 12, 31) if fy < 2026 else date(2026, 9, 30)
        fdate = date(fy + 1, 2, 1) if fy < 2026 else date(2026, 10, 28)
        for ptype in (FundamentalPeriodType.ANNUAL, FundamentalPeriodType.TTM):
            if fy == 2026 and ptype is FundamentalPeriodType.ANNUAL:
                continue
            periods.append(
                SecFundamentalPeriod(
                    instrument_id="us_equity:TSLA",
                    period_type=ptype,
                    form="10-K" if fy < 2026 else "10-Q",
                    fiscal_period_end=fend,
                    filing_date=fdate,
                    accepted_at=datetime(fdate.year, fdate.month, fdate.day, 21, tzinfo=UTC),
                    split_basis_verified=True,
                    revenue=(31.5 + idx * 12.0) * 1e9,
                    operating_profit=(2.0 + idx * 1.2) * 1e9,
                    net_profit=(0.9 + idx * 1.0) * 1e9,
                    diluted_eps=(0.9 + idx * 1.0) / 3.5,
                    diluted_shares=3.5e9,
                    operating_cash_flow=14.0e9,
                    capital_spending=9.0e9,
                    current_assets=55.0e9,
                    total_assets=120.0e9,
                    current_liabilities=28.0e9,
                    total_liabilities=48.0e9,
                    short_term_debt=None if fy >= 2025 else 2.5e9,
                    long_term_debt=None if fy >= 2025 else 5.0e9,  # Stopped debt tags (>400d)
                    cash_and_short_term_investments=33.0e9,
                    equity=72.0e9,
                    dividends_per_share=0.0,
                )
            )
    daily = _daily_series(
        date(2020, 1, 2),
        date(2026, 12, 23),
        lambda d: 80.0 + 180.0 * ((d - date(2020, 1, 2)).days / 2500.0),
    )
    report = build_company_analysis(
        CompanyAnalysisInput(
            ticker="TSLA",
            company_name="Tesla, Inc.",
            bundle=SecFundamentalsBundle(
                periods=tuple(periods),
                splits=(),
                company_metadata=meta,
            ),
            daily_closes=daily,
            as_of=DEFAULT_AS_OF,
        )
    )
    _assert_clean_report_invariants(report)
    assert report.dividend_yield is None
    assert _check(report, "dividend", "paid_10y").state is CheckState.NOT_MET
    assert _check(report, "dividend", "no_cut_10y").state is CheckState.NOT_APPLICABLE
    assert _check(report, "dividend", "no_cut_10y").reason == "Company does not pay a dividend"
    assert _check(report, "dividend", "fcf_cover").state is CheckState.NOT_APPLICABLE
    assert not any(
        row.key == "dividends_per_share" for grp in report.yearly_table.groups for row in grp.rows
    )
    # Missing LT debt must NOT be treated as 0 debt
    assert _check(report, "health", "net_debt_to_equity_under_40").state is CheckState.MISSING


def test_missing_dividend_data_never_claims_company_does_not_pay() -> None:
    """When DPS is None (missing/unextracted), never claim the company does not pay a dividend."""
    meta = SecCompanyMetadata(sic="7389", sic_description="Business Services")
    periods: list[SecFundamentalPeriod] = []
    for fy in range(2023, 2027):
        fend = date(fy, 9, 30)
        fdate = date(fy, 11, 5)
        for ptype in (FundamentalPeriodType.ANNUAL, FundamentalPeriodType.TTM):
            periods.append(
                SecFundamentalPeriod(
                    instrument_id="us_equity:PAYR",
                    period_type=ptype,
                    form="10-K",
                    fiscal_period_end=fend,
                    filing_date=fdate,
                    accepted_at=datetime(fdate.year, fdate.month, fdate.day, 21, tzinfo=UTC),
                    split_basis_verified=True,
                    revenue=40.0e9,
                    operating_profit=25.0e9,
                    net_profit=20.0e9,
                    diluted_eps=10.0,
                    diluted_shares=2.0e9,
                    operating_cash_flow=22.0e9,
                    capital_spending=1.0e9,
                    current_assets=30.0e9,
                    total_assets=90.0e9,
                    current_liabilities=15.0e9,
                    total_liabilities=50.0e9,
                    short_term_debt=0.0,
                    long_term_debt=20.0e9,
                    cash_and_short_term_investments=15.0e9,
                    equity=40.0e9,
                    dividends_per_share=None,
                )
            )
    daily = _daily_series(date(2023, 1, 3), date(2026, 12, 23), lambda _d: 300.0)
    report = build_company_analysis(
        CompanyAnalysisInput(
            ticker="PAYR",
            company_name="Payer Corp.",
            bundle=SecFundamentalsBundle(periods=tuple(periods), splits=(), company_metadata=meta),
            daily_closes=daily,
            as_of=DEFAULT_AS_OF,
        )
    )
    _assert_clean_report_invariants(report)
    div_area = next(a for a in report.areas if a.key == "dividend")
    assert report.dividend_yield is None
    assert div_area.headline == "Not enough data"
    for chk in div_area.checks:
        assert chk.state is CheckState.MISSING
        assert chk.reason is not None
        assert "does not pay a dividend" not in chk.reason.lower()


@pytest.mark.parametrize(
    ("cfo", "cash", "expected_runway_state"),
    [
        (-1.2e9, 0.8e9, CheckState.NOT_MET),  # 0.67y runway (< 1y)
        (-0.5e9, 2.0e9, CheckState.MET),  # 4.0y runway (>= 1y)
        (0.4e9, 1.0e9, CheckState.MET),  # Positive CFO despite net loss
    ],
)
def test_loss_making_company_branch_ps_bridge_and_cash_runway(
    cfo: float, cash: float, expected_runway_state: CheckState
) -> None:
    meta = SecCompanyMetadata(sic="7372", sic_description="Prepackaged Software")
    periods: list[SecFundamentalPeriod] = []
    for idx, fy in enumerate(range(2022, 2027)):
        fend = date(fy, 9, 30)
        fdate = date(fy, 11, 5)
        for ptype in (FundamentalPeriodType.ANNUAL, FundamentalPeriodType.TTM):
            periods.append(
                SecFundamentalPeriod(
                    instrument_id="us_equity:LOSS",
                    period_type=ptype,
                    form="10-K",
                    fiscal_period_end=fend,
                    filing_date=fdate,
                    accepted_at=datetime(fdate.year, fdate.month, fdate.day, 21, tzinfo=UTC),
                    split_basis_verified=True,
                    revenue=(1.0 + idx * 0.4) * 1e9,
                    operating_profit=-0.6e9,
                    net_profit=-0.7e9,
                    diluted_eps=-0.7e9 / 200e6,
                    diluted_shares=200e6,
                    operating_cash_flow=cfo,
                    capital_spending=0.1e9,
                    current_assets=cash + 0.3e9,
                    total_assets=4.0e9,
                    current_liabilities=0.5e9,
                    total_liabilities=1.5e9,
                    short_term_debt=0.1e9,
                    long_term_debt=0.4e9,
                    cash_and_short_term_investments=cash,
                    equity=2.5e9,
                )
            )
    daily = _daily_series(
        date(2022, 1, 3),
        date(2026, 12, 23),
        lambda d: 25.0 + 15.0 * ((d - date(2022, 1, 3)).days / 1800.0),
    )
    report = build_company_analysis(
        CompanyAnalysisInput(
            ticker="LOSS",
            company_name="LossCo Inc.",
            bundle=SecFundamentalsBundle(
                periods=tuple(periods),
                splits=(),
                company_metadata=meta,
            ),
            daily_closes=daily,
            as_of=DEFAULT_AS_OF,
        )
    )
    _assert_clean_report_invariants(report)
    assert report.headline.business_branch is HeadlineBusinessBranch.B1_LOSS
    assert report.price_bridge.branch is PriceBridgeBranch.LOSS_PRICE_TO_SALES
    assert [p.name for p in report.price_bridge.parts] == [
        "revenue",
        "from more shares",
        "price to sales",
    ]
    assert _check(report, "valuation", "pe_peers").state is CheckState.NOT_APPLICABLE
    assert _check(report, "health", "cash_runway").state is expected_runway_state


def test_negative_equity_and_short_history_and_pit_cutoff() -> None:
    """Negative equity -> N/A equity checks; 2y history -> missing 5y/10y; PIT blocks future."""
    meta = SecCompanyMetadata(sic="5812", sic_description="Eating Places")
    p2025 = SecFundamentalPeriod(
        instrument_id="us_equity:NEGEQ",
        period_type=FundamentalPeriodType.ANNUAL,
        form="10-K",
        fiscal_period_end=date(2025, 12, 31),
        filing_date=date(2026, 2, 15),
        accepted_at=datetime(2026, 2, 15, 21, tzinfo=UTC),
        split_basis_verified=True,
        revenue=10.0e9,
        operating_profit=2.5e9,
        net_profit=1.8e9,
        diluted_eps=3.6,
        diluted_shares=500e6,
        operating_cash_flow=2.2e9,
        capital_spending=0.4e9,
        current_assets=3.0e9,
        total_assets=18.0e9,
        current_liabilities=2.0e9,
        total_liabilities=21.0e9,
        short_term_debt=1.0e9,
        long_term_debt=16.0e9,
        cash_and_short_term_investments=2.0e9,
        equity=-3.0e9,
    )
    p2025_ttm = replace(p2025, period_type=FundamentalPeriodType.TTM)
    # Future filing accepted AFTER cutoff that must be completely invisible
    p2026_future = replace(
        p2025_ttm,
        fiscal_period_end=date(2026, 9, 30),
        filing_date=date(2026, 11, 10),
        accepted_at=datetime(2026, 11, 10, 21, tzinfo=UTC),
        revenue=99.0e9,
        equity=50.0e9,
    )
    cutoff = datetime(2026, 6, 1, 23, 59, tzinfo=UTC)
    daily = _daily_series(date(2025, 1, 2), date(2026, 12, 1), lambda _d: 50.0)
    report = build_company_analysis(
        CompanyAnalysisInput(
            ticker="NEGEQ",
            company_name="NegEq Corp.",
            bundle=SecFundamentalsBundle(
                periods=(p2025, p2025_ttm, p2026_future),
                splits=(),
                company_metadata=meta,
            ),
            daily_closes=daily,
            as_of=cutoff,
        )
    )
    _assert_clean_report_invariants(report)
    # Strict PIT cutoff excluded the Nov 2026 filing and post-June prices
    assert report.trailing_period_end == date(2025, 12, 31)
    assert report.price_date is not None and report.price_date <= date(2026, 6, 1)
    assert _check(report, "profitability", "roe_above_15").state is CheckState.NOT_APPLICABLE
    assert (
        _check(report, "health", "net_debt_to_equity_under_40").state is CheckState.NOT_APPLICABLE
    )
    assert _check(report, "health", "debt_to_equity_lower_5y").state is CheckState.NOT_APPLICABLE
    # Short history -> 5y checks MISSING, never NOT_MET
    assert _check(report, "growth", "revenue_5y").state is CheckState.MISSING
    assert report.yearly_table.phone_column_count == len(report.yearly_table.columns)


def test_13f_option_included_refusal_and_missing_sources_empty_bundle() -> None:
    """13F rows with includes_options=True are refused; empty bundle reports UNAVAILABLE."""
    apple_inp = _make_apple_fixture()
    bad_13f = replace(
        apple_inp,
        ownership=OwnershipInputs(
            form4_trades=(),
            institutional_13f=(
                Institutional13fObservation(
                    quarter_end=date(2026, 9, 30),
                    available_date=date(2026, 11, 14),
                    shares_held=10e9,
                    holder_count=3000,
                    includes_options=True,
                ),
            ),
            short_interest=None,
            short_interest_unavailable_reason="FINRA short interest store not populated.",
        ),
    )
    rep_bad = build_company_analysis(bad_13f)
    _assert_clean_report_invariants(rep_bad)
    assert rep_bad.owners.funds_available is False
    assert rep_bad.owners.funds_unavailable_reason is not None
    assert "option" in rep_bad.owners.funds_unavailable_reason.lower()
    assert any(n.source == "SEC Form 13F" for n in rep_bad.missing_sources)
    assert any(n.source == "FINRA short interest" for n in rep_bad.missing_sources)

    empty_meta = SecCompanyMetadata(sic="3571")
    rep_empty = build_company_analysis(
        CompanyAnalysisInput(
            ticker="EMPTY",
            company_name="Empty Corp.",
            bundle=SecFundamentalsBundle(
                periods=(),
                splits=(),
                company_metadata=empty_meta,
            ),
            as_of=DEFAULT_AS_OF,
            missing_sources=(
                MissingSourceNotice(
                    source="sec_fundamentals",
                    reason="No stored SEC filings for EMPTY.",
                ),
            ),
        )
    )
    _assert_clean_report_invariants(rep_empty)
    assert rep_empty.status is AnalysisStatus.UNAVAILABLE
    assert rep_empty.price is None
    assert rep_empty.trailing_period_end is None
    assert any(n.source == "sec_fundamentals" for n in rep_empty.missing_sources)


@settings(max_examples=25, deadline=None)
@given(
    params=st.tuples(
        st.floats(min_value=1e8, max_value=1e11, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.6, max_value=3.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.05, max_value=0.35, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.05, max_value=0.35, allow_nan=False, allow_infinity=False),
        st.floats(min_value=1e7, max_value=1e10, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.7, max_value=1.3, allow_nan=False, allow_infinity=False),
        st.floats(min_value=6.0, max_value=45.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=6.0, max_value=45.0, allow_nan=False, allow_infinity=False),
    )
)
def test_price_bridge_multiplicative_reconciliation_property(
    params: tuple[float, float, float, float, float, float, float, float],
) -> None:
    """For any positive-earnings general company, bridge parts multiply to exact p1 / p0."""
    rev0, rev_growth, margin0, margin1, sh0, sh_ratio, pe0, pe1 = params
    rev1 = rev0 * rev_growth
    np0 = rev0 * margin0
    np1 = rev1 * margin1
    sh1 = sh0 * sh_ratio
    eps0 = np0 / sh0
    eps1 = np1 / sh1
    p0 = eps0 * pe0
    p1 = eps1 * pe1

    meta = SecCompanyMetadata(sic="3571")
    periods = []
    for fy, rev, np_, eps, sh in (
        (2021, rev0, np0, eps0, sh0),
        (2026, rev1, np1, eps1, sh1),
    ):
        fend = date(fy, 9, 30)
        fdate = date(fy, 11, 1)
        for ptype in (FundamentalPeriodType.ANNUAL, FundamentalPeriodType.TTM):
            periods.append(
                SecFundamentalPeriod(
                    instrument_id="us_equity:PROP",
                    period_type=ptype,
                    form="10-K",
                    fiscal_period_end=fend,
                    filing_date=fdate,
                    accepted_at=datetime(fdate.year, fdate.month, fdate.day, 21, tzinfo=UTC),
                    split_basis_verified=True,
                    revenue=rev,
                    operating_profit=np_ * 1.2,
                    net_profit=np_,
                    diluted_eps=eps,
                    diluted_shares=sh,
                    equity=rev * 0.5,
                )
            )
    daily = (
        DailyClosePoint(day=date(2021, 11, 1), close=p0),
        DailyClosePoint(day=date(2026, 11, 2), close=p1),
    )
    report = build_company_analysis(
        CompanyAnalysisInput(
            ticker="PROP",
            company_name="Property Corp.",
            bundle=SecFundamentalsBundle(
                periods=tuple(periods),
                splits=(),
                company_metadata=meta,
            ),
            daily_closes=daily,
            as_of=DEFAULT_AS_OF,
        )
    )
    assert report.price_bridge.branch is PriceBridgeBranch.GENERAL_PE
    assert report.price_bridge.total_multiplier == pytest.approx(p1 / p0, rel=1e-6)
    prod = math.prod(part.multiplier for part in report.price_bridge.parts)
    assert prod == pytest.approx(p1 / p0, rel=1e-5)


@pytest.mark.parametrize(
    ("ticker", "company_name"),
    [
        ("BBY", "Best Buy"),
        ("BBY", "Best Buy Co., Inc."),
        ("SNOW", "Snowflake"),
        ("SNOW", "Snowflake Inc."),
    ],
)
def test_real_company_names_best_buy_and_snowflake_do_not_crash_forbidden_prose_guard(
    ticker: str, company_name: str
) -> None:
    """Real issuer names like Best Buy and Snowflake must not trigger forbidden-prose ValueError."""
    inp = replace(_make_apple_fixture(), ticker=ticker, company_name=company_name)
    report = build_company_analysis(inp)
    _assert_clean_report_invariants(report)
    assert company_name in report.headline.headline

    # Real evaluative/advice prose must STILL raise even when company_name is allowlisted.
    with pytest.raises(ValueError, match="forbidden term"):
        assert_no_forbidden_language(f"{company_name} is a buy", allowed_names=(company_name,))
    with pytest.raises(ValueError, match="forbidden term"):
        assert_no_forbidden_language(
            f"{company_name} has a 5-point snowflake rating",
            allowed_names=(company_name,),
        )


def test_cover_shares_enforces_as_of_bound_blocks_year_later_lookahead_and_adjusts_splits() -> None:
    """_cover_shares_at never looks ahead past as_of or a year later, and split-adjusts shares."""
    cover_2026 = ShareCountObservation(
        shares=14.85e9,
        period_end=date(2026, 9, 28),
        filing_date=date(2026, 11, 2),
    )
    # 1. Year-later lookahead blocked: 2025-09-30 13F must NOT pick up the 2026-09-28 cover.
    assert (
        _cover_shares_at(
            (cover_2026,),
            date(2025, 9, 30),
            as_of=DEFAULT_AS_OF,
            match_on_or_after_period_end=True,
        )
        is None
    )
    # 2. Upper as_of bound enforced: filing on 2026-11-02 is invisible as of 2026-10-15.
    assert (
        _cover_shares_at(
            (cover_2026,),
            date(2026, 9, 30),
            as_of=datetime(2026, 10, 15, 23, 59, tzinfo=UTC),
            match_on_or_after_period_end=True,
        )
        is None
    )
    # 3. Same-quarter 52-week fiscal calendar still matches once filed on/before as_of.
    assert _cover_shares_at(
        (cover_2026,),
        date(2026, 9, 30),
        as_of=datetime(2026, 11, 14, 23, 59, tzinfo=UTC),
        match_on_or_after_period_end=True,
    ) == pytest.approx(14.85e9)

    # 4. In end-to-end report, AAPL with only a 2026 cover must leave funds_year_ago_share as None
    #    instead of leaking 2026 cover shares into the 2025 13F percentage.
    apple_report = build_company_analysis(_make_apple_fixture())
    assert apple_report.owners.funds_share_of_all == pytest.approx(9.6822e9 / 14.85e9, rel=1e-4)
    assert apple_report.owners.funds_year_ago_share is None

    # 5. Split adjustment: pre-split cover shares (split_adjusted=False) scale by 10x after split
    #    so split-adjusted 13F shares divided by cover shares give exact ownership percentage.
    split_10_for_1 = SecSplitEvent(
        split_accepted_at=datetime(2024, 8, 28, 21, 0, tzinfo=UTC),
        split_filing_date=date(2024, 8, 28),
        ratio=10.0,
    )
    pre_split_cover = ShareCountObservation(
        shares=2.45e9,
        period_end=date(2024, 6, 30),
        filing_date=date(2024, 7, 25),
        split_adjusted=False,
    )
    adjusted = _cover_shares_at(
        (pre_split_cover,),
        date(2024, 6, 30),
        as_of=DEFAULT_AS_OF,
        splits=(split_10_for_1,),
        match_on_or_after_period_end=True,
    )
    assert adjusted == pytest.approx(24.5e9)

    # Before the split acceptance timestamp, no split adjustment is applied.
    pre_cutoff = datetime(2024, 8, 15, 21, 0, tzinfo=UTC)
    unadjusted = _cover_shares_at(
        (pre_split_cover,),
        date(2024, 6, 30),
        as_of=pre_cutoff,
        splits=(split_10_for_1,),
        match_on_or_after_period_end=True,
    )
    assert unadjusted == pytest.approx(2.45e9)


def test_peer_with_future_price_date_is_filtered_at_as_of() -> None:
    """_compute_peer_row must ignore peer.latest_close when peer.price_date > as_of."""
    as_of_cutoff = datetime(2026, 12, 10, 23, 59, tzinfo=UTC)
    future_peer = replace(
        _simple_peer(
            ("FUTR", "Future Peer Corp.", "3571"),
            (80e9, 72e9, 4.0e9, 0.8e9, 200.0),
        ),
        price_date=date(2026, 12, 23),
    )
    valid_peer = replace(
        _simple_peer(
            ("DELL", "Dell Technologies Inc.", "3571"),
            (95e9, 88e9, 4.5e9, 0.72e9, 130.0),
        ),
        price_date=date(2026, 12, 10),
    )
    inp = replace(
        _make_apple_fixture(),
        as_of=as_of_cutoff,
        peers=(future_peer, valid_peer),
    )
    report = build_company_analysis(inp)
    _assert_clean_report_invariants(report)

    futr_row = next(p for p in report.peers if p.ticker == "FUTR")
    dell_row = next(p for p in report.peers if p.ticker == "DELL")
    assert futr_row.pe_ratio is None
    assert dell_row.pe_ratio is not None and dell_row.pe_ratio > 0.0


def test_headline_computes_price_state_and_changes_without_display_periods() -> None:
    """Price state and 1y/5y changes are computed from daily closes even without SEC filings."""
    meta = SecCompanyMetadata(sic="3571")
    empty_bundle = SecFundamentalsBundle(periods=(), splits=(), company_metadata=meta)
    daily = (
        DailyClosePoint(day=date(2021, 12, 23), close=100.0),
        DailyClosePoint(day=date(2025, 12, 23), close=120.0),
        DailyClosePoint(day=date(2026, 12, 23), close=150.0),
    )

    with_prices = build_company_analysis(
        CompanyAnalysisInput(
            ticker="NOPR",
            company_name="NoFilings Corp.",
            bundle=empty_bundle,
            daily_closes=daily,
            as_of=DEFAULT_AS_OF,
        )
    )
    _assert_clean_report_invariants(with_prices)
    assert with_prices.headline.business_branch is HeadlineBusinessBranch.UNAVAILABLE
    assert with_prices.headline.price_branch is HeadlinePriceBranch.P2_YEAR_MOVE
    assert with_prices.quarterly_band is None
    assert with_prices.price_chart.price_change_1y == pytest.approx(0.25)
    assert with_prices.price_chart.price_change_5y == pytest.approx(0.50)

    without_prices = build_company_analysis(
        CompanyAnalysisInput(
            ticker="NOPR",
            company_name="NoFilings Corp.",
            bundle=empty_bundle,
            daily_closes=(),
            as_of=DEFAULT_AS_OF,
        )
    )
    _assert_clean_report_invariants(without_prices)
    assert without_prices.headline.business_branch is HeadlineBusinessBranch.UNAVAILABLE
    assert without_prices.headline.price_branch is HeadlinePriceBranch.UNAVAILABLE
    assert without_prices.quarterly_band is None
    assert without_prices.price_chart.price_change_1y is None
    assert without_prices.price_chart.price_change_5y is None


def test_short_interest_shares_render_without_percentage_when_ratio_unavailable() -> None:
    """Short share counts render cleanly when short_share_of_all is None; absent data falls back."""
    apple_inp = _make_apple_fixture()
    short_only_inp = replace(
        apple_inp,
        shares_on_cover=(),
        ownership=OwnershipInputs(
            form4_trades=None,
            institutional_13f=None,
            short_interest=(
                ShortInterestObservation(
                    settlement_date=date(2026, 12, 15),
                    short_shares=163.4e6,
                ),
            ),
        ),
    )
    report = build_company_analysis(short_only_inp)
    _assert_clean_report_invariants(report)
    assert report.owners.short_available is True
    assert report.owners.short_share_of_all is None
    assert report.owners.short_shares == pytest.approx(163.4e6)
    assert "163.4 million shares" in report.owners.summary_text
    assert "%" not in report.owners.summary_text
    assert "Not enough" not in report.owners.summary_text

    owners_area = _area(report, "owners")
    assert owners_area.headline == "Short interest 163.4 million shares"
    assert "%" not in owners_area.headline
    assert owners_area.headline_sub is None

    no_ownership_inp = replace(
        apple_inp,
        shares_on_cover=(),
        ownership=OwnershipInputs(
            form4_trades=None,
            institutional_13f=None,
            short_interest=None,
        ),
    )
    empty_owners_report = build_company_analysis(no_ownership_inp)
    _assert_clean_report_invariants(empty_owners_report)
    assert empty_owners_report.owners.short_available is False
    assert "Not enough stored ownership data" in empty_owners_report.owners.summary_text
    assert _area(empty_owners_report, "owners").headline == "Not enough data"

    empty_funds = _Funds13fSummary(False, None, None, None, None, None, None, "Not enough data")
    missing_shares_short = _ShortSummary(True, None, None, date(2026, 12, 15), None, None, (), None)
    assert "Not enough stored ownership data" in _format_ownership_sentence(
        empty_funds, missing_shares_short, None, None, as_of_date=DEFAULT_AS_OF.date()
    )
    missing_shares_summary = OwnershipSummary(
        False,
        None,
        None,
        None,
        None,
        None,
        None,
        False,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        True,
        None,
        None,
        date(2026, 12, 15),
        None,
        None,
        (),
        None,
        None,
        "",
    )
    area_owners, _ = _build_owners_and_history_areas(
        missing_shares_summary,
        DrawdownHistoryModel(None, None, (), (), None),
    )
    assert area_owners.headline == "Not enough data"


def test_initial_missing_sources_deduplicates_sec_fundamentals_and_avoids_cutoff_jargon() -> None:
    """sec_fundamentals is not duplicated against input notices and avoids cutoff dev phrasing."""
    empty_bundle = SecFundamentalsBundle(
        periods=(),
        splits=(),
        company_metadata=SecCompanyMetadata(sic="3571"),
    )

    prefilled = build_company_analysis(
        CompanyAnalysisInput(
            ticker="EMPTY",
            company_name="Empty Corp.",
            bundle=empty_bundle,
            as_of=DEFAULT_AS_OF,
            missing_sources=(
                MissingSourceNotice(
                    source="sec_fundamentals",
                    reason="No stored SEC filings for EMPTY.",
                ),
                MissingSourceNotice(
                    source="daily_bars",
                    reason="No stored price history for EMPTY.",
                ),
            ),
        )
    )
    _assert_clean_report_invariants(prefilled)
    sec_notices = [m for m in prefilled.missing_sources if m.source == "sec_fundamentals"]
    bar_notices = [m for m in prefilled.missing_sources if m.source == "daily_bars"]
    assert len(sec_notices) == 1
    assert sec_notices[0].reason == "No stored SEC filings for EMPTY."
    assert len(bar_notices) == 1
    assert bar_notices[0].reason == "No stored price history for EMPTY."

    default_missing = build_company_analysis(
        CompanyAnalysisInput(
            ticker="EMPTY",
            company_name="Empty Corp.",
            bundle=empty_bundle,
            as_of=DEFAULT_AS_OF,
        )
    )
    _assert_clean_report_invariants(default_missing)
    default_sec = [m for m in default_missing.missing_sources if m.source == "sec_fundamentals"]
    assert len(default_sec) == 1
    assert "cutoff" not in default_sec[0].reason.lower()
    assert "requested date" in default_sec[0].reason.lower()


def test_fmt_dm_includes_year_only_across_calendar_year_boundary() -> None:
    assert _fmt_dm(date(2026, 9, 30), date(2026, 12, 30)) == "30 September"
    assert _fmt_dm(date(2026, 9, 30), date(2027, 1, 2)) == "30 September 2026"
    assert _fmt_dm(date(2026, 12, 24), date(2027, 1, 2)) == "24 December 2026"
    assert _fmt_dm(date(2027, 1, 5), date(2026, 12, 30)) == "5 January 2027"


def test_ownership_summary_qualifies_past_year_dates_as_of_next_year() -> None:
    apple_inp = _make_apple_fixture()

    same_year = build_company_analysis(
        replace(apple_inp, as_of=datetime(2026, 12, 30, 23, 59, tzinfo=UTC))
    )
    _assert_clean_report_invariants(same_year)
    assert "on 30 September (shares lent out can count twice)" in same_year.owners.summary_text
    assert "on 15 December;" not in same_year.owners.summary_text
    assert "on 15 December." in same_year.owners.summary_text
    assert "2026" not in same_year.owners.summary_text

    next_year = build_company_analysis(
        replace(apple_inp, as_of=datetime(2027, 1, 2, 23, 59, tzinfo=UTC))
    )
    _assert_clean_report_invariants(next_year)
    assert "on 30 September 2026 (shares lent out can count twice)" in next_year.owners.summary_text
    assert "on 15 December 2026." in next_year.owners.summary_text


def test_headline_drawdown_note_qualifies_past_year_dates_across_year_boundary() -> None:
    apple_inp = _make_apple_fixture()
    latest = apple_inp.bundle.periods[-1]
    spanning_fall = MarkedDrawdown(
        peak_date=date(2026, 12, 10),
        peak_price=280.0,
        bottom_date=date(2027, 1, 5),
        bottom_price=210.0,
        depth=-0.25,
        recovered_date=None,
    )
    p_state_pe = _PriceHeadlineState(
        branch=HeadlinePriceBranch.P1_OPEN_DRAWDOWN,
        latest_price=215.0,
        price_date=date(2027, 1, 10),
        p1=200.0,
        e1=6.5,
        p5=None,
        e5=None,
        y1=None,
        y5=None,
        pe_now=31.0,
        open_fall=spanning_fall,
    )
    _, note_pe = _format_price_copy(latest, p_state_pe, date(2027, 1, 10), date(2027, 1, 10))
    assert "on 10 December 2026 and had lost" in note_pe
    assert "by 5 January;" in note_pe

    both_2026_fall = MarkedDrawdown(
        peak_date=date(2026, 12, 10),
        peak_price=280.0,
        bottom_date=date(2026, 12, 24),
        bottom_price=210.0,
        depth=-0.25,
        recovered_date=None,
    )
    p_state_loss = _PriceHeadlineState(
        branch=HeadlinePriceBranch.P1_OPEN_DRAWDOWN,
        latest_price=215.0,
        price_date=date(2026, 12, 31),
        p1=None,
        e1=None,
        p5=None,
        e5=None,
        y1=None,
        y5=None,
        pe_now=None,
        open_fall=both_2026_fall,
    )
    _, note_loss = _format_price_copy(latest, p_state_loss, date(2026, 12, 31), date(2027, 1, 2))
    assert "on 10 December 2026 and had lost" in note_loss
    assert "by 24 December 2026." in note_loss

    same_year_old_peak = MarkedDrawdown(
        peak_date=date(2026, 1, 10),
        peak_price=280.0,
        bottom_date=date(2026, 12, 15),
        bottom_price=210.0,
        depth=-0.25,
        recovered_date=None,
    )
    p_state_old = replace(p_state_loss, price_date=date(2026, 12, 30), open_fall=same_year_old_peak)
    _, note_old = _format_price_copy(latest, p_state_old, date(2026, 12, 30), date(2026, 12, 30))
    assert "on 10 January 2026 and had lost" in note_old
    assert "2026 2026" not in note_old
    assert "by 15 December." in note_old

    def _drawdown_close(day: date) -> float:
        if day < date(2026, 12, 1):
            return 250.0
        if day == date(2026, 12, 10):
            return 300.0
        if day < date(2026, 12, 24):
            return 260.0
        return 210.0

    report = build_company_analysis(
        replace(
            apple_inp,
            as_of=datetime(2027, 1, 2, 23, 59, tzinfo=UTC),
            daily_closes=_daily_series(date(2025, 1, 2), date(2026, 12, 31), _drawdown_close),
        )
    )
    _assert_clean_report_invariants(report)
    assert report.headline.price_branch is HeadlinePriceBranch.P1_OPEN_DRAWDOWN
    assert "on 10 December 2026 and had lost" in report.headline.note
    assert "by 24 December 2026" in report.headline.note
