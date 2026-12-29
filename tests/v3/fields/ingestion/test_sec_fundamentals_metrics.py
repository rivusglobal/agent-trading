"""Tests for point-in-time downstream SEC fundamental metrics, valuation, and growth."""

from __future__ import annotations

import math
from dataclasses import fields as dc_fields
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TypedDict, Unpack

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rivus.core.market_data.fields.ingestion.sec.fundamentals_metrics import (
    SecDerivedPeriodMetrics,
    compute_growth_metrics,
    compute_period_metrics,
    compute_valuation_metrics,
    summarize_company_fundamentals,
    summarize_from_bundle,
)
from rivus.core.market_data.fields.ingestion.sec.fundamentals_store import SecFundamentalsStore
from rivus.core.market_data.fields.ingestion.sec.types import (
    FundamentalPeriodType,
    SecCompanyMetadata,
    SecFundamentalPeriod,
    SecFundamentalsBundle,
    SecSplitEvent,
)

UTC = timezone.utc


class _PeriodOverrides(TypedDict, total=False):
    period_type: FundamentalPeriodType
    form: str
    split_basis_verified: bool
    revenue: float | None
    operating_profit: float | None
    net_profit: float | None
    diluted_eps: float | None
    diluted_shares: float | None
    interest_cost: float | None
    operating_cash_flow: float | None
    capital_spending: float | None
    current_assets: float | None
    total_assets: float | None
    current_liabilities: float | None
    total_liabilities: float | None
    short_term_debt: float | None
    long_term_debt: float | None
    cash_and_short_term_investments: float | None
    equity: float | None
    dividends_per_share: float | None


def _period(
    fiscal_end: date,
    accepted: datetime,
    **overrides: Unpack[_PeriodOverrides],
) -> SecFundamentalPeriod:
    base = SecFundamentalPeriod(
        instrument_id="AAPL",
        period_type=FundamentalPeriodType.TTM,
        form="10-Q",
        fiscal_period_end=fiscal_end,
        filing_date=accepted.date(),
        accepted_at=accepted,
        split_basis_verified=True,
        revenue=1_000.0,
        operating_profit=250.0,
        net_profit=200.0,
        diluted_eps=2.0,
        diluted_shares=100.0,
        interest_cost=25.0,
        operating_cash_flow=300.0,
        capital_spending=60.0,
        current_assets=500.0,
        total_assets=2_000.0,
        current_liabilities=250.0,
        total_liabilities=1_200.0,
        short_term_debt=100.0,
        long_term_debt=400.0,
        cash_and_short_term_investments=300.0,
        equity=800.0,
        dividends_per_share=0.5,
    )
    return replace(base, **overrides)


def test_compute_period_metrics_and_valuation_exact_values() -> None:
    p = _period(date(2026, 9, 26), datetime(2026, 11, 3, 21, 0, tzinfo=UTC), form="10-K")
    derived = compute_period_metrics(p)

    assert derived.free_cash_flow == pytest.approx(240.0)
    assert derived.total_debt == pytest.approx(500.0)
    assert derived.net_debt == pytest.approx(200.0)
    assert derived.long_term_liabilities == pytest.approx(950.0)
    assert derived.working_capital == pytest.approx(250.0)
    assert derived.fcf_per_share == pytest.approx(2.4)
    assert derived.book_value_per_share == pytest.approx(8.0)
    assert derived.sales_per_share == pytest.approx(10.0)
    assert derived.cfo_per_share == pytest.approx(3.0)
    assert derived.operating_margin == pytest.approx(0.25)
    assert derived.net_margin == pytest.approx(0.20)
    assert derived.fcf_margin == pytest.approx(0.24)
    assert derived.roe == pytest.approx(0.25)
    assert derived.roa == pytest.approx(0.10)
    assert derived.current_ratio == pytest.approx(2.0)
    assert derived.debt_to_equity == pytest.approx(0.625)
    assert derived.debt_to_assets == pytest.approx(0.25)
    assert derived.interest_coverage == pytest.approx(10.0)
    assert derived.payout_ratio == pytest.approx(0.25)

    val = compute_valuation_metrics(p, 40.0, derived=derived)
    assert val.share_price == pytest.approx(40.0)
    assert val.market_cap == pytest.approx(4_000.0)
    assert val.enterprise_value == pytest.approx(4_200.0)
    assert val.pe_ratio == pytest.approx(20.0)
    assert val.price_to_sales == pytest.approx(4.0)
    assert val.price_to_book == pytest.approx(5.0)
    assert val.price_to_fcf == pytest.approx(4_000.0 / 240.0)
    assert val.fcf_yield == pytest.approx(240.0 / 4_000.0)
    assert val.earnings_yield == pytest.approx(0.05)
    assert val.dividend_yield == pytest.approx(0.0125)
    assert val.ev_to_operating_profit == pytest.approx(4_200.0 / 250.0)


def test_missing_debt_never_substituted_with_zero_and_negative_guards() -> None:
    # Missing long_term_debt (e.g. GS): total_debt and debt ratios stay None, never treat None as 0.
    p = _period(
        date(2026, 9, 30),
        datetime(2026, 11, 3, 21, 0, tzinfo=UTC),
        long_term_debt=None,
        interest_cost=-100.0,  # negative-signed expense (DIS/FTV/LKQ)
        capital_spending=-10.0,  # inverted sign -> FCF must refuse
        diluted_eps=-1.5,  # negative earnings -> P/E and payout stay None
        equity=-50.0,  # negative equity -> ROE and P/B stay None
    )
    derived = compute_period_metrics(p)
    assert derived.total_debt is None
    assert derived.net_debt is None
    assert derived.debt_to_equity is None
    assert derived.debt_to_assets is None
    assert derived.interest_coverage is None
    assert derived.free_cash_flow is None
    assert derived.fcf_per_share is None
    assert derived.fcf_margin is None
    assert derived.roe is None
    assert derived.payout_ratio is None

    val = compute_valuation_metrics(p, 50.0, derived=derived)
    assert val.enterprise_value is None
    assert val.ev_to_operating_profit is None
    assert val.pe_ratio is None
    assert val.price_to_book is None
    assert val.price_to_fcf is None
    assert val.earnings_yield == pytest.approx(-1.5 / 50.0)

    for bad_price in (0.0, -5.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="share_price"):
            compute_valuation_metrics(p, bad_price)


def test_same_period_end_guard_blocks_mixed_period_math() -> None:
    p = _period(date(2026, 9, 30), datetime(2026, 11, 3, 21, 0, tzinfo=UTC))
    # Suppose capital_spending was carried from FY2025 while operating_cash_flow is Q3 2026.
    ends = {
        "revenue": date(2026, 9, 30),
        "operating_profit": date(2026, 9, 30),
        "net_profit": date(2026, 9, 30),
        "diluted_eps": date(2026, 9, 30),
        "diluted_shares": date(2026, 9, 30),
        "interest_cost": date(2025, 12, 31),
        "operating_cash_flow": date(2026, 9, 30),
        "capital_spending": date(2025, 12, 31),
        "current_assets": date(2026, 9, 30),
        "total_assets": date(2026, 9, 30),
        "current_liabilities": date(2026, 9, 30),
        "total_liabilities": date(2026, 9, 30),
        "short_term_debt": date(2026, 9, 30),
        "long_term_debt": date(2025, 12, 31),
        "cash_and_short_term_investments": date(2026, 9, 30),
        "equity": date(2026, 9, 30),
        "dividends_per_share": date(2026, 9, 30),
    }
    derived = compute_period_metrics(p, field_period_ends=ends)
    assert derived.free_cash_flow is None
    assert derived.fcf_per_share is None
    assert derived.fcf_margin is None
    assert derived.total_debt is None
    assert derived.net_debt is None
    assert derived.interest_coverage is None
    # Same-period fields still compute cleanly.
    assert derived.operating_margin == pytest.approx(0.25)
    assert derived.current_ratio == pytest.approx(2.0)
    assert derived.long_term_liabilities == pytest.approx(950.0)


def test_unverified_split_basis_blocks_share_based_metrics_and_growth() -> None:
    prior = _period(
        date(2025, 9, 30),
        datetime(2025, 11, 1, 21, 0, tzinfo=UTC),
        split_basis_verified=False,
        revenue=800.0,
        diluted_eps=1.5,
    )
    current = _period(
        date(2026, 9, 30),
        datetime(2026, 11, 1, 21, 0, tzinfo=UTC),
        split_basis_verified=False,
        revenue=1_000.0,
        diluted_eps=2.0,
    )
    derived = compute_period_metrics(current)
    assert derived.fcf_per_share is None
    assert derived.sales_per_share is None
    assert derived.book_value_per_share is None
    assert derived.payout_ratio is None
    assert derived.free_cash_flow == pytest.approx(240.0)

    val = compute_valuation_metrics(current, 40.0, derived=derived)
    assert val.market_cap is None
    assert val.pe_ratio is None
    assert val.earnings_yield is None
    assert val.dividend_yield is None

    growth = compute_growth_metrics((prior, current))
    assert growth.revenue_growth_yoy == pytest.approx(0.25)
    assert growth.diluted_eps_growth_yoy is None


def test_growth_metrics_matches_exact_year_ago_and_refuses_neighbours() -> None:
    # 52/53-week fiscal calendar (364d apart): exact match.
    prior_52w = _period(
        date(2025, 9, 27),
        datetime(2025, 11, 1, 21, 0, tzinfo=UTC),
        revenue=400.0,
        operating_profit=100.0,
        net_profit=80.0,
        diluted_eps=4.0,
        operating_cash_flow=120.0,
        capital_spending=20.0,
    )
    cur_52w = _period(
        date(2026, 9, 26),
        datetime(2026, 11, 3, 21, 0, tzinfo=UTC),
        revenue=460.0,
        operating_profit=130.0,
        net_profit=100.0,
        diluted_eps=5.0,
        operating_cash_flow=150.0,
        capital_spending=30.0,
    )
    g = compute_growth_metrics((prior_52w, cur_52w))
    assert g.prior_fiscal_period_end == date(2025, 9, 27)
    assert g.revenue_growth_yoy == pytest.approx(0.15)
    assert g.operating_profit_growth_yoy == pytest.approx(0.30)
    assert g.net_profit_growth_yoy == pytest.approx(0.25)
    assert g.diluted_eps_growth_yoy == pytest.approx(0.25)
    assert g.fcf_growth_yoy == pytest.approx(0.20)

    # Neighbouring quarter (only 273d prior, or 455d prior): MUST stay None, never substitute.
    too_close = _period(date(2025, 12, 27), datetime(2026, 2, 1, 21, 0, tzinfo=UTC), revenue=410.0)
    too_far = _period(date(2025, 6, 28), datetime(2025, 8, 1, 21, 0, tzinfo=UTC), revenue=390.0)
    g_missing = compute_growth_metrics((too_far, too_close, cur_52w))
    assert g_missing.prior_fiscal_period_end is None
    assert g_missing.revenue_growth_yoy is None
    assert g_missing.diluted_eps_growth_yoy is None
    assert g_missing.fcf_growth_yoy is None


def test_pit_split_adjustment_and_cagr_in_summarize_company_fundamentals(tmp_path: Path) -> None:
    store = SecFundamentalsStore(tmp_path / "sec_fundamentals")
    # 5-year annual history with a 4-for-1 split accepted on 2024-11-01.
    split = SecSplitEvent(
        split_accepted_at=datetime(2024, 11, 1, 21, 0, tzinfo=UTC),
        split_filing_date=date(2024, 11, 1),
        ratio=4.0,
    )
    periods: list[SecFundamentalPeriod] = []
    # FY2021..FY2026: revenue doubles every 5y; pre-split EPS is on 1x basis, post-split on 4x.
    for idx, yr in enumerate(range(2021, 2027)):
        rev = 100.0 * (1.10**idx)
        pre_split = yr < 2024
        eps = (4.0 if pre_split else 1.0) * (1.10**idx)
        shares = 100.0 if pre_split else 400.0
        cfo = 30.0 * (1.10**idx)
        capex = 10.0 * (1.10**idx)
        acc = datetime(yr, 11, 1, 21, 0, tzinfo=UTC)
        end = date(yr, 9, 30)
        for ptype in (FundamentalPeriodType.ANNUAL, FundamentalPeriodType.TTM):
            periods.append(
                _period(
                    end,
                    acc,
                    period_type=ptype,
                    form="10-K",
                    revenue=rev,
                    net_profit=40.0 * (1.10**idx),
                    diluted_eps=eps,
                    diluted_shares=shares,
                    operating_cash_flow=cfo,
                    capital_spending=capex,
                )
            )
    # Add a 2027 filing that must NEVER be visible when querying as_of 2026-12-01.
    periods.append(
        _period(
            date(2027, 9, 30),
            datetime(2027, 11, 1, 21, 0, tzinfo=UTC),
            period_type=FundamentalPeriodType.TTM,
            form="10-K",
            revenue=9_999.0,
            diluted_eps=99.0,
        )
    )
    meta = SecCompanyMetadata(sic="3571", sic_description="Electronic Computers")
    store.write("us_equity:AAPL", periods, (split,), metadata=meta)

    # Query as_of 2023-12-01 (BEFORE the 2024 4-for-1 split): pre-split basis preserved!
    pre_summary = summarize_company_fundamentals(
        store,
        "AAPL",
        as_of=datetime(2023, 12, 1, 0, 0, tzinfo=UTC),
        share_price=80.0,
    )
    assert pre_summary is not None
    assert pre_summary.snapshot.fiscal_period_end == date(2023, 9, 30)
    assert pre_summary.snapshot.period.diluted_eps == pytest.approx(4.0 * 1.10**2)
    assert pre_summary.snapshot.period.diluted_shares == pytest.approx(100.0)
    assert pre_summary.valuation is not None
    assert pre_summary.valuation.pe_ratio == pytest.approx(80.0 / (4.0 * 1.10**2))
    assert pre_summary.growth.revenue_growth_yoy == pytest.approx(0.10)
    assert pre_summary.growth.diluted_eps_growth_yoy == pytest.approx(0.10)

    # Query as_of 2026-12-01 (AFTER split, BEFORE 2027 filing): 5Y EPS CAGR is split-adjusted 10%!
    post_summary = summarize_company_fundamentals(
        store,
        "AAPL",
        as_of=datetime(2026, 12, 1, 0, 0, tzinfo=UTC),
        share_price=32.2102,
    )
    assert post_summary is not None
    assert post_summary.snapshot.fiscal_period_end == date(2026, 9, 30)
    assert post_summary.snapshot.company_metadata == meta
    assert post_summary.annual_periods_count == 6
    assert post_summary.growth.revenue_growth_yoy == pytest.approx(0.10)
    assert post_summary.growth.diluted_eps_growth_yoy == pytest.approx(0.10)
    assert post_summary.growth.revenue_cagr_3y == pytest.approx(0.10)
    assert post_summary.growth.revenue_cagr_5y == pytest.approx(0.10)
    assert post_summary.growth.diluted_eps_cagr_5y == pytest.approx(0.10)
    assert post_summary.growth.fcf_cagr_5y == pytest.approx(0.10)
    assert post_summary.valuation is not None
    assert post_summary.valuation.pe_ratio == pytest.approx(32.2102 / (1.0 * 1.10**5))

    # Absent instrument returns None cleanly.
    assert summarize_company_fundamentals(store, "NOPE") is None
    assert summarize_from_bundle(SecFundamentalsBundle()) is None


def test_as_of_none_uses_consistent_cutoff_across_snapshot_splits_and_counts() -> None:
    """When as_of=None and a newer QUARTERLY + split exists after latest TTM, cutoff matches."""
    fy24_ttm = _period(
        date(2024, 9, 30),
        datetime(2024, 11, 1, 21, 0, tzinfo=UTC),
        period_type=FundamentalPeriodType.TTM,
        form="10-K",
        diluted_eps=4.0,
        diluted_shares=100.0,
    )
    fy25_ttm = _period(
        date(2025, 9, 30),
        datetime(2025, 11, 1, 21, 0, tzinfo=UTC),
        period_type=FundamentalPeriodType.TTM,
        form="10-K",
        diluted_eps=4.4,
        diluted_shares=100.0,
    )
    q1_26 = _period(
        date(2025, 12, 31),
        datetime(2026, 2, 1, 21, 0, tzinfo=UTC),
        period_type=FundamentalPeriodType.QUARTERLY,
        form="10-Q",
        diluted_eps=0.3,
        diluted_shares=400.0,
    )
    split = SecSplitEvent(
        split_accepted_at=datetime(2026, 2, 1, 21, 0, tzinfo=UTC),
        split_filing_date=date(2026, 2, 1),
        ratio=4.0,
    )
    bundle = SecFundamentalsBundle(periods=(fy24_ttm, fy25_ttm, q1_26), splits=(split,))
    summary = summarize_from_bundle(bundle, as_of=None)
    assert summary is not None
    # Cutoff must equal the global latest accepted_at (2026-02-01), so snapshot, splits, and
    # period counts are all on one consistent post-split basis with zero lookahead mismatch.
    assert summary.snapshot.as_of == datetime(2026, 2, 1, 21, 0, tzinfo=UTC)
    assert summary.snapshot.period.split_factor == pytest.approx(4.0)
    assert summary.snapshot.period.diluted_eps == pytest.approx(1.1)
    assert summary.growth.diluted_eps_growth_yoy == pytest.approx(0.10)
    assert summary.quarterly_periods_count == 1


def test_overflow_and_caller_non_finite_derived_never_propagate_inf_or_nan() -> None:
    extreme = _period(
        date(2026, 9, 30),
        datetime(2026, 11, 1, 21, 0, tzinfo=UTC),
        operating_cash_flow=-1e308,
        capital_spending=1e308,
        short_term_debt=1e308,
        long_term_debt=1e308,
        cash_and_short_term_investments=0.0,
        diluted_shares=1e200,
    )
    derived = compute_period_metrics(extreme)
    for field in dc_fields(derived):
        val = getattr(derived, field.name)
        assert val is None or math.isfinite(val), f"non-finite derived.{field.name}={val}"
    val_extreme = compute_valuation_metrics(extreme, 1e200, derived=derived)
    for field in dc_fields(val_extreme):
        val = getattr(val_extreme, field.name)
        assert val is None or math.isfinite(val), f"non-finite valuation.{field.name}={val}"

    normal = _period(date(2026, 9, 30), datetime(2026, 11, 1, 21, 0, tzinfo=UTC))
    val_bad_derived = compute_valuation_metrics(
        normal,
        40.0,
        derived=SecDerivedPeriodMetrics(net_debt=math.nan, free_cash_flow=math.inf),
    )
    assert val_bad_derived.enterprise_value is None
    assert val_bad_derived.price_to_fcf is None
    assert val_bad_derived.fcf_yield is None


def test_quarterly_period_withholds_annualized_ratios_and_growth_keeps_latest_revision() -> None:
    q = _period(
        date(2026, 3, 31),
        datetime(2026, 5, 1, 21, 0, tzinfo=UTC),
        period_type=FundamentalPeriodType.QUARTERLY,
    )
    derived = compute_period_metrics(q)
    assert derived.operating_margin == pytest.approx(0.25)
    assert derived.current_ratio == pytest.approx(2.0)
    assert derived.roe is None
    assert derived.roa is None

    val = compute_valuation_metrics(q, 40.0, derived=derived)
    assert val.market_cap == pytest.approx(4_000.0)
    assert val.price_to_book == pytest.approx(5.0)
    assert val.pe_ratio is None
    assert val.price_to_sales is None
    assert val.price_to_fcf is None
    assert val.ev_to_operating_profit is None

    # Duplicate fiscal_period_end revisions passed directly: latest accepted_at wins.
    prior_old = _period(date(2025, 9, 30), datetime(2025, 11, 1, 21, 0, tzinfo=UTC), revenue=100.0)
    prior_rev = _period(date(2025, 9, 30), datetime(2026, 11, 1, 21, 0, tzinfo=UTC), revenue=200.0)
    cur = _period(date(2026, 9, 30), datetime(2026, 11, 1, 21, 0, tzinfo=UTC), revenue=250.0)
    g = compute_growth_metrics((prior_old, prior_rev, cur))
    assert g.revenue_growth_yoy == pytest.approx(0.25)


@given(
    price=st.floats(min_value=0.01, max_value=1e6, allow_nan=False, allow_infinity=False),
    rev=st.floats(min_value=1.0, max_value=1e15, allow_nan=False, allow_infinity=False),
    net=st.floats(min_value=-1e15, max_value=1e15, allow_nan=False, allow_infinity=False),
    shares=st.floats(min_value=1.0, max_value=1e12, allow_nan=False, allow_infinity=False),
    split=st.floats(min_value=0.1, max_value=25.0, allow_nan=False, allow_infinity=False),
)
def test_property_all_outputs_finite_and_valuation_split_invariant(
    price: float, rev: float, net: float, shares: float, split: float
) -> None:
    eps = net / shares
    p1 = _period(
        date(2026, 9, 30),
        datetime(2026, 11, 1, 21, 0, tzinfo=UTC),
        revenue=rev,
        net_profit=net,
        diluted_eps=eps,
        diluted_shares=shares,
    )
    p2 = _period(
        date(2026, 9, 30),
        datetime(2026, 11, 1, 21, 0, tzinfo=UTC),
        revenue=rev,
        net_profit=net,
        diluted_eps=eps / split,
        diluted_shares=shares * split,
    )
    d1, d2 = compute_period_metrics(p1), compute_period_metrics(p2)
    v1 = compute_valuation_metrics(p1, price, derived=d1)
    v2 = compute_valuation_metrics(p2, price / split, derived=d2)
    for obj in (d1, d2, v1, v2):
        for field in dc_fields(obj):
            val = getattr(obj, field.name)
            assert val is None or math.isfinite(val)
    assert v1.market_cap == pytest.approx(v2.market_cap, rel=1e-6)
    if v1.pe_ratio is not None:
        assert v2.pe_ratio == pytest.approx(v1.pe_ratio, rel=1e-6)
