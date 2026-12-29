"""Pure, point-in-time downstream calculations over stored SEC XBRL fundamentals.

Computes standard fundamental analysis ratios, derived totals, valuation multiples,
year-over-year growth rates, and multi-year annual CAGRs directly from stored
:class:`SecFundamentalPeriod` / :class:`SecFundamentalSnapshot` records without any
I/O, vendor network calls, or lookahead.

Accounting and PIT guards:
- Every cross-field formula on a carried snapshot requires all participating inputs to
  share the exact same ``fiscal_period_end`` (checked via ``field_period_ends``).
- Missing values stay ``None`` (never substituted with ``0.0``): e.g. ``total_debt``
  requires both ``short_term_debt`` and ``long_term_debt`` to be present and non-negative.
- Negative or zero denominators for undefined ratios (e.g. negative EPS for P/E, negative
  equity for ROE/P/B, negative-signed interest expense for interest coverage, negative prior
  period for YoY growth) return ``None``.
- Share-basis metrics (EPS, per-share figures, market cap, P/E, EPS growth) require
  ``split_basis_verified`` on every participating period.
- YoY growth compares strictly against the same fiscal period one year earlier
  (``fiscal_period_end`` 330..400 days prior, closest to 365d), never a neighbouring quarter.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime

from rivus.core.market_data.fields.ingestion.sec.fundamentals_store import (
    SecFundamentalsStore,
    build_fundamental_snapshot,
    select_fundamental_periods,
)
from rivus.core.market_data.fields.ingestion.sec.types import (
    FUNDAMENTAL_FIELD_MAX_AGE_DAYS,
    FundamentalPeriodType,
    SecFundamentalPeriod,
    SecFundamentalsBundle,
    SecFundamentalSnapshot,
)

# Calendar-day bounds for matching the same fiscal period N years earlier (covers 52/53-week
# fiscal calendars such as AAPL, COST, SYY, WMT while rejecting adjacent quarters).
_YOY_MIN_DAYS = 330
_YOY_MAX_DAYS = 400
_YOY_TARGET_DAYS = 365
_MULTI_YEAR_DRIFT_DAYS = 35


@dataclass(frozen=True)
class SecDerivedPeriodMetrics:
    """Derived cash-flow, balance-sheet, per-share, profitability, and leverage metrics."""

    free_cash_flow: float | None = None
    total_debt: float | None = None
    net_debt: float | None = None
    long_term_liabilities: float | None = None
    working_capital: float | None = None
    fcf_per_share: float | None = None
    book_value_per_share: float | None = None
    sales_per_share: float | None = None
    cfo_per_share: float | None = None
    operating_margin: float | None = None
    net_margin: float | None = None
    fcf_margin: float | None = None
    roe: float | None = None
    roa: float | None = None
    current_ratio: float | None = None
    debt_to_equity: float | None = None
    debt_to_assets: float | None = None
    interest_coverage: float | None = None
    payout_ratio: float | None = None


@dataclass(frozen=True)
class SecValuationMetrics:
    """Market-price valuation multiples anchored to a caller-supplied share price at ``as_of``."""

    share_price: float
    market_cap: float | None = None
    enterprise_value: float | None = None
    pe_ratio: float | None = None
    price_to_sales: float | None = None
    price_to_book: float | None = None
    price_to_fcf: float | None = None
    fcf_yield: float | None = None
    earnings_yield: float | None = None
    dividend_yield: float | None = None
    ev_to_operating_profit: float | None = None


@dataclass(frozen=True)
class SecGrowthMetrics:
    """Point-in-time YoY TTM growth rates and multi-year annual CAGRs."""

    prior_fiscal_period_end: date | None = None
    revenue_growth_yoy: float | None = None
    operating_profit_growth_yoy: float | None = None
    net_profit_growth_yoy: float | None = None
    diluted_eps_growth_yoy: float | None = None
    fcf_growth_yoy: float | None = None
    revenue_cagr_3y: float | None = None
    revenue_cagr_5y: float | None = None
    diluted_eps_cagr_5y: float | None = None
    fcf_cagr_5y: float | None = None


@dataclass(frozen=True)
class SecFundamentalsSummary:
    """Complete point-in-time fundamental summary for one company at ``as_of``."""

    snapshot: SecFundamentalSnapshot
    derived: SecDerivedPeriodMetrics
    growth: SecGrowthMetrics
    valuation: SecValuationMetrics | None
    annual_periods_count: int
    quarterly_periods_count: int


def _finite(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _positive(value: float | None) -> float | None:
    out = _finite(value)
    if out is None or out <= 0.0:
        return None
    return out


def _non_negative(value: float | None) -> float | None:
    out = _finite(value)
    if out is None or out < 0.0:
        return None
    return out


def _same_period(field_period_ends: Mapping[str, date] | None, *field_names: str) -> bool:
    """Verify every named field came from the exact same ``fiscal_period_end``."""
    if field_period_ends is None:
        return True
    if not field_names:
        return True
    first = field_period_ends.get(field_names[0])
    if first is None:
        return False
    return all(field_period_ends.get(name) == first for name in field_names[1:])


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    num = _finite(numerator)
    den = _positive(denominator)
    if num is None or den is None:
        return None
    out = num / den
    return out if math.isfinite(out) else None


def _period_fcf(
    period: SecFundamentalPeriod,
    field_period_ends: Mapping[str, date] | None = None,
) -> float | None:
    cfo = _finite(period.operating_cash_flow)
    capex = _non_negative(period.capital_spending)
    if cfo is None or capex is None:
        return None
    if not _same_period(field_period_ends, "operating_cash_flow", "capital_spending"):
        return None
    return _finite(cfo - capex)


def compute_period_metrics(
    period: SecFundamentalPeriod,
    *,
    field_period_ends: Mapping[str, date] | None = None,
) -> SecDerivedPeriodMetrics:
    """Compute derived totals, per-share figures, margins, returns, and leverage for ``period``.

    Flow-to-stock annualized return ratios (``roe``, ``roa``) require an annualized period
    (``TTM`` or ``ANNUAL``) and return ``None`` for single-quarter periods.
    """
    ends = field_period_ends
    is_annualized = period.period_type is not FundamentalPeriodType.QUARTERLY
    rev = _positive(period.revenue)
    op = _finite(period.operating_profit)
    net = _finite(period.net_profit)
    eps = _finite(period.diluted_eps) if period.split_basis_verified else None
    shares = _positive(period.diluted_shares) if period.split_basis_verified else None
    div_ps = _non_negative(period.dividends_per_share) if period.split_basis_verified else None
    interest = _positive(period.interest_cost)
    cfo = _finite(period.operating_cash_flow)
    curr_a = _non_negative(period.current_assets)
    tot_a = _positive(period.total_assets)
    curr_l = _non_negative(period.current_liabilities)
    tot_l = _non_negative(period.total_liabilities)
    st_debt = _non_negative(period.short_term_debt)
    lt_debt = _non_negative(period.long_term_debt)
    cash = _non_negative(period.cash_and_short_term_investments)
    eq = _finite(period.equity)
    pos_eq = _positive(eq)

    fcf = _period_fcf(period, ends)
    total_debt = (
        _finite(st_debt + lt_debt)
        if st_debt is not None
        and lt_debt is not None
        and _same_period(ends, "short_term_debt", "long_term_debt")
        else None
    )
    net_debt = (
        _finite(total_debt - cash)
        if total_debt is not None
        and cash is not None
        and _same_period(
            ends, "short_term_debt", "long_term_debt", "cash_and_short_term_investments"
        )
        else None
    )
    lt_liab = (
        _finite(tot_l - curr_l)
        if tot_l is not None
        and curr_l is not None
        and tot_l >= curr_l
        and _same_period(ends, "total_liabilities", "current_liabilities")
        else None
    )
    working_cap = (
        _finite(curr_a - curr_l)
        if curr_a is not None
        and curr_l is not None
        and _same_period(ends, "current_assets", "current_liabilities")
        else None
    )

    fcf_ps = (
        _ratio(fcf, shares)
        if _same_period(ends, "operating_cash_flow", "capital_spending", "diluted_shares")
        else None
    )
    bv_ps = _ratio(eq, shares) if _same_period(ends, "equity", "diluted_shares") else None
    sales_ps = _ratio(rev, shares) if _same_period(ends, "revenue", "diluted_shares") else None
    cfo_ps = (
        _ratio(cfo, shares) if _same_period(ends, "operating_cash_flow", "diluted_shares") else None
    )

    op_margin = _ratio(op, rev) if _same_period(ends, "operating_profit", "revenue") else None
    net_margin = _ratio(net, rev) if _same_period(ends, "net_profit", "revenue") else None
    fcf_margin = (
        _ratio(fcf, rev)
        if _same_period(ends, "operating_cash_flow", "capital_spending", "revenue")
        else None
    )
    roe = (
        _ratio(net, pos_eq)
        if is_annualized and _same_period(ends, "net_profit", "equity")
        else None
    )
    roa = (
        _ratio(net, tot_a)
        if is_annualized and _same_period(ends, "net_profit", "total_assets")
        else None
    )

    curr_ratio = (
        _ratio(curr_a, curr_l)
        if _same_period(ends, "current_assets", "current_liabilities")
        else None
    )
    d_to_e = (
        _ratio(total_debt, pos_eq)
        if _same_period(ends, "short_term_debt", "long_term_debt", "equity")
        else None
    )
    d_to_a = (
        _ratio(total_debt, tot_a)
        if _same_period(ends, "short_term_debt", "long_term_debt", "total_assets")
        else None
    )
    int_cov = (
        _ratio(op, interest) if _same_period(ends, "operating_profit", "interest_cost") else None
    )
    payout = (
        _ratio(div_ps, _positive(eps))
        if div_ps is not None and _same_period(ends, "dividends_per_share", "diluted_eps")
        else None
    )

    return SecDerivedPeriodMetrics(
        free_cash_flow=fcf,
        total_debt=total_debt,
        net_debt=net_debt,
        long_term_liabilities=lt_liab,
        working_capital=working_cap,
        fcf_per_share=fcf_ps,
        book_value_per_share=bv_ps,
        sales_per_share=sales_ps,
        cfo_per_share=cfo_ps,
        operating_margin=op_margin,
        net_margin=net_margin,
        fcf_margin=fcf_margin,
        roe=roe,
        roa=roa,
        current_ratio=curr_ratio,
        debt_to_equity=d_to_e,
        debt_to_assets=d_to_a,
        interest_coverage=int_cov,
        payout_ratio=payout,
    )


def compute_valuation_metrics(
    period: SecFundamentalPeriod,
    share_price: float,
    *,
    derived: SecDerivedPeriodMetrics | None = None,
    field_period_ends: Mapping[str, date] | None = None,
) -> SecValuationMetrics:
    """Compute valuation multiples from ``period`` and a positive finite ``share_price``.

    Flow-based valuation multiples (P/E, P/S, P/FCF, FCF yield, earnings yield, dividend yield,
    EV/operating profit) require an annualized period (``TTM`` or ``ANNUAL``) and return ``None``
    for single-quarter periods.
    """
    price = _positive(share_price)
    if price is None:
        raise ValueError(f"share_price must be finite and strictly positive, got {share_price!r}")
    ends = field_period_ends
    is_annualized = period.period_type is not FundamentalPeriodType.QUARTERLY
    metrics = (
        derived if derived is not None else compute_period_metrics(period, field_period_ends=ends)
    )
    shares = _positive(period.diluted_shares) if period.split_basis_verified else None
    eps = _finite(period.diluted_eps) if period.split_basis_verified else None
    div_ps = _non_negative(period.dividends_per_share) if period.split_basis_verified else None
    safe_net_debt = _finite(metrics.net_debt)
    safe_fcf = _finite(metrics.free_cash_flow)

    market_cap = _finite(price * shares) if shares is not None else None
    ev = (
        _finite(market_cap + safe_net_debt)
        if market_cap is not None
        and safe_net_debt is not None
        and _same_period(
            ends,
            "diluted_shares",
            "short_term_debt",
            "long_term_debt",
            "cash_and_short_term_investments",
        )
        else None
    )
    pe = _ratio(price, _positive(eps)) if is_annualized else None
    p_s = (
        _ratio(market_cap, _positive(period.revenue))
        if is_annualized and _same_period(ends, "diluted_shares", "revenue")
        else None
    )
    p_b = (
        _ratio(market_cap, _positive(period.equity))
        if _same_period(ends, "diluted_shares", "equity")
        else None
    )
    p_fcf = (
        _ratio(market_cap, _positive(safe_fcf))
        if is_annualized
        and _same_period(ends, "diluted_shares", "operating_cash_flow", "capital_spending")
        else None
    )
    fcf_yield = (
        _ratio(safe_fcf, market_cap)
        if is_annualized
        and _same_period(ends, "diluted_shares", "operating_cash_flow", "capital_spending")
        else None
    )
    earnings_yield = _ratio(eps, price) if is_annualized else None
    dividend_yield = _ratio(div_ps, price) if is_annualized else None
    ev_ebit = (
        _ratio(_positive(ev), _positive(period.operating_profit))
        if is_annualized
        and _same_period(
            ends,
            "diluted_shares",
            "short_term_debt",
            "long_term_debt",
            "cash_and_short_term_investments",
            "operating_profit",
        )
        else None
    )

    return SecValuationMetrics(
        share_price=price,
        market_cap=market_cap,
        enterprise_value=ev,
        pe_ratio=pe,
        price_to_sales=p_s,
        price_to_book=p_b,
        price_to_fcf=p_fcf,
        fcf_yield=fcf_yield,
        earnings_yield=earnings_yield,
        dividend_yield=dividend_yield,
        ev_to_operating_profit=ev_ebit,
    )


def _dedup_latest_by_period_end(
    periods: Sequence[SecFundamentalPeriod],
) -> list[SecFundamentalPeriod]:
    """Keep the newest revision per ``fiscal_period_end``, sorted oldest period_end first."""
    latest_by_end: dict[date, SecFundamentalPeriod] = {}
    for period in periods:
        prev = latest_by_end.get(period.fiscal_period_end)
        if prev is None or period.accepted_at >= prev.accepted_at:
            latest_by_end[period.fiscal_period_end] = period
    return sorted(latest_by_end.values(), key=lambda p: (p.fiscal_period_end, p.accepted_at))


def _match_prior_period(
    periods: Sequence[SecFundamentalPeriod],
    target_end: date,
    *,
    min_days: int,
    max_days: int,
    ideal_days: int,
) -> SecFundamentalPeriod | None:
    best: SecFundamentalPeriod | None = None
    best_distance: int | None = None
    for candidate in periods:
        delta = (target_end - candidate.fiscal_period_end).days
        if not (min_days <= delta <= max_days):
            continue
        distance = abs(delta - ideal_days)
        if best is None or best_distance is None or distance <= best_distance:
            best = candidate
            best_distance = distance
    return best


def _yoy_change(current: float | None, prior: float | None) -> float | None:
    cur = _finite(current)
    prev = _positive(prior)
    if cur is None or prev is None:
        return None
    out = (cur / prev) - 1.0
    return out if math.isfinite(out) else None


def _extract_positive_revenue(period: SecFundamentalPeriod) -> float | None:
    return _positive(period.revenue)


def _extract_positive_verified_eps(period: SecFundamentalPeriod) -> float | None:
    if not period.split_basis_verified:
        return None
    return _positive(period.diluted_eps)


def _extract_positive_fcf(period: SecFundamentalPeriod) -> float | None:
    return _positive(_period_fcf(period))


def _annual_cagr(
    annual_periods: Sequence[SecFundamentalPeriod],
    years: int,
    extractor: Callable[[SecFundamentalPeriod], float | None],
) -> float | None:
    if years <= 0 or len(annual_periods) < 2:
        return None
    ordered = _dedup_latest_by_period_end(annual_periods)
    if len(ordered) < 2:
        return None
    latest = ordered[-1]
    ideal_days = years * _YOY_TARGET_DAYS
    prior = _match_prior_period(
        ordered[:-1],
        latest.fiscal_period_end,
        min_days=ideal_days - _MULTI_YEAR_DRIFT_DAYS,
        max_days=ideal_days + _MULTI_YEAR_DRIFT_DAYS,
        ideal_days=ideal_days,
    )
    if prior is None:
        return None
    end_val = extractor(latest)
    start_val = extractor(prior)
    if end_val is None or start_val is None:
        return None
    out = (end_val / start_val) ** (1.0 / years) - 1.0
    return out if math.isfinite(out) else None


def compute_growth_metrics(
    ttm_periods: Sequence[SecFundamentalPeriod],
    annual_periods: Sequence[SecFundamentalPeriod] = (),
) -> SecGrowthMetrics:
    """Compute strict PIT YoY growth from TTM periods and multi-year CAGRs from annual periods.

    Callers must pass periods already filtered by ``accepted_at <= as_of`` and split-adjusted
    onto ``as_of``'s share basis (as returned by :meth:`SecFundamentalsStore.read_periods`).
    """
    prior_end: date | None = None
    rev_yoy: float | None = None
    op_yoy: float | None = None
    net_yoy: float | None = None
    eps_yoy: float | None = None
    fcf_yoy: float | None = None

    if ttm_periods:
        ordered_ttm = _dedup_latest_by_period_end(ttm_periods)
        latest = ordered_ttm[-1]
        prior = _match_prior_period(
            ordered_ttm[:-1],
            latest.fiscal_period_end,
            min_days=_YOY_MIN_DAYS,
            max_days=_YOY_MAX_DAYS,
            ideal_days=_YOY_TARGET_DAYS,
        )
        if prior is not None:
            prior_end = prior.fiscal_period_end
            rev_yoy = _yoy_change(_positive(latest.revenue), prior.revenue)
            op_yoy = _yoy_change(latest.operating_profit, prior.operating_profit)
            net_yoy = _yoy_change(latest.net_profit, prior.net_profit)
            if latest.split_basis_verified and prior.split_basis_verified:
                eps_yoy = _yoy_change(latest.diluted_eps, prior.diluted_eps)
            fcf_yoy = _yoy_change(_period_fcf(latest), _period_fcf(prior))

    return SecGrowthMetrics(
        prior_fiscal_period_end=prior_end,
        revenue_growth_yoy=rev_yoy,
        operating_profit_growth_yoy=op_yoy,
        net_profit_growth_yoy=net_yoy,
        diluted_eps_growth_yoy=eps_yoy,
        fcf_growth_yoy=fcf_yoy,
        revenue_cagr_3y=_annual_cagr(annual_periods, 3, _extract_positive_revenue),
        revenue_cagr_5y=_annual_cagr(annual_periods, 5, _extract_positive_revenue),
        diluted_eps_cagr_5y=_annual_cagr(annual_periods, 5, _extract_positive_verified_eps),
        fcf_cagr_5y=_annual_cagr(annual_periods, 5, _extract_positive_fcf),
    )


def summarize_from_bundle(
    bundle: SecFundamentalsBundle,
    *,
    as_of: datetime | None = None,
    share_price: float | None = None,
    max_age_days: int = FUNDAMENTAL_FIELD_MAX_AGE_DAYS,
) -> SecFundamentalsSummary | None:
    """Compute a complete PIT fundamental summary from a raw stored bundle."""
    snapshot = build_fundamental_snapshot(
        bundle,
        as_of=as_of,
        max_age_days=max_age_days,
        split_adjusted=True,
    )
    if snapshot is None:
        return None
    cutoff = snapshot.as_of
    ttm = select_fundamental_periods(
        bundle, period_type=FundamentalPeriodType.TTM, as_of=cutoff, split_adjusted=True
    )
    annual = select_fundamental_periods(
        bundle, period_type=FundamentalPeriodType.ANNUAL, as_of=cutoff, split_adjusted=True
    )
    quarterly = select_fundamental_periods(
        bundle, period_type=FundamentalPeriodType.QUARTERLY, as_of=cutoff, split_adjusted=True
    )
    derived = compute_period_metrics(snapshot.period, field_period_ends=snapshot.field_period_ends)
    growth = compute_growth_metrics(ttm, annual)
    valuation = (
        compute_valuation_metrics(
            snapshot.period,
            share_price,
            derived=derived,
            field_period_ends=snapshot.field_period_ends,
        )
        if share_price is not None
        else None
    )
    return SecFundamentalsSummary(
        snapshot=snapshot,
        derived=derived,
        growth=growth,
        valuation=valuation,
        annual_periods_count=len(annual),
        quarterly_periods_count=len(quarterly),
    )


def summarize_company_fundamentals(
    store: SecFundamentalsStore,
    instrument_id: str,
    *,
    as_of: datetime | None = None,
    share_price: float | None = None,
    max_age_days: int = FUNDAMENTAL_FIELD_MAX_AGE_DAYS,
) -> SecFundamentalsSummary | None:
    """Read ``instrument_id`` once from ``store`` and return its full PIT fundamental summary."""
    bundle = store.read_bundle(instrument_id)
    if not bundle.periods:
        return None
    return summarize_from_bundle(
        bundle,
        as_of=as_of,
        share_price=share_price,
        max_age_days=max_age_days,
    )
