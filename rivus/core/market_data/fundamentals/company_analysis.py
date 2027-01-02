"""Deterministic standard company analysis engine (Approved Design A + CEO spec).

Computes all figures, checks, headline/summary facts, aligned chart series, price-change
driver decomposition, quarterly trends, peer comparisons, ownership summaries, and historical
drawdown statistics purely from stored SEC XBRL fundamentals, stored daily closing prices,
and stored ownership/short-interest records.

Design invariants:
- Pure and I/O-free: zero network calls, zero vendor imports, zero ``datetime.now()`` calls.
- Strict point-in-time cutoff (``as_of``): no filing, split, price, or ownership record with
  an availability timestamp after ``as_of`` is ever read.
- Missing is never zero and never counts as a failed check: ``CheckState.MISSING`` and
  ``CheckState.NOT_APPLICABLE`` are excluded from ``met_count / counted_count``.
- Facts and history only: no buy/sell/hold advice, no overall company score, no price target,
  no analyst forecasts (explicitly noted as past growth only), and no Simply Wall St wording.
- Shared across chat, Playground, and MCP so every surface reports identical numbers.
"""

from __future__ import annotations

import math
import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from enum import StrEnum

from rivus.core.market_data.fields.ingestion.sec.fundamentals_metrics import (
    SecDerivedPeriodMetrics,
    compute_period_metrics,
)
from rivus.core.market_data.fields.ingestion.sec.fundamentals_store import (
    build_fundamental_snapshot,
    select_fundamental_periods,
)
from rivus.core.market_data.fields.ingestion.sec.types import (
    FUNDAMENTAL_FIELD_MAX_AGE_DAYS,
    FundamentalPeriodType,
    SecFundamentalPeriod,
    SecFundamentalsBundle,
    SecSplitEvent,
)

NO_ADVICE_NOTICE = (
    "Facts and filed history only. Rivus gives no buy, sell, or hold call, "
    "no price target, and no overall company score."
)
PAST_GROWTH_ONLY_NOTICE = "Past growth only: analyst forecasts are not stored or shown."
COMPARISON_LINE_DISCLAIMER = "not an estimate of value"

_MONTH_NAMES: tuple[str, ...] = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_MONTH_SHORT: tuple[str, ...] = tuple(m[:3] for m in _MONTH_NAMES)
_SMALL_WORDS: tuple[str, ...] = (
    "no",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
)

_YOY_TARGET_DAYS = 365
_MULTI_YEAR_DRIFT_DAYS = 45
_ROLLING_INTERIM_MIN_DAYS = 35
_PEER_STALE_MAX_DAYS = 220
_DRAWDOWN_HORIZONS: tuple[int, ...] = (21, 63, 252)
_FORBIDDEN_PROSE_RE = re.compile(
    r"[—–]"
    r"|(?i:\b(?:buy|sell|cheap|expensive|undervalued|overvalued|good|strong|"
    r"attractive|impressive|snowflake|simply\s+wall\s+st)\b)"
    r"|\b(?:nan|None|inf)\b"
)


def _scrub_allowed_names(text: str, allowed_names: Sequence[str]) -> str:
    if not allowed_names:
        return text
    scrubbed = text
    for name in sorted(
        {n.strip() for n in allowed_names if n and n.strip()}, key=len, reverse=True
    ):
        scrubbed = scrubbed.replace(name, "COMPANY")
    return scrubbed


def has_forbidden_prose(text: str, *, allowed_names: Sequence[str] = ()) -> bool:
    """Return True if ``text`` contains advice/evaluative wording, em-dashes, or nan/None."""
    return bool(_FORBIDDEN_PROSE_RE.search(_scrub_allowed_names(text, allowed_names)))


class CompanyKind(StrEnum):
    """SEC SIC-based issuer category controlling financial-statement applicability."""

    GENERAL = "general"
    BANK = "bank"
    INSURER = "insurer"
    REIT = "reit"


class CheckState(StrEnum):
    """Outcome of one factual check; only ``MET`` and ``NOT_MET`` enter area counts."""

    MET = "yes"
    NOT_MET = "no"
    MISSING = "missing"
    NOT_APPLICABLE = "na"


class AnalysisStatus(StrEnum):
    """Overall completeness of a company analysis response."""

    AVAILABLE = "available"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"


class HeadlineBusinessBranch(StrEnum):
    """Deterministic business branch driving the Design A research-page headline."""

    B1_LOSS = "B1"
    B2_FASTEST_REVENUE = "B2"
    B3_ONE_QUARTER_PROFIT = "B3"
    B4_RECORD_EPS = "B4"
    B5_GENERAL = "B5"
    UNAVAILABLE = "unavailable"


class HeadlinePriceBranch(StrEnum):
    """Deterministic price branch driving the second half of the Design A headline."""

    P1_OPEN_DRAWDOWN = "P1"
    P2_YEAR_MOVE = "P2"
    P3_FLAT = "P3"
    UNAVAILABLE = "unavailable"


class PriceBridgeBranch(StrEnum):
    """Factorization branch of the Design A price-change explanation bar."""

    GENERAL_PE = "general_pe"
    BANK_BOOK_RETURN = "bank_book_return"
    LOSS_PRICE_TO_SALES = "loss_price_to_sales"
    UNAVAILABLE = "unavailable"


class BridgePartKind(StrEnum):
    """Visual/semantic grouping of a price-change bridge factor."""

    BUSINESS = "business"
    MARKET = "market"


class QuarterlyMetricKind(StrEnum):
    """Metric shown in the 12-quarter lower-band bar chart."""

    REVENUE_YOY_PCT = "revenue_yoy_pct"
    NET_PROFIT_YOY_USD = "net_profit_yoy_usd"


@dataclass(frozen=True)
class DailyClosePoint:
    """One split-adjusted daily closing price."""

    day: date
    close: float


@dataclass(frozen=True)
class ShareCountObservation:
    """Cover-page shares outstanding as reported on a periodic SEC filing."""

    shares: float
    period_end: date
    filing_date: date
    source: str = "SEC filing cover page"
    split_adjusted: bool = False


@dataclass(frozen=True)
class Form4TradeRecord:
    """One parsed SEC Form 4 Table I non-derivative transaction row."""

    reporting_owner_id: str
    transaction_date: date
    filing_date: date
    accepted_at: datetime
    transaction_code: str
    acquired_disposed_code: str
    shares: float
    price_per_share: float


@dataclass(frozen=True)
class Institutional13fObservation:
    """One quarter-end SEC Form 13F institutional holding aggregate."""

    quarter_end: date
    available_date: date
    shares_held: float
    holder_count: int | None
    includes_options: bool = False
    split_adjusted: bool = True


@dataclass(frozen=True)
class ShortInterestObservation:
    """One FINRA bi-monthly settlement short-interest position."""

    settlement_date: date
    short_shares: float


@dataclass(frozen=True)
class OwnershipInputs:
    """Optional ownership & insider inputs read from Rivus stores."""

    form4_trades: tuple[Form4TradeRecord, ...] | None = None
    form4_source: str = "SEC Form 4"
    form4_unavailable_reason: str | None = None
    institutional_13f: tuple[Institutional13fObservation, ...] | None = None
    institutional_13f_source: str = "SEC Form 13F"
    institutional_13f_unavailable_reason: str | None = None
    short_interest: tuple[ShortInterestObservation, ...] | None = None
    short_interest_source: str = "FINRA short interest"
    short_interest_unavailable_reason: str | None = None


@dataclass(frozen=True)
class PeerCompanyInput:
    """One same-SIC peer's stored fundamentals and latest daily close."""

    ticker: str
    company_name: str
    bundle: SecFundamentalsBundle
    latest_close: float | None = None
    price_date: date | None = None


@dataclass(frozen=True)
class MissingSourceNotice:
    """Explicit disclosure of an unavailable or unconfigured data dependency."""

    source: str
    reason: str


@dataclass(frozen=True)
class CompanyAnalysisInput:
    """All inputs needed to compute a deterministic standard company analysis."""

    ticker: str
    company_name: str
    bundle: SecFundamentalsBundle
    daily_closes: tuple[DailyClosePoint, ...] = ()
    price_source: str = "Stored daily closes"
    as_of: datetime | None = None
    shares_on_cover: tuple[ShareCountObservation, ...] = ()
    peers: tuple[PeerCompanyInput, ...] = ()
    ownership: OwnershipInputs | None = None
    dividend_payer_yields: tuple[float, ...] = ()
    missing_sources: tuple[MissingSourceNotice, ...] = ()
    max_age_days: int = FUNDAMENTAL_FIELD_MAX_AGE_DAYS


@dataclass(frozen=True)
class AnalysisCheck:
    """One deterministic factual check with exact threshold, period end, and source."""

    key: str
    label: str
    state: CheckState
    value: float | None
    value_text: str | None
    limit_text: str
    period_end: date | None
    source: str | None
    reason: str | None = None


@dataclass(frozen=True)
class AnalysisArea:
    """One of the seven standard analysis areas from the CEO build specification."""

    key: str
    title: str
    headline: str
    headline_sub: str | None
    met_count: int | None
    counted_count: int | None
    applicable: bool
    checks: tuple[AnalysisCheck, ...]
    source: str | None


@dataclass(frozen=True)
class HeadlineSummary:
    """Design A factual headline and 2-3 sentence note derived strictly from code."""

    business_branch: HeadlineBusinessBranch
    price_branch: HeadlinePriceBranch
    headline: str
    note: str


@dataclass(frozen=True)
class WeeklyPricePoint:
    """One weekly point on the aligned Design A log-scale price chart."""

    day: date
    close: float
    filed_eps: float | None
    pe_ratio: float | None
    comparison_value: float | None


@dataclass(frozen=True)
class MarkedDrawdown:
    """One peak-to-trough fall marked on the Design A price chart."""

    peak_date: date
    peak_price: float
    bottom_date: date
    bottom_price: float
    depth: float
    recovered_date: date | None


@dataclass(frozen=True)
class PriceChartModel:
    """Aligned weekly price series, median-P/E comparison line, and marked falls."""

    weekly_points: tuple[WeeklyPricePoint, ...]
    median_pe_10y: float | None
    median_pe_years: int
    comparison_line_label: str | None
    marked_falls: tuple[MarkedDrawdown, ...]
    open_fall: MarkedDrawdown | None
    more_falls_omitted: bool
    price_change_1y: float | None
    price_change_5y: float | None


@dataclass(frozen=True)
class PriceBridgePart:
    """One multiplicative driver in the Design A price-change bar."""

    name: str
    subtitle: str
    multiplier: float
    kind: BridgePartKind


@dataclass(frozen=True)
class PriceBridgeModel:
    """Exact multiplicative breakdown reconciling start price to end price."""

    branch: PriceBridgeBranch
    start_date: date | None
    start_price: float | None
    end_price: float | None
    total_multiplier: float | None
    parts: tuple[PriceBridgePart, ...]
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class YearlyColumn:
    """One column shared between the Design A chart and financial table."""

    label: str
    period_start: date
    period_end: date
    filing_date: date
    is_rolling_ttm: bool
    fiscal_year: int | None


@dataclass(frozen=True)
class YearlyTableRow:
    """One row of the aligned Design A financial table (missing stays ``None``)."""

    key: str
    label: str
    decimals: int
    quiet: bool
    values: tuple[float | None, ...]
    cagr_pct: float | None


@dataclass(frozen=True)
class YearlyTableGroup:
    """One titled section of the Design A financial table."""

    title: str
    rows: tuple[YearlyTableRow, ...]


@dataclass(frozen=True)
class YearlyTableModel:
    """Up to 10 aligned yearly columns (desktop) with latest 5 for phone."""

    fiscal_year_end_month: str | None
    is_rolling_latest: bool
    columns: tuple[YearlyColumn, ...]
    phone_column_count: int
    groups: tuple[YearlyTableGroup, ...]


@dataclass(frozen=True)
class QuarterlyBarPoint:
    """One quarter bar in the Design A lower-band chart."""

    period_end: date
    period_end_year_before: date
    value: float | None
    highlighted: bool


@dataclass(frozen=True)
class QuarterlyBandModel:
    """Up to 12 quarters of YoY revenue % or net-profit $B change."""

    metric_kind: QuarterlyMetricKind
    heading: str
    caption: str
    quarters: tuple[QuarterlyBarPoint, ...]


@dataclass(frozen=True)
class PeerComparisonRow:
    """One row in the Design A SIC peer table."""

    ticker: str
    company_name: str
    is_company: bool
    pe_ratio: float | None
    revenue_growth_1y: float | None
    period_end: date | None
    left_out_reason: str | None = None


@dataclass(frozen=True)
class InsiderBucketSummary:
    """12-month Form 4 open-market buy or sell summary (codes P / S only)."""

    people_count: int
    shares: float
    notional_usd: float


@dataclass(frozen=True)
class ShortInterestPoint:
    """One dated short-interest percentage observation."""

    settlement_date: date
    short_shares: float
    share_of_all: float | None


@dataclass(frozen=True)
class OwnershipSummary:
    """Owners & insiders summary (Form 4 P/S, 13F stock-only, FINRA short interest)."""

    insiders_available: bool
    insiders_window_start: date | None
    insiders_window_end: date | None
    insiders_buys: InsiderBucketSummary | None
    insiders_sells: InsiderBucketSummary | None
    insiders_unavailable_reason: str | None
    insiders_source: str | None
    funds_available: bool
    funds_share_of_all: float | None
    funds_shares_held: float | None
    funds_holder_count: int | None
    funds_as_of: date | None
    funds_year_ago_share: float | None
    funds_year_ago_date: date | None
    funds_unavailable_reason: str | None
    funds_source: str | None
    short_available: bool
    short_share_of_all: float | None
    short_shares: float | None
    short_as_of: date | None
    short_year_ago_share: float | None
    short_year_ago_date: date | None
    short_series: tuple[ShortInterestPoint, ...]
    short_unavailable_reason: str | None
    short_source: str | None
    summary_text: str


@dataclass(frozen=True)
class DrawdownEvent:
    """One historical fall of 10% or 20% from the running high with forward returns."""

    event_date: date
    peak_date: date
    fall_pct: float
    after_1m_pct: float | None
    after_3m_pct: float | None
    after_12m_pct: float | None


@dataclass(frozen=True)
class HorizonSummary:
    """Median forward return and sample count for one trading-day horizon."""

    trading_days: int
    median_return_pct: float | None
    sample_count: int


@dataclass(frozen=True)
class DrawdownBucket:
    """All historical falls at one threshold (10% or 20%)."""

    threshold_pct: float
    label: str
    event_count: int
    horizons: tuple[HorizonSummary, ...]
    events: tuple[DrawdownEvent, ...]


@dataclass(frozen=True)
class DrawdownHistoryModel:
    """Historical drawdown statistics vs ordinary trading days."""

    start_date: date | None
    end_date: date | None
    buckets: tuple[DrawdownBucket, ...]
    ordinary_day: tuple[HorizonSummary, ...]
    source: str | None


@dataclass(frozen=True)
class CompanyAnalysisReport:
    """Complete deterministic standard company analysis (Design A + 7 standard areas)."""

    ticker: str
    company_name: str
    company_kind: CompanyKind
    sic: str | None
    sic_description: str | None
    as_of: datetime
    status: AnalysisStatus
    price: float | None
    price_date: date | None
    price_source: str | None
    trailing_period_end: date | None
    latest_filing_date: date | None
    latest_form: str | None
    fiscal_year_end_month: str | None
    market_cap: float | None
    market_cap_share_basis: str | None
    dividend_yield: float | None
    headline: HeadlineSummary
    price_chart: PriceChartModel
    price_bridge: PriceBridgeModel
    yearly_table: YearlyTableModel
    quarterly_band: QuarterlyBandModel | None
    peers: tuple[PeerComparisonRow, ...]
    owners: OwnershipSummary
    drawdown_history: DrawdownHistoryModel
    areas: tuple[AnalysisArea, ...]
    methodology_notes: tuple[str, ...]
    sources: tuple[str, ...]
    missing_sources: tuple[MissingSourceNotice, ...]
    no_advice_notice: str = NO_ADVICE_NOTICE
    past_growth_only_notice: str = PAST_GROWTH_ONLY_NOTICE


# ---------------------------------------------------------------------------
# Internal context carriers (keep helper arity small and typed).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _QuarterComparison:
    current: SecFundamentalPeriod
    prior: SecFundamentalPeriod
    revenue_yoy: float | None
    net_profit_diff: float | None


@dataclass(frozen=True)
class _BusinessHeadlineState:
    branch: HeadlineBusinessBranch
    g_now: float | None
    slower: tuple[float, ...]
    since_year: int | None
    np_sum: float | None
    np0_sum: float | None
    top_q: _QuarterComparison | None
    top_add: float | None
    rest_add: float | None
    top_share: float


@dataclass(frozen=True)
class _PriceHeadlineState:
    branch: HeadlinePriceBranch
    latest_price: float | None
    price_date: date | None
    p1: float | None
    e1: float | None
    p5: float | None
    e5: float | None
    y1: float | None
    y5: float | None
    pe_now: float | None
    open_fall: MarkedDrawdown | None


@dataclass(frozen=True)
class _PeerRollup:
    rows: tuple[PeerComparisonRow, ...]
    pe_values: tuple[float, ...]
    ps_values: tuple[float, ...]
    pfcf_values: tuple[float, ...]


@dataclass(frozen=True)
class _AreaBuildContext:
    kind: CompanyKind
    latest: SecFundamentalPeriod
    derived: SecDerivedPeriodMetrics
    ttm_periods: tuple[SecFundamentalPeriod, ...]
    annual_periods: tuple[SecFundamentalPeriod, ...]
    weekly_points: tuple[WeeklyPricePoint, ...]
    latest_price: float | None
    price_date: date | None
    price_source: str | None
    peers: _PeerRollup
    dividend_payer_yields: tuple[float, ...]
    owners: OwnershipSummary
    drawdown_history: DrawdownHistoryModel
    prior_1y: SecFundamentalPeriod | None
    prior_5y: SecFundamentalPeriod | None
    src: str
    val_source: str
    field_period_ends: Mapping[str, date] | None = None


def _fields_same_period(ctx: _AreaBuildContext, *field_names: str) -> bool:
    ends = ctx.field_period_ends
    if ends is None or not field_names:
        return True
    first = ends.get(field_names[0])
    if first is None:
        return False
    return all(ends.get(name) == first for name in field_names[1:])


# ---------------------------------------------------------------------------
# Public classification & validation helpers.
# ---------------------------------------------------------------------------


def classify_company_kind(sic: str | None) -> CompanyKind:
    """Classify an issuer strictly from its 4-digit SEC SIC code."""
    if sic is None:
        return CompanyKind.GENERAL
    digits = sic.strip()
    if not digits.isdigit():
        return CompanyKind.GENERAL
    code = int(digits)
    if 6000 <= code <= 6199:
        return CompanyKind.BANK
    if 6300 <= code <= 6499:
        return CompanyKind.INSURER
    if code == 6798:
        return CompanyKind.REIT
    return CompanyKind.GENERAL


def is_financial_kind(kind: CompanyKind) -> bool:
    """True for banks, insurers, and REITs where standard FCF/working-capital checks do not fit."""
    return kind in (CompanyKind.BANK, CompanyKind.INSURER, CompanyKind.REIT)


def assert_no_forbidden_language(text: str, *, allowed_names: Sequence[str] = ()) -> None:
    """Raise ``ValueError`` if generated copy contains advice, ratings, or banned terms."""
    match = _FORBIDDEN_PROSE_RE.search(_scrub_allowed_names(text, allowed_names))
    if match is not None:
        raise ValueError(f"Generated analysis text contains forbidden term {match.group()!r}")


# ---------------------------------------------------------------------------
# Numeric & formatting primitives.
# ---------------------------------------------------------------------------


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


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    num = _finite(numerator)
    den = _positive(denominator)
    if num is None or den is None:
        return None
    out = num / den
    return out if math.isfinite(out) else None


def _scale(value: float | None, factor: float) -> float | None:
    return None if value is None else value * factor


def _fmt_num(value: float, decimals: int = 1) -> str:
    return f"{value:,.{decimals}f}".replace("-", "−")


def _fmt_usd(value: float) -> str:
    if value < 0:
        return f"−${abs(value):,.2f}"
    return f"${value:,.2f}"


def _fmt_bn(value: float) -> str:
    abs_val = abs(value)
    prefix = "−" if value < 0 else ""
    if abs_val >= 1e12:
        return f"{prefix}${abs_val / 1e12:.2f} trillion"
    if abs_val >= 1e9:
        return f"{prefix}${abs_val / 1e9:,.1f} billion"
    if abs_val >= 1e6:
        return f"{prefix}${abs_val / 1e6:,.1f} million"
    return f"{prefix}${abs_val:,.0f}"


def _fmt_shares(value: float) -> str:
    abs_val = abs(value)
    prefix = "−" if value < 0 else ""
    if abs_val >= 1e9:
        return f"{prefix}{abs_val / 1e9:,.1f} billion shares"
    if abs_val >= 1e6:
        return f"{prefix}{abs_val / 1e6:,.1f} million shares"
    unit = "share" if round(abs_val) == 1 else "shares"
    return f"{prefix}{abs_val:,.0f} {unit}"


def _fmt_money_short(value: float) -> str:
    abs_val = abs(value)
    prefix = "−" if value < 0 else ""
    if abs_val >= 1e12:
        return f"{prefix}${abs_val / 1e12:.1f}T"
    if abs_val >= 1e9:
        return f"{prefix}${abs_val / 1e9:.1f}B"
    if abs_val >= 1e6:
        return f"{prefix}${abs_val / 1e6:.1f}M"
    return f"{prefix}${abs_val:,.2f}"


def _fmt_pct(value: float, decimals: int = 1, *, signed: bool = False) -> str:
    scaled = abs(value) * 100.0
    rounded = round(value * 100.0, decimals)
    if signed:
        if rounded < 0:
            return f"−{scaled:.{decimals}f}%"
        if rounded > 0:
            return f"+{scaled:.{decimals}f}%"
        return f"{0.0:.{decimals}f}%"
    if rounded < 0:
        return f"−{scaled:.{decimals}f}%"
    return f"{scaled:.{decimals}f}%"


def _fmt_day(d: date) -> str:
    return f"{d.day} {_MONTH_SHORT[d.month - 1]} {d.year}"


def _fmt_dm(d: date, reference: date) -> str:
    base = f"{d.day} {_MONTH_NAMES[d.month - 1]}"
    return f"{base} {d.year}" if d.year != reference.year else base


def _fmt_my(d: date, *, short: bool = False) -> str:
    month = _MONTH_SHORT[d.month - 1] if short else _MONTH_NAMES[d.month - 1]
    return f"{month} {d.year}"


def _word(n: int) -> str:
    return _SMALL_WORDS[n] if 0 <= n < len(_SMALL_WORDS) else str(n)


def _possessive(name: str) -> str:
    return f"{name}’" if name.endswith("s") else f"{name}’s"


def _moved(value: float, decimals: int = 1) -> str:
    if round(value * 100.0, decimals) == 0:
        return "was unchanged"
    verb = "rose" if value >= 0 else "fell"
    return f"{verb} {_fmt_pct(abs(value), decimals)}"


def _filing_source(period: SecFundamentalPeriod) -> str:
    return f"SEC {period.form}, filed {_fmt_day(period.filing_date)}"


def _newest_period(*periods: SecFundamentalPeriod) -> SecFundamentalPeriod:
    return max(periods, key=lambda p: (p.accepted_at, p.fiscal_period_end))


def _years_back_date(anchor: date, years: int) -> date:
    if anchor.month == 2 and anchor.day == 29:
        return anchor.replace(year=anchor.year - years, day=28)
    return anchor.replace(year=anchor.year - years)


def _match_prior_period(
    periods: Sequence[SecFundamentalPeriod],
    target_end: date,
    *,
    years: int = 1,
) -> SecFundamentalPeriod | None:
    ideal = years * _YOY_TARGET_DAYS
    drift = _MULTI_YEAR_DRIFT_DAYS if years > 1 else 35
    min_days = ideal - drift
    max_days = ideal + drift
    best: SecFundamentalPeriod | None = None
    best_distance: int | None = None
    for candidate in periods:
        delta = (target_end - candidate.fiscal_period_end).days
        if not (min_days <= delta <= max_days):
            continue
        distance = abs(delta - ideal)
        if best is None or best_distance is None or distance <= best_distance:
            best = candidate
            best_distance = distance
    return best


def _period_fcf(period: SecFundamentalPeriod) -> float | None:
    cfo = _finite(period.operating_cash_flow)
    capex = _non_negative(period.capital_spending)
    if cfo is None or capex is None:
        return None
    return _finite(cfo - capex)


def _period_total_debt(period: SecFundamentalPeriod) -> float | None:
    st_debt = _non_negative(period.short_term_debt)
    lt_debt = _non_negative(period.long_term_debt)
    if st_debt is None or lt_debt is None:
        return None
    return _finite(st_debt + lt_debt)


def _resolve_cutoff(inp: CompanyAnalysisInput) -> datetime:
    if inp.as_of is not None:
        if inp.as_of.tzinfo is None:
            raise ValueError(f"as_of must be tz-aware UTC, got naive {inp.as_of!r}")
        return inp.as_of.astimezone(timezone.utc)
    candidates: list[datetime] = [p.accepted_at for p in inp.bundle.periods]
    if inp.daily_closes:
        last_day = max(c.day for c in inp.daily_closes)
        candidates.append(
            datetime(last_day.year, last_day.month, last_day.day, 23, 59, 59, tzinfo=timezone.utc)
        )
    if not candidates:
        return datetime(1970, 1, 1, tzinfo=timezone.utc)
    return max(candidates)


# ---------------------------------------------------------------------------
# Price series & drawdown calculations.
# ---------------------------------------------------------------------------


def _filter_daily_closes(
    closes: Sequence[DailyClosePoint], cutoff_day: date
) -> tuple[DailyClosePoint, ...]:
    by_day: dict[date, float] = {}
    for point in closes:
        if point.day > cutoff_day:
            continue
        price = _positive(point.close)
        if price is not None:
            by_day[point.day] = price
    return tuple(DailyClosePoint(day=d, close=by_day[d]) for d in sorted(by_day))


def _weekly_closes(daily: Sequence[DailyClosePoint]) -> tuple[DailyClosePoint, ...]:
    by_week: dict[tuple[int, int], DailyClosePoint] = {}
    for point in daily:
        iso = point.day.isocalendar()
        by_week[(iso.year, iso.week)] = point
    return tuple(sorted(by_week.values(), key=lambda p: p.day))


def _latest_ttm_filed_by(
    ttm_periods: Sequence[SecFundamentalPeriod], target_day: date
) -> SecFundamentalPeriod | None:
    chosen: SecFundamentalPeriod | None = None
    for period in ttm_periods:
        if period.accepted_at.date() <= target_day and (
            chosen is None
            or (period.fiscal_period_end, period.accepted_at)
            >= (chosen.fiscal_period_end, chosen.accepted_at)
        ):
            chosen = period
    return chosen


def _build_weekly_series(
    weekly: Sequence[DailyClosePoint],
    ttm_periods: Sequence[SecFundamentalPeriod],
) -> tuple[tuple[WeeklyPricePoint, ...], float | None, int]:
    raw_points: list[tuple[date, float, float | None, float | None]] = []
    for pt in weekly:
        filed = _latest_ttm_filed_by(ttm_periods, pt.day)
        eps: float | None = None
        pe: float | None = None
        if filed is not None and filed.split_basis_verified:
            eps = _finite(filed.diluted_eps)
            if eps is not None and eps > 0.0:
                pe = _ratio(pt.close, eps)
        raw_points.append((pt.day, pt.close, eps, pe))

    if not raw_points:
        return (), None, 0
    floor_10y = _years_back_date(raw_points[-1][0], 10)
    pe_pairs = [(day, pe) for day, _, _, pe in raw_points if pe is not None and day >= floor_10y]
    median_pe = statistics.median(pe for _, pe in pe_pairs) if pe_pairs else None
    if len(pe_pairs) >= 2:
        span_years = max(1, round((pe_pairs[-1][0] - pe_pairs[0][0]).days / 365.25))
    else:
        span_years = 1 if pe_pairs else 0

    points = tuple(
        WeeklyPricePoint(
            day=day,
            close=close,
            filed_eps=eps,
            pe_ratio=pe,
            comparison_value=(
                eps * median_pe if median_pe is not None and eps is not None and eps > 0.0 else None
            ),
        )
        for day, close, eps, pe in raw_points
    )
    return points, median_pe, span_years


def _find_chart_drawdowns(
    daily: Sequence[DailyClosePoint], window_start: date
) -> tuple[tuple[MarkedDrawdown, ...], MarkedDrawdown | None, bool]:
    in_window = [pt for pt in daily if pt.day >= window_start]
    if len(in_window) < 2:
        return (), None, False

    episodes: list[MarkedDrawdown] = []
    peak_day, peak_price = in_window[0].day, in_window[0].close
    trough_day, trough_price = peak_day, peak_price
    in_fall = False

    for pt in in_window[1:]:
        if pt.close >= peak_price:
            if in_fall and trough_price / peak_price - 1.0 <= -0.20:
                episodes.append(
                    MarkedDrawdown(
                        peak_date=peak_day,
                        peak_price=peak_price,
                        bottom_date=trough_day,
                        bottom_price=trough_price,
                        depth=trough_price / peak_price - 1.0,
                        recovered_date=pt.day,
                    )
                )
            peak_day = trough_day = pt.day
            peak_price = trough_price = pt.close
            in_fall = False
            continue
        if pt.close < trough_price:
            trough_day, trough_price = pt.day, pt.close
        if trough_price / peak_price - 1.0 <= -0.20:
            in_fall = True

    if in_fall and trough_price / peak_price - 1.0 <= -0.20:
        episodes.append(
            MarkedDrawdown(
                peak_date=peak_day,
                peak_price=peak_price,
                bottom_date=trough_day,
                bottom_price=trough_price,
                depth=trough_price / peak_price - 1.0,
                recovered_date=None,
            )
        )

    episodes.sort(key=lambda e: e.depth)
    latest_price = in_window[-1].close
    open_fall = next(
        (e for e in episodes if e.recovered_date is None and latest_price / e.peak_price <= 0.90),
        None,
    )
    deep_30 = [e for e in episodes if e.depth <= -0.30]
    selected = deep_30[:4] if deep_30 else episodes[:1]
    more_omitted = len(deep_30) > 4
    if open_fall is not None and open_fall not in selected:
        selected.append(open_fall)
    selected.sort(key=lambda e: e.bottom_date)
    return tuple(selected), open_fall, more_omitted


def _summarize_horizons(
    rows: Sequence[tuple[float | None, float | None, float | None]],
) -> tuple[HorizonSummary, ...]:
    out: list[HorizonSummary] = []
    for pos, horizon in enumerate(_DRAWDOWN_HORIZONS):
        vals = [v for row in rows if (v := row[pos]) is not None]
        out.append(
            HorizonSummary(
                trading_days=horizon,
                median_return_pct=statistics.median(vals) if vals else None,
                sample_count=len(vals),
            )
        )
    return tuple(out)


def _forward_returns_at(
    daily: Sequence[DailyClosePoint], idx: int
) -> tuple[float | None, float | None, float | None]:
    base = daily[idx].close
    h1, h3, h12 = _DRAWDOWN_HORIZONS
    r1 = daily[idx + h1].close / base - 1.0 if idx + h1 < len(daily) else None
    r3 = daily[idx + h3].close / base - 1.0 if idx + h3 < len(daily) else None
    r12 = daily[idx + h12].close / base - 1.0 if idx + h12 < len(daily) else None
    return r1, r3, r12


def _build_drawdown_history(
    daily: Sequence[DailyClosePoint], price_source: str | None
) -> DrawdownHistoryModel:
    if len(daily) < 2:
        return DrawdownHistoryModel(
            start_date=daily[0].day if daily else None,
            end_date=daily[-1].day if daily else None,
            buckets=(),
            ordinary_day=tuple(
                HorizonSummary(trading_days=h, median_return_pct=None, sample_count=0)
                for h in _DRAWDOWN_HORIZONS
            ),
            source=price_source if daily else None,
        )

    buckets: list[DrawdownBucket] = []
    for threshold in (0.10, 0.20):
        high = 0.0
        high_day = daily[0].day
        armed = True
        events: list[DrawdownEvent] = []
        event_rows: list[tuple[float | None, float | None, float | None]] = []
        for idx, pt in enumerate(daily):
            if pt.close > high:
                high, high_day, armed = pt.close, pt.day, True
            elif armed and high > 0.0 and pt.close <= high * (1.0 - threshold):
                armed = False
                a1, a3, a12 = _forward_returns_at(daily, idx)
                events.append(
                    DrawdownEvent(
                        event_date=pt.day,
                        peak_date=high_day,
                        fall_pct=pt.close / high - 1.0,
                        after_1m_pct=a1,
                        after_3m_pct=a3,
                        after_12m_pct=a12,
                    )
                )
                event_rows.append((a1, a3, a12))
        buckets.append(
            DrawdownBucket(
                threshold_pct=threshold,
                label=f"{threshold:.0%} fall",
                event_count=len(events),
                horizons=_summarize_horizons(event_rows),
                events=tuple(events),
            )
        )

    ordinary_rows = [_forward_returns_at(daily, idx) for idx in range(len(daily))]
    source_text = (
        f"{price_source}, {_fmt_day(daily[0].day)} to {_fmt_day(daily[-1].day)}"
        if price_source
        else None
    )
    return DrawdownHistoryModel(
        start_date=daily[0].day,
        end_date=daily[-1].day,
        buckets=tuple(buckets),
        ordinary_day=_summarize_horizons(ordinary_rows),
        source=source_text,
    )


# ---------------------------------------------------------------------------
# Aligned Design A yearly financial table.
# ---------------------------------------------------------------------------


def _select_display_columns(
    annual_periods: Sequence[SecFundamentalPeriod],
    ttm_periods: Sequence[SecFundamentalPeriod],
) -> tuple[tuple[SecFundamentalPeriod, ...], bool]:
    ordered_annual = list(annual_periods)
    latest_ttm = ttm_periods[-1] if ttm_periods else None
    if latest_ttm is not None:
        if not ordered_annual:
            return (latest_ttm,), True
        gap = (latest_ttm.fiscal_period_end - ordered_annual[-1].fiscal_period_end).days
        if gap > _ROLLING_INTERIM_MIN_DAYS:
            return tuple(ordered_annual[-9:] + [latest_ttm]), True
    return tuple(ordered_annual[-10:]), False


def _make_table_row(
    key: str,
    label: str,
    raw_values: Sequence[float | None],
    *,
    span_years: float,
    spec: tuple[int, bool, bool] = (1, False, False),
) -> YearlyTableRow | None:
    """Build one table row; ``spec = (decimals, compute_cagr, quiet)``."""
    if not any(v is not None for v in raw_values):
        return None
    decimals, compute_cagr, quiet = spec
    finite_vals = [abs(v) for v in raw_values if v is not None]
    adj_dec = 0 if finite_vals and max(finite_vals) >= 1000.0 and decimals > 0 else decimals
    cagr_pct: float | None = None
    if compute_cagr and len(raw_values) >= 2 and span_years > 0.25:
        start_v = _positive(raw_values[0])
        end_v = _positive(raw_values[-1])
        if start_v is not None and end_v is not None:
            out = (end_v / start_v) ** (1.0 / span_years) - 1.0
            cagr_pct = out * 100.0 if math.isfinite(out) else None
    return YearlyTableRow(
        key=key,
        label=label,
        decimals=adj_dec,
        quiet=quiet,
        values=tuple(raw_values),
        cagr_pct=cagr_pct,
    )


def _table_columns_and_growth(
    display_periods: Sequence[SecFundamentalPeriod],
    annual_periods: Sequence[SecFundamentalPeriod],
    ttm_periods: Sequence[SecFundamentalPeriod],
    *,
    is_rolling: bool,
) -> tuple[tuple[YearlyColumn, ...], dict[date, float | None]]:
    columns: list[YearlyColumn] = []
    rev_growth: dict[date, float | None] = {}
    last_idx = len(display_periods) - 1
    for idx, period in enumerate(display_periods):
        rolling_col = is_rolling and idx == last_idx
        p_start = (
            display_periods[idx - 1].fiscal_period_end + timedelta(days=1)
            if rolling_col and idx > 0
            else _years_back_date(period.fiscal_period_end, 1) + timedelta(days=1)
        )
        end = period.fiscal_period_end
        label = f"{end.year} to {_MONTH_SHORT[end.month - 1]}" if rolling_col else str(end.year)
        columns.append(
            YearlyColumn(
                label=label,
                period_start=p_start,
                period_end=end,
                filing_date=period.filing_date,
                is_rolling_ttm=rolling_col,
                fiscal_year=None if rolling_col else end.year,
            )
        )
        prior = _match_prior_period(ttm_periods if rolling_col else annual_periods, end, years=1)
        cur_rev = _positive(period.revenue)
        prev_rev = _positive(prior.revenue) if prior is not None else None
        rev_growth[end] = cur_rev / prev_rev - 1.0 if cur_rev and prev_rev else None
    return tuple(columns), rev_growth


def _table_groups_financial(
    display_periods: Sequence[SecFundamentalPeriod],
    metrics: Sequence[SecDerivedPeriodMetrics],
    rev_growth: dict[date, float | None],
    *,
    is_rolling: bool,
    span_years: float,
) -> list[YearlyTableGroup]:
    end_word = "at the end" if is_rolling else "at year end"
    g1 = [
        _make_table_row(
            "revenue",
            "Revenue",
            [_scale(p.revenue, 1e-9) for p in display_periods],
            span_years=span_years,
            spec=(1, True, False),
        ),
        _make_table_row(
            "revenue_yoy",
            "Change in a year, %",
            [_scale(rev_growth[p.fiscal_period_end], 100.0) for p in display_periods],
            span_years=span_years,
            spec=(1, False, True),
        ),
        _make_table_row(
            "net_profit",
            "Net profit",
            [_scale(p.net_profit, 1e-9) for p in display_periods],
            span_years=span_years,
            spec=(1, True, False),
        ),
        _make_table_row(
            "equity",
            f"Equity {end_word}",
            [_scale(p.equity, 1e-9) for p in display_periods],
            span_years=span_years,
            spec=(1, True, False),
        ),
        _make_table_row(
            "roe",
            "Return on equity, %",
            [_scale(m.roe, 100.0) for m in metrics],
            span_years=span_years,
        ),
        _make_table_row(
            "shares",
            "Share count, billion",
            [
                _scale(p.diluted_shares, 1e-9) if p.split_basis_verified else None
                for p in display_periods
            ],
            span_years=span_years,
            spec=(2, True, True),
        ),
    ]
    g2 = [
        _make_table_row(
            "eps",
            "Earnings",
            [p.diluted_eps if p.split_basis_verified else None for p in display_periods],
            span_years=span_years,
            spec=(2, True, False),
        ),
        _make_table_row(
            "dividend",
            "Dividend",
            [
                p.dividends_per_share
                if p.split_basis_verified and _positive(p.dividends_per_share) is not None
                else None
                for p in display_periods
            ],
            span_years=span_years,
            spec=(2, True, False),
        ),
        _make_table_row(
            "book_value_ps",
            "Book value",
            [m.book_value_per_share for m in metrics],
            span_years=span_years,
            spec=(1, True, False),
        ),
    ]
    groups: list[YearlyTableGroup] = []
    if rows1 := tuple(r for r in g1 if r is not None):
        groups.append(YearlyTableGroup(title="Billions of dollars", rows=rows1))
    if rows2 := tuple(r for r in g2 if r is not None):
        groups.append(YearlyTableGroup(title="Per share, dollars", rows=rows2))
    return groups


def _table_groups_general(
    display_periods: Sequence[SecFundamentalPeriod],
    metrics: Sequence[SecDerivedPeriodMetrics],
    rev_growth: dict[date, float | None],
    *,
    is_rolling: bool,
    span_years: float,
) -> list[YearlyTableGroup]:
    g1 = [
        _make_table_row(
            "revenue",
            "Revenue",
            [_scale(p.revenue, 1e-9) for p in display_periods],
            span_years=span_years,
            spec=(1, True, False),
        ),
        _make_table_row(
            "revenue_yoy",
            "Change in a year, %",
            [_scale(rev_growth[p.fiscal_period_end], 100.0) for p in display_periods],
            span_years=span_years,
            spec=(1, False, True),
        ),
        _make_table_row(
            "operating_profit",
            "Operating profit",
            [_scale(p.operating_profit, 1e-9) for p in display_periods],
            span_years=span_years,
            spec=(1, True, False),
        ),
        _make_table_row(
            "net_profit",
            "Net profit",
            [_scale(p.net_profit, 1e-9) for p in display_periods],
            span_years=span_years,
            spec=(1, True, False),
        ),
        _make_table_row(
            "net_margin",
            "Net margin, %",
            [_scale(m.net_margin, 100.0) for m in metrics],
            span_years=span_years,
            spec=(1, False, True),
        ),
        _make_table_row(
            "free_cash_flow",
            "Free cash flow",
            [_scale(m.free_cash_flow, 1e-9) for m in metrics],
            span_years=span_years,
            spec=(1, True, False),
        ),
        _make_table_row(
            "shares",
            "Share count, billion",
            [
                _scale(p.diluted_shares, 1e-9) if p.split_basis_verified else None
                for p in display_periods
            ],
            span_years=span_years,
            spec=(2, True, True),
        ),
    ]
    g2 = [
        _make_table_row(
            "eps",
            "Earnings",
            [p.diluted_eps if p.split_basis_verified else None for p in display_periods],
            span_years=span_years,
            spec=(2, True, False),
        ),
        _make_table_row(
            "dividend",
            "Dividend",
            [
                p.dividends_per_share
                if p.split_basis_verified and _positive(p.dividends_per_share) is not None
                else None
                for p in display_periods
            ],
            span_years=span_years,
            spec=(2, True, False),
        ),
    ]
    g3 = [
        _make_table_row(
            "cash",
            "Cash",
            [_scale(p.cash_and_short_term_investments, 1e-9) for p in display_periods],
            span_years=span_years,
            spec=(1, True, False),
        ),
        _make_table_row(
            "debt",
            "Debt",
            [_scale(m.total_debt, 1e-9) for m in metrics],
            span_years=span_years,
            spec=(1, True, False),
        ),
        _make_table_row(
            "equity",
            "Equity",
            [_scale(p.equity, 1e-9) for p in display_periods],
            span_years=span_years,
            spec=(1, True, False),
        ),
    ]
    groups: list[YearlyTableGroup] = []
    if rows1 := tuple(r for r in g1 if r is not None):
        groups.append(YearlyTableGroup(title="Billions of dollars", rows=rows1))
    if rows2 := tuple(r for r in g2 if r is not None):
        groups.append(YearlyTableGroup(title="Per share, dollars", rows=rows2))
    if rows3 := tuple(r for r in g3 if r is not None):
        title3 = (
            "At the end, billions of dollars" if is_rolling else "At year end, billions of dollars"
        )
        groups.append(YearlyTableGroup(title=title3, rows=rows3))
    return groups


def _table_price_group(
    columns: Sequence[YearlyColumn],
    metrics: Sequence[SecDerivedPeriodMetrics],
    weekly_points: Sequence[WeeklyPricePoint],
    daily_closes: Sequence[DailyClosePoint],
    *,
    kind: CompanyKind,
) -> YearlyTableGroup | None:
    is_rolling = bool(columns and columns[-1].is_rolling_ttm)
    last_idx = len(columns) - 1
    price_ends: list[float | None] = []
    pe_highs: list[float | None] = []
    pe_lows: list[float | None] = []
    for idx, col in enumerate(columns):
        is_last = idx == last_idx
        if not daily_closes:
            price_ends.append(None)
        elif is_last and col.is_rolling_ttm:
            price_ends.append(daily_closes[-1].close)
        else:
            matching = [pt.close for pt in daily_closes if pt.day <= col.period_end]
            price_ends.append(matching[-1] if matching else None)
        end_bound = (
            daily_closes[-1].day
            if is_last and col.is_rolling_ttm and daily_closes
            else col.period_end
        )
        pes = [
            pt.pe_ratio
            for pt in weekly_points
            if pt.pe_ratio is not None and col.period_start <= pt.day <= end_bound
        ]
        pe_highs.append(max(pes) if pes else None)
        pe_lows.append(min(pes) if pes else None)

    candidates = [
        _make_table_row(
            "price_end",
            "At the end, $" if is_rolling else "At year end, $",
            price_ends,
            span_years=0.0,
        ),
        _make_table_row("pe_high", "P/E, highest week", pe_highs, span_years=0.0),
        _make_table_row("pe_low", "P/E, lowest week", pe_lows, span_years=0.0),
    ]
    if is_financial_kind(kind):
        pb_vals = [
            _ratio(pe, m.book_value_per_share) for pe, m in zip(price_ends, metrics, strict=True)
        ]
        candidates.append(
            _make_table_row("price_to_book", "Price to book value", pb_vals, span_years=0.0)
        )
    rows = tuple(r for r in candidates if r is not None)
    if not rows:
        return None
    price_date = daily_closes[-1].day if daily_closes else None
    if is_rolling and price_date is not None:
        title = (
            f"Share price, {columns[-1].period_start.year} until "
            f"{price_date.day} {_MONTH_SHORT[price_date.month - 1]}"
        )
    else:
        title = "Share price"
    return YearlyTableGroup(title=title, rows=rows)


def _build_yearly_table(
    periods_pack: tuple[
        Sequence[SecFundamentalPeriod],
        Sequence[SecFundamentalPeriod],
        Sequence[SecFundamentalPeriod],
    ],
    price_pack: tuple[Sequence[WeeklyPricePoint], Sequence[DailyClosePoint]],
    *,
    is_rolling: bool,
    kind: CompanyKind,
) -> tuple[YearlyTableModel, dict[date, float | None]]:
    display_periods, annual_periods, ttm_periods = periods_pack
    weekly_points, daily_closes = price_pack
    if not display_periods:
        empty = YearlyTableModel(
            fiscal_year_end_month=None,
            is_rolling_latest=False,
            columns=(),
            phone_column_count=0,
            groups=(),
        )
        return empty, {}

    columns, rev_growth = _table_columns_and_growth(
        display_periods, annual_periods, ttm_periods, is_rolling=is_rolling
    )
    metrics = [compute_period_metrics(p) for p in display_periods]
    span_years = (
        (display_periods[-1].fiscal_period_end - display_periods[0].fiscal_period_end).days / 365.25
        if len(display_periods) >= 2
        else 0.0
    )
    groups = (
        _table_groups_financial(
            display_periods, metrics, rev_growth, is_rolling=is_rolling, span_years=span_years
        )
        if is_financial_kind(kind)
        else _table_groups_general(
            display_periods, metrics, rev_growth, is_rolling=is_rolling, span_years=span_years
        )
    )
    price_group = _table_price_group(columns, metrics, weekly_points, daily_closes, kind=kind)
    if price_group is not None:
        groups.append(price_group)
    latest_annual = annual_periods[-1] if annual_periods else display_periods[-1]
    fy_month = _MONTH_NAMES[latest_annual.fiscal_period_end.month - 1]
    model = YearlyTableModel(
        fiscal_year_end_month=fy_month,
        is_rolling_latest=is_rolling,
        columns=columns,
        phone_column_count=min(5, len(columns)),
        groups=tuple(groups),
    )
    return model, rev_growth


# ---------------------------------------------------------------------------
# Price-change decomposition bridge.
# ---------------------------------------------------------------------------


def _was_text(value_text: str, mult: float) -> str:
    return f"{'down ' if mult < 1.0 else ''}from {value_text}"


def _unavailable_bridge(
    reason: str,
    *,
    start_date: date | None = None,
    start_price: float | None = None,
    end_price: float | None = None,
) -> PriceBridgeModel:
    total = end_price / start_price if start_price and end_price else None
    return PriceBridgeModel(
        branch=PriceBridgeBranch.UNAVAILABLE,
        start_date=start_date,
        start_price=start_price,
        end_price=end_price,
        total_multiplier=total,
        parts=(),
        unavailable_reason=reason,
    )


def _bridge_parts_for_branch(
    start_period: SecFundamentalPeriod,
    end_period: SecFundamentalPeriod,
    p0: float,
    p1: float,
    *,
    kind: CompanyKind,
) -> tuple[PriceBridgeBranch, tuple[PriceBridgePart, ...], str | None]:
    sh0 = _positive(start_period.diluted_shares)
    sh1 = _positive(end_period.diluted_shares)
    if sh0 is None or sh1 is None:
        return (
            PriceBridgeBranch.UNAVAILABLE,
            (),
            "Diluted share count unavailable at start or end of window.",
        )
    share_dec = 1 if sh0 >= 1e10 else 2
    share_part = PriceBridgePart(
        name=f"from {'fewer' if sh1 < sh0 else 'more'} shares",
        subtitle=f"{sh0 / 1e9:.{share_dec}f} to {sh1 / 1e9:.{share_dec}f} billion",
        multiplier=sh0 / sh1,
        kind=BridgePartKind.BUSINESS,
    )
    eps0 = _finite(start_period.diluted_eps)
    eps1 = _finite(end_period.diluted_eps)
    rev0 = _positive(start_period.revenue)
    rev1 = _positive(end_period.revenue)

    if eps0 is None or eps1 is None or eps0 <= 0.0 or eps1 <= 0.0:
        if rev0 is None or rev1 is None:
            return (
                PriceBridgeBranch.UNAVAILABLE,
                (),
                "Revenue unavailable for price-to-sales decomposition.",
            )
        rev_mult = rev1 / rev0
        ps0, ps1 = p0 * sh0 / rev0, p1 * sh1 / rev1
        rev_lbl = f"${rev0 / 1e9:,.0f} billion" if rev0 >= 1e9 else _fmt_bn(rev0)
        parts = (
            PriceBridgePart(
                "revenue", _was_text(rev_lbl, rev_mult), rev_mult, BridgePartKind.BUSINESS
            ),
            share_part,
            PriceBridgePart(
                "price to sales",
                _was_text(_fmt_num(ps0), ps1 / ps0),
                ps1 / ps0,
                BridgePartKind.MARKET,
            ),
        )
        return PriceBridgeBranch.LOSS_PRICE_TO_SALES, parts, None

    if is_financial_kind(kind):
        eq0, eq1 = _positive(start_period.equity), _positive(end_period.equity)
        if eq0 is None or eq1 is None:
            return (
                PriceBridgeBranch.UNAVAILABLE,
                (),
                "Positive equity required for bank book-value decomposition.",
            )
        bv0, bv1 = eq0 / sh0, eq1 / sh1
        r0, r1 = eps0 / bv0, eps1 / bv1
        pe0, pe1 = p0 / eps0, p1 / eps1
        parts = (
            PriceBridgePart(
                "book value per share",
                _was_text(f"${bv0:,.0f}", bv1 / bv0),
                bv1 / bv0,
                BridgePartKind.BUSINESS,
            ),
            PriceBridgePart(
                "return on book value",
                _was_text(_fmt_pct(r0), r1 / r0),
                r1 / r0,
                BridgePartKind.BUSINESS,
            ),
            PriceBridgePart(
                "P/E", _was_text(_fmt_num(pe0), pe1 / pe0), pe1 / pe0, BridgePartKind.MARKET
            ),
        )
        return PriceBridgeBranch.BANK_BOOK_RETURN, parts, None

    if rev0 is None or rev1 is None:
        return (
            PriceBridgeBranch.UNAVAILABLE,
            (),
            "Revenue unavailable for price decomposition.",
        )
    rev_mult = rev1 / rev0
    m0, m1 = (eps0 * sh0) / rev0, (eps1 * sh1) / rev1
    pe0, pe1 = p0 / eps0, p1 / eps1
    rev_lbl = f"${rev0 / 1e9:,.0f} billion" if rev0 >= 1e9 else _fmt_bn(rev0)
    general_parts: tuple[PriceBridgePart, ...] = (
        PriceBridgePart("revenue", _was_text(rev_lbl, rev_mult), rev_mult, BridgePartKind.BUSINESS),
        PriceBridgePart(
            "net margin", f"{_fmt_pct(m0)} to {_fmt_pct(m1)}", m1 / m0, BridgePartKind.BUSINESS
        ),
        share_part,
        PriceBridgePart(
            "P/E", _was_text(_fmt_num(pe0), pe1 / pe0), pe1 / pe0, BridgePartKind.MARKET
        ),
    )
    return PriceBridgeBranch.GENERAL_PE, general_parts, None


def _build_price_bridge(
    display_periods: Sequence[SecFundamentalPeriod],
    annual_periods: Sequence[SecFundamentalPeriod],
    weekly_points: Sequence[WeeklyPricePoint],
    *,
    latest_price: float | None,
    kind: CompanyKind,
) -> PriceBridgeModel:
    if latest_price is None or not weekly_points or len(display_periods) < 2:
        return _unavailable_bridge(
            "Requires at least two filed periods and stored price history.", end_price=latest_price
        )
    earlier = [
        p for p in annual_periods if p.fiscal_period_end < display_periods[0].fiscal_period_end
    ]
    start_period = earlier[-1] if earlier else display_periods[0]
    end_period = display_periods[-1]
    if start_period.fiscal_period_end >= end_period.fiscal_period_end:
        return _unavailable_bridge(
            "Fewer than two distinct fiscal periods available.", end_price=latest_price
        )
    if not start_period.split_basis_verified or not end_period.split_basis_verified:
        return _unavailable_bridge(
            "Split basis could not be verified across the full window.", end_price=latest_price
        )
    start_week = next(
        (pt for pt in weekly_points if pt.day >= start_period.accepted_at.date()), None
    )
    if start_week is None or start_week.close <= 0.0:
        return _unavailable_bridge(
            "Price history does not reach the start filing date.", end_price=latest_price
        )
    branch, parts, err = _bridge_parts_for_branch(
        start_period, end_period, start_week.close, latest_price, kind=kind
    )
    if err is not None:
        return _unavailable_bridge(
            err, start_date=start_week.day, start_price=start_week.close, end_price=latest_price
        )
    return PriceBridgeModel(
        branch=branch,
        start_date=start_week.day,
        start_price=start_week.close,
        end_price=latest_price,
        total_multiplier=latest_price / start_week.close,
        parts=parts,
        unavailable_reason=None,
    )


# ---------------------------------------------------------------------------
# Headline, summary note, and 12-quarter band.
# ---------------------------------------------------------------------------


def _build_quarter_comparisons(
    quarterly_periods: Sequence[SecFundamentalPeriod],
) -> tuple[_QuarterComparison, ...]:
    comparisons: list[_QuarterComparison] = []
    for period in quarterly_periods[-12:]:
        prior = _match_prior_period(quarterly_periods, period.fiscal_period_end, years=1)
        if prior is None:
            continue
        cur_rev, prev_rev = _positive(period.revenue), _positive(prior.revenue)
        rev_yoy = cur_rev / prev_rev - 1.0 if cur_rev and prev_rev else None
        cur_np, prev_np = _finite(period.net_profit), _finite(prior.net_profit)
        np_diff = cur_np - prev_np if cur_np is not None and prev_np is not None else None
        comparisons.append(_QuarterComparison(period, prior, rev_yoy, np_diff))
    return tuple(comparisons)


def _trailing_quarter_profit_spike(
    quarter_comparisons: Sequence[_QuarterComparison],
) -> tuple[
    float | None, float | None, _QuarterComparison | None, float | None, float | None, float
]:
    last4 = quarter_comparisons[-4:] if len(quarter_comparisons) >= 4 else ()
    if len(last4) != 4 or not all(
        q.current.net_profit is not None and q.prior.net_profit is not None for q in last4
    ):
        return None, None, None, None, None, 0.0
    np_sum = sum(q.current.net_profit for q in last4 if q.current.net_profit is not None)
    np0_sum = sum(q.prior.net_profit for q in last4 if q.prior.net_profit is not None)
    if not (np_sum > np0_sum and np0_sum > 0.0):
        return np_sum, np0_sum, None, None, None, 0.0
    diffs = [q for q in last4 if q.net_profit_diff is not None]
    if len(diffs) != 4:
        return np_sum, np0_sum, None, None, None, 0.0
    top_q = max(diffs, key=lambda q: q.net_profit_diff or -math.inf)
    top_add = top_q.net_profit_diff
    if top_add is None:
        return np_sum, np0_sum, None, None, None, 0.0
    total_add = np_sum - np0_sum
    return np_sum, np0_sum, top_q, top_add, total_add - top_add, top_add / total_add


def _select_business_state(
    display_periods: Sequence[SecFundamentalPeriod],
    rev_growth_by_end: dict[date, float | None],
    quarter_comparisons: Sequence[_QuarterComparison],
) -> _BusinessHeadlineState:
    latest = display_periods[-1]
    g_now = rev_growth_by_end.get(latest.fiscal_period_end)
    slower: list[float] = []
    since_year: int | None = None
    if g_now is not None:
        for p in reversed(display_periods[:-1]):
            val = rev_growth_by_end.get(p.fiscal_period_end)
            if val is None:
                break
            if val >= g_now:
                since_year = p.fiscal_period_end.year
                break
            slower.append(val)

    np_sum, np0_sum, top_q, top_add, rest_add, top_share = _trailing_quarter_profit_spike(
        quarter_comparisons
    )
    latest_eps = latest.diluted_eps if latest.split_basis_verified else None
    verified_eps = [
        p.diluted_eps
        for p in display_periods
        if p.split_basis_verified and p.diluted_eps is not None
    ]
    is_record = (
        latest_eps is not None
        and latest_eps > 0.0
        and len(verified_eps) >= 2
        and latest_eps >= max(verified_eps)
    )

    if latest.net_profit is not None and latest.net_profit < 0.0:
        branch = HeadlineBusinessBranch.B1_LOSS
    elif g_now is not None and g_now >= 0.05 and len(slower) >= 4:
        branch = HeadlineBusinessBranch.B2_FASTEST_REVENUE
    elif top_q is not None and top_share >= 0.60:
        branch = HeadlineBusinessBranch.B3_ONE_QUARTER_PROFIT
    elif is_record:
        branch = HeadlineBusinessBranch.B4_RECORD_EPS
    else:
        branch = HeadlineBusinessBranch.B5_GENERAL

    return _BusinessHeadlineState(
        branch=branch,
        g_now=g_now,
        slower=tuple(slower),
        since_year=since_year,
        np_sum=np_sum,
        np0_sum=np0_sum,
        top_q=top_q,
        top_add=top_add,
        rest_add=rest_add,
        top_share=top_share,
    )


def _select_price_state(
    latest: SecFundamentalPeriod | None,
    daily_closes: Sequence[DailyClosePoint],
    weekly_points: Sequence[WeeklyPricePoint],
    open_fall: MarkedDrawdown | None,
) -> _PriceHeadlineState:
    latest_price = daily_closes[-1].close if daily_closes else None
    price_date = daily_closes[-1].day if daily_closes else None

    def _back(years: int) -> tuple[float | None, float | None]:
        if price_date is None or not daily_closes:
            return None, None
        target = _years_back_date(price_date, years)
        prior_prices = [pt.close for pt in daily_closes if pt.day <= target]
        if not prior_prices:
            return None, None
        prior_eps = [
            pt.filed_eps
            for pt in weekly_points
            if pt.day <= target and pt.filed_eps is not None and pt.filed_eps > 0.0
        ]
        return prior_prices[-1], (prior_eps[-1] if prior_eps else None)

    p1, e1 = _back(1)
    p5, e5 = _back(5)
    y1 = (
        latest_price / p1 - 1.0
        if latest_price is not None and p1 is not None and p1 > 0.0
        else None
    )
    y5 = (
        latest_price / p5 - 1.0
        if latest_price is not None and p5 is not None and p5 > 0.0
        else None
    )
    latest_eps = latest.diluted_eps if latest is not None and latest.split_basis_verified else None
    pe_now = _ratio(latest_price, _positive(latest_eps))

    if open_fall is not None:
        branch = HeadlinePriceBranch.P1_OPEN_DRAWDOWN
    elif y1 is not None and abs(y1) >= 0.01:
        branch = HeadlinePriceBranch.P2_YEAR_MOVE
    elif y1 is not None:
        branch = HeadlinePriceBranch.P3_FLAT
    else:
        branch = HeadlinePriceBranch.UNAVAILABLE
    return _PriceHeadlineState(
        branch, latest_price, price_date, p1, e1, p5, e5, y1, y5, pe_now, open_fall
    )


def _format_business_headline(
    company_name: str,
    display_periods: Sequence[SecFundamentalPeriod],
    b_state: _BusinessHeadlineState,
    *,
    year_label: str,
    span: str,
) -> str:
    latest = display_periods[-1]
    npg = (
        b_state.np_sum / b_state.np0_sum - 1.0
        if b_state.np_sum is not None and b_state.np0_sum is not None and b_state.np0_sum > 0.0
        else None
    )
    if b_state.branch is HeadlineBusinessBranch.B1_LOSS and latest.net_profit is not None:
        return f"{company_name} lost {_fmt_bn(-latest.net_profit)} in 12 months"
    if b_state.branch is HeadlineBusinessBranch.B2_FASTEST_REVENUE and b_state.g_now is not None:
        since_txt = (
            f"since {b_state.since_year}"
            if b_state.since_year is not None
            else f"in {_word(len(b_state.slower) + 1)} years"
        )
        return (
            f"{_possessive(company_name)} revenue grew {_fmt_pct(b_state.g_now, 0)}, "
            f"its fastest {year_label} {since_txt}"
        )
    if b_state.branch is HeadlineBusinessBranch.B3_ONE_QUARTER_PROFIT and npg is not None:
        return f"{_possessive(company_name)} profit rose {_fmt_pct(npg, 0)}, mostly in one quarter"
    if b_state.branch is HeadlineBusinessBranch.B4_RECORD_EPS:
        prior = _match_prior_period(display_periods[:-1], latest.fiscal_period_end, years=1)
        eg = (
            latest.diluted_eps / prior.diluted_eps - 1.0
            if latest.diluted_eps is not None
            and prior is not None
            and prior.split_basis_verified
            and prior.diluted_eps is not None
            and prior.diluted_eps > 0.0
            else None
        )
        if eg is not None:
            return (
                f"{_possessive(company_name)} profit per share {_moved(eg, 0)}, "
                f"to its highest in {_word(len(display_periods))} years"
            )
        return (
            f"{_possessive(company_name)} profit per share reached its highest "
            f"in {_word(len(display_periods))} years"
        )
    if b_state.g_now is not None:
        return f"{_possessive(company_name)} revenue {_moved(b_state.g_now, 0)} in a year"
    return f"{company_name} filed results for {span}"


def _format_business_copy(
    company_name: str,
    display_periods: Sequence[SecFundamentalPeriod],
    b_state: _BusinessHeadlineState,
    ref_today: date,
    *,
    is_rolling: bool,
) -> tuple[str, str]:
    latest = display_periods[-1]
    year_label = "12 months" if is_rolling else "year"
    end_near = (
        _MONTH_NAMES[latest.fiscal_period_end.month - 1]
        if (ref_today - latest.fiscal_period_end).days < 330
        else _fmt_my(latest.fiscal_period_end)
    )
    span = f"the {year_label} to {end_near}"
    npg = (
        b_state.np_sum / b_state.np0_sum - 1.0
        if b_state.np_sum is not None and b_state.np0_sum is not None and b_state.np0_sum > 0.0
        else None
    )
    head = _format_business_headline(
        company_name, display_periods, b_state, year_label=year_label, span=span
    )

    if b_state.branch is HeadlineBusinessBranch.B2_FASTEST_REVENUE and latest.revenue is not None:
        most = max(b_state.slower)
        n_before = _word(len(b_state.slower))
        tail = (
            f"In none of the {n_before} years before had it grown more than {_fmt_pct(most)}."
            if most > 0.0
            else f"It had fallen in each of the {n_before} years before."
        )
        return head, f"Revenue was {_fmt_bn(latest.revenue)} in {span}. {tail}"

    if (
        b_state.branch is HeadlineBusinessBranch.B3_ONE_QUARTER_PROFIT
        and b_state.np_sum is not None
        and b_state.np0_sum is not None
        and b_state.top_q is not None
    ):
        top_end = b_state.top_q.current.fiscal_period_end
        top_near = (
            _MONTH_NAMES[top_end.month - 1]
            if (ref_today - top_end).days < 330
            else _fmt_my(top_end)
        )
        q_rev = b_state.top_q.revenue_yoy
        rev_clause = (
            f"revenue in that quarter was {_fmt_pct(abs(q_rev))} "
            f"{'higher' if q_rev >= 0.0 else 'lower'} than a year before, and what lay behind "
            f"{'that' if q_rev > 0.0 else 'the profit'} is not in the data used here."
            if q_rev is not None
            else "what lay behind that profit jump is not in the data used here."
        )
        share_pct = _fmt_pct(b_state.top_share, 0)
        sentence = (
            f"Net profit was {_fmt_bn(b_state.np_sum)} in {span}, "
            f"after {_fmt_bn(b_state.np0_sum)} in the {year_label} before. "
            f"The three months to {top_near} made {share_pct} of the increase; {rev_clause}"
        )
        return head, sentence

    if latest.revenue is not None and b_state.g_now is not None:
        base = f"Revenue {_moved(b_state.g_now)} to {_fmt_bn(latest.revenue)} in {span}"
    elif latest.revenue is not None:
        base = f"Revenue was {_fmt_bn(latest.revenue)} in {span}"
    else:
        base = f"Latest filed period ended {_fmt_day(latest.fiscal_period_end)}"
    if latest.net_profit is not None and latest.net_profit < 0.0:
        return head, f"{base}, with a net loss of {_fmt_bn(-latest.net_profit)}."
    if latest.net_profit is not None and npg is not None and latest.net_profit > 0.0:
        return head, f"{base}, and net profit {_moved(npg)} to {_fmt_bn(latest.net_profit)}."
    if latest.net_profit is not None:
        return head, f"{base}, and net profit was {_fmt_bn(latest.net_profit)}."
    return head, f"{base}."


def _format_price_copy(
    latest: SecFundamentalPeriod,
    p_state: _PriceHeadlineState,
    ref_today: date,
    as_of_date: date,
) -> tuple[str, str]:
    if (
        p_state.branch is HeadlinePriceBranch.P1_OPEN_DRAWDOWN
        and p_state.open_fall is not None
        and p_state.latest_price is not None
    ):
        fall = p_state.open_fall
        down = 1.0 - p_state.latest_price / fall.peak_price
        hi_near = (
            _MONTH_NAMES[fall.peak_date.month - 1]
            if (ref_today - fall.peak_date).days < 330
            else _fmt_my(fall.peak_date)
        )
        hi_lbl = (
            f"{fall.peak_date.day} {_fmt_my(fall.peak_date)}"
            if hi_near == _fmt_my(fall.peak_date)
            else _fmt_dm(fall.peak_date, as_of_date)
        )
        bottom_lbl = _fmt_dm(fall.bottom_date, as_of_date)
        clause = f", and the price is down {_fmt_pct(down, 0)} since {hi_near}"
        if p_state.pe_now is not None and p_state.p1 is not None and p_state.e1 is not None:
            note = (
                f"The price closed at {_fmt_usd(fall.peak_price)} on {hi_lbl} and had lost "
                f"{_fmt_pct(abs(fall.depth))} by {bottom_lbl}; "
                f"it now stands at {_fmt_num(p_state.pe_now)} times a year’s earnings "
                f"(price to earnings, P/E), after {_fmt_num(p_state.p1 / p_state.e1)} a year ago."
            )
        else:
            note = (
                f"The price closed at {_fmt_usd(fall.peak_price)} on {hi_lbl} and had lost "
                f"{_fmt_pct(abs(fall.depth))} by {bottom_lbl}. "
                "With a loss there is no price to earnings ratio."
            )
        return clause, note

    if (
        p_state.branch in (HeadlinePriceBranch.P2_YEAR_MOVE, HeadlinePriceBranch.P3_FLAT)
        and p_state.price_date is not None
        and p_state.y1 is not None
    ):
        if p_state.branch is HeadlinePriceBranch.P2_YEAR_MOVE:
            direction = "up" if p_state.y1 >= 0.0 else "down"
            clause = (
                f", and the price is {direction} {_fmt_pct(abs(p_state.y1), 0)} "
                f"since last {_MONTH_NAMES[p_state.price_date.month - 1]}"
            )
        else:
            clause = ", and the price is where it was a year ago"
        latest_eps = latest.diluted_eps if latest.split_basis_verified else None
        if (
            p_state.y5 is not None
            and p_state.pe_now is not None
            and p_state.p5 is not None
            and p_state.e5 is not None
            and latest_eps is not None
        ):
            e5_chg = latest_eps / p_state.e5 - 1.0
            same_dir = e5_chg * p_state.y5 > 0.0 and abs(p_state.y5) >= 0.005
            pe_then = _fmt_num(p_state.p5 / p_state.e5)
            pe_now_txt = _fmt_num(p_state.pe_now)
            px_txt = _fmt_pct(abs(p_state.y5), 0) if same_dir else _moved(p_state.y5, 0)
            tail = (
                f"the rest is price to earnings (P/E), up from {pe_then} to {pe_now_txt}."
                if p_state.y5 > e5_chg > 0.0
                else f"price to earnings (P/E) went from {pe_then} to {pe_now_txt}."
            )
            eps_move = _moved(e5_chg, 0)
            return (
                clause,
                f"Over five years profit per share {eps_move} and the price {px_txt}; {tail}",
            )
        if p_state.y5 is not None and p_state.pe_now is None:
            return (
                clause,
                f"Over five years the price {_moved(p_state.y5, 0)}. "
                "With a loss there is no price to earnings ratio.",
            )
        if p_state.y5 is not None:
            return clause, f"Over five years the price {_moved(p_state.y5, 0)}."
        return clause, ""
    return "", ""


def _build_quarterly_band(
    quarter_comparisons: Sequence[_QuarterComparison],
    b_state: _BusinessHeadlineState,
) -> QuarterlyBandModel | None:
    if not quarter_comparisons:
        return None
    if (
        b_state.branch is HeadlineBusinessBranch.B3_ONE_QUARTER_PROFIT
        and b_state.top_q is not None
        and b_state.top_add is not None
        and b_state.rest_add is not None
    ):
        r_bn = b_state.rest_add / 1e9
        if round(r_bn, 1) > 0.0:
            other_txt = _fmt_bn(b_state.rest_add)
        elif round(r_bn, 1) < 0.0:
            other_txt = f"took away {_fmt_bn(-b_state.rest_add)}"
        else:
            other_txt = "nothing"
        q_month = _MONTH_NAMES[b_state.top_q.current.fiscal_period_end.month - 1]
        heading = (
            f"The quarter to {q_month} added {_fmt_bn(b_state.top_add)} to net profit, "
            f"the other three together {other_txt}"
        )
        points = tuple(
            QuarterlyBarPoint(
                period_end=q.current.fiscal_period_end,
                period_end_year_before=q.prior.fiscal_period_end,
                value=None if q.net_profit_diff is None else q.net_profit_diff / 1e9,
                highlighted=q.current.fiscal_period_end == b_state.top_q.current.fiscal_period_end,
            )
            for q in quarter_comparisons
        )
        assert_no_forbidden_language(heading)
        return QuarterlyBandModel(
            metric_kind=QuarterlyMetricKind.NET_PROFIT_YOY_USD,
            heading=heading,
            caption="Net profit, change from the quarter a year before, $ billion",
            quarters=points,
        )

    recent_revs = [q.revenue_yoy for q in quarter_comparisons[-4:] if q.revenue_yoy is not None]
    if len(recent_revs) == 4:
        lo_r, hi_r, newest_r = min(recent_revs[:3]), max(recent_revs[:3]), recent_revs[3]
        if min(lo_r, newest_r) > 0.0 and not (lo_r <= newest_r <= hi_r):
            extreme = "lowest" if newest_r < lo_r else "highest"
            heading = (
                f"Revenue growth was {extreme} in the newest quarter: {_fmt_pct(newest_r)}, "
                f"after {_fmt_pct(lo_r)} to {_fmt_pct(hi_r)} in the three before"
            )
        else:
            heading = (
                f"Revenue {_moved(newest_r)} in the newest quarter, "
                f"after changes of {_fmt_pct(lo_r, signed=True)} to "
                f"{_fmt_pct(hi_r, signed=True)} in the three before"
            )
    elif recent_revs:
        heading = f"Revenue {_moved(recent_revs[-1])} in the newest quarter"
    else:
        heading = "Quarterly revenue changes from a year before"
    highlight_start = max(0, len(quarter_comparisons) - 4)
    points = tuple(
        QuarterlyBarPoint(
            period_end=q.current.fiscal_period_end,
            period_end_year_before=q.prior.fiscal_period_end,
            value=None if q.revenue_yoy is None else q.revenue_yoy * 100.0,
            highlighted=idx >= highlight_start,
        )
        for idx, q in enumerate(quarter_comparisons)
    )
    assert_no_forbidden_language(heading)
    return QuarterlyBandModel(
        metric_kind=QuarterlyMetricKind.REVENUE_YOY_PCT,
        heading=heading,
        caption="Revenue, change from the quarter a year before, %",
        quarters=points,
    )


def _build_headline_and_quarters(
    subject: tuple[str, date],
    display_periods: Sequence[SecFundamentalPeriod],
    rev_growth_by_end: dict[date, float | None],
    quarter_comparisons: Sequence[_QuarterComparison],
    price_inputs: tuple[
        Sequence[DailyClosePoint], Sequence[WeeklyPricePoint], MarkedDrawdown | None, bool
    ],
) -> tuple[HeadlineSummary, QuarterlyBandModel | None, float | None, float | None]:
    company_name, as_of_date = subject
    daily_closes, weekly_points, open_fall, is_rolling = price_inputs
    latest = display_periods[-1] if display_periods else None
    p_state = _select_price_state(latest, daily_closes, weekly_points, open_fall)
    if latest is None:
        summary = HeadlineSummary(
            business_branch=HeadlineBusinessBranch.UNAVAILABLE,
            price_branch=p_state.branch,
            headline=f"{company_name}: stored SEC filing data is unavailable",
            note="No stored SEC XBRL fundamental periods were found up to the requested date.",
        )
        return summary, None, p_state.y1, p_state.y5

    b_state = _select_business_state(display_periods, rev_growth_by_end, quarter_comparisons)
    ref_today = p_state.price_date if p_state.price_date is not None else latest.filing_date

    head_bus, note_bus = _format_business_copy(
        company_name, display_periods, b_state, ref_today, is_rolling=is_rolling
    )
    head_px, note_px = _format_price_copy(latest, p_state, ref_today, as_of_date)
    headline = f"{head_bus}{head_px}"
    note = " ".join(s for s in (note_bus, note_px) if s)
    assert_no_forbidden_language(headline, allowed_names=(company_name,))
    assert_no_forbidden_language(note, allowed_names=(company_name,))
    q_band = _build_quarterly_band(quarter_comparisons, b_state)
    return (
        HeadlineSummary(b_state.branch, p_state.branch, headline, note),
        q_band,
        p_state.y1,
        p_state.y5,
    )


# ---------------------------------------------------------------------------
# Peer comparison rollup.
# ---------------------------------------------------------------------------


def _compute_peer_row(
    peer: PeerCompanyInput,
    cutoff: datetime,
    anchor_date: date,
    kind: CompanyKind,
    max_age_days: int,
) -> tuple[PeerComparisonRow, float | None, float | None, float | None]:
    snap = build_fundamental_snapshot(
        peer.bundle, as_of=cutoff, max_age_days=max_age_days, split_adjusted=True
    )
    if snap is None:
        return (
            PeerComparisonRow(
                peer.ticker,
                peer.company_name,
                False,
                None,
                None,
                None,
                "No SEC filings stored for peer",
            ),
            None,
            None,
            None,
        )
    if (anchor_date - snap.fiscal_period_end).days > _PEER_STALE_MAX_DAYS:
        return (
            PeerComparisonRow(
                peer.ticker,
                peer.company_name,
                False,
                None,
                None,
                snap.fiscal_period_end,
                f"No recent {anchor_date.year} figures in stored SEC data",
            ),
            None,
            None,
            None,
        )
    p = snap.period
    ttm = select_fundamental_periods(
        peer.bundle, period_type=FundamentalPeriodType.TTM, as_of=cutoff, split_adjusted=True
    )
    prior_ttm = (
        _match_prior_period(ttm[:-1], p.fiscal_period_end, years=1) if len(ttm) >= 2 else None
    )
    cur_rev = _positive(p.revenue)
    prev_rev = _positive(prior_ttm.revenue) if prior_ttm is not None else None
    rev_growth = cur_rev / prev_rev - 1.0 if cur_rev and prev_rev else None
    price = (
        _positive(peer.latest_close)
        if peer.price_date is None or peer.price_date <= cutoff.date()
        else None
    )
    shares = _positive(p.diluted_shares) if p.split_basis_verified else None
    eps = _positive(p.diluted_eps) if p.split_basis_verified else None
    pe = _ratio(price, eps)
    cap = price * shares if price is not None and shares is not None else None
    ps = _ratio(cap, cur_rev)
    pfcf = None if is_financial_kind(kind) else _ratio(cap, _positive(_period_fcf(p)))
    return (
        PeerComparisonRow(
            peer.ticker, peer.company_name, False, pe, rev_growth, snap.fiscal_period_end
        ),
        pe,
        ps,
        pfcf,
    )


def _build_peers_rollup(
    inp: CompanyAnalysisInput,
    latest_period: SecFundamentalPeriod | None,
    latest_price: float | None,
    rev_growth_by_end: dict[date, float | None],
    context: tuple[datetime, date, CompanyKind],
) -> _PeerRollup:
    cutoff, anchor_date, kind = context
    rows: list[PeerComparisonRow] = []
    pe_vals: list[float] = []
    ps_vals: list[float] = []
    pfcf_vals: list[float] = []
    if latest_period is not None:
        company_pe = (
            _ratio(latest_price, _positive(latest_period.diluted_eps))
            if latest_period.split_basis_verified
            else None
        )
        rows.append(
            PeerComparisonRow(
                ticker=inp.ticker,
                company_name=inp.company_name,
                is_company=True,
                pe_ratio=company_pe,
                revenue_growth_1y=rev_growth_by_end.get(latest_period.fiscal_period_end),
                period_end=latest_period.fiscal_period_end,
            )
        )
    computed: list[PeerComparisonRow] = []
    for peer_inp in inp.peers:
        row, p_pe, p_ps, p_pfcf = _compute_peer_row(
            peer_inp, cutoff, anchor_date, kind, inp.max_age_days
        )
        computed.append(row)
        if row.left_out_reason is None:
            if p_pe is not None:
                pe_vals.append(p_pe)
            if p_ps is not None:
                ps_vals.append(p_ps)
            if p_pfcf is not None:
                pfcf_vals.append(p_pfcf)
    computed.sort(
        key=lambda r: (
            r.left_out_reason is not None,
            -(r.pe_ratio if r.pe_ratio is not None else -1.0),
            r.ticker,
        )
    )
    rows.extend(computed)
    return _PeerRollup(tuple(rows), tuple(pe_vals), tuple(ps_vals), tuple(pfcf_vals))


# ---------------------------------------------------------------------------
# Ownership & insiders (Form 4 P/S only, 13F stock-only, FINRA short interest).
# ---------------------------------------------------------------------------


_COVER_PERIOD_TOLERANCE_DAYS = 14
_COVER_FILING_LAG_DAYS = 90


def _cover_shares_at(
    covers: Sequence[ShareCountObservation],
    target_day: date,
    *,
    as_of: datetime | None = None,
    splits: Sequence[SecSplitEvent] = (),
    match_on_or_after_period_end: bool = False,
) -> float | None:
    if not covers:
        return None
    if as_of is not None:
        upper_day = as_of.date()
        eff_cutoff = as_of
    else:
        upper_day = target_day
        eff_cutoff = datetime(
            upper_day.year, upper_day.month, upper_day.day, 23, 59, 59, tzinfo=timezone.utc
        )
    visible = [c for c in covers if c.filing_date <= upper_day and _positive(c.shares) is not None]
    if not visible:
        return None
    chosen: ShareCountObservation | None = None
    if match_on_or_after_period_end:
        period_lo = target_day - timedelta(days=_COVER_PERIOD_TOLERANCE_DAYS)
        period_hi = target_day + timedelta(days=_COVER_PERIOD_TOLERANCE_DAYS)
        filing_hi = min(upper_day, target_day + timedelta(days=_COVER_FILING_LAG_DAYS))
        near = [
            c
            for c in visible
            if period_lo <= c.period_end <= period_hi and c.filing_date <= filing_hi
        ]
        if near:
            chosen = min(near, key=lambda c: (abs((c.period_end - target_day).days), c.filing_date))
    if chosen is None:
        known_hi = min(target_day, upper_day)
        known = [c for c in visible if c.filing_date <= known_hi]
        if not known:
            return None
        chosen = max(known, key=lambda c: (c.period_end, c.filing_date))
    if chosen.split_adjusted or not splits:
        return chosen.shares
    return chosen.shares * _split_multiplier_between(splits, chosen.filing_date, eff_cutoff)


def _split_multiplier_between(
    splits: Sequence[SecSplitEvent], start_day: date, cutoff: datetime
) -> float:
    factor = 1.0
    for event in splits:
        if event.split_filing_date > start_day and event.split_accepted_at <= cutoff:
            factor *= event.ratio
    return factor


def _summarize_insiders(
    ownership: OwnershipInputs, cutoff: datetime, anchor_day: date
) -> tuple[
    bool,
    date | None,
    date | None,
    InsiderBucketSummary | None,
    InsiderBucketSummary | None,
    str | None,
]:
    if ownership.form4_trades is None:
        return (
            False,
            None,
            None,
            None,
            None,
            ownership.form4_unavailable_reason or "Not enough data",
        )
    window_end = anchor_day
    window_start = _years_back_date(anchor_day, 1) + timedelta(days=1)
    buy_people: set[str] = set()
    sell_people: set[str] = set()
    buy_shares = buy_usd = sell_shares = sell_usd = 0.0
    for row in ownership.form4_trades:
        if row.accepted_at > cutoff or not (window_start <= row.transaction_date <= window_end):
            continue
        code = row.transaction_code.strip().upper()
        ad = row.acquired_disposed_code.strip().upper()
        sh, px = _non_negative(row.shares), _non_negative(row.price_per_share)
        if sh is None or px is None:
            continue
        if code == "P" and ad == "A":
            buy_people.add(row.reporting_owner_id)
            buy_shares += sh
            buy_usd += sh * px
        elif code == "S" and ad == "D":
            sell_people.add(row.reporting_owner_id)
            sell_shares += sh
            sell_usd += sh * px
    return (
        True,
        window_start,
        window_end,
        InsiderBucketSummary(len(buy_people), buy_shares, buy_usd),
        InsiderBucketSummary(len(sell_people), sell_shares, sell_usd),
        None,
    )


@dataclass(frozen=True)
class _Funds13fSummary:
    available: bool
    share_of_all: float | None
    shares_held: float | None
    holder_count: int | None
    as_of: date | None
    year_ago_share: float | None
    year_ago_date: date | None
    unavailable_reason: str | None


def _summarize_13f(
    ownership: OwnershipInputs,
    covers: Sequence[ShareCountObservation],
    splits: Sequence[SecSplitEvent],
    cutoff: datetime,
) -> _Funds13fSummary:
    if ownership.institutional_13f is None:
        return _Funds13fSummary(
            False,
            None,
            None,
            None,
            None,
            None,
            None,
            ownership.institutional_13f_unavailable_reason or "Not enough data",
        )
    visible = [obs for obs in ownership.institutional_13f if obs.available_date <= cutoff.date()]
    stock_only = [obs for obs in visible if not obs.includes_options]
    if visible and not stock_only:
        return _Funds13fSummary(
            False,
            None,
            None,
            None,
            None,
            None,
            None,
            "Stored 13F series includes option rows; stock-only 13F count is required.",
        )
    if not stock_only:
        return _Funds13fSummary(
            False,
            None,
            None,
            None,
            None,
            None,
            None,
            ownership.institutional_13f_unavailable_reason or "Not enough data",
        )
    stock_only.sort(key=lambda obs: obs.quarter_end)
    latest = stock_only[-1]
    factor = (
        1.0
        if latest.split_adjusted
        else _split_multiplier_between(splits, latest.quarter_end, cutoff)
    )
    adj_shares = latest.shares_held * factor
    cover = _cover_shares_at(
        covers,
        latest.quarter_end,
        as_of=cutoff,
        splits=splits,
        match_on_or_after_period_end=True,
    )
    share = _ratio(adj_shares, cover)
    prev_candidates = [
        obs for obs in stock_only[:-1] if 300 <= (latest.quarter_end - obs.quarter_end).days <= 400
    ]
    prev_share: float | None = None
    prev_date: date | None = None
    if prev_candidates:
        prev = min(
            prev_candidates, key=lambda obs: abs((latest.quarter_end - obs.quarter_end).days - 365)
        )
        p_factor = (
            1.0
            if prev.split_adjusted
            else _split_multiplier_between(splits, prev.quarter_end, cutoff)
        )
        p_cover = _cover_shares_at(
            covers,
            prev.quarter_end,
            as_of=cutoff,
            splits=splits,
            match_on_or_after_period_end=True,
        )
        prev_date = prev.quarter_end
        prev_share = _ratio(prev.shares_held * p_factor, p_cover)
    reason = (
        None
        if share is not None
        else "Cover-page share count unavailable to compute 13F ownership percentage."
    )
    return _Funds13fSummary(
        True,
        share,
        adj_shares,
        latest.holder_count,
        latest.quarter_end,
        prev_share,
        prev_date,
        reason,
    )


@dataclass(frozen=True)
class _ShortSummary:
    available: bool
    share_of_all: float | None
    shares: float | None
    as_of: date | None
    year_ago_share: float | None
    year_ago_date: date | None
    series: tuple[ShortInterestPoint, ...]
    unavailable_reason: str | None


def _summarize_short_interest(
    ownership: OwnershipInputs,
    covers: Sequence[ShareCountObservation],
    splits: Sequence[SecSplitEvent],
    cutoff: datetime,
) -> _ShortSummary:
    if ownership.short_interest is None:
        return _ShortSummary(
            False,
            None,
            None,
            None,
            None,
            None,
            (),
            ownership.short_interest_unavailable_reason or "Not enough data",
        )
    visible = sorted(
        (s for s in ownership.short_interest if s.settlement_date <= cutoff.date()),
        key=lambda s: s.settlement_date,
    )
    if not visible:
        return _ShortSummary(
            False,
            None,
            None,
            None,
            None,
            None,
            (),
            ownership.short_interest_unavailable_reason or "Not enough data",
        )
    series = tuple(
        ShortInterestPoint(
            settlement_date=item.settlement_date,
            short_shares=item.short_shares,
            share_of_all=_ratio(
                item.short_shares,
                _cover_shares_at(
                    covers,
                    item.settlement_date,
                    as_of=datetime(
                        min(item.settlement_date, cutoff.date()).year,
                        min(item.settlement_date, cutoff.date()).month,
                        min(item.settlement_date, cutoff.date()).day,
                        23,
                        59,
                        59,
                        tzinfo=timezone.utc,
                    ),
                    splits=splits,
                ),
            ),
        )
        for item in visible
    )
    last_pt = series[-1]
    prev_candidates = [
        pt
        for pt in series[:-1]
        if 300 <= (last_pt.settlement_date - pt.settlement_date).days <= 400
    ]
    prev_share: float | None = None
    prev_date: date | None = None
    if prev_candidates:
        prev_pt = min(
            prev_candidates,
            key=lambda pt: abs((last_pt.settlement_date - pt.settlement_date).days - 365),
        )
        prev_date, prev_share = prev_pt.settlement_date, prev_pt.share_of_all
    reason = (
        None
        if last_pt.share_of_all is not None
        else "Cover-page share count unavailable to compute short interest percentage."
    )
    return _ShortSummary(
        True,
        last_pt.share_of_all,
        last_pt.short_shares,
        last_pt.settlement_date,
        prev_share,
        prev_date,
        series,
        reason,
    )


def _format_ownership_sentence(
    funds: _Funds13fSummary,
    short: _ShortSummary,
    buys: InsiderBucketSummary | None,
    sells: InsiderBucketSummary | None,
    *,
    as_of_date: date,
) -> str:
    parts: list[str] = []
    if funds.available and funds.share_of_all is not None and funds.as_of is not None:
        parts.append(
            f"Firms that file form 13F held {_fmt_pct(funds.share_of_all)} of the shares on "
            f"{_fmt_dm(funds.as_of, as_of_date)} (shares lent out can count twice)"
        )
    if short.available:
        short_date_suffix = (
            f" on {_fmt_dm(short.as_of, as_of_date)}" if short.as_of is not None else ""
        )
        if short.share_of_all is not None:
            parts.append(f"{_fmt_pct(short.share_of_all)} were sold short{short_date_suffix}")
        elif (short_shares := _non_negative(short.shares)) is not None:
            parts.append(f"{_fmt_shares(short_shares)} were sold short{short_date_suffix}")
    first = "; ".join(parts) + "." if parts else ""
    second = ""
    if buys is not None and sells is not None:
        actions: list[str] = []
        if sells.people_count > 0:
            plural = "s" if sells.people_count > 1 else ""
            sells_word = _word(sells.people_count)
            sells_amt = _fmt_bn(sells.notional_usd)
            actions.append(f"{sells_word} insider{plural} sold shares for {sells_amt}")
        if buys.people_count > 0:
            plural = "s" if buys.people_count > 1 else ""
            buys_word = _word(buys.people_count)
            buys_amt = _fmt_bn(buys.notional_usd)
            actions.append(f"{buys_word} insider{plural} bought shares for {buys_amt}")
        act = (
            " and ".join(actions)
            if actions
            else "no insider bought or sold shares on the open market"
        )
        second = f"{act[0].upper()}{act[1:]} in 12 months."
    combined = " ".join(s for s in (first, second) if s)
    return (
        combined
        or "Not enough stored ownership data to report 13F, short interest, or Form 4 totals."
    )


def _build_ownership(
    ownership: OwnershipInputs | None,
    covers: Sequence[ShareCountObservation],
    splits: Sequence[SecSplitEvent],
    cutoff: datetime,
    anchor_day: date,
) -> tuple[OwnershipSummary, list[MissingSourceNotice]]:
    missing: list[MissingSourceNotice] = []
    if ownership is None:
        reason = (
            "Ownership sources (SEC Form 4, SEC Form 13F, FINRA short interest) were not provided."
        )
        missing.append(MissingSourceNotice("ownership", reason))
        return (
            OwnershipSummary(
                False,
                None,
                None,
                None,
                None,
                "Not enough data",
                None,
                False,
                None,
                None,
                None,
                None,
                None,
                None,
                "Not enough data",
                None,
                False,
                None,
                None,
                None,
                None,
                None,
                (),
                "Not enough data",
                None,
                "Ownership, short interest, and insider filing data are not available.",
            ),
            missing,
        )

    ins_ok, ins_s, ins_e, buys, sells, ins_err = _summarize_insiders(ownership, cutoff, anchor_day)
    if not ins_ok and ins_err is not None:
        missing.append(MissingSourceNotice(ownership.form4_source, ins_err))
    funds = _summarize_13f(ownership, covers, splits, cutoff)
    if not funds.available and funds.unavailable_reason is not None:
        missing.append(
            MissingSourceNotice(ownership.institutional_13f_source, funds.unavailable_reason)
        )
    short = _summarize_short_interest(ownership, covers, splits, cutoff)
    if not short.available and short.unavailable_reason is not None:
        missing.append(
            MissingSourceNotice(ownership.short_interest_source, short.unavailable_reason)
        )

    summary_text = _format_ownership_sentence(funds, short, buys, sells, as_of_date=cutoff.date())
    return (
        OwnershipSummary(
            insiders_available=ins_ok,
            insiders_window_start=ins_s,
            insiders_window_end=ins_e,
            insiders_buys=buys,
            insiders_sells=sells,
            insiders_unavailable_reason=ins_err,
            insiders_source=ownership.form4_source if ins_ok else None,
            funds_available=funds.available,
            funds_share_of_all=funds.share_of_all,
            funds_shares_held=funds.shares_held,
            funds_holder_count=funds.holder_count,
            funds_as_of=funds.as_of,
            funds_year_ago_share=funds.year_ago_share,
            funds_year_ago_date=funds.year_ago_date,
            funds_unavailable_reason=funds.unavailable_reason,
            funds_source=ownership.institutional_13f_source if funds.available else None,
            short_available=short.available,
            short_share_of_all=short.share_of_all,
            short_shares=short.shares,
            short_as_of=short.as_of,
            short_year_ago_share=short.year_ago_share,
            short_year_ago_date=short.year_ago_date,
            short_series=short.series,
            short_unavailable_reason=short.unavailable_reason,
            short_source=ownership.short_interest_source if short.available else None,
            summary_text=summary_text,
        ),
        missing,
    )


# ---------------------------------------------------------------------------
# CEO build-spec 7 standard areas & checks.
# ---------------------------------------------------------------------------


def _area_from_checks(
    identity: tuple[str, str],
    headline: str,
    checks: Sequence[AnalysisCheck] | None,
    *,
    headline_sub: str | None = None,
    meta: tuple[bool, str | None] = (True, None),
) -> AnalysisArea:
    key, title = identity
    applicable, source = meta
    if checks is None:
        return AnalysisArea(key, title, headline, headline_sub, None, None, applicable, (), source)
    counted = sum(c.state in (CheckState.MET, CheckState.NOT_MET) for c in checks)
    met = sum(c.state is CheckState.MET for c in checks)
    return AnalysisArea(
        key, title, headline, headline_sub, met, counted, applicable, tuple(checks), source
    )


def _check_na(spec: tuple[str, str, str], end: date, source: str, reason: str) -> AnalysisCheck:
    key, label, limit_text = spec
    return AnalysisCheck(
        key, label, CheckState.NOT_APPLICABLE, None, None, limit_text, end, source, reason
    )


def _check_missing(
    spec: tuple[str, str, str],
    end: date,
    source: str,
    reason: str,
    *,
    shown: tuple[float | None, str | None] = (None, None),
) -> AnalysisCheck:
    key, label, limit_text = spec
    value, value_text = shown
    return AnalysisCheck(
        key, label, CheckState.MISSING, value, value_text, limit_text, end, source, reason
    )


def _build_valuation_area(ctx: _AreaBuildContext) -> AnalysisArea:
    is_fin = is_financial_kind(ctx.kind)
    fin_reason = f"Does not apply to a {ctx.kind.value}"
    end, src = ctx.latest.fiscal_period_end, ctx.val_source
    eps_ok = ctx.latest.split_basis_verified
    eps_now = _finite(ctx.latest.diluted_eps) if eps_ok else None
    shares_now = _positive(ctx.latest.diluted_shares) if eps_ok else None
    cap_now = ctx.latest_price * shares_now if ctx.latest_price and shares_now else None
    pe_now = _ratio(ctx.latest_price, _positive(eps_now))
    ps_now = _ratio(cap_now, _positive(ctx.latest.revenue))
    pfcf_now = None if is_fin else _ratio(cap_now, _positive(ctx.derived.free_cash_flow))

    pe_5y, ps_5y, pfcf_5y = _weekly_5y_multiples(ctx)
    pe_mid = statistics.median(pe_5y) if pe_5y else None
    ps_mid = statistics.median(ps_5y) if ps_5y else None
    pfcf_mid = statistics.median(pfcf_5y) if pfcf_5y else None

    pe_na = (
        "Not meaningful with negative or zero earnings"
        if eps_now is not None and eps_now <= 0.0
        else None
    )
    pfcf_na = (
        fin_reason
        if is_fin
        else (
            "Not meaningful with negative or zero free cash flow"
            if ctx.derived.free_cash_flow is not None and ctx.derived.free_cash_flow <= 0.0
            else None
        )
    )
    p_pe = statistics.median(ctx.peers.pe_values) if ctx.peers.pe_values else None
    p_ps = statistics.median(ctx.peers.ps_values) if ctx.peers.ps_values else None
    p_pfcf = statistics.median(ctx.peers.pfcf_values) if ctx.peers.pfcf_values else None

    def _cmp(
        spec: tuple[str, str, str],
        pair: tuple[float | None, float | None],
        *,
        na: str | None = None,
        miss: str = "Not enough data",
    ) -> AnalysisCheck:
        key, label, lim = spec
        val, ref = pair
        if na is not None:
            return _check_na(spec, end, src, na)
        if val is None or ref is None:
            return _check_missing(
                spec,
                end,
                src,
                miss,
                shown=(val, None if val is None else _fmt_num(val)),
            )
        state = CheckState.MET if val < ref else CheckState.NOT_MET
        return AnalysisCheck(key, label, state, val, _fmt_num(val), lim, end, src)

    checks = (
        _cmp(
            (
                "pe_own_5y",
                "Price to earnings below its own 5-year middle",
                f"5-year middle {_fmt_num(pe_mid)}" if pe_mid else "below its 5-year middle",
            ),
            (pe_now, pe_mid),
            na=pe_na,
            miss="Split basis not verified"
            if not eps_ok
            else "Not enough price or earnings history",
        ),
        _cmp(
            (
                "ps_own_5y",
                "Price to sales below its own 5-year middle",
                f"5-year middle {_fmt_num(ps_mid)}" if ps_mid else "below its 5-year middle",
            ),
            (ps_now, ps_mid),
            miss="Split basis not verified"
            if not eps_ok
            else "Not enough price or revenue history",
        ),
        _cmp(
            (
                "pfcf_own_5y",
                "Price to free cash flow below its own 5-year middle",
                f"5-year middle {_fmt_num(pfcf_mid)}" if pfcf_mid else "below its 5-year middle",
            ),
            (pfcf_now, pfcf_mid),
            na=pfcf_na,
            miss="Not enough price or free cash flow history",
        ),
        _cmp(
            (
                "pe_peers",
                "Price to earnings below peer middle",
                f"middle of {len(ctx.peers.pe_values)} peers {_fmt_num(p_pe)}"
                if p_pe
                else "below peer middle",
            ),
            (pe_now, p_pe),
            na=pe_na,
            miss="No comparable SIC peers with positive P/E",
        ),
        _cmp(
            (
                "ps_peers",
                "Price to sales below peer middle",
                f"middle of {len(ctx.peers.ps_values)} peers {_fmt_num(p_ps)}"
                if p_ps
                else "below peer middle",
            ),
            (ps_now, p_ps),
            miss="No comparable SIC peers with price to sales",
        ),
        _cmp(
            (
                "pfcf_peers",
                "Price to free cash flow below peer middle",
                f"middle of {len(ctx.peers.pfcf_values)} peers {_fmt_num(p_pfcf)}"
                if p_pfcf
                else "below peer middle",
            ),
            (pfcf_now, p_pfcf),
            na=pfcf_na,
            miss="No comparable SIC peers with positive free cash flow",
        ),
    )
    if pe_now is not None:
        head, sub = (
            f"P/E {_fmt_num(pe_now)}",
            f"5-year middle {_fmt_num(pe_mid)}" if pe_mid else None,
        )
    elif pe_na is not None and ps_now is not None:
        head, sub = f"P/S {_fmt_num(ps_now)}", "P/E not meaningful"
    else:
        head, sub = "Not enough data", None
    return _area_from_checks(
        ("valuation", "Valuation"), head, checks, headline_sub=sub, meta=(True, src)
    )


def _weekly_5y_multiples(
    ctx: _AreaBuildContext,
) -> tuple[list[float], list[float], list[float]]:
    pe_5y: list[float] = []
    ps_5y: list[float] = []
    pfcf_5y: list[float] = []
    if ctx.price_date is None:
        return pe_5y, ps_5y, pfcf_5y
    floor_5y = _years_back_date(ctx.price_date, 5)
    is_fin = is_financial_kind(ctx.kind)
    for pt in ctx.weekly_points:
        if pt.day < floor_5y:
            continue
        if pt.pe_ratio is not None:
            pe_5y.append(pt.pe_ratio)
        filed = _latest_ttm_filed_by(ctx.ttm_periods, pt.day)
        if filed is None or not filed.split_basis_verified:
            continue
        f_sh = _positive(filed.diluted_shares)
        if f_sh is None:
            continue
        f_cap = pt.close * f_sh
        if (f_ps := _ratio(f_cap, _positive(filed.revenue))) is not None:
            ps_5y.append(f_ps)
        if not is_fin and (f_pfcf := _ratio(f_cap, _positive(_period_fcf(filed)))) is not None:
            pfcf_5y.append(f_pfcf)
    return pe_5y, ps_5y, pfcf_5y


def _growth_up_check(
    ctx: _AreaBuildContext,
    spec: tuple[str, str, str],
    vals: tuple[float | None, float | None, SecFundamentalPeriod | None],
    *,
    is_money: bool = True,
    reasons: tuple[str | None, str | None] = (None, None),
) -> AnalysisCheck:
    key, label, ago_label = spec
    cur_val, old_val, old_period = vals
    na_reason, missing_reason = reasons
    end, src = ctx.latest.fiscal_period_end, ctx.src
    if na_reason is not None:
        return _check_na((key, label, f"above {ago_label}"), end, src, na_reason)
    fmt = _fmt_money_short if is_money else _fmt_usd
    if cur_val is None or old_val is None or old_period is None:
        return _check_missing(
            (key, label, f"above {ago_label}"),
            end,
            src,
            missing_reason or f"Fewer than {ago_label} of filed history",
            shown=(cur_val, None if cur_val is None else fmt(cur_val)),
        )
    newest = _newest_period(ctx.latest, old_period)
    state = CheckState.MET if cur_val > old_val else CheckState.NOT_MET
    return AnalysisCheck(
        key,
        label,
        state,
        cur_val,
        fmt(cur_val),
        f"{ago_label} {fmt(old_val)}",
        newest.fiscal_period_end,
        _filing_source(newest),
    )


def _build_growth_area(ctx: _AreaBuildContext) -> AnalysisArea:
    is_fin = is_financial_kind(ctx.kind)
    fin_reason = f"Does not apply to a {ctx.kind.value}"
    eps_ok = ctx.latest.split_basis_verified
    eps_now = _finite(ctx.latest.diluted_eps) if eps_ok else None
    shares_now = _positive(ctx.latest.diluted_shares) if eps_ok else None
    p1, p5 = ctx.prior_1y, ctx.prior_5y
    eps_1y = p1.diluted_eps if p1 is not None and p1.split_basis_verified else None
    eps_5y = p5.diluted_eps if p5 is not None and p5.split_basis_verified else None
    sh_1y = _positive(p1.diluted_shares) if p1 is not None and p1.split_basis_verified else None

    if shares_now is not None and sh_1y is not None and p1 is not None:
        newest = _newest_period(ctx.latest, p1)
        shares_check = AnalysisCheck(
            "shares_not_rising_1y",
            "Share count not rising over 1 year",
            CheckState.MET if shares_now <= sh_1y else CheckState.NOT_MET,
            shares_now,
            f"{shares_now / 1e9:.2f}B shares",
            f"a year ago {sh_1y / 1e9:.2f}B shares",
            newest.fiscal_period_end,
            _filing_source(newest),
        )
    else:
        reason = (
            "Split basis not verified"
            if not eps_ok or (p1 is not None and not p1.split_basis_verified)
            else "Share count unavailable a year earlier"
        )
        shares_check = _check_missing(
            (
                "shares_not_rising_1y",
                "Share count not rising over 1 year",
                "not rising over 1 year",
            ),
            ctx.latest.fiscal_period_end,
            ctx.src,
            reason,
            shown=(shares_now, None if shares_now is None else f"{shares_now / 1e9:.2f}B shares"),
        )

    eps1_miss = (
        "Split basis not verified"
        if not eps_ok or (p1 is not None and not p1.split_basis_verified)
        else "Fewer than 1 year of filed EPS history"
    )
    eps5_miss = (
        "Split basis not verified"
        if not eps_ok or (p5 is not None and not p5.split_basis_verified)
        else "Fewer than 5 years of filed EPS history"
    )
    checks = (
        _growth_up_check(
            ctx,
            ("revenue_1y", "Revenue up over 1 year", "a year ago"),
            (_finite(ctx.latest.revenue), _finite(p1.revenue) if p1 else None, p1),
        ),
        _growth_up_check(
            ctx,
            ("revenue_5y", "Revenue up over 5 years", "5 years ago"),
            (_finite(ctx.latest.revenue), _finite(p5.revenue) if p5 else None, p5),
        ),
        _growth_up_check(
            ctx,
            ("eps_1y", "Earnings per share up over 1 year", "a year ago"),
            (eps_now, eps_1y, p1),
            is_money=False,
            reasons=(None, eps1_miss),
        ),
        _growth_up_check(
            ctx,
            ("eps_5y", "Earnings per share up over 5 years", "5 years ago"),
            (eps_now, eps_5y, p5),
            is_money=False,
            reasons=(None, eps5_miss),
        ),
        _growth_up_check(
            ctx,
            ("fcf_5y", "Free cash flow up over 5 years", "5 years ago"),
            (ctx.derived.free_cash_flow, _period_fcf(p5) if p5 else None, p5),
            reasons=(fin_reason if is_fin else None, None),
        ),
        shares_check,
    )
    cur_rev, prev_rev = _positive(ctx.latest.revenue), _positive(p1.revenue) if p1 else None
    rev_rate = cur_rev / prev_rev - 1.0 if cur_rev and prev_rev else None
    head = (
        f"Revenue {_fmt_pct(rev_rate, signed=True)}" if rev_rate is not None else "Past growth only"
    )
    return _area_from_checks(
        ("growth", "Growth so far"),
        head,
        checks,
        headline_sub="over 1 year" if rev_rate is not None else None,
        meta=(True, ctx.src),
    )


def _profitability_non_financial_checks(ctx: _AreaBuildContext) -> tuple[AnalysisCheck, ...]:
    end, src = ctx.latest.fiscal_period_end, ctx.src
    debt_aligned = _fields_same_period(
        ctx, "equity", "net_profit", "short_term_debt", "long_term_debt"
    )
    total_debt = ctx.derived.total_debt if debt_aligned else None
    capital = (
        total_debt + ctx.latest.equity
        if total_debt is not None and ctx.latest.equity is not None
        else None
    )
    roce = _ratio(ctx.latest.net_profit, _positive(capital))
    roce_spec = ("roce_above_15", "Return on debt plus equity above 15%", "above 15%")
    if capital is not None and capital <= 0.0:
        roce_chk = _check_na(
            roce_spec, end, src, "Does not apply when debt plus equity is zero or negative"
        )
    elif roce is not None:
        roce_chk = AnalysisCheck(
            "roce_above_15",
            "Return on debt plus equity above 15%",
            CheckState.MET if roce > 0.15 else CheckState.NOT_MET,
            roce,
            _fmt_pct(roce),
            "above 15%",
            end,
            src,
        )
    else:
        roce_chk = _check_missing(roce_spec, end, src, "Debt, equity, or net profit missing")

    cfo = _finite(ctx.latest.operating_cash_flow)
    np_val = _finite(ctx.latest.net_profit)
    if cfo is not None and np_val is not None:
        cfo_chk = AnalysisCheck(
            "cfo_above_net_profit",
            "Operating cash flow above net profit",
            CheckState.MET if cfo > np_val else CheckState.NOT_MET,
            cfo,
            _fmt_money_short(cfo),
            f"net profit {_fmt_money_short(np_val)}",
            end,
            src,
        )
    else:
        cfo_chk = _check_missing(
            ("cfo_above_net_profit", "Operating cash flow above net profit", "above net profit"),
            end,
            src,
            "Operating cash flow or net profit missing",
            shown=(cfo, None if cfo is None else _fmt_money_short(cfo)),
        )

    last5 = ctx.annual_periods[-5:]
    fcf5 = [_period_fcf(p) for p in last5]
    if len(last5) == 5 and all(v is not None for v in fcf5):
        pos = sum(1 for v in fcf5 if v is not None and v > 0.0)
        fcf_chk = AnalysisCheck(
            "fcf_positive_5y",
            "Free cash flow positive in each of the last 5 years",
            CheckState.MET if pos == 5 else CheckState.NOT_MET,
            float(pos),
            f"{pos} of 5 years",
            "all 5 years above $0",
            last5[-1].fiscal_period_end,
            _filing_source(last5[-1]),
        )
    else:
        fcf_chk = _check_missing(
            (
                "fcf_positive_5y",
                "Free cash flow positive in each of the last 5 years",
                "all 5 years above $0",
            ),
            end,
            src,
            "Fewer than 5 annual periods with free cash flow",
        )
    return roce_chk, cfo_chk, fcf_chk


def _build_profitability_area(ctx: _AreaBuildContext) -> AnalysisArea:
    end, src = ctx.latest.fiscal_period_end, ctx.src
    is_fin = is_financial_kind(ctx.kind)
    fin_reason = f"Does not apply to a {ctx.kind.value}"
    net_m = ctx.derived.net_margin
    net_m_1y = (
        _ratio(ctx.prior_1y.net_profit, _positive(ctx.prior_1y.revenue)) if ctx.prior_1y else None
    )
    op_m = ctx.derived.operating_margin
    op_m_5y = (
        _ratio(ctx.prior_5y.operating_profit, _positive(ctx.prior_5y.revenue))
        if ctx.prior_5y
        else None
    )

    if net_m is not None and net_m_1y is not None:
        nm_chk = AnalysisCheck(
            "net_margin_1y",
            "Net margin above a year earlier",
            CheckState.MET if net_m > net_m_1y else CheckState.NOT_MET,
            net_m,
            _fmt_pct(net_m),
            f"a year earlier {_fmt_pct(net_m_1y)}",
            end,
            src,
        )
    else:
        nm_chk = _check_missing(
            ("net_margin_1y", "Net margin above a year earlier", "above a year earlier"),
            end,
            src,
            "Net margin unavailable for current or prior year",
            shown=(net_m, None if net_m is None else _fmt_pct(net_m)),
        )

    om_spec = ("operating_margin_5y", "Operating margin above 5 years ago", "above 5 years ago")
    if ctx.kind in (CompanyKind.BANK, CompanyKind.INSURER):
        om_chk = _check_na(om_spec, end, src, fin_reason)
    elif op_m is not None and op_m_5y is not None:
        om_chk = AnalysisCheck(
            "operating_margin_5y",
            "Operating margin above 5 years ago",
            CheckState.MET if op_m > op_m_5y else CheckState.NOT_MET,
            op_m,
            _fmt_pct(op_m),
            f"5 years ago {_fmt_pct(op_m_5y)}",
            end,
            src,
        )
    else:
        om_chk = _check_missing(
            om_spec,
            end,
            src,
            "Operating margin unavailable 5 years ago",
            shown=(op_m, None if op_m is None else _fmt_pct(op_m)),
        )

    roe_spec = ("roe_above_15", "Return on equity above 15%", "above 15%")
    if ctx.latest.equity is not None and ctx.latest.equity <= 0.0:
        roe_chk = _check_na(roe_spec, end, src, "Does not apply when equity is zero or negative")
    elif ctx.derived.roe is not None:
        roe_chk = AnalysisCheck(
            "roe_above_15",
            "Return on equity above 15%",
            CheckState.MET if ctx.derived.roe > 0.15 else CheckState.NOT_MET,
            ctx.derived.roe,
            _fmt_pct(ctx.derived.roe),
            "above 15%",
            end,
            src,
        )
    else:
        roe_chk = _check_missing(roe_spec, end, src, "Net profit or equity missing")

    tail = (
        (
            _check_na(
                ("roce_above_15", "Return on debt plus equity above 15%", "above 15%"),
                end,
                src,
                fin_reason,
            ),
            _check_na(
                (
                    "cfo_above_net_profit",
                    "Operating cash flow above net profit",
                    "above net profit",
                ),
                end,
                src,
                fin_reason,
            ),
            _check_na(
                (
                    "fcf_positive_5y",
                    "Free cash flow positive in each of the last 5 years",
                    "all 5 years above $0",
                ),
                end,
                src,
                fin_reason,
            ),
        )
        if is_fin
        else _profitability_non_financial_checks(ctx)
    )
    head = f"Net margin {_fmt_pct(net_m)}" if net_m is not None else "Not enough data"
    sub = f"a year earlier {_fmt_pct(net_m_1y)}" if net_m_1y is not None else None
    return _area_from_checks(
        ("profitability", "Profitability"),
        head,
        (nm_chk, om_chk, roe_chk, *tail),
        headline_sub=sub,
        meta=(True, src),
    )


def _health_cash_flow_checks(ctx: _AreaBuildContext) -> tuple[AnalysisCheck, ...]:
    end, src = ctx.latest.fiscal_period_end, ctx.src
    is_loss = ctx.latest.net_profit is not None and ctx.latest.net_profit < 0.0
    if is_loss:
        cash = _non_negative(ctx.latest.cash_and_short_term_investments)
        burn = (
            ctx.derived.free_cash_flow
            if ctx.derived.free_cash_flow is not None
            else _finite(ctx.latest.operating_cash_flow)
        )
        if cash is None or burn is None:
            return (
                _check_missing(
                    ("cash_runway", "Cash runway of at least 1 year", "at least 1.0 year"),
                    end,
                    src,
                    "Cash or cash flow unavailable to compute runway",
                ),
            )
        if burn >= 0.0:
            return (
                AnalysisCheck(
                    "cash_runway",
                    "Cash runway of at least 1 year",
                    CheckState.MET,
                    None,
                    "Cash flow positive",
                    "at least 1.0 year",
                    end,
                    src,
                ),
            )
        runway = cash / (-burn)
        return (
            AnalysisCheck(
                "cash_runway",
                "Cash runway of at least 1 year",
                CheckState.MET if runway >= 1.0 else CheckState.NOT_MET,
                runway,
                f"{_fmt_num(runway)} years",
                "at least 1.0 year",
                end,
                src,
            ),
        )

    cfo = _finite(ctx.latest.operating_cash_flow)
    debt = (
        ctx.derived.total_debt
        if _fields_same_period(ctx, "operating_cash_flow", "short_term_debt", "long_term_debt")
        else None
    )
    if cfo is not None and debt is not None:
        if debt == 0.0:
            cfo_chk = AnalysisCheck(
                "cfo_above_20pct_debt",
                "Operating cash flow above 20% of debt",
                CheckState.MET if cfo >= 0.0 else CheckState.NOT_MET,
                None,
                "No debt",
                "above 20%",
                end,
                src,
            )
        else:
            ratio = cfo / debt
            cfo_chk = AnalysisCheck(
                "cfo_above_20pct_debt",
                "Operating cash flow above 20% of debt",
                CheckState.MET if ratio > 0.20 else CheckState.NOT_MET,
                ratio,
                _fmt_pct(ratio),
                "above 20%",
                end,
                src,
            )
    else:
        cfo_chk = _check_missing(
            ("cfo_above_20pct_debt", "Operating cash flow above 20% of debt", "above 20%"),
            end,
            src,
            "Operating cash flow or total debt missing",
        )

    int_cov = ctx.derived.interest_coverage
    if int_cov is not None:
        int_chk = AnalysisCheck(
            "interest_coverage_3x",
            "Operating profit at least 3 times interest",
            CheckState.MET if int_cov >= 3.0 else CheckState.NOT_MET,
            int_cov,
            f"{_fmt_num(int_cov)}x",
            "at least 3.0x",
            end,
            src,
        )
    else:
        int_chk = _check_missing(
            ("interest_coverage_3x", "Operating profit at least 3 times interest", "at least 3.0x"),
            end,
            src,
            "Interest cost or operating profit not filed in the latest period",
        )
    return cfo_chk, int_chk


def _build_health_area(ctx: _AreaBuildContext) -> AnalysisArea:
    end, src = ctx.latest.fiscal_period_end, ctx.src
    if is_financial_kind(ctx.kind):
        fin_reason = f"Does not apply to a {ctx.kind.value}"
        na_rows = tuple(
            _check_na(spec, end, src, fin_reason)
            for spec in (
                (
                    "current_assets_gt_current_liabilities",
                    "Current assets above current liabilities",
                    "above current liabilities",
                ),
                (
                    "current_assets_gt_long_term_liabilities",
                    "Current assets above long-term liabilities",
                    "above long-term liabilities",
                ),
                ("net_debt_to_equity_under_40", "Net debt to equity under 40%", "under 40%"),
                (
                    "debt_to_equity_lower_5y",
                    "Debt to equity lower than 5 years ago",
                    "below 5 years ago",
                ),
                ("cfo_above_20pct_debt", "Operating cash flow above 20% of debt", "above 20%"),
                (
                    "interest_coverage_3x",
                    "Operating profit at least 3 times interest",
                    "at least 3 times",
                ),
            )
        )
        return _area_from_checks(
            ("health", "Financial health"),
            "Does not apply",
            na_rows,
            headline_sub=f"for a {ctx.kind.value}",
            meta=(False, src),
        )

    ca, cl, ltl = (
        _non_negative(ctx.latest.current_assets),
        _non_negative(ctx.latest.current_liabilities),
        ctx.derived.long_term_liabilities,
    )
    ca_cl = (
        AnalysisCheck(
            "current_assets_gt_current_liabilities",
            "Current assets above current liabilities",
            CheckState.MET if ca > cl else CheckState.NOT_MET,
            ca,
            _fmt_money_short(ca),
            f"current liabilities {_fmt_money_short(cl)}",
            end,
            src,
        )
        if ca is not None and cl is not None
        else _check_missing(
            (
                "current_assets_gt_current_liabilities",
                "Current assets above current liabilities",
                "above current liabilities",
            ),
            end,
            src,
            "Current assets or current liabilities not filed",
            shown=(ca, None if ca is None else _fmt_money_short(ca)),
        )
    )
    ca_ltl = (
        AnalysisCheck(
            "current_assets_gt_long_term_liabilities",
            "Current assets above long-term liabilities",
            CheckState.MET if ca > ltl else CheckState.NOT_MET,
            ca,
            _fmt_money_short(ca),
            f"long-term liabilities {_fmt_money_short(ltl)}",
            end,
            src,
        )
        if ca is not None and ltl is not None
        else _check_missing(
            (
                "current_assets_gt_long_term_liabilities",
                "Current assets above long-term liabilities",
                "above long-term liabilities",
            ),
            end,
            src,
            "Total or current liabilities not filed",
            shown=(ca, None if ca is None else _fmt_money_short(ca)),
        )
    )

    non_pos_eq = ctx.latest.equity is not None and ctx.latest.equity <= 0.0
    eq_pos = _positive(ctx.latest.equity)
    nd_to_eq: float | None = None
    nd_spec = ("net_debt_to_equity_under_40", "Net debt to equity under 40%", "under 40%")
    if non_pos_eq:
        nd_chk = _check_na(nd_spec, end, src, "Does not apply when equity is zero or negative")
    elif (
        ctx.derived.net_debt is not None
        and eq_pos is not None
        and _fields_same_period(
            ctx,
            "short_term_debt",
            "long_term_debt",
            "cash_and_short_term_investments",
            "equity",
        )
    ):
        nd_to_eq = ctx.derived.net_debt / eq_pos
        nd_chk = AnalysisCheck(
            "net_debt_to_equity_under_40",
            "Net debt to equity under 40%",
            CheckState.MET if nd_to_eq < 0.40 else CheckState.NOT_MET,
            nd_to_eq,
            _fmt_pct(nd_to_eq) if nd_to_eq >= 0.0 else "Net cash",
            "under 40%",
            end,
            src,
        )
    else:
        nd_chk = _check_missing(
            nd_spec, end, src, "Debt, cash and short-term investments, or equity missing"
        )

    p5_non_pos = (
        ctx.prior_5y is not None and ctx.prior_5y.equity is not None and ctx.prior_5y.equity <= 0.0
    )
    d_to_e_5y = (
        _ratio(_period_total_debt(ctx.prior_5y), _positive(ctx.prior_5y.equity))
        if ctx.prior_5y is not None and not p5_non_pos
        else None
    )
    de_spec = (
        "debt_to_equity_lower_5y",
        "Debt to equity lower than 5 years ago",
        "below 5 years ago",
    )
    if non_pos_eq or p5_non_pos:
        de_chk = _check_na(de_spec, end, src, "Does not apply when equity is zero or negative")
    elif ctx.derived.debt_to_equity is not None and d_to_e_5y is not None:
        de_chk = AnalysisCheck(
            "debt_to_equity_lower_5y",
            "Debt to equity lower than 5 years ago",
            CheckState.MET if ctx.derived.debt_to_equity < d_to_e_5y else CheckState.NOT_MET,
            ctx.derived.debt_to_equity,
            _fmt_pct(ctx.derived.debt_to_equity),
            f"5 years ago {_fmt_pct(d_to_e_5y)}",
            end,
            src,
        )
    else:
        de_chk = _check_missing(
            de_spec,
            end,
            src,
            "Debt or equity unavailable 5 years ago",
            shown=(
                ctx.derived.debt_to_equity,
                None
                if ctx.derived.debt_to_equity is None
                else _fmt_pct(ctx.derived.debt_to_equity),
            ),
        )

    tail = _health_cash_flow_checks(ctx)
    if nd_to_eq is not None and nd_to_eq < 0.0:
        head, sub = "Net cash", None
    elif nd_to_eq is not None:
        head, sub = f"Net debt {_fmt_pct(nd_to_eq)}", "of equity"
    elif non_pos_eq:
        head, sub = "Negative equity", None
    else:
        head, sub = "Not enough data", None
    return _area_from_checks(
        ("health", "Financial health"),
        head,
        (ca_cl, ca_ltl, nd_chk, de_chk, *tail),
        headline_sub=sub,
        meta=(True, src),
    )


def _dividend_10y_checks(
    ctx: _AreaBuildContext,
) -> tuple[AnalysisCheck, AnalysisCheck, AnalysisCheck]:
    end, src = ctx.latest.fiscal_period_end, ctx.src
    eps_ok = ctx.latest.split_basis_verified
    last10 = ctx.annual_periods[-10:]
    if len(last10) == 10 and all(p.split_basis_verified for p in last10):
        paid_cnt = sum(
            1 for p in last10 if p.dividends_per_share is not None and p.dividends_per_share > 0.0
        )
        paid_chk = AnalysisCheck(
            "paid_10y",
            "Dividend paid every year for 10 years",
            CheckState.MET if paid_cnt == 10 else CheckState.NOT_MET,
            float(paid_cnt),
            f"{paid_cnt} of 10 years",
            "all 10 years",
            last10[-1].fiscal_period_end,
            _filing_source(last10[-1]),
        )
    else:
        paid_chk = _check_missing(
            ("paid_10y", "Dividend paid every year for 10 years", "all 10 years"),
            end,
            src,
            "Split basis not verified" if not eps_ok else "Fewer than 10 years of filed history",
        )

    last11 = ctx.annual_periods[-11:]
    if len(last11) == 11 and all(
        p.split_basis_verified and p.dividends_per_share is not None for p in last11
    ):
        seq = [p.dividends_per_share for p in last11 if p.dividends_per_share is not None]
        cuts = sum(1 for a, b in zip(seq[:-1], seq[1:], strict=True) if b < a - 1e-9)
        cut_chk = AnalysisCheck(
            "no_cut_10y",
            "No dividend cut in 10 years",
            CheckState.MET if cuts == 0 else CheckState.NOT_MET,
            float(cuts),
            "1 cut" if cuts == 1 else f"{cuts} cuts",
            "no cuts",
            last11[-1].fiscal_period_end,
            _filing_source(last11[-1]),
        )
        hi_chk = AnalysisCheck(
            "higher_10y",
            "Dividend higher than 10 years ago",
            CheckState.MET if seq[-1] > seq[0] else CheckState.NOT_MET,
            seq[-1],
            _fmt_usd(seq[-1]),
            f"10 years ago {_fmt_usd(seq[0])}",
            last11[-1].fiscal_period_end,
            _filing_source(last11[-1]),
        )
    else:
        reason = (
            "Split basis not verified"
            if not eps_ok or any(not p.split_basis_verified for p in last11)
            else "Fewer than 10 years of split-adjusted dividend history"
        )
        cut_chk = _check_missing(
            ("no_cut_10y", "No dividend cut in 10 years", "no cuts"), end, src, reason
        )
        hi_chk = _check_missing(
            ("higher_10y", "Dividend higher than 10 years ago", "above 10 years ago"),
            end,
            src,
            reason,
        )
    return paid_chk, cut_chk, hi_chk


def _build_dividend_area(ctx: _AreaBuildContext) -> AnalysisArea:
    end, src = ctx.latest.fiscal_period_end, ctx.src
    eps_ok = ctx.latest.split_basis_verified
    dps_now = _non_negative(ctx.latest.dividends_per_share) if eps_ok else None
    annual_dps = [
        p.dividends_per_share for p in ctx.annual_periods if p.dividends_per_share is not None
    ]
    pays = (dps_now is not None and dps_now > 0.0) or any(v > 0.0 for v in annual_dps)
    div_yield = _ratio(dps_now, ctx.latest_price) if dps_now is not None and dps_now > 0.0 else None

    if not pays and eps_ok and dps_now is not None:
        no_div_reason = "Company does not pay a dividend"
        no_div_checks = (
            AnalysisCheck(
                "paid_10y",
                "Dividend paid every year for 10 years",
                CheckState.NOT_MET,
                0.0,
                "No dividend paid",
                "all 10 years",
                end,
                src,
            ),
            _check_na(
                ("no_cut_10y", "No dividend cut in 10 years", "no cuts"), end, src, no_div_reason
            ),
            _check_na(
                ("higher_10y", "Dividend higher than 10 years ago", "above 10 years ago"),
                end,
                src,
                no_div_reason,
            ),
            _check_na(
                ("earnings_cover", "Dividend covered by earnings", "earnings above dividend"),
                end,
                src,
                no_div_reason,
            ),
            _check_na(
                (
                    "fcf_cover",
                    "Dividend covered by free cash flow",
                    "free cash flow above dividend",
                ),
                end,
                src,
                no_div_reason,
            ),
            _check_na(
                (
                    "yield_above_payer_median",
                    "Yield above the middle of dividend payers",
                    "above payer middle",
                ),
                end,
                src,
                no_div_reason,
            ),
        )
        return _area_from_checks(
            ("dividend", "Dividend"), "No dividend", no_div_checks, meta=(True, src)
        )

    if not pays and eps_ok:
        missing_reason = "Dividend data is unavailable in the filings read"
        missing_checks = (
            _check_missing(
                ("paid_10y", "Dividend paid every year for 10 years", "all 10 years"),
                end,
                src,
                missing_reason,
            ),
            _check_missing(
                ("no_cut_10y", "No dividend cut in 10 years", "no cuts"),
                end,
                src,
                missing_reason,
            ),
            _check_missing(
                ("higher_10y", "Dividend higher than 10 years ago", "above 10 years ago"),
                end,
                src,
                missing_reason,
            ),
            _check_missing(
                ("earnings_cover", "Dividend covered by earnings", "earnings above dividend"),
                end,
                src,
                missing_reason,
            ),
            _check_missing(
                (
                    "fcf_cover",
                    "Dividend covered by free cash flow",
                    "free cash flow above dividend",
                ),
                end,
                src,
                missing_reason,
            ),
            _check_missing(
                (
                    "yield_above_payer_median",
                    "Yield above the middle of dividend payers",
                    "above payer middle",
                ),
                end,
                src,
                missing_reason,
            ),
        )
        return _area_from_checks(
            ("dividend", "Dividend"), "Not enough data", missing_checks, meta=(True, src)
        )

    paid_chk, cut_chk, hi_chk = _dividend_10y_checks(ctx)
    eps_now = _finite(ctx.latest.diluted_eps) if eps_ok else None
    if dps_now is not None and dps_now > 0.0 and eps_now is not None:
        earn_chk = AnalysisCheck(
            "earnings_cover",
            "Dividend covered by earnings",
            CheckState.MET if eps_now > dps_now else CheckState.NOT_MET,
            dps_now,
            _fmt_usd(dps_now),
            f"earnings per share {_fmt_usd(eps_now)}",
            end,
            src,
        )
    else:
        earn_chk = _check_missing(
            ("earnings_cover", "Dividend covered by earnings", "earnings above dividend"),
            end,
            src,
            "Split basis not verified" if not eps_ok else "Dividend or EPS missing",
            shown=(dps_now, None if dps_now is None else _fmt_usd(dps_now)),
        )

    fcf_spec = ("fcf_cover", "Dividend covered by free cash flow", "free cash flow above dividend")
    if is_financial_kind(ctx.kind):
        fcf_chk = _check_na(fcf_spec, end, src, f"Does not apply to a {ctx.kind.value}")
    elif dps_now is not None and dps_now > 0.0 and ctx.derived.fcf_per_share is not None:
        fcf_chk = AnalysisCheck(
            "fcf_cover",
            "Dividend covered by free cash flow",
            CheckState.MET if ctx.derived.fcf_per_share > dps_now else CheckState.NOT_MET,
            dps_now,
            _fmt_usd(dps_now),
            f"free cash flow per share {_fmt_usd(ctx.derived.fcf_per_share)}",
            end,
            src,
        )
    else:
        fcf_chk = _check_missing(
            fcf_spec,
            end,
            src,
            "Split basis not verified"
            if not eps_ok
            else "Free cash flow per share or dividend missing",
            shown=(dps_now, None if dps_now is None else _fmt_usd(dps_now)),
        )

    payers = [y for y in ctx.dividend_payer_yields if _positive(y) is not None]
    if div_yield is not None and payers:
        mid = statistics.median(payers)
        yld_chk = AnalysisCheck(
            "yield_above_payer_median",
            "Yield above the middle of dividend payers",
            CheckState.MET if div_yield > mid else CheckState.NOT_MET,
            div_yield,
            _fmt_pct(div_yield),
            f"middle of {len(payers)} payers {_fmt_pct(mid)}",
            end,
            ctx.val_source,
        )
    else:
        yld_chk = _check_missing(
            (
                "yield_above_payer_median",
                "Yield above the middle of dividend payers",
                "middle of payers in our list",
            ),
            end,
            ctx.val_source,
            "Dividend-payer universe median is not available yet",
            shown=(div_yield, None if div_yield is None else _fmt_pct(div_yield)),
        )

    head = f"Yield {_fmt_pct(div_yield)}" if div_yield is not None else "Not enough data"
    sub = f"{_fmt_usd(dps_now)} a share" if dps_now is not None and dps_now > 0.0 else None
    return _area_from_checks(
        ("dividend", "Dividend"),
        head,
        (paid_chk, cut_chk, hi_chk, earn_chk, fcf_chk, yld_chk),
        headline_sub=sub,
        meta=(True, ctx.val_source if div_yield is not None else src),
    )


def _build_owners_and_history_areas(
    owners: OwnershipSummary, drawdown_history: DrawdownHistoryModel
) -> tuple[AnalysisArea, AnalysisArea]:
    if owners.short_available and owners.short_share_of_all is not None:
        o_head = f"Short interest {_fmt_pct(owners.short_share_of_all)}"
    elif (
        owners.short_available and (short_shares := _non_negative(owners.short_shares)) is not None
    ):
        o_head = f"Short interest {_fmt_shares(short_shares)}"
    elif owners.funds_available and owners.funds_share_of_all is not None:
        o_head = f"13F held {_fmt_pct(owners.funds_share_of_all)}"
    else:
        o_head = "Not enough data"
    o_sub = (
        f"a year earlier {_fmt_pct(owners.short_year_ago_share)}"
        if owners.short_available
        and owners.short_share_of_all is not None
        and owners.short_year_ago_share is not None
        else None
    )
    o_src = (
        "; ".join(
            s for s in (owners.funds_source, owners.insiders_source, owners.short_source) if s
        )
        or None
    )
    area_owners = _area_from_checks(
        ("owners", "Owners and insiders"), o_head, None, headline_sub=o_sub, meta=(True, o_src)
    )

    if drawdown_history.buckets and drawdown_history.start_date is not None:
        h_head = f"{drawdown_history.buckets[0].event_count} falls of 10%"
        h_sub = f"since {drawdown_history.start_date.year}"
    else:
        h_head, h_sub = "Not enough data", None
    area_history = _area_from_checks(
        ("history", "What happened before"),
        h_head,
        None,
        headline_sub=h_sub,
        meta=(True, drawdown_history.source),
    )
    return area_owners, area_history


def _empty_seven_areas(
    kind: CompanyKind, owners: OwnershipSummary, drawdown_history: DrawdownHistoryModel
) -> tuple[AnalysisArea, ...]:
    area_owners, area_history = _build_owners_and_history_areas(owners, drawdown_history)
    return (
        _area_from_checks(("valuation", "Valuation"), "Not enough data", ()),
        _area_from_checks(("growth", "Growth so far"), "Not enough data", ()),
        _area_from_checks(("profitability", "Profitability"), "Not enough data", ()),
        _area_from_checks(
            ("health", "Financial health"),
            "Not enough data",
            (),
            meta=(not is_financial_kind(kind), None),
        ),
        _area_from_checks(("dividend", "Dividend"), "Not enough data", ()),
        area_owners,
        area_history,
    )


def _build_seven_areas(ctx: _AreaBuildContext) -> tuple[AnalysisArea, ...]:
    area_owners, area_history = _build_owners_and_history_areas(ctx.owners, ctx.drawdown_history)
    return (
        _build_valuation_area(ctx),
        _build_growth_area(ctx),
        _build_profitability_area(ctx),
        _build_health_area(ctx),
        _build_dividend_area(ctx),
        area_owners,
        area_history,
    )


# ---------------------------------------------------------------------------
# Provenance & top-level entry point.
# ---------------------------------------------------------------------------


def _compute_market_cap(
    price_at: tuple[float | None, date],
    valid_covers: Sequence[ShareCountObservation],
    latest_period: SecFundamentalPeriod | None,
    splits: Sequence[SecSplitEvent],
    cutoff: datetime,
) -> tuple[float | None, str | None]:
    latest_price, anchor_date = price_at
    if latest_price is None:
        return None, None
    cover = _cover_shares_at(
        valid_covers,
        anchor_date,
        as_of=cutoff,
        splits=splits,
    )
    if cover is not None:
        return latest_price * cover, "cover_page_shares"
    if latest_period is not None and latest_period.split_basis_verified:
        diluted_sh = _positive(latest_period.diluted_shares)
        if diluted_sh is not None:
            return latest_price * diluted_sh, "diluted_average_shares"
    return None, None


def _build_methodology_and_sources(
    inp: CompanyAnalysisInput,
    kind: CompanyKind,
    latest_period: SecFundamentalPeriod | None,
    owners: OwnershipSummary,
    meta: tuple[datetime, date | None, str | None],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    cutoff, price_date, market_cap_basis = meta
    notes: list[str] = [
        "P/E counts the earnings filed by each date.",
        "Net debt equals short-term and long-term debt (commercial paper included) "
        "minus cash and short-term investments only.",
    ]
    if is_financial_kind(kind):
        notes.append(
            f"Debt, free cash flow, and current-asset ratios do not describe a {kind.value} "
            "and are marked not applicable."
        )
    if market_cap_basis == "cover_page_shares":
        notes.append(
            "Table and price-change bar use diluted average shares; market value and "
            "ownership percentages use the cover-page share count."
        )
    elif market_cap_basis == "diluted_average_shares":
        notes.append(
            "Cover-page share count is unavailable; "
            "market value uses verified diluted average shares."
        )
    visible_splits = [s for s in inp.bundle.splits if s.split_accepted_at <= cutoff]
    if visible_splits:
        desc = ", ".join(
            f"{s.ratio:g} for 1 ({_fmt_my(s.split_filing_date)})" for s in visible_splits
        )
        notes.append(
            "Per-share figures and share counts are adjusted onto the split basis at cutoff "
            f"({desc})."
        )

    sources: list[str] = []
    if latest_period is not None:
        sources.append(f"SEC XBRL filings to {_fmt_day(latest_period.filing_date)}")
    for owner_src in (owners.funds_source, owners.insiders_source, owners.short_source):
        if owner_src:
            sources.append(owner_src)
    if price_date is not None:
        sources.append(f"{inp.price_source} to {_fmt_day(price_date)}")
    return tuple(notes), tuple(sources)


def _analysis_status(
    latest_period: SecFundamentalPeriod | None,
    daily: Sequence[DailyClosePoint],
    areas: Sequence[AnalysisArea],
    missing_sources: Sequence[MissingSourceNotice],
) -> AnalysisStatus:
    if latest_period is None and not daily:
        return AnalysisStatus.UNAVAILABLE
    if latest_period is None or not daily:
        return AnalysisStatus.PARTIAL
    if any(m.source in ("sec_fundamentals", "daily_bars") for m in missing_sources):
        return AnalysisStatus.PARTIAL
    if any(c.state is CheckState.MISSING for area in areas for c in area.checks):
        return AnalysisStatus.PARTIAL
    return AnalysisStatus.AVAILABLE


def _initial_missing_sources(
    inp: CompanyAnalysisInput,
    latest: SecFundamentalPeriod | None,
    daily: Sequence[DailyClosePoint],
) -> list[MissingSourceNotice]:
    missing: list[MissingSourceNotice] = list(inp.missing_sources)
    present = {m.source for m in missing}
    if latest is None and "sec_fundamentals" not in present:
        missing.append(
            MissingSourceNotice(
                "sec_fundamentals",
                "No stored SEC XBRL fundamental periods were found up to the requested date.",
            )
        )
    if not daily and "daily_bars" not in present:
        missing.append(
            MissingSourceNotice("daily_bars", "No stored daily closing price history available.")
        )
    if "analyst_forecasts" not in present:
        missing.append(MissingSourceNotice("analyst_forecasts", PAST_GROWTH_ONLY_NOTICE))
    if not inp.peers and "sic_peers" not in present:
        missing.append(MissingSourceNotice("sic_peers", "No same-SIC peer fundamentals loaded."))
    return missing


def build_company_analysis(inp: CompanyAnalysisInput) -> CompanyAnalysisReport:
    """Compute the complete deterministic standard company analysis for one US company."""
    cutoff = _resolve_cutoff(inp)
    meta = inp.bundle.company_metadata
    sic, sic_desc = (meta.sic, meta.sic_description) if meta is not None else (None, None)
    kind = classify_company_kind(sic)

    snapshot = build_fundamental_snapshot(
        inp.bundle, as_of=cutoff, max_age_days=inp.max_age_days, split_adjusted=True
    )
    ttm = select_fundamental_periods(
        inp.bundle, period_type=FundamentalPeriodType.TTM, as_of=cutoff, split_adjusted=True
    )
    annual = select_fundamental_periods(
        inp.bundle, period_type=FundamentalPeriodType.ANNUAL, as_of=cutoff, split_adjusted=True
    )
    quarterly = select_fundamental_periods(
        inp.bundle, period_type=FundamentalPeriodType.QUARTERLY, as_of=cutoff, split_adjusted=True
    )
    latest = snapshot.period if snapshot is not None else (ttm[-1] if ttm else None)
    daily = _filter_daily_closes(inp.daily_closes, cutoff.date())
    latest_price = daily[-1].close if daily else None
    price_date = daily[-1].day if daily else None
    anchor_date = price_date if price_date is not None else cutoff.date()
    missing_sources = _initial_missing_sources(inp, latest, daily)

    display_periods, is_rolling = _select_display_columns(annual, ttm)
    weekly_points, median_pe_10y, median_pe_years = _build_weekly_series(_weekly_closes(daily), ttm)
    chart_start = (
        _years_back_date(display_periods[0].fiscal_period_end, 1) + timedelta(days=1)
        if display_periods
        else (daily[0].day if daily else cutoff.date())
    )
    marked_falls, open_fall, more_omitted = _find_chart_drawdowns(daily, chart_start)
    yearly_table, rev_growth_by_end = _build_yearly_table(
        (display_periods, annual, ttm), (weekly_points, daily), is_rolling=is_rolling, kind=kind
    )
    headline, quarterly_band, y1, y5 = _build_headline_and_quarters(
        (inp.company_name, cutoff.date()),
        display_periods,
        rev_growth_by_end,
        _build_quarter_comparisons(quarterly),
        (daily, weekly_points, open_fall, is_rolling),
    )
    price_bridge = _build_price_bridge(
        display_periods, annual, weekly_points, latest_price=latest_price, kind=kind
    )
    comparison_label = (
        f"{_fmt_num(median_pe_10y)} times earnings, the middle of {_word(median_pe_years)} years, "
        f"{COMPARISON_LINE_DISCLAIMER}"
        if median_pe_10y is not None
        else None
    )
    price_chart = PriceChartModel(
        weekly_points=tuple(pt for pt in weekly_points if pt.day >= chart_start),
        median_pe_10y=median_pe_10y,
        median_pe_years=median_pe_years,
        comparison_line_label=comparison_label,
        marked_falls=marked_falls,
        open_fall=open_fall,
        more_falls_omitted=more_omitted,
        price_change_1y=y1,
        price_change_5y=y5,
    )

    peers = _build_peers_rollup(
        inp, latest, latest_price, rev_growth_by_end, (cutoff, anchor_date, kind)
    )
    valid_covers = tuple(c for c in inp.shares_on_cover if c.filing_date <= cutoff.date())
    if not valid_covers and inp.bundle.cover_shares:
        valid_covers = tuple(
            ShareCountObservation(
                shares=obs.shares,
                period_end=obs.as_of_date,
                filing_date=obs.filing_date,
                source="SEC filings",
                split_adjusted=False,
            )
            for obs in inp.bundle.cover_shares
            if obs.accepted_at <= cutoff
        )
    owners, owner_missing = _build_ownership(
        inp.ownership, valid_covers, inp.bundle.splits, cutoff, anchor_date
    )
    missing_sources.extend(owner_missing)
    drawdown_history = _build_drawdown_history(daily, inp.price_source if daily else None)

    if latest is None:
        areas = _empty_seven_areas(kind, owners, drawdown_history)
    else:
        src = _filing_source(latest)
        val_src = (
            f"{src}; {inp.price_source} to {_fmt_day(price_date)}" if daily and price_date else src
        )
        prior_1y = (
            _match_prior_period(ttm[:-1], latest.fiscal_period_end, years=1)
            if len(ttm) >= 2
            else None
        )
        prior_5y = (
            _match_prior_period(ttm[:-1], latest.fiscal_period_end, years=5)
            if len(ttm) >= 2
            else None
        )
        if prior_5y is None and len(annual) >= 2:
            prior_5y = _match_prior_period(annual, latest.fiscal_period_end, years=5)
        field_period_ends = snapshot.field_period_ends if snapshot is not None else None
        area_ctx = _AreaBuildContext(
            kind,
            latest,
            compute_period_metrics(latest, field_period_ends=field_period_ends),
            ttm,
            annual,
            weekly_points,
            latest_price,
            price_date,
            inp.price_source if daily else None,
            peers,
            inp.dividend_payer_yields,
            owners,
            drawdown_history,
            prior_1y,
            prior_5y,
            src,
            val_src,
            field_period_ends=field_period_ends,
        )
        areas = _build_seven_areas(area_ctx)

    market_cap, market_cap_basis = _compute_market_cap(
        (latest_price, anchor_date),
        valid_covers,
        latest,
        inp.bundle.splits,
        cutoff,
    )
    div_yield = (
        _ratio(_positive(latest.dividends_per_share), latest_price)
        if latest is not None and latest.split_basis_verified
        else None
    )
    notes, sources = _build_methodology_and_sources(
        inp, kind, latest, owners, (cutoff, price_date, market_cap_basis)
    )
    status = _analysis_status(latest, daily, areas, missing_sources)
    return CompanyAnalysisReport(
        ticker=inp.ticker,
        company_name=inp.company_name,
        company_kind=kind,
        sic=sic,
        sic_description=sic_desc,
        as_of=cutoff,
        status=status,
        price=latest_price,
        price_date=price_date,
        price_source=inp.price_source if daily else None,
        trailing_period_end=latest.fiscal_period_end if latest is not None else None,
        latest_filing_date=latest.filing_date if latest is not None else None,
        latest_form=latest.form if latest is not None else None,
        fiscal_year_end_month=yearly_table.fiscal_year_end_month,
        market_cap=market_cap,
        market_cap_share_basis=market_cap_basis,
        dividend_yield=div_yield,
        headline=headline,
        price_chart=price_chart,
        price_bridge=price_bridge,
        yearly_table=yearly_table,
        quarterly_band=quarterly_band,
        peers=peers.rows,
        owners=owners,
        drawdown_history=drawdown_history,
        areas=areas,
        methodology_notes=notes,
        sources=sources,
        missing_sources=tuple(missing_sources),
    )
