"""SEC EDGAR XBRL company fundamental statement extraction (annual, quarterly, TTM).

Extracts all 17 standard fundamental analysis fields directly from SEC ``companyfacts``
and ``submissions`` documents:

- Flow (USD): revenue, operating profit, net profit, interest cost, operating cash flow,
  capital spending.
- Flow (USD/shares, split-sensitive): diluted EPS, dividends per share.
- Duration (shares, split-sensitive): diluted share count.
- Balance sheet (instant USD): current assets, total assets, current liabilities, total
  liabilities, short-term debt, long-term debt, cash and short-term investments, equity.

Every emitted :class:`SecFundamentalPeriod` carries both ``fiscal_period_end`` (so fiscal
years ending in any month are labelled accurately) and ``filing_date`` / UTC ``accepted_at``
(strict point-in-time availability). Values that are absent or cannot be verified stay
``None``; ``dividends_per_share`` is ``0.0`` only when a full-year or TTM cash-flow statement
is present and no non-zero dividend fact appears in the window.
"""

from __future__ import annotations

import functools
import logging
import math
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from enum import StrEnum
from statistics import median

from rivus.adapters.sec.submission_filings import CikSubmissionsSweep, SubmissionsPageClient
from rivus.adapters.sec.symbol_ledger import FilerWindow
from rivus.adapters.sec.types import SecCompanyFacts, SecFactEntry, SecTrailingTotal
from rivus.adapters.sec.xbrl_client import SecXbrlClient
from rivus.adapters.sec.xbrl_equity import (
    EQUITY_PARENT_TAG as _EQUITY_PARENT_TAG,
)
from rivus.adapters.sec.xbrl_equity import (
    EQUITY_TOTAL_TAG as _EQUITY_TOTAL_TAG,
)
from rivus.adapters.sec.xbrl_equity import (
    TEMPORARY_EQUITY_TAGS as _TEMPORARY_EQUITY_TAGS,
)
from rivus.adapters.sec.xbrl_equity import (
    derived_parent_equity_by_filing,
)
from rivus.adapters.sec.xbrl_equity import (
    has_noncontrolling_interest as _has_noncontrolling_interest,
)
from rivus.adapters.sec.xbrl_filing_cal import (
    FilingEnrichmentRequest,
    enrich_fundamental_raw_facts,
)
from rivus.adapters.sec.xbrl_filing_facts import (
    FilingTagSpec,
    OmittedFilingRequest,
    fetch_omitted_filing_facts,
)
from rivus.adapters.sec.xbrl_filing_shares import (
    CachedFilingDocumentsClient,
    SecFilingDocumentsClient,
)
from rivus.adapters.sec.xbrl_job import (
    _ACCEPTED_FORMS,
    _CALENDAR_DRIFT_DAYS,
    _CFO_TAGS,
    _COVER_SHARES_TAG,
    _EMPTY_ACCEPTANCE,
    _EQUITY_TAGS,
    _EXCISE_ROUNDING,
    _EXCISE_TAG,
    _MIN_QUARTER_SPAN_DAYS,
    _NET_INCOME_TAGS,
    _PERIOD_END_TAGS,
    _SHARES_TAGS,
    _TAX_INCLUSIVE_REVENUE_TAG,
    _WEEK_53_DRIFT_DAYS,
    _YEAR_SPAN_DAYS,
    XBRL_HISTORY_START,
    _days_between,
    _differs,
    _entry_accepted_at,
    _filing_key,
    _filings_disagree,
    _first_filed_spans,
    _latest_filed_near_before,
    _merge_facts,
    _merge_raw_facts,
    _own_period,
    _plausible_share_count,
    _resolve_acceptance_times,
    _same_filing,
    _shown_equal,
    _span_days,
    resolve_filers,
    select_fact_entry,
)
from rivus.adapters.sec.xbrl_job import (
    _prior_benchmark_value as _job_prior_benchmark_value,
)
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fields.ingestion.constant import SOURCE_ISOLATED_ERRORS
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.sec.fundamentals_store import (
    SecFundamentalsStore,
    canonical_sec_instrument_id,
)
from rivus.core.market_data.fields.ingestion.sec.types import (
    FUNDAMENTAL_FIELD_MAX_AGE_DAYS,
    FundamentalPeriodType,
    SecCompanyMetadata,
    SecCoverShareObservation,
    SecFundamentalPeriod,
    SecSplitEvent,
)

logger = logging.getLogger(__name__)

# Keys a 10-K's off-calendar flows (its restated quarters) apart from the filings' own periods.
_RESTATED_SUFFIX = "@10-K-quarters"

# Consolidated revenue tags (includes utility RegulatedAndUnregulatedOperatingRevenue).
_REVENUE_TAGS: tuple[str, ...] = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    _TAX_INCLUSIVE_REVENUE_TAG,
    "SalesRevenueNet",
    "RevenuesNetOfInterestExpense",
    "RegulatedAndUnregulatedOperatingRevenue",
)


class FundamentalBuildStatus(StrEnum):
    """Per-company outcome of :func:`build_company_fundamentals`."""

    BUILT = "built"
    BLOCKED = "cannot_build"
    FAILED = "failed"


@dataclass(frozen=True)
class FundamentalBuildResult:
    """Build disposition for one instrument in :func:`build_company_fundamentals`."""

    instrument_id: str
    status: FundamentalBuildStatus
    error_type: str | None = None


def _with_quarters(facts: dict[str, list[SecFactEntry]], tag: str) -> list[SecFactEntry]:
    return facts.get(tag, []) + facts.get(f"{tag}{_RESTATED_SUFFIX}", [])


def _without_gross_sales(
    facts: dict[str, list[SecFactEntry]],
) -> dict[str, list[SecFactEntry]]:
    """Drop each revenue figure that its own filing shows to include excise tax."""
    reported: dict[tuple[str, str, str], set[float]] = {}
    for tag in _REVENUE_TAGS:
        for e in facts.get(tag, []):
            reported.setdefault((_filing_key(e), e["start"], e["end"]), set()).add(e["val"])
    gross: set[tuple[str, str, str, float]] = set()
    for tax in facts.get(_EXCISE_TAG, []):
        key = (_filing_key(tax), tax["start"], tax["end"])
        for total in reported.get(key, ()):
            slack = _EXCISE_ROUNDING * total
            if tax["val"] > slack and any(
                abs(total - tax["val"] - net) <= slack for net in reported[key]
            ):
                gross.add((*key, total))
    return {
        **facts,
        **{
            tag: [
                e
                for e in facts.get(tag, [])
                if (_filing_key(e), e["start"], e["end"], e["val"]) not in gross
            ]
            for tag in _REVENUE_TAGS
        },
    }


def _revenue_flows_only(facts: dict[str, list[SecFactEntry]]) -> dict[str, list[SecFactEntry]]:
    """Drop revenue and excise-tax entries filed with no ``start``."""
    flows = {**facts}
    for tag in (*_REVENUE_TAGS, _EXCISE_TAG):
        entries = facts.get(tag, [])
        flows[tag] = [e for e in entries if "start" in e]
        if dropped := [e["filed"] for e in entries if "start" not in e]:
            logger.warning(
                "sec_xbrl_flow_fact_without_start_dropped",
                extra={"tag": tag, "count": len(dropped), "filed": sorted(dropped)},
            )
    return flows


def _consolidated(facts: dict[str, list[SecFactEntry]]) -> dict[str, list[SecFactEntry]]:
    """Net revenue only, and per filing and span its largest value."""
    net = _without_gross_sales(facts)
    for tag in _REVENUE_TAGS:
        totals: dict[tuple[str, str, str], float] = {}
        for e in net.get(tag, []):
            span_key = (_filing_key(e), e["start"], e["end"])
            totals[span_key] = max(totals.get(span_key, e["val"]), e["val"])
        net[tag] = [
            e
            for e in net.get(tag, [])
            if e["val"] == totals[(_filing_key(e), e["start"], e["end"])]
        ]
    return net


def _year_before(span: SecFactEntry) -> SecFactEntry:
    back = timedelta(days=365)
    return {
        **span,
        "start": (date.fromisoformat(span["start"]) - back).isoformat(),
        "end": (date.fromisoformat(span["end"]) - back).isoformat(),
    }


def _moved_with_restated_year(
    facts: dict[str, list[SecFactEntry]],
    tag_pair: tuple[str, str],
    year_and_prior: tuple[SecFactEntry, SecFactEntry],
    total: float,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> bool:
    """Whether ``prior`` is the old comparative restated as the 10-K restated the year before."""
    tag, year_tag = tag_pair
    year, prior = year_and_prior
    tag_entries, year_entries = (_with_quarters(facts, name) for name in tag_pair)
    if any(
        _same_filing(entry, year)
        and "start" in entry
        and _span_days(entry) >= _MIN_QUARTER_SPAN_DAYS
        and _span_days(entry) not in _YEAR_SPAN_DAYS
        and entry["end"] > year["start"]
        for entry in (*tag_entries, *year_entries)
    ):
        return False
    latest = functools.partial(_latest_filed_near_before, acceptance_by_accn=acceptance_by_accn)
    last_year = _year_before(year)
    was = latest(year_entries, last_year, max_ref=year, strictly_before_ref=year)
    now = latest(year_entries, last_year, max_ref=year, strictly_before_ref=prior)
    old = latest(tag_entries, prior, max_ref=year, strictly_before_ref=year)
    if was is None or now is None or old is None or not _same_filing(now, year):
        return False
    shown = latest(tag_entries, _year_before(old), max_ref=old, strictly_before_ref=prior)
    if shown is None or not _same_filing(shown, old):
        return False
    first = _first_filed_spans(tag_entries, acceptance_by_accn)[(shown["start"], shown["end"])]
    old_value, was_value, now_value = (float(e["val"]) for e in (old, was, now))
    return (
        min(old_value, was_value, now_value) > 0
        and not _differs(float(shown["val"]), float(first["val"]), total)
        and _differs(was_value, now_value, total)
        and not _differs(old_value * now_value / was_value, float(prior["val"]), total)
    )


def _prior_benchmark_value(
    facts: dict[str, list[SecFactEntry]],
    tag_pair: tuple[str, str],
    tags: tuple[str, ...],
    year_and_prior: tuple[SecFactEntry, SecFactEntry],
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> float | None:
    """Prior-YTD benchmark as of ``year``'s filing (strictly before ``prior``'s filing)."""
    merged = {name: _with_quarters(facts, name) for name in (*tags, *tag_pair)}
    return _job_prior_benchmark_value(merged, tag_pair, tags, year_and_prior, acceptance_by_accn)


def _ttm_outcome_for_tag(
    facts: dict[str, list[SecFactEntry]],
    tag: str,
    tags: tuple[str, ...],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> tuple[SecTrailingTotal | None, list[tuple[str, datetime]]]:
    """Earliest-buildable trailing total for ``tag``, plus any restated-year refusals."""
    spans = {name: _first_filed_spans(facts.get(name, []), acceptance_by_accn) for name in tags}
    built: list[SecTrailingTotal] = []
    refused: list[tuple[str, datetime]] = []
    for current in (e for e in spans[tag].values() if e["end"] == period_end):
        current_acc = _entry_accepted_at(current, acceptance_by_accn)
        if _span_days(current) in _YEAR_SPAN_DAYS:
            built.append(SecTrailingTotal(float(current["val"]), current["filed"], current_acc))
            continue
        years = (
            (name, year)
            for name in (tag, *(other for other in tags if other != tag))
            for year in spans[name].values()
            if _span_days(year) in _YEAR_SPAN_DAYS
            and 0 < _days_between(year["end"], current["start"]) <= _CALENDAR_DRIFT_DAYS
        )
        for name, year in years:
            total = float(year["val"])
            year_acc = _entry_accepted_at(year, acceptance_by_accn)
            effective_filed = max(current["filed"], year["filed"])
            effective_acc = max(current_acc, year_acc)
            filing_keys = {_filing_key(current), _filing_key(year)}
            if name != tag and _filings_disagree(facts, (tag, name), filing_keys, total):
                continue
            if (
                name != tag
                and tag in _REVENUE_TAGS
                and not _shown_equal(spans[tag], spans[name], effective_acc, acceptance_by_accn)
            ):
                continue
            for prior in facts.get(tag, []):
                if not (
                    _same_filing(prior, current)
                    and "start" in prior
                    and abs(_days_between(year["start"], prior["start"])) <= _CALENDAR_DRIFT_DAYS
                    and abs(_span_days(prior) - _span_days(current)) <= _WEEK_53_DRIFT_DAYS
                ):
                    continue
                benchmark = _prior_benchmark_value(
                    facts, (tag, name), tags, (year, prior), acceptance_by_accn
                )
                if (
                    benchmark is not None
                    and _differs(benchmark, float(prior["val"]), total)
                    and not (
                        tag in _REVENUE_TAGS
                        and _moved_with_restated_year(
                            facts, (tag, name), (year, prior), total, acceptance_by_accn
                        )
                    )
                ):
                    logger.info(
                        "sec_xbrl_restated_year_refused",
                        extra={"tag": tag, "period_end": period_end, "filed": current["filed"]},
                    )
                    refused.append((effective_filed, effective_acc))
                    continue
                value = float(current["val"]) + total - float(prior["val"])
                built.append(SecTrailingTotal(value, effective_filed, effective_acc))
    return min(built, key=lambda total: total.accepted_at, default=None), refused


def _ttm_outcome_for_period(
    facts: dict[str, list[SecFactEntry]],
    tags: tuple[str, ...],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> tuple[SecTrailingTotal | None, list[tuple[str, datetime]]]:
    """Earliest-buildable trailing total across ``tags``, plus restated-year refusals."""
    outcomes = [
        _ttm_outcome_for_tag(facts, tag, tags, period_end, acceptance_by_accn) for tag in tags
    ]
    refused = [item for _, tag_refused in outcomes for item in tag_refused]
    best = min(
        (total for total, _ in outcomes if total is not None),
        key=lambda total: total.accepted_at,
        default=None,
    )
    return best, refused


def _revenue_ttm_outcome_for_period(
    facts: dict[str, list[SecFactEntry]],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> tuple[SecTrailingTotal | None, list[tuple[str, datetime]]]:
    """Earliest-buildable revenue TTM plus refusals; ties prefer net tags and largest total."""
    outcomes = [
        (tag, *_ttm_outcome_for_tag(facts, tag, _REVENUE_TAGS, period_end, acceptance_by_accn))
        for tag in _REVENUE_TAGS
    ]
    refused = [item for _, _, tag_refused in outcomes for item in tag_refused]
    candidates = [(tag, total) for tag, total, _ in outcomes if total is not None]
    if not candidates:
        return None, refused
    _, best = min(
        candidates,
        key=lambda item: (
            item[1].accepted_at,
            item[0] == _TAX_INCLUSIVE_REVENUE_TAG,
            -item[1].value,
        ),
    )
    return best, refused


def company_metadata_from_submissions(
    submissions_client: SubmissionsPageClient | None,
    ciks: tuple[int, ...],
    sweeps: Mapping[int, CikSubmissionsSweep] | None = None,
) -> SecCompanyMetadata | None:
    if submissions_client is None and not sweeps:
        return None
    for cik in reversed(ciks):
        sweep = None if sweeps is None else sweeps.get(cik)
        if sweep is not None:
            doc = sweep.submissions()
        elif submissions_client is not None:
            doc = submissions_client.fetch_submissions(cik)
        else:
            continue
        raw_sic = doc.get("sic")
        raw_desc = doc.get("sicDescription")
        sic = str(raw_sic).strip() if isinstance(raw_sic, str) and raw_sic.strip() else None
        desc = str(raw_desc).strip() if isinstance(raw_desc, str) and raw_desc.strip() else None
        if sic is not None or desc is not None:
            return SecCompanyMetadata(sic=sic, sic_description=desc)
    return None


# Single-quarter duration span (supports 12-to-17-week fiscal quarters, incl. 53-week Q4).
_QUARTER_SPAN_DAYS = range(65, 125)
# Upper bound for a 9-month YTD span used to derive standalone Q4 from 10-K minus Q3 YTD.
_YTD_NINE_MONTH_SPAN_DAYS = range(245, 295)

# Ordered US-GAAP tag fallbacks per fundamental concept.
_GOODS_ONLY_REVENUE_TAG = "SalesRevenueGoodsNet"
_SERVICES_ONLY_REVENUE_TAG = "SalesRevenueServicesNet"
_FUNDAMENTAL_REVENUE_TAGS: tuple[str, ...] = (*_REVENUE_TAGS, _GOODS_ONLY_REVENUE_TAG)
_OPERATING_PROFIT_TAGS: tuple[str, ...] = ("OperatingIncomeLoss",)
_BASIC_EPS_TAG = "EarningsPerShareBasic"
_BASIC_AND_DILUTED_EPS_TAG = "EarningsPerShareBasicAndDiluted"
_DILUTED_EPS_ONLY_TAG = "EarningsPerShareDiluted"
_DILUTED_EPS_TAGS: tuple[str, ...] = (
    _DILUTED_EPS_ONLY_TAG,
    _BASIC_AND_DILUTED_EPS_TAG,
)
_DILUTED_SHARES_TAGS: tuple[str, ...] = (
    "WeightedAverageNumberOfDilutedSharesOutstanding",
    "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
)
_BASIC_SHARES_FALLBACK_TAGS: tuple[str, ...] = ("WeightedAverageNumberOfSharesOutstandingBasic",)
_INTEREST_COST_TAGS: tuple[str, ...] = (
    "InterestExpense",
    "InterestExpenseNonoperating",
    "InterestAndDebtExpense",
    "InterestExpenseDebt",
    "InterestExpenseOperating",
)
_CAPEX_TAGS: tuple[str, ...] = (
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "PaymentsToAcquireProductiveAssets",
    "PaymentsToAcquireMachineryAndEquipment",
    "PaymentsToAcquireOtherPropertyPlantAndEquipment",
)
_DIVIDENDS_PS_TAGS: tuple[str, ...] = (
    "CommonStockDividendsPerShareDeclared",
    "CommonStockDividendsPerShareCashPaid",
)
# Strictly common-stock cash dividend USD totals (safe to divide by common diluted shares).
_COMMON_DIVIDENDS_USD_TAGS: tuple[str, ...] = (
    "PaymentsOfDividendsCommonStock",
    "DividendsCommonStockCash",
    "DividendsCommonStock",
)
# Total cash dividends USD (usable only when no preferred or minority dividend tag is positive).
_TOTAL_DIVIDENDS_USD_TAGS: tuple[str, ...] = (
    "PaymentsOfDividends",
    "DividendsCash",
    "Dividends",
)
_NON_COMMON_DIVIDENDS_USD_TAGS: tuple[str, ...] = (
    "DividendsPreferredStock",
    "DividendsPreferredStockCash",
    "PaymentsOfDividendsPreferredStockAndPreferenceStock",
    "PreferredStockDividendsAndOtherAdjustments",
    "PreferredStockDividendsIncomeStatementImpact",
    "PaymentsOfDividendsMinorityInterest",
)
_ALL_DIVIDENDS_USD_TAGS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (*_COMMON_DIVIDENDS_USD_TAGS, *_TOTAL_DIVIDENDS_USD_TAGS, *_NON_COMMON_DIVIDENDS_USD_TAGS)
    )
)
_DIVIDEND_INSTANT_MARKER_KEY = "__dividend_instant_nonzero__"

# Instant (balance-sheet) tags.
_CURRENT_ASSETS_TAGS: tuple[str, ...] = ("AssetsCurrent",)
_TOTAL_ASSETS_TAGS: tuple[str, ...] = ("Assets",)
_CURRENT_LIABILITIES_TAGS: tuple[str, ...] = ("LiabilitiesCurrent",)
_TOTAL_LIABILITIES_DIRECT_TAGS: tuple[str, ...] = ("Liabilities",)
_NONCURRENT_LIABILITIES_TAGS: tuple[str, ...] = ("LiabilitiesNoncurrent",)
_LIAB_AND_EQUITY_TAGS: tuple[str, ...] = ("LiabilitiesAndStockholdersEquity",)

# Debt tags: structured to avoid double-counting current maturities of long-term debt.
_SHORT_TERM_BORROWINGS_TAG = "ShortTermBorrowings"
_NOTES_AND_LOANS_PAYABLE_TAG = "NotesAndLoansPayable"
_SHORT_TERM_BORROWING_PART_TAGS: tuple[str, ...] = (
    "CommercialPaper",
    "OtherShortTermBorrowings",
)
_CURRENT_LT_DEBT_TAGS: tuple[str, ...] = (
    "LongTermDebtCurrent",
    "LongTermDebtAndCapitalLeaseObligationsCurrent",
    "NotesPayableCurrent",
)
_DEBT_CURRENT_TOTAL_TAG = "DebtCurrent"
_LT_DEBT_MATURITIES_12M_TAG = "LongTermDebtMaturitiesRepaymentsOfPrincipalInNextTwelveMonths"
_LONG_TERM_DEBT_NONCURRENT_TAGS: tuple[str, ...] = (
    "LongTermDebtNoncurrent",
    "LongTermDebtAndCapitalLeaseObligations",
    "LongTermDebtAndFinanceLeasesNoncurrent",
    "LongTermNotesPayable",
    "LongTermNotesAndLoans",
    "ConvertibleDebtNoncurrent",
)
_LONG_TERM_DEBT_TOTAL_TAGS: tuple[str, ...] = (
    "LongTermDebt",
    "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
)

# Cash & short-term investments tags.
_CASH_AND_ST_COMBINED_TAGS: tuple[str, ...] = ("CashCashEquivalentsAndShortTermInvestments",)
_CASH_ONLY_TAGS: tuple[str, ...] = (
    "CashAndCashEquivalentsAtCarryingValue",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
)
_ST_INVESTMENTS_TAGS: tuple[str, ...] = (
    "ShortTermInvestments",
    "MarketableSecuritiesCurrent",
    "DebtSecuritiesCurrent",
    "AvailableForSaleSecuritiesCurrent",
    "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
    "OtherShortTermInvestments",
)

# Anchor tags used to identify each filing's own fiscal period end (never footnote schedules).
_FILING_ANCHOR_TAGS: frozenset[str] = frozenset(
    {
        *_PERIOD_END_TAGS,
        *_OPERATING_PROFIT_TAGS,
        *_FUNDAMENTAL_REVENUE_TAGS,
        *_CFO_TAGS,
        *_TOTAL_ASSETS_TAGS,
        *_EQUITY_TAGS,
    }
)
# Exclude instant equity tags from period discovery so opening-balance-sheet equity instants
# (e.g. Jan 1 ASC 326/LDTI transitions or 3-year statement-of-equity starts) never emit periods.
_PERIOD_DISCOVERY_TAGS: frozenset[str] = _FILING_ANCHOR_TAGS - frozenset(_EQUITY_TAGS)

_FLOW_USD_TAGS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *_PERIOD_END_TAGS,
            *_FUNDAMENTAL_REVENUE_TAGS,
            _SERVICES_ONLY_REVENUE_TAG,
            *_OPERATING_PROFIT_TAGS,
            *_INTEREST_COST_TAGS,
            *_CFO_TAGS,
            *_CAPEX_TAGS,
            *_ALL_DIVIDENDS_USD_TAGS,
            _EXCISE_TAG,
        )
    )
)

_FLOW_PER_SHARE_TAGS: tuple[str, ...] = tuple(
    dict.fromkeys((*_DILUTED_EPS_TAGS, _BASIC_EPS_TAG, *_DIVIDENDS_PS_TAGS))
)

_DURATION_SHARE_TAGS: tuple[str, ...] = tuple(dict.fromkeys((*_DILUTED_SHARES_TAGS, *_SHARES_TAGS)))

_INSTANT_USD_TAGS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *_CURRENT_ASSETS_TAGS,
            *_TOTAL_ASSETS_TAGS,
            *_CURRENT_LIABILITIES_TAGS,
            *_TOTAL_LIABILITIES_DIRECT_TAGS,
            *_NONCURRENT_LIABILITIES_TAGS,
            *_LIAB_AND_EQUITY_TAGS,
            *_EQUITY_TAGS,
            *_TEMPORARY_EQUITY_TAGS,
            _SHORT_TERM_BORROWINGS_TAG,
            _NOTES_AND_LOANS_PAYABLE_TAG,
            *_SHORT_TERM_BORROWING_PART_TAGS,
            *_CURRENT_LT_DEBT_TAGS,
            _DEBT_CURRENT_TOTAL_TAG,
            _LT_DEBT_MATURITIES_12M_TAG,
            *_LONG_TERM_DEBT_NONCURRENT_TAGS,
            *_LONG_TERM_DEBT_TOTAL_TAGS,
            *_CASH_AND_ST_COMBINED_TAGS,
            *_CASH_ONLY_TAGS,
            *_ST_INVESTMENTS_TAGS,
            "MinorityInterest",
        )
    )
)

_FUNDAMENTAL_INSTANT_TAGS: frozenset[str] = frozenset(_INSTANT_USD_TAGS)

_FUNDAMENTAL_TAG_UNIT_KEY: dict[str, str] = {
    **{tag: "USD" for tag in _FLOW_USD_TAGS},
    **{tag: "USD" for tag in _INSTANT_USD_TAGS},
    **{tag: "USD/shares" for tag in _FLOW_PER_SHARE_TAGS},
    **{tag: "shares" for tag in _DURATION_SHARE_TAGS},
}

FUNDAMENTAL_FILING_TAG_SPEC = FilingTagSpec(
    tag_unit_key={
        tag: unit for tag, unit in _FUNDAMENTAL_TAG_UNIT_KEY.items() if unit in ("USD", "shares")
    },
    instant_tags=_FUNDAMENTAL_INSTANT_TAGS,
    cover_shares_tag=_COVER_SHARES_TAG,
)

# Split detection bounds.
_SPLIT_RATIO_LOW = 0.80
_SPLIT_RATIO_HIGH = 1.25
_SPLIT_RATIO_MIN_PLAUSIBLE = 0.01
_SPLIT_RATIO_MAX_PLAUSIBLE = 100.0
_SPLIT_SNAP_TOLERANCE = 0.01
# Canonical coprime (new_shares, old_shares) forward split ratios (inverted for reverse splits).
# Explicit entries avoid overlapping 1% snap windows at large ratios (above 50:1).
_SIMPLE_SPLIT_FRACTIONS: tuple[tuple[int, int], ...] = (
    (5, 4),
    (4, 3),
    (3, 2),
    (2, 1),
    (5, 2),
    (3, 1),
    (4, 1),
    (5, 1),
    (6, 1),
    (7, 1),
    (8, 1),
    (9, 1),
    (10, 1),
    (12, 1),
    (15, 1),
    (20, 1),
    (25, 1),
    (30, 1),
    (40, 1),
    (50, 1),
    (60, 1),
    (75, 1),
    (100, 1),
)
_SPLIT_EPS_CONFIRM_TOLERANCE = 0.15
_SPLIT_EPS_MIN_ABS = 0.05
_SPLIT_EPS_POST_MIN_ABS = 0.01
_SPLIT_NET_INCOME_STABILITY_TOLERANCE = 0.02
_PER_SHARE_ROUNDING_FLOOR = 0.02
_UNVERIFIED_SHARE_JUMP_HIGH = 2.5
_UNVERIFIED_SHARE_JUMP_LOW = 0.4
_IMPLIED_SHARES_MIN_EPS = 0.10
# Multi-period dividend entries smaller than 85% of the sum of >=2 standalone quarters
# inside the same span are per-quarter rates tagged on cumulative contexts (e.g. Visa).
_DIVIDEND_RATE_CORRUPTION_RATIO = 0.85
_DIVIDEND_RATE_SINGLE_QUARTER_MAX_RATIO = 1.35
_DIVIDEND_RATE_QUARTER_SPREAD_MAX = 1.5
_DIVIDEND_MIN_QUARTERS_FOR_RATE_CHECK = 2
_DIVIDEND_ANNUAL_WINDOW_DAYS = 380
_DIVIDEND_QUARTER_WINDOW_DAYS = 105
_LOSS_YEAR_SHARES_DIVERGENCE_TOL = 0.10
_QUARTERS_IN_YEAR = 4
# Short-term debt sum tolerance when deciding whether DebtCurrent covers the components.
_DEBT_CURRENT_COVERAGE_TOLERANCE = 0.98
# Prior short-term investments below 5% of current cash are immaterial when discontinued.
_UNREADABLE_INVESTMENTS_MIN_CASH_RATIO = 0.05
# Basic shares stand in for diluted shares only when basic/diluted EPS match (1c and 1%),
# with positive EPS >= $0.50 (so 2-decimal rounding cannot mask >1% dilution) or a loss.
_BASIC_DILUTED_EPS_ABS_TOL = 0.01 + 1e-9
_BASIC_DILUTED_EPS_REL_TOL = 0.01
_BASIC_DILUTED_EPS_MIN_POSITIVE = 0.50
_ZERO_DILUTION_NI_RECONCILE_TOL = 0.02
_ZERO_DILUTION_MIN_ABS_EPS = 0.10
_ZERO_DILUTION_MAX_SHARE_EXPANSION = 1.01


@dataclass(frozen=True)
class _SplitEdge:
    pre_acc: datetime
    post_acc: datetime
    post_filed: date
    ratio: float


@dataclass(frozen=True)
class _StampedValue:
    value: float
    filed: str
    accepted_at: datetime


@dataclass(frozen=True)
class _ExtractionContext:
    """Shared read-only inputs for extracting one company's fundamental periods."""

    facts: dict[str, list[SecFactEntry]]
    instrument_id: str
    acceptance_by_accn: Mapping[str, datetime]
    splits: tuple[SecSplitEvent, ...] = ()
    dividend_presence_facts: Mapping[str, list[SecFactEntry]] | None = None


@dataclass(frozen=True)
class _PeriodMeta:
    instrument_id: str
    period_type: FundamentalPeriodType
    form: str
    period_end: str


@dataclass(frozen=True)
class _SpanFilter:
    span_range: range | None = None
    required_form: str | None = None


_DEFAULT_SPAN_FILTER = _SpanFilter()


@dataclass(frozen=True)
class FundamentalHolderFacts:
    """One symbol-ledger holder's filtered fundamental facts, acceptance map, and metadata."""

    window: FilerWindow
    facts: dict[str, list[SecFactEntry]] | None
    acceptance_by_accn: Mapping[str, datetime]
    company_metadata: SecCompanyMetadata | None = None


def _extract_nonzero_instant_dividends(
    us_gaap: Mapping[str, object],
) -> list[SecFactEntry]:
    instant_divs: list[SecFactEntry] = []
    for tag, unit_key in (
        *((t, "USD/shares") for t in _DIVIDENDS_PS_TAGS),
        *((t, "USD") for t in _ALL_DIVIDENDS_USD_TAGS),
    ):
        node = us_gaap.get(tag)
        if not isinstance(node, Mapping):
            continue
        units = node.get("units")
        if not isinstance(units, Mapping):
            continue
        for entry in units.get(unit_key, ()):
            if entry.get("form") not in _ACCEPTED_FORMS or "start" in entry:
                continue
            val = entry.get("val")
            if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                continue
            if float(val) != 0.0 and entry["end"] <= entry["filed"]:
                instant_divs.append(entry)
    return instant_divs


def extract_raw_fundamental_facts(companyfacts: SecCompanyFacts) -> dict[str, list[SecFactEntry]]:
    """Extract raw 10-Q/10-K us-gaap fundamental entries and dei cover shares."""
    us_gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    facts: dict[str, list[SecFactEntry]] = {}
    for tag, unit_key in _FUNDAMENTAL_TAG_UNIT_KEY.items():
        entries = us_gaap.get(tag, {}).get("units", {}).get(unit_key, [])
        cleaned: list[SecFactEntry] = []
        for entry in entries:
            if entry.get("form") not in _ACCEPTED_FORMS:
                continue
            val = entry.get("val")
            if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                continue
            if entry["end"] > entry["filed"]:
                continue
            if tag in _FUNDAMENTAL_INSTANT_TAGS:
                if "start" in entry:
                    continue
            else:
                if "start" not in entry or entry["start"] >= entry["end"]:
                    continue
            cleaned.append(entry)
        facts[tag] = cleaned
    dei = companyfacts.get("facts", {}).get("dei", {})
    cover = dei.get(_COVER_SHARES_TAG, {}).get("units", {}).get("shares", [])
    facts[_COVER_SHARES_TAG] = [
        e
        for e in cover
        if e.get("form") in _ACCEPTED_FORMS
        and isinstance(e.get("val"), (int, float))
        and math.isfinite(float(e["val"]))
    ]
    # Track non-zero instant-dated dividend facts (e.g. DIS payment-date DPS) so confirm_zero
    # never mistakes an instant-only payer for a non-payer after flow filtering drops them.
    if instant_divs := _extract_nonzero_instant_dividends(us_gaap):
        facts[_DIVIDEND_INSTANT_MARKER_KEY] = instant_divs
    return facts


def _largest_net_revenue_only(
    facts: dict[str, list[SecFactEntry]],
) -> dict[str, list[SecFactEntry]]:
    """Per filing and span keep only the largest net revenue across tags.

    A different figure under another tag is a part of it (a segment, a joint venture, contract
    revenue beside lease revenue, a zero line) or gross sales, and must never stand in for it.
    """
    largest: dict[tuple[str, str, str], float] = {}
    for tag in _FUNDAMENTAL_REVENUE_TAGS:
        if tag == _TAX_INCLUSIVE_REVENUE_TAG:
            continue
        for e in facts.get(tag, []):
            key = (_filing_key(e), e["start"], e["end"])
            largest[key] = max(largest.get(key, e["val"]), e["val"])
    return facts | {
        tag: [
            e
            for e in facts.get(tag, [])
            if e["val"] == largest.get((_filing_key(e), e["start"], e["end"]), e["val"])
        ]
        for tag in _FUNDAMENTAL_REVENUE_TAGS
    }


def _is_zero_dilution_basic_eps(
    eps_val: float,
    ni: float | None,
    basic_sh: float | None,
    dil_sh: float | None,
) -> bool:
    if ni is None or basic_sh is None or ni == 0.0 or abs(eps_val) < _ZERO_DILUTION_MIN_ABS_EPS:
        return False
    if dil_sh is not None and dil_sh > basic_sh * _ZERO_DILUTION_MAX_SHARE_EXPANSION:
        return False
    implied_ni = eps_val * basic_sh
    return (ni > 0.0) == (implied_ni > 0.0) and abs(
        ni / implied_ni - 1.0
    ) <= _ZERO_DILUTION_NI_RECONCILE_TOL


def _span_positive_share_map(
    entries: list[SecFactEntry],
    *,
    take_max: bool = False,
) -> dict[tuple[str, str, str], float]:
    out: dict[tuple[str, str, str], float] = {}
    for entry in entries:
        if "start" not in entry:
            continue
        val = float(entry["val"])
        if val <= 0.0:
            continue
        key = (_filing_key(entry), entry["start"], entry["end"])
        if take_max:
            prev = out.get(key)
            if prev is None or val > prev:
                out[key] = val
        else:
            out.setdefault(key, val)
    return out


def _filings_with_observed_eps_dilution(
    facts: dict[str, list[SecFactEntry]],
) -> frozenset[str]:
    """Filings that report ``EarningsPerShareDiluted`` distinct from ``EarningsPerShareBasic``."""
    basic_by_key: dict[tuple[str, str, str], float] = {
        (_filing_key(e), e["start"], e["end"]): float(e["val"])
        for e in facts.get(_BASIC_EPS_TAG, [])
        if "start" in e
    }
    diluted_filings: set[str] = set()
    for entry in facts.get(_DILUTED_EPS_ONLY_TAG, []):
        if "start" not in entry:
            continue
        fkey = _filing_key(entry)
        basic_val = basic_by_key.get((fkey, entry["start"], entry["end"]))
        if basic_val is not None and not math.isclose(
            basic_val, float(entry["val"]), rel_tol=1e-4, abs_tol=1e-4
        ):
            diluted_filings.add(fkey)
    return frozenset(diluted_filings)


def _with_verified_zero_dilution_basic_eps(
    facts: dict[str, list[SecFactEntry]],
) -> dict[str, list[SecFactEntry]]:
    """Promote ``EarningsPerShareBasic`` to ``EarningsPerShareBasicAndDiluted`` for spans with
    no diluted EPS tag where ``NetIncomeLoss / (EPS_basic * basic_shares)`` reconciles within 2%
    and reported diluted shares (if any) do not exceed basic shares by more than 1%."""
    basic_eps_entries = facts.get(_BASIC_EPS_TAG, [])
    if not basic_eps_entries:
        return facts
    diluted_keys = {
        (_filing_key(e), e["start"], e["end"])
        for tag in _DILUTED_EPS_TAGS
        for e in facts.get(tag, [])
        if "start" in e
    }
    ni_by_key = _net_income_lookup(facts)
    basic_sh_by_key = _span_positive_share_map(
        facts.get("WeightedAverageNumberOfSharesOutstandingBasic", [])
    )
    dil_sh_by_key = _span_positive_share_map(
        facts.get("WeightedAverageNumberOfDilutedSharesOutstanding", []), take_max=True
    )
    diluted_filings = _filings_with_observed_eps_dilution(facts)

    promoted: list[SecFactEntry] = []
    for entry in basic_eps_entries:
        if "start" not in entry:
            continue
        fkey = _filing_key(entry)
        key = (fkey, entry["start"], entry["end"])
        if key in diluted_keys:
            continue
        dil_sh = dil_sh_by_key.get(key)
        if dil_sh is None and fkey in diluted_filings:
            continue
        if _is_zero_dilution_basic_eps(
            float(entry["val"]),
            ni_by_key.get(key),
            basic_sh_by_key.get(key),
            dil_sh,
        ):
            promoted.append(entry)
            diluted_keys.add(key)
    if not promoted:
        return facts
    return {
        **facts,
        _BASIC_AND_DILUTED_EPS_TAG: [*facts.get(_BASIC_AND_DILUTED_EPS_TAG, []), *promoted],
    }


def finalize_fundamental_facts(
    raw_facts: dict[str, list[SecFactEntry]],
) -> dict[str, list[SecFactEntry]]:
    """Filter statement facts to each filing's fiscal calendar and consolidated net revenue."""
    cover = raw_facts.get(_COVER_SHARES_TAG, [])
    us_gaap_only = _with_verified_zero_dilution_basic_eps(
        {tag: raw_facts.get(tag, []) for tag in _FUNDAMENTAL_TAG_UNIT_KEY}
    )
    # Drop SalesRevenueGoodsNet in filings that also report SalesRevenueServicesNet so a mixed
    # goods+services filer never substitutes a partial goods-only subtotal for total revenue.
    services_filings = {_filing_key(e) for e in us_gaap_only.get(_SERVICES_ONLY_REVENUE_TAG, [])}
    if services_filings:
        us_gaap_only[_GOODS_ONLY_REVENUE_TAG] = [
            e
            for e in us_gaap_only.get(_GOODS_ONLY_REVENUE_TAG, [])
            if _filing_key(e) not in services_filings
        ]
    flows = _revenue_flows_only(us_gaap_only)

    period_ends: dict[str, str] = {}
    for tag in _FILING_ANCHOR_TAGS:
        for entry in flows.get(tag, []):
            key = _filing_key(entry)
            period_ends[key] = max(period_ends.get(key, ""), entry["end"])
    # Fallback for filings lacking anchor tags (e.g. balance-sheet-only stub in synthetic fixtures).
    for _tag, entries in flows.items():
        for entry in entries:
            key = _filing_key(entry)
            if key not in period_ends:
                period_ends[key] = entry["end"]

    own = _consolidated(
        {tag: [e for e in es if _own_period(e, period_ends)] for tag, es in flows.items()}
    )
    quarters = _consolidated(
        {
            tag: [e for e in es if e["form"] == "10-K" and not _own_period(e, period_ends)]
            for tag, es in flows.items()
        }
    )
    finalized = _largest_net_revenue_only(own) | {
        f"{tag}{_RESTATED_SUFFIX}": es for tag, es in _largest_net_revenue_only(quarters).items()
    }
    finalized[_COVER_SHARES_TAG] = cover
    if instant_divs := raw_facts.get(_DIVIDEND_INSTANT_MARKER_KEY):
        finalized[_DIVIDEND_INSTANT_MARKER_KEY] = instant_divs
    return finalized


def filter_fundamental_facts(companyfacts: SecCompanyFacts) -> dict[str, list[SecFactEntry]]:
    """Filtered 10-Q/10-K fundamental facts ready for extraction."""
    return finalize_fundamental_facts(extract_raw_fundamental_facts(companyfacts))


def _snap_split_ratio(raw_ratio: float) -> float | None:
    """Snap a split ratio within 1% of a canonical simple split fraction, or return None."""
    if not math.isfinite(raw_ratio) or raw_ratio <= 0.0:
        return None
    is_forward = raw_ratio >= 1.0
    magnitude = raw_ratio if is_forward else 1.0 / raw_ratio
    best_fraction: tuple[int, int] | None = None
    best_error = _SPLIT_SNAP_TOLERANCE
    for numerator, denominator in _SIMPLE_SPLIT_FRACTIONS:
        target = numerator / denominator
        rel_error = abs(magnitude - target) / target
        if rel_error <= best_error:
            best_error = rel_error
            best_fraction = (numerator, denominator)
    if best_fraction is None:
        return None
    numerator, denominator = best_fraction
    return numerator / denominator if is_forward else denominator / numerator


def _eps_lookup(
    facts: dict[str, list[SecFactEntry]],
) -> dict[tuple[str, str, str], float]:
    out: dict[tuple[str, str, str], float] = {}
    for tag in _DILUTED_EPS_TAGS:
        for entry in facts.get(tag, []):
            if "start" not in entry:
                continue
            out[(_filing_key(entry), entry["start"], entry["end"])] = float(entry["val"])
    return out


def _eps_confirms_split(
    eps_by_key: Mapping[tuple[str, str, str], float],
    span_filings: tuple[str, str, str, str],
    ratio: float,
) -> bool:
    f1, f2, start, end = span_filings
    eps1 = eps_by_key.get((f1, start, end))
    eps2 = eps_by_key.get((f2, start, end))
    if eps1 is None or eps2 is None or abs(eps1) < _SPLIT_EPS_MIN_ABS or eps2 == 0.0:
        return False
    if (eps1 > 0.0) != (eps2 > 0.0):
        return False
    return abs((eps1 / eps2) / ratio - 1.0) <= _SPLIT_EPS_CONFIRM_TOLERANCE


def _net_income_lookup(
    facts: dict[str, list[SecFactEntry]],
) -> dict[tuple[str, str, str], float]:
    out: dict[tuple[str, str, str], float] = {}
    for tag in _NET_INCOME_TAGS:
        for entry in facts.get(tag, []):
            if "start" not in entry:
                continue
            key = (_filing_key(entry), entry["start"], entry["end"])
            out.setdefault(key, float(entry["val"]))
    return out


def _plausible_shares_lookup(
    facts: dict[str, list[SecFactEntry]],
    acceptance_by_accn: Mapping[str, datetime],
) -> dict[tuple[str, str, str], float]:
    out: dict[tuple[str, str, str], float] = {}
    for tag in _DURATION_SHARE_TAGS:
        for entry in facts.get(tag, []):
            if "start" not in entry or not _plausible_share_count(facts, entry, acceptance_by_accn):
                continue
            key = (_filing_key(entry), entry["start"], entry["end"])
            out.setdefault(key, float(entry["val"]))
    return out


def _collect_eps_split_edges(
    facts: dict[str, list[SecFactEntry]],
    acceptance_by_accn: Mapping[str, datetime],
) -> list[_SplitEdge]:
    """Detect comparative diluted-EPS split restatements for multi-class filers lacking share tags.

    Requires ``NetIncomeLoss`` for the exact same ``(start, end)`` span to be unchanged within 2%
    between the two filings so an earnings restatement never triggers a false split.
    """
    net_by_key = _net_income_lookup(facts)
    shares_by_key = _plausible_shares_lookup(facts, acceptance_by_accn)
    by_span: dict[tuple[str, str, str], dict[str, tuple[datetime, date, float]]] = {}
    for tag in _DILUTED_EPS_TAGS:
        for entry in facts.get(tag, []):
            if "start" not in entry:
                continue
            acc = _entry_accepted_at(entry, acceptance_by_accn)
            by_span.setdefault((tag, entry["start"], entry["end"]), {})[_filing_key(entry)] = (
                acc,
                date.fromisoformat(entry["filed"]),
                float(entry["val"]),
            )
    edges: list[_SplitEdge] = []
    for (_tag, start, end), filings in by_span.items():
        ordered = sorted(filings.items(), key=lambda item: item[1][0])
        for idx in range(len(ordered) - 1):
            f1, (acc1, _filed1, eps1) = ordered[idx]
            f2, (acc2, filed2, eps2) = ordered[idx + 1]
            if (
                acc2 <= acc1
                or abs(eps1) < _SPLIT_EPS_MIN_ABS
                or abs(eps2) < _SPLIT_EPS_POST_MIN_ABS
                or (eps1 > 0.0) != (eps2 > 0.0)
            ):
                continue
            ratio = eps1 / eps2
            if _SPLIT_RATIO_LOW <= ratio <= _SPLIT_RATIO_HIGH:
                continue
            if not (_SPLIT_RATIO_MIN_PLAUSIBLE < ratio < _SPLIT_RATIO_MAX_PLAUSIBLE):
                continue
            net1 = net_by_key.get((f1, start, end))
            net2 = net_by_key.get((f2, start, end))
            if net1 is None or net2 is None or net1 == 0.0 or (net1 > 0.0) != (net2 > 0.0):
                continue
            if abs(net2 / net1 - 1.0) > _SPLIT_NET_INCOME_STABILITY_TOLERANCE:
                continue
            sh1 = shares_by_key.get((f1, start, end))
            sh2 = shares_by_key.get((f2, start, end))
            if sh1 is not None and sh2 is not None and sh1 > 0.0 and sh2 > 0.0:
                if abs((sh2 / sh1) / ratio - 1.0) > _SPLIT_EPS_CONFIRM_TOLERANCE:
                    continue
            edges.append(_SplitEdge(pre_acc=acc1, post_acc=acc2, post_filed=filed2, ratio=ratio))
    return edges


def _collect_split_edges(
    facts: dict[str, list[SecFactEntry]],
    acceptance_by_accn: Mapping[str, datetime],
) -> list[_SplitEdge]:
    eps_by_key = _eps_lookup(facts)
    by_span: dict[tuple[str, str, str], dict[str, tuple[datetime, date, float]]] = {}
    for tag in _DURATION_SHARE_TAGS:
        for entry in facts.get(tag, []):
            if "start" not in entry or not _plausible_share_count(facts, entry, acceptance_by_accn):
                continue
            acc = _entry_accepted_at(entry, acceptance_by_accn)
            by_span.setdefault((tag, entry["start"], entry["end"]), {})[_filing_key(entry)] = (
                acc,
                date.fromisoformat(entry["filed"]),
                float(entry["val"]),
            )
    edges: list[_SplitEdge] = []
    for (_tag, start, end), filings in by_span.items():
        ordered = sorted(filings.items(), key=lambda item: item[1][0])
        for idx in range(len(ordered) - 1):
            f1, (acc1, _filed1, v1) = ordered[idx]
            f2, (acc2, filed2, v2) = ordered[idx + 1]
            if acc2 <= acc1 or v1 <= 0.0 or v2 <= 0.0:
                continue
            ratio = v2 / v1
            if _SPLIT_RATIO_LOW <= ratio <= _SPLIT_RATIO_HIGH:
                continue
            if not (_SPLIT_RATIO_MIN_PLAUSIBLE < ratio < _SPLIT_RATIO_MAX_PLAUSIBLE):
                continue
            if not _eps_confirms_split(eps_by_key, (f1, f2, start, end), ratio):
                continue
            edges.append(_SplitEdge(pre_acc=acc1, post_acc=acc2, post_filed=filed2, ratio=ratio))
    edges.extend(_collect_eps_split_edges(facts, acceptance_by_accn))
    return edges


def _cluster_split_edges(edges: list[_SplitEdge]) -> tuple[SecSplitEvent, ...]:
    events: list[SecSplitEvent] = []
    remaining = edges
    while remaining:
        earliest = min(remaining, key=lambda edge: edge.post_acc)
        split_acc = earliest.post_acc
        snapped = _snap_split_ratio(median(e.ratio for e in remaining if e.post_acc == split_acc))
        if snapped is None:
            remaining = [edge for edge in remaining if edge.post_acc != split_acc]
            continue
        events.append(
            SecSplitEvent(
                split_accepted_at=split_acc,
                split_filing_date=earliest.post_filed,
                ratio=snapped,
            )
        )
        next_remaining: list[_SplitEdge] = []
        for edge in remaining:
            if edge.pre_acc < split_acc <= edge.post_acc:
                residual = edge.ratio / snapped
                outside = not (_SPLIT_RATIO_LOW <= residual <= _SPLIT_RATIO_HIGH)
                if outside and edge.post_acc > split_acc:
                    next_remaining.append(
                        _SplitEdge(
                            pre_acc=split_acc,
                            post_acc=edge.post_acc,
                            post_filed=edge.post_filed,
                            ratio=residual,
                        )
                    )
            else:
                next_remaining.append(edge)
        remaining = next_remaining
    return tuple(sorted(events, key=lambda item: item.split_accepted_at))


def detect_split_events(
    facts: dict[str, list[SecFactEntry]],
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> tuple[SecSplitEvent, ...]:
    """Detect verified stock splits from comparative share-count restatements in SEC filings.

    Every candidate ratio is filtered through ``_plausible_share_count`` (rejecting 1,000x
    and 1,000,000x XBRL unit-scale tagging bugs), confirmed against comparative diluted EPS in
    both filings, and snapped to a canonical simple split fraction (or refused). Each event is
    stamped at the earliest post-split filing's UTC ``accepted_at`` so readers never apply a
    split before it was filed.
    """
    return _cluster_split_edges(_collect_split_edges(facts, acceptance_by_accn))


def _split_factor_between(
    earlier_acc: datetime,
    later_acc: datetime,
    splits: tuple[SecSplitEvent, ...],
) -> float:
    """Cumulative split ratio for splits accepted in ``(earlier_acc, later_acc]``."""
    factor = 1.0
    for event in splits:
        if earlier_acc < event.split_accepted_at <= later_acc:
            factor *= event.ratio
    return factor


def _per_share_differs(first: float, second: float, year: float) -> bool:
    if abs(first - second) <= _PER_SHARE_ROUNDING_FLOOR:
        return False
    return _differs(first, second, year)


def _quarters_inside(
    entry: SecFactEntry,
    quarterly: list[SecFactEntry],
    acceptance_by_accn: Mapping[str, datetime],
    splits: tuple[SecSplitEvent, ...],
    known_by: datetime | None = None,
) -> list[float]:
    """Each standalone quarter inside ``entry``'s span, latest filed by ``known_by``, on
    ``entry``'s share basis."""
    entry_acc = _entry_accepted_at(entry, acceptance_by_accn)
    by_qend: dict[str, tuple[datetime, float]] = {}
    for q in quarterly:
        q_acc = _entry_accepted_at(q, acceptance_by_accn)
        if (
            (known_by is not None and q_acc > known_by)
            or _days_between(entry["start"], q["start"]) < -_CALENDAR_DRIFT_DAYS
            or _days_between(q["end"], entry["end"]) < -_CALENDAR_DRIFT_DAYS
            or q["val"] <= 0
        ):
            continue
        basis = _split_factor_between(q_acc, entry_acc, splits) / _split_factor_between(
            entry_acc, q_acc, splits
        )
        held = by_qend.get(q["end"])
        if held is None or q_acc >= held[0]:
            by_qend[q["end"]] = (q_acc, float(q["val"]) / basis)
    return [value for _, value in by_qend.values()]


def _without_quarterly_rate_dividends(
    facts: dict[str, list[SecFactEntry]],
    acceptance_by_accn: Mapping[str, datetime],
    splits: tuple[SecSplitEvent, ...],
) -> dict[str, list[SecFactEntry]]:
    """Drop longer-span dividends that are not the sum of their quarters.

    A filer whose full-year span equals every quarter inside it tags a rate there (Visa); only
    its spans that quarters add up to are kept. Those quarters are often filed after the span,
    so for such a filer later evidence removes values it can never add. For other filers, drop
    a longer span only when it is at single-quarter scale so a cumulative value mis-tagged on
    one 90-day quarter (e.g. JPM Q2 2019) never drops valid 6M/9M/12M totals.
    """
    longer: list[tuple[SecFactEntry, list[SecFactEntry]]] = []
    for tag in _DIVIDENDS_PS_TAGS:
        # Per tag: declared and paid amounts fall in different quarters.
        entries = [e for e in facts.get(tag, []) if "start" in e]
        quarterly = [
            e
            for e in _with_quarters(facts, tag)
            if "start" in e and _span_days(e) in _QUARTER_SPAN_DAYS
        ]
        longer += [(e, quarterly) for e in entries if _span_days(e) >= _QUARTER_SPAN_DAYS.stop]
    tags_rates = False
    for entry, quarterly in longer:
        if _span_days(entry) not in _YEAR_SPAN_DAYS:
            continue
        quarters = _quarters_inside(entry, quarterly, acceptance_by_accn, splits)
        tags_rates = tags_rates or (
            len(quarters) >= _DIVIDEND_MIN_QUARTERS_FOR_RATE_CHECK
            and all(math.isclose(entry["val"], q) for q in quarters)
        )
    dropped: list[SecFactEntry] = []
    for entry, quarterly in longer:
        known_by = None if tags_rates else _entry_accepted_at(entry, acceptance_by_accn)
        quarters = _quarters_inside(entry, quarterly, acceptance_by_accn, splits, known_by)
        if len(quarters) < _DIVIDEND_MIN_QUARTERS_FOR_RATE_CHECK:
            unconfirmed = tags_rates
        elif tags_rates:
            unconfirmed = 0 < entry["val"] < _DIVIDEND_RATE_CORRUPTION_RATIO * sum(quarters)
        else:
            quarters_consistent = len(quarters) > _DIVIDEND_MIN_QUARTERS_FOR_RATE_CHECK or max(
                quarters
            ) <= _DIVIDEND_RATE_QUARTER_SPREAD_MAX * min(quarters)
            unconfirmed = (
                0 < entry["val"] < _DIVIDEND_RATE_CORRUPTION_RATIO * sum(quarters)
                and entry["val"] <= _DIVIDEND_RATE_SINGLE_QUARTER_MAX_RATIO * median(quarters)
                and quarters_consistent
            )
        if unconfirmed:
            dropped.append(entry)
    return facts | {
        tag: [e for e in facts.get(tag, []) if e not in dropped] for tag in _DIVIDENDS_PS_TAGS
    }


def _four_quarter_per_share_ttm(
    facts: dict[str, list[SecFactEntry]],
    tags: tuple[str, ...],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime],
    splits: tuple[SecSplitEvent, ...],
) -> SecTrailingTotal | None:
    """Sum 4 consecutive standalone quarters ending on ``period_end`` (split-adjusted)."""
    by_end: dict[str, tuple[datetime, int, SecFactEntry]] = {}
    for rank, tag in enumerate(tags):
        for entry in _first_filed_spans(_with_quarters(facts, tag), acceptance_by_accn).values():
            if _span_days(entry) not in _QUARTER_SPAN_DAYS:
                continue
            acc = _entry_accepted_at(entry, acceptance_by_accn)
            prev = by_end.get(entry["end"])
            if prev is None or (acc, rank) < (prev[0], prev[1]):
                by_end[entry["end"]] = (acc, rank, entry)
    last_item = by_end.get(period_end)
    if last_item is None:
        return None
    last_acc, _, q3 = last_item
    chain: list[tuple[datetime, SecFactEntry]] = [(last_acc, q3)]
    for _ in range(_QUARTERS_IN_YEAR - 1):
        curr_start = chain[-1][1]["start"]
        preds = [
            (acc, rank, e)
            for acc, rank, e in by_end.values()
            if acc <= last_acc and 0 < _days_between(e["end"], curr_start) <= _CALENDAR_DRIFT_DAYS
        ]
        if not preds:
            return None
        pred_acc, _, pred_entry = min(preds, key=lambda item: (item[0], item[1]))
        chain.append((pred_acc, pred_entry))
    earliest_q = chain[-1][1]
    if _days_between(earliest_q["start"], q3["end"]) not in _YEAR_SPAN_DAYS:
        return None
    total = sum(
        float(entry["val"]) / _split_factor_between(acc, last_acc, splits) for acc, entry in chain
    )
    filed = max(entry["filed"] for _, entry in chain)
    return SecTrailingTotal(total, filed, last_acc)


def _split_aware_per_share_ttm(
    facts: dict[str, list[SecFactEntry]],
    tags: tuple[str, ...],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime],
    splits: tuple[SecSplitEvent, ...],
) -> SecTrailingTotal | None:
    """Earliest-buildable trailing-twelve-month total for per-share flows across stock splits."""
    spans = {name: _first_filed_spans(facts.get(name, []), acceptance_by_accn) for name in tags}
    candidates: list[tuple[datetime, int, SecTrailingTotal]] = []
    for rank, tag in enumerate(tags):
        for current in (e for e in spans[tag].values() if e["end"] == period_end):
            current_acc = _entry_accepted_at(current, acceptance_by_accn)
            if _span_days(current) in _YEAR_SPAN_DAYS:
                candidates.append(
                    (
                        current_acc,
                        rank,
                        SecTrailingTotal(float(current["val"]), current["filed"], current_acc),
                    )
                )
                continue
            years = (
                (name, year)
                for name in (tag, *(other for other in tags if other != tag))
                for year in spans[name].values()
                if _span_days(year) in _YEAR_SPAN_DAYS
                and 0 < _days_between(year["end"], current["start"]) <= _CALENDAR_DRIFT_DAYS
            )
            for name, year in years:
                year_acc = _entry_accepted_at(year, acceptance_by_accn)
                effective_filed = max(current["filed"], year["filed"])
                effective_acc = max(current_acc, year_acc)
                year_to_eff = _split_factor_between(year_acc, effective_acc, splits)
                curr_to_eff = _split_factor_between(current_acc, effective_acc, splits)
                year_eff = float(year["val"]) / year_to_eff
                for prior in facts.get(tag, []):
                    if not (
                        _same_filing(prior, current)
                        and "start" in prior
                        and abs(_days_between(year["start"], prior["start"]))
                        <= _CALENDAR_DRIFT_DAYS
                        and abs(_span_days(prior) - _span_days(current)) <= _WEEK_53_DRIFT_DAYS
                    ):
                        continue
                    prior_eff = float(prior["val"]) / curr_to_eff
                    bench_entry = _latest_filed_near_before(
                        _with_quarters(facts, tag),
                        prior,
                        max_ref=year,
                        strictly_before_ref=prior,
                        acceptance_by_accn=acceptance_by_accn,
                    )
                    if bench_entry is not None:
                        bench_acc = _entry_accepted_at(bench_entry, acceptance_by_accn)
                        bench_to_eff = _split_factor_between(bench_acc, effective_acc, splits)
                        bench_eff = float(bench_entry["val"]) / bench_to_eff
                        if _per_share_differs(bench_eff, prior_eff, year_eff):
                            continue
                    else:
                        bench_val = _prior_benchmark_value(
                            facts, (tag, name), tags, (year, prior), acceptance_by_accn
                        )
                        if bench_val is not None:
                            bench_eff = bench_val / year_to_eff
                            if _per_share_differs(bench_eff, prior_eff, year_eff):
                                continue
                    value = (float(current["val"]) - float(prior["val"])) / curr_to_eff + year_eff
                    candidates.append(
                        (
                            effective_acc,
                            rank,
                            SecTrailingTotal(value, effective_filed, effective_acc),
                        )
                    )
    if not candidates:
        return None
    _, _, best = min(candidates, key=lambda item: (item[0], item[1]))
    return best


def _earliest_flow_for_span(
    ctx: _ExtractionContext,
    tags: tuple[str, ...],
    period_end: str,
    span_filter: _SpanFilter,
) -> _StampedValue | None:
    """Earliest-accepted flow ending on ``period_end`` matching ``span_filter``."""
    assert span_filter.span_range is not None
    candidates: list[tuple[datetime, int, _StampedValue]] = []
    for rank, tag in enumerate(tags):
        matching = [
            e
            for e in ctx.facts.get(tag, [])
            if e["end"] == period_end
            and "start" in e
            and _span_days(e) in span_filter.span_range
            and (span_filter.required_form is None or e["form"] == span_filter.required_form)
        ]
        if not matching:
            continue
        chosen = min(matching, key=lambda e: _entry_accepted_at(e, ctx.acceptance_by_accn))
        acc = _entry_accepted_at(chosen, ctx.acceptance_by_accn)
        stamped = _StampedValue(float(chosen["val"]), chosen["filed"], acc)
        candidates.append((acc, rank, stamped))
    if not candidates:
        return None
    _, _, best = min(candidates, key=lambda item: (item[0], item[1]))
    return best


def _ranked_share_entries(
    ctx: _ExtractionContext,
    tags: tuple[str, ...],
    period_end: str,
    span_filter: _SpanFilter = _DEFAULT_SPAN_FILTER,
) -> list[tuple[datetime, int, int, SecFactEntry]]:
    return sorted(
        (
            (
                _entry_accepted_at(entry, ctx.acceptance_by_accn),
                rank,
                _span_days(entry),
                entry,
            )
            for rank, tag in enumerate(tags)
            for entry in ctx.facts.get(tag, [])
            if entry["end"] == period_end
            and "start" in entry
            and (span_filter.span_range is None or _span_days(entry) in span_filter.span_range)
            and (span_filter.required_form is None or entry["form"] == span_filter.required_form)
        ),
        key=lambda row: row[:3],
    )


def _basic_equals_diluted_eps_for_entry(
    facts: dict[str, list[SecFactEntry]],
    entry: SecFactEntry,
) -> bool:
    """True when the same filing and span unambiguously prove basic EPS equals diluted EPS."""
    if "start" not in entry:
        return False
    target = (_filing_key(entry), entry["start"], entry["end"])
    basic_vals = {
        float(e["val"])
        for e in facts.get(_BASIC_EPS_TAG, [])
        if "start" in e and (_filing_key(e), e["start"], e["end"]) == target
    }
    diluted_vals = {
        float(e["val"])
        for e in facts.get(_DILUTED_EPS_ONLY_TAG, [])
        if "start" in e and (_filing_key(e), e["start"], e["end"]) == target
    }
    if not diluted_vals and any(
        "start" in combined
        and (_filing_key(combined), combined["start"], combined["end"]) == target
        and (not basic_vals or float(combined["val"]) in basic_vals)
        for combined in facts.get(_BASIC_AND_DILUTED_EPS_TAG, [])
    ):
        return True
    if not basic_vals or not diluted_vals:
        return False
    if len(basic_vals) != 1 or len(diluted_vals) != 1:
        return False
    basic_eps = next(iter(basic_vals))
    diluted_eps = next(iter(diluted_vals))
    if 0.0 <= basic_eps < _BASIC_DILUTED_EPS_MIN_POSITIVE:
        return False
    return abs(basic_eps - diluted_eps) <= _BASIC_DILUTED_EPS_ABS_TOL and math.isclose(
        basic_eps, diluted_eps, rel_tol=_BASIC_DILUTED_EPS_REL_TOL, abs_tol=1e-9
    )


def _diluted_shares_for_period(
    ctx: _ExtractionContext,
    period_end: str,
    span_filter: _SpanFilter = _DEFAULT_SPAN_FILTER,
) -> _StampedValue | None:
    """Earliest-accepted diluted shares, falling back to Basic shares on equal basic/diluted EPS.

    Ranks diluted and Basic tags together by ``(accepted_at, rank, span_days)`` so direct diluted
    tags win same-filing ties while a later comparative filing never retroactively erases an
    earlier filing's authorized Basic share count.
    """
    all_tags = (*_DILUTED_SHARES_TAGS, *_BASIC_SHARES_FALLBACK_TAGS)
    direct_count = len(_DILUTED_SHARES_TAGS)
    for acc, rank, _, entry in _ranked_share_entries(ctx, all_tags, period_end, span_filter):
        if not _plausible_share_count(ctx.facts, entry, ctx.acceptance_by_accn):
            continue
        if rank < direct_count or _basic_equals_diluted_eps_for_entry(ctx.facts, entry):
            return _StampedValue(float(entry["val"]), entry["filed"], acc)
    return None


def _quarterly_flow_for_period(
    ctx: _ExtractionContext,
    tags: tuple[str, ...],
    period_end: str,
    form: str,
    *,
    per_share: bool = False,
) -> _StampedValue | None:
    """Single-quarter flow: direct ~90d entry if present, else YTD minus prior YTD."""
    direct = _earliest_flow_for_span(ctx, tags, period_end, _SpanFilter(_QUARTER_SPAN_DAYS, form))
    if direct is not None:
        return direct

    # Derive standalone quarter by subtracting the preceding YTD from the current YTD (or FY).
    candidates: list[tuple[datetime, int, _StampedValue]] = []
    for rank, tag in enumerate(tags):
        spans = _first_filed_spans(ctx.facts.get(tag, []), ctx.acceptance_by_accn)
        curr_entries = [
            e
            for e in spans.values()
            if e["end"] == period_end
            and e["form"] == form
            and (
                (_span_days(e) in _YEAR_SPAN_DAYS)
                if form == "10-K"
                else (_span_days(e) > _QUARTER_SPAN_DAYS.stop - 1)
            )
        ]
        for curr in curr_entries:
            curr_acc = _entry_accepted_at(curr, ctx.acceptance_by_accn)
            for prev_tag in (tag, *(other for other in tags if other != tag)):
                prev_spans = _first_filed_spans(ctx.facts.get(prev_tag, []), ctx.acceptance_by_accn)
                prev_matches = [
                    e
                    for e in prev_spans.values()
                    if abs(_days_between(curr["start"], e["start"])) <= _CALENDAR_DRIFT_DAYS
                    and _days_between(e["end"], curr["end"]) in _QUARTER_SPAN_DAYS
                    and _entry_accepted_at(e, ctx.acceptance_by_accn) <= curr_acc
                    and (form != "10-K" or _span_days(e) in _YTD_NINE_MONTH_SPAN_DAYS)
                ]
                if not prev_matches:
                    continue
                prev = min(
                    prev_matches, key=lambda e: _entry_accepted_at(e, ctx.acceptance_by_accn)
                )
                prev_acc = _entry_accepted_at(prev, ctx.acceptance_by_accn)
                prev_val = float(prev["val"])
                if per_share:
                    factor = _split_factor_between(prev_acc, curr_acc, ctx.splits)
                    prev_val = prev_val / factor
                diff_val = round(float(curr["val"]) - prev_val, 6)
                filed = max(curr["filed"], prev["filed"])
                acc = max(curr_acc, prev_acc)
                candidates.append((acc, rank, _StampedValue(diff_val, filed, acc)))
                break
    if not candidates:
        return None
    _, _, best = min(candidates, key=lambda item: (item[0], item[1]))
    return best


def _instant_by_filing(
    facts: dict[str, list[SecFactEntry]],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime],
    *,
    required_form: str | None = None,
) -> list[tuple[datetime, str, str, dict[str, float]]]:
    """Per-filing map of instant balance-sheet tags at ``period_end``, earliest-accepted first."""
    by_filing: dict[str, tuple[datetime, str, dict[str, float]]] = {}
    for tag in _INSTANT_USD_TAGS:
        for entry in facts.get(tag, []):
            if entry["end"] != period_end:
                continue
            if required_form is not None and entry["form"] != required_form:
                continue
            fkey = _filing_key(entry)
            acc = _entry_accepted_at(entry, acceptance_by_accn)
            existing = by_filing.get(fkey)
            if existing is None:
                by_filing[fkey] = (acc, entry["filed"], {tag: float(entry["val"])})
            else:
                prev_acc, prev_filed, tag_map = existing
                val = float(entry["val"])
                if tag not in tag_map or val > tag_map[tag]:
                    tag_map[tag] = val
                if acc < prev_acc:
                    by_filing[fkey] = (acc, min(prev_filed, entry["filed"]), tag_map)
    return sorted(
        ((acc, filed, fkey, tag_map) for fkey, (acc, filed, tag_map) in by_filing.items()),
        key=lambda item: item[0],
    )


def _first_in_map(tag_map: Mapping[str, float], tags: tuple[str, ...]) -> float | None:
    for tag in tags:
        if tag in tag_map:
            return tag_map[tag]
    return None


def _derive_total_liabilities(
    tag_map: Mapping[str, float],
    facts: dict[str, list[SecFactEntry]],
    period_end: str,
    as_of: datetime,
    acceptance_by_accn: Mapping[str, datetime],
) -> float | None:
    """Resolve total liabilities: direct tag -> current+noncurrent -> Assets - TotalEquity."""
    direct = _first_in_map(tag_map, _TOTAL_LIABILITIES_DIRECT_TAGS)
    if direct is not None:
        return direct
    curr = _first_in_map(tag_map, _CURRENT_LIABILITIES_TAGS)
    noncurr = _first_in_map(tag_map, _NONCURRENT_LIABILITIES_TAGS)
    if curr is not None and noncurr is not None:
        return curr + noncurr
    total_side = _first_in_map(tag_map, (*_LIAB_AND_EQUITY_TAGS, *_TOTAL_ASSETS_TAGS))
    if total_side is None:
        return None
    total_eq = tag_map.get(_EQUITY_TOTAL_TAG)
    if total_eq is None:
        parent_eq = tag_map.get(_EQUITY_PARENT_TAG)
        if parent_eq is not None and not _has_noncontrolling_interest(
            facts, period_end, as_of, acceptance_by_accn
        ):
            total_eq = parent_eq
    if total_eq is None:
        return None
    temp_eq = _first_in_map(tag_map, _TEMPORARY_EQUITY_TAGS) or 0.0
    derived = total_side - total_eq - temp_eq
    if derived < 0.0:
        return None
    if curr is not None and derived < curr - 1.0:
        return None
    return derived


def _derive_short_term_debt(tag_map: Mapping[str, float]) -> float | None:
    """Resolve short-term debt without double-counting current maturities of long-term debt."""
    st_borrowings: float | None = tag_map.get(_SHORT_TERM_BORROWINGS_TAG)
    if st_borrowings is None:
        parts = [tag_map[t] for t in _SHORT_TERM_BORROWING_PART_TAGS if t in tag_map]
        if parts:
            st_borrowings = sum(parts)
    if st_borrowings is None and _NOTES_AND_LOANS_PAYABLE_TAG in tag_map:
        curr_liab = _first_in_map(tag_map, _CURRENT_LIABILITIES_TAGS)
        notes = tag_map[_NOTES_AND_LOANS_PAYABLE_TAG]
        if curr_liab is not None and 0.0 <= notes <= curr_liab:
            st_borrowings = notes
    curr_lt = _first_in_map(tag_map, _CURRENT_LT_DEBT_TAGS)
    debt_curr = tag_map.get(_DEBT_CURRENT_TOTAL_TAG)
    if (
        curr_lt is None
        and debt_curr is None
        and _first_in_map(tag_map, _LONG_TERM_DEBT_NONCURRENT_TAGS) is not None
        and _LT_DEBT_MATURITIES_12M_TAG in tag_map
    ):
        mat_12m = tag_map[_LT_DEBT_MATURITIES_12M_TAG]
        curr_liab = _first_in_map(tag_map, _CURRENT_LIABILITIES_TAGS)
        if (
            curr_liab is not None
            and mat_12m >= 0.0
            and (st_borrowings or 0.0) + mat_12m <= curr_liab
        ):
            curr_lt = mat_12m
    sum_parts: float | None = None
    if st_borrowings is not None or curr_lt is not None:
        sum_parts = (st_borrowings or 0.0) + (curr_lt or 0.0)

    if debt_curr is not None and (
        sum_parts is None or debt_curr >= sum_parts * _DEBT_CURRENT_COVERAGE_TOLERANCE
    ):
        return debt_curr
    return sum_parts


def _derive_long_term_debt(tag_map: Mapping[str, float]) -> float | None:
    """Resolve long-term debt, preferring strictly noncurrent tags to prevent double counting."""
    noncurr = _first_in_map(tag_map, _LONG_TERM_DEBT_NONCURRENT_TAGS)
    if noncurr is not None:
        return noncurr
    total_lt = _first_in_map(tag_map, _LONG_TERM_DEBT_TOTAL_TAGS)
    if total_lt is None:
        return None
    curr_mat = _first_in_map(
        tag_map,
        ("LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"),
    )
    if curr_mat is not None and total_lt >= curr_mat:
        return total_lt - curr_mat
    return total_lt


def _recent_prior_st_investments(
    facts: dict[str, list[SecFactEntry]],
    filing_key: str,
    period_end: str,
    as_of: datetime,
    acceptance_by_accn: Mapping[str, datetime],
) -> float | None:
    """Most recent prior standard-tag short-term investments within a year when this filing
    uses no standard tag for them at any date; ``None`` otherwise."""
    stated = [
        entry
        for tag in _ST_INVESTMENTS_TAGS
        for entry in facts.get(tag, [])
        if _entry_accepted_at(entry, acceptance_by_accn) <= as_of
    ]
    if any(_filing_key(e) == filing_key for e in stated):
        return None
    recent = [
        e
        for e in stated
        if 0 <= _days_between(e["end"], period_end) <= FUNDAMENTAL_FIELD_MAX_AGE_DAYS
    ]
    if not recent:
        return None
    latest_end = max(e["end"] for e in recent)
    latest_max = max((float(e["val"]) for e in recent if e["end"] == latest_end), default=0.0)
    return latest_max if latest_max > 0.0 else None


def _derive_cash_and_st_investments(
    tag_map: Mapping[str, float], *, prior_st_investments: float | None
) -> float | None:
    """Resolve cash, cash equivalents, and short-term investments from one filing.

    A holder whose filing puts material investments under a tag of its own (NVIDIA FY26)
    gets ``None``, not cash alone; a later filing's standard tag backfills it. When prior
    investments were immaterial (<5% of current cash) and discontinued (LLY), keep cash.
    """
    combined = _first_in_map(tag_map, _CASH_AND_ST_COMBINED_TAGS)
    if combined is not None:
        return combined
    cash = _first_in_map(tag_map, _CASH_ONLY_TAGS)
    if cash is None:
        return None
    st_inv = _first_in_map(tag_map, _ST_INVESTMENTS_TAGS)
    if st_inv is None:
        if prior_st_investments is not None and (
            cash <= 0.0 or prior_st_investments >= cash * _UNREADABLE_INVESTMENTS_MIN_CASH_RATIO
        ):
            return None
        return cash
    return cash + st_inv


def _derive_balance_sheet_equity(
    tag_map: Mapping[str, float],
    derived_entry: tuple[datetime, SecFactEntry] | None,
    *,
    allow_wholly_owned_total: bool,
) -> float | None:
    """Resolve parent equity: direct SE -> same-filing SE_NCI - MI -> wholly-owned SE_NCI."""
    direct = tag_map.get(_EQUITY_PARENT_TAG)
    if direct is not None:
        return direct
    if derived_entry is not None:
        return float(derived_entry[1]["val"])
    if allow_wholly_owned_total:
        return tag_map.get(_EQUITY_TOTAL_TAG)
    return None


def _balance_sheet_for_period(
    facts: dict[str, list[SecFactEntry]],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime],
    *,
    required_form: str | None = None,
) -> dict[str, _StampedValue]:
    """Resolve all 8 instant balance-sheet fields at ``period_end`` (earliest filing per field)."""
    filings = _instant_by_filing(facts, period_end, acceptance_by_accn, required_form=required_form)
    derived_equity_by_filing = derived_parent_equity_by_filing(
        facts, period_end, acceptance_by_accn, required_form=required_form
    )
    out: dict[str, _StampedValue] = {}
    seen_total_equity = False
    for acc, filed, fkey, tag_map in filings:
        allow_wholly_owned = (
            _EQUITY_TOTAL_TAG in tag_map
            and not seen_total_equity
            and not _has_noncontrolling_interest(facts, period_end, acc, acceptance_by_accn)
        )
        computed: dict[str, float | None] = {
            "current_assets": _first_in_map(tag_map, _CURRENT_ASSETS_TAGS),
            "total_assets": _first_in_map(tag_map, _TOTAL_ASSETS_TAGS),
            "current_liabilities": _first_in_map(tag_map, _CURRENT_LIABILITIES_TAGS),
            "total_liabilities": _derive_total_liabilities(
                tag_map, facts, period_end, acc, acceptance_by_accn
            ),
            "short_term_debt": _derive_short_term_debt(tag_map),
            "long_term_debt": _derive_long_term_debt(tag_map),
            "cash_and_short_term_investments": _derive_cash_and_st_investments(
                tag_map,
                prior_st_investments=_recent_prior_st_investments(
                    facts, fkey, period_end, acc, acceptance_by_accn
                ),
            ),
            "equity": _derive_balance_sheet_equity(
                tag_map,
                derived_equity_by_filing.get(fkey),
                allow_wholly_owned_total=allow_wholly_owned,
            ),
        }
        if _EQUITY_TOTAL_TAG in tag_map:
            seen_total_equity = True
        for name, val in computed.items():
            if val is not None and name not in out:
                out[name] = _StampedValue(val, filed, acc)
    return out


def _period_form_for_end(
    facts: dict[str, list[SecFactEntry]],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime],
) -> str | None:
    """Whether ``period_end`` was first reported as a ``10-K`` or ``10-Q``."""
    entries = [
        e for tag in _FILING_ANCHOR_TAGS for e in facts.get(tag, []) if e["end"] == period_end
    ]
    if not entries:
        return None
    # A fiscal year end has a 10-K full-year flow; prefer 10-K if any full-year 10-K flow exists.
    if any(
        e["form"] == "10-K" and "start" in e and _span_days(e) in _YEAR_SPAN_DAYS for e in entries
    ):
        return "10-K"
    chosen = select_fact_entry(entries, acceptance_by_accn)
    return None if chosen is None else chosen["form"]


def _period_original_acceptance(
    facts: dict[str, list[SecFactEntry]],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime],
    *,
    required_form: str | None = None,
) -> datetime | None:
    """UTC acceptance instant of the original filing reporting ``period_end``."""
    entries = [
        e
        for tag in _FILING_ANCHOR_TAGS
        for e in facts.get(tag, [])
        if e["end"] == period_end and (required_form is None or e["form"] == required_form)
    ]
    if not entries:
        return None
    return min(_entry_accepted_at(e, acceptance_by_accn) for e in entries)


def _period_from_values(
    meta: _PeriodMeta,
    values: Mapping[str, float | None],
    filed: date,
    accepted_at: datetime,
) -> SecFundamentalPeriod:
    return SecFundamentalPeriod(
        instrument_id=meta.instrument_id,
        period_type=meta.period_type,
        form=meta.form,
        fiscal_period_end=date.fromisoformat(meta.period_end),
        filing_date=filed,
        accepted_at=accepted_at,
        revenue=values.get("revenue"),
        operating_profit=values.get("operating_profit"),
        net_profit=values.get("net_profit"),
        diluted_eps=values.get("diluted_eps"),
        diluted_shares=values.get("diluted_shares"),
        interest_cost=values.get("interest_cost"),
        operating_cash_flow=values.get("operating_cash_flow"),
        capital_spending=values.get("capital_spending"),
        current_assets=values.get("current_assets"),
        total_assets=values.get("total_assets"),
        current_liabilities=values.get("current_liabilities"),
        total_liabilities=values.get("total_liabilities"),
        short_term_debt=values.get("short_term_debt"),
        long_term_debt=values.get("long_term_debt"),
        cash_and_short_term_investments=values.get("cash_and_short_term_investments"),
        equity=values.get("equity"),
        dividends_per_share=values.get("dividends_per_share"),
    )


def _assemble_periods_with_backfill(
    meta: _PeriodMeta,
    fields_map: Mapping[str, _StampedValue | None],
    *,
    max_accepted_at: datetime | None,
    splits: tuple[SecSplitEvent, ...],
) -> list[SecFundamentalPeriod]:
    """Emit the contemporaneous period plus strictly-PIT comparative backfill revisions.

    When a company later switches from a custom extension tag to a standard US-GAAP tag and
    reports earlier comparative years (e.g. NVIDIA ``PaymentsToAcquireProductiveAssets`` in
    FY24 10-K covering FY22 and FY23), we preserve the original contemporaneous row AND emit
    a revision row dated at the LATER filing's ``filing_date`` / ``accepted_at`` that fills
    only the previously-``None`` fields (putting carried-over share-basis fields onto the
    later filing's share basis so split adjustments stay exact).
    """
    present = {
        k: v
        for k, v in fields_map.items()
        if v is not None and (max_accepted_at is None or v.accepted_at <= max_accepted_at)
    }
    if not present:
        return []
    base_filed = date.fromisoformat(max(v.filed for v in present.values()))
    base_acc = max(v.accepted_at for v in present.values())
    values: dict[str, float | None] = {k: v.value for k, v in present.items()}
    emitted: list[SecFundamentalPeriod] = [_period_from_values(meta, values, base_filed, base_acc)]

    if max_accepted_at is None:
        return emitted
    late = {
        k: v
        for k, v in fields_map.items()
        if v is not None and v.accepted_at > max_accepted_at and k not in present
    }
    if not late:
        return emitted

    prev_acc = base_acc
    for later_acc in sorted({v.accepted_at for v in late.values()}):
        batch = {k: v for k, v in late.items() if v.accepted_at == later_acc}
        factor = _split_factor_between(prev_acc, later_acc, splits)
        if not math.isclose(factor, 1.0, rel_tol=1e-9):
            eps_val = values.get("diluted_eps")
            if eps_val is not None:
                values["diluted_eps"] = eps_val / factor
            shares_val = values.get("diluted_shares")
            if shares_val is not None:
                values["diluted_shares"] = shares_val * factor
            div_val = values.get("dividends_per_share")
            if div_val is not None:
                values["dividends_per_share"] = div_val / factor
        for key, stamped in batch.items():
            values[key] = stamped.value
        later_filed = date.fromisoformat(max(v.filed for v in batch.values()))
        emitted.append(_period_from_values(meta, values, later_filed, later_acc))
        prev_acc = later_acc
    return emitted


def _to_stamped(total: SecTrailingTotal | None) -> _StampedValue | None:
    if total is None:
        return None
    return _StampedValue(total.value, total.filed, total.accepted_at)


@dataclass(frozen=True)
class _DividendWindow:
    period_end: str
    window_days: int
    confirm_zero: bool


def _has_nonzero_dividend_in_window(
    ctx: _ExtractionContext,
    tags: tuple[str, ...],
    period_end: str,
    window_days: int,
    *,
    known_by: datetime | None = None,
) -> bool:
    presence = ctx.dividend_presence_facts if ctx.dividend_presence_facts is not None else ctx.facts
    end_date = date.fromisoformat(period_end)
    min_end = (end_date - timedelta(days=window_days)).isoformat()
    max_end = (end_date + timedelta(days=_CALENDAR_DRIFT_DAYS)).isoformat()
    for tag in tags:
        for entry in presence.get(tag, ()):
            if not (min_end < entry["end"] <= max_end):
                continue
            if float(entry["val"]) == 0.0:
                continue
            if (
                known_by is not None
                and _entry_accepted_at(entry, ctx.acceptance_by_accn) > known_by
            ):
                continue
            return True
    return False


def _loss_year_shares_mismatch(
    shares: _StampedValue,
    net: _StampedValue | None,
    eps: _StampedValue | None,
    splits: tuple[SecSplitEvent, ...],
) -> bool:
    """Detect loss-year antidilutive/single-class diluted_shares diverging from net_profit / eps."""
    if (
        net is None
        or eps is None
        or net.value >= 0.0
        or eps.value >= 0.0
        or abs(eps.value) < _IMPLIED_SHARES_MIN_EPS
    ):
        return False
    target_acc = max(shares.accepted_at, eps.accepted_at)
    sh_adj = shares.value * _split_factor_between(shares.accepted_at, target_acc, splits)
    imp_adj = (net.value / eps.value) * _split_factor_between(eps.accepted_at, target_acc, splits)
    return sh_adj <= 0.0 or abs(imp_adj / sh_adj - 1.0) > _LOSS_YEAR_SHARES_DIVERGENCE_TOL


def _effective_shares_stamped(
    fields_map: Mapping[str, _StampedValue | None],
    target_accepted_at: datetime,
    splits: tuple[SecSplitEvent, ...],
) -> _StampedValue | None:
    shares = fields_map.get("diluted_shares")
    net = fields_map.get("net_profit")
    eps = fields_map.get("diluted_eps")
    if shares is not None and shares.value > 0.0:
        if _loss_year_shares_mismatch(shares, net, eps, splits):
            return None
        factor = _split_factor_between(shares.accepted_at, target_accepted_at, splits)
        return _StampedValue(
            shares.value * factor,
            shares.filed,
            max(shares.accepted_at, target_accepted_at),
        )
    if (
        net is not None
        and eps is not None
        and abs(eps.value) >= _IMPLIED_SHARES_MIN_EPS
        and (net.value > 0.0) == (eps.value > 0.0)
    ):
        factor = _split_factor_between(eps.accepted_at, target_accepted_at, splits)
        return _StampedValue(
            (net.value / eps.value) * factor,
            max(net.filed, eps.filed),
            max(net.accepted_at, eps.accepted_at, target_accepted_at),
        )
    return None


def _dividends_ps_from_cash_usd(
    ctx: _ExtractionContext,
    fields_map: Mapping[str, _StampedValue | None],
    div_usd: _StampedValue | None,
    window: _DividendWindow,
) -> _StampedValue | None:
    if div_usd is not None and div_usd.value < 0.0:
        return None
    if div_usd is not None and div_usd.value > 0.0:
        shares = _effective_shares_stamped(fields_map, div_usd.accepted_at, ctx.splits)
        if shares is None or shares.value <= 0.0:
            return None
        return _StampedValue(
            div_usd.value / shares.value,
            max(div_usd.filed, shares.filed),
            max(div_usd.accepted_at, shares.accepted_at),
        )
    if not window.confirm_zero:
        return None
    anchor = div_usd if div_usd is not None else fields_map.get("operating_cash_flow")
    if anchor is None:
        return None
    all_presence_tags = (
        *_DIVIDENDS_PS_TAGS,
        *_ALL_DIVIDENDS_USD_TAGS,
        _DIVIDEND_INSTANT_MARKER_KEY,
    )
    if _has_nonzero_dividend_in_window(
        ctx,
        all_presence_tags,
        window.period_end,
        window.window_days,
        known_by=anchor.accepted_at,
    ):
        return None
    return _StampedValue(0.0, anchor.filed, anchor.accepted_at)


def _select_common_dividend_usd(
    ctx: _ExtractionContext,
    period_end: str,
    window_days: int,
    picker: Callable[[tuple[str, ...]], _StampedValue | None],
) -> _StampedValue | None:
    zero_candidate: _StampedValue | None = None
    for tag in _COMMON_DIVIDENDS_USD_TAGS:
        candidate = picker((tag,))
        if candidate is None:
            continue
        if candidate.value != 0.0:
            return candidate
        if zero_candidate is None or candidate.accepted_at < zero_candidate.accepted_at:
            zero_candidate = candidate
    for tag in _TOTAL_DIVIDENDS_USD_TAGS:
        total = picker((tag,))
        if total is None:
            continue
        if total.value == 0.0:
            if zero_candidate is None or total.accepted_at < zero_candidate.accepted_at:
                zero_candidate = total
            continue
        if _has_nonzero_dividend_in_window(
            ctx,
            _NON_COMMON_DIVIDENDS_USD_TAGS,
            period_end,
            window_days,
            known_by=total.accepted_at,
        ):
            return None
        return total
    return zero_candidate


def _build_annual_periods(
    ctx: _ExtractionContext,
    period_end: str,
) -> list[SecFundamentalPeriod]:
    balance = _balance_sheet_for_period(ctx.facts, period_end, ctx.acceptance_by_accn)
    yr = _SpanFilter(_YEAR_SPAN_DAYS, "10-K")
    fields_map: dict[str, _StampedValue | None] = {
        **balance,
        "revenue": _earliest_flow_for_span(ctx, _FUNDAMENTAL_REVENUE_TAGS, period_end, yr),
        "operating_profit": _earliest_flow_for_span(ctx, _OPERATING_PROFIT_TAGS, period_end, yr),
        "net_profit": _earliest_flow_for_span(ctx, _NET_INCOME_TAGS, period_end, yr),
        "diluted_eps": _earliest_flow_for_span(ctx, _DILUTED_EPS_TAGS, period_end, yr),
        "diluted_shares": _diluted_shares_for_period(ctx, period_end, yr),
        "interest_cost": _earliest_flow_for_span(ctx, _INTEREST_COST_TAGS, period_end, yr),
        "operating_cash_flow": _earliest_flow_for_span(ctx, _CFO_TAGS, period_end, yr),
        "capital_spending": _earliest_flow_for_span(ctx, _CAPEX_TAGS, period_end, yr),
        "dividends_per_share": _earliest_flow_for_span(ctx, _DIVIDENDS_PS_TAGS, period_end, yr),
    }
    if fields_map["dividends_per_share"] is None:
        div_usd = _select_common_dividend_usd(
            ctx,
            period_end,
            _DIVIDEND_ANNUAL_WINDOW_DAYS,
            lambda tags: _earliest_flow_for_span(ctx, tags, period_end, yr),
        )
        fields_map["dividends_per_share"] = _dividends_ps_from_cash_usd(
            ctx,
            fields_map,
            div_usd,
            _DividendWindow(period_end, _DIVIDEND_ANNUAL_WINDOW_DAYS, confirm_zero=True),
        )
    # Require at least one 10-K annual flow so a comparative-only balance-sheet date isn't emitted.
    if not any(
        fields_map[k] is not None
        for k in ("revenue", "net_profit", "operating_cash_flow", "operating_profit")
    ):
        return []
    cutoff = _period_original_acceptance(
        ctx.facts, period_end, ctx.acceptance_by_accn, required_form="10-K"
    )
    meta = _PeriodMeta(ctx.instrument_id, FundamentalPeriodType.ANNUAL, "10-K", period_end)
    return _assemble_periods_with_backfill(
        meta, fields_map, max_accepted_at=cutoff, splits=ctx.splits
    )


def _build_quarterly_periods(
    ctx: _ExtractionContext,
    period_end: str,
    form: str,
) -> list[SecFundamentalPeriod]:
    balance = _balance_sheet_for_period(
        ctx.facts, period_end, ctx.acceptance_by_accn, required_form=form
    )
    fields_map: dict[str, _StampedValue | None] = {
        **balance,
        "revenue": _quarterly_flow_for_period(ctx, _FUNDAMENTAL_REVENUE_TAGS, period_end, form),
        "operating_profit": _quarterly_flow_for_period(
            ctx, _OPERATING_PROFIT_TAGS, period_end, form
        ),
        "net_profit": _quarterly_flow_for_period(ctx, _NET_INCOME_TAGS, period_end, form),
        "diluted_eps": _quarterly_flow_for_period(
            ctx, _DILUTED_EPS_TAGS, period_end, form, per_share=True
        ),
        "diluted_shares": _diluted_shares_for_period(
            ctx, period_end, _SpanFilter(_QUARTER_SPAN_DAYS, form)
        ),
        "interest_cost": _quarterly_flow_for_period(ctx, _INTEREST_COST_TAGS, period_end, form),
        "operating_cash_flow": _quarterly_flow_for_period(ctx, _CFO_TAGS, period_end, form),
        "capital_spending": _quarterly_flow_for_period(ctx, _CAPEX_TAGS, period_end, form),
        "dividends_per_share": _quarterly_flow_for_period(
            ctx, _DIVIDENDS_PS_TAGS, period_end, form, per_share=True
        ),
    }
    if fields_map["dividends_per_share"] is None:
        div_usd = _select_common_dividend_usd(
            ctx,
            period_end,
            _DIVIDEND_QUARTER_WINDOW_DAYS,
            lambda tags: _quarterly_flow_for_period(ctx, tags, period_end, form),
        )
        fields_map["dividends_per_share"] = _dividends_ps_from_cash_usd(
            ctx,
            fields_map,
            div_usd,
            _DividendWindow(period_end, _DIVIDEND_QUARTER_WINDOW_DAYS, confirm_zero=False),
        )
    cutoff = _period_original_acceptance(
        ctx.facts, period_end, ctx.acceptance_by_accn, required_form=form
    )
    meta = _PeriodMeta(ctx.instrument_id, FundamentalPeriodType.QUARTERLY, form, period_end)
    return _assemble_periods_with_backfill(
        meta, fields_map, max_accepted_at=cutoff, splits=ctx.splits
    )


def _build_ttm_periods(
    ctx: _ExtractionContext,
    period_end: str,
    form: str,
) -> list[SecFundamentalPeriod]:
    facts, acc = ctx.facts, ctx.acceptance_by_accn
    balance = _balance_sheet_for_period(facts, period_end, acc)
    rev_total, _ = _revenue_ttm_outcome_for_period(facts, period_end, acc)
    if rev_total is None:
        rev_total, _ = _ttm_outcome_for_period(facts, _FUNDAMENTAL_REVENUE_TAGS, period_end, acc)
    op_total, _ = _ttm_outcome_for_period(facts, _OPERATING_PROFIT_TAGS, period_end, acc)
    net_total, _ = _ttm_outcome_for_period(facts, _NET_INCOME_TAGS, period_end, acc)
    int_total, _ = _ttm_outcome_for_period(facts, _INTEREST_COST_TAGS, period_end, acc)
    cfo_total, _ = _ttm_outcome_for_period(facts, _CFO_TAGS, period_end, acc)
    capex_total, _ = _ttm_outcome_for_period(facts, _CAPEX_TAGS, period_end, acc)
    eps_total = _split_aware_per_share_ttm(facts, _DILUTED_EPS_TAGS, period_end, acc, ctx.splits)
    div_total = _split_aware_per_share_ttm(facts, _DIVIDENDS_PS_TAGS, period_end, acc, ctx.splits)
    if div_total is None:
        div_total = _four_quarter_per_share_ttm(
            facts, _DIVIDENDS_PS_TAGS, period_end, acc, ctx.splits
        )
    shares_val = _diluted_shares_for_period(ctx, period_end)
    fields_map: dict[str, _StampedValue | None] = {
        **balance,
        "revenue": _to_stamped(rev_total),
        "operating_profit": _to_stamped(op_total),
        "net_profit": _to_stamped(net_total),
        "diluted_eps": _to_stamped(eps_total),
        "diluted_shares": shares_val,
        "interest_cost": _to_stamped(int_total),
        "operating_cash_flow": _to_stamped(cfo_total),
        "capital_spending": _to_stamped(capex_total),
        "dividends_per_share": _to_stamped(div_total),
    }
    if fields_map["dividends_per_share"] is None:
        div_usd = _select_common_dividend_usd(
            ctx,
            period_end,
            _DIVIDEND_ANNUAL_WINDOW_DAYS,
            lambda tags: _to_stamped(_ttm_outcome_for_period(facts, tags, period_end, acc)[0]),
        )
        fields_map["dividends_per_share"] = _dividends_ps_from_cash_usd(
            ctx,
            fields_map,
            div_usd,
            _DividendWindow(period_end, _DIVIDEND_ANNUAL_WINDOW_DAYS, confirm_zero=True),
        )
    cutoff = _period_original_acceptance(facts, period_end, acc, required_form=form)
    meta = _PeriodMeta(ctx.instrument_id, FundamentalPeriodType.TTM, form, period_end)
    return _assemble_periods_with_backfill(
        meta, fields_map, max_accepted_at=cutoff, splits=ctx.splits
    )


def _effective_share_count(period: SecFundamentalPeriod) -> float | None:
    if period.diluted_shares is not None and period.diluted_shares > 0.0:
        return period.diluted_shares
    if (
        period.net_profit is not None
        and period.diluted_eps is not None
        and abs(period.diluted_eps) >= _IMPLIED_SHARES_MIN_EPS
        and (period.net_profit > 0.0) == (period.diluted_eps > 0.0)
    ):
        return period.net_profit / period.diluted_eps
    return None


def _latest_by_period_end(
    periods: list[SecFundamentalPeriod],
    period_type: FundamentalPeriodType,
) -> list[tuple[SecFundamentalPeriod, float]]:
    by_end: dict[date, tuple[SecFundamentalPeriod, float]] = {}
    for p in periods:
        if p.period_type is not period_type:
            continue
        shares = _effective_share_count(p)
        if shares is None or shares <= 0.0:
            continue
        prev = by_end.get(p.fiscal_period_end)
        if prev is None or p.accepted_at >= prev[0].accepted_at:
            by_end[p.fiscal_period_end] = (p, shares)
    return [by_end[end] for end in sorted(by_end)]


def _mark_unverified_split_discontinuities(
    periods: list[SecFundamentalPeriod],
    splits: tuple[SecSplitEvent, ...],
) -> list[SecFundamentalPeriod]:
    """Flag periods before any unexplained >2.5x share-count jump as ``split_basis_verified=False``.

    Protects downstream checks from silently mixing pre- and post-split share bases when a
    company's XBRL history lacks the comparative restatements needed to measure a split ratio.
    Uses ``diluted_shares`` when present, falling back to implied shares (``net_profit / eps``)
    for multi-class filers lacking un-dimensioned share counts.
    """
    if not periods:
        return periods
    latest_acc = max(p.accepted_at for p in periods)
    reference = _latest_by_period_end(periods, FundamentalPeriodType.TTM)
    if len(reference) < 2:
        reference = _latest_by_period_end(periods, FundamentalPeriodType.ANNUAL)
    unverified_before: datetime | None = None
    unverified_before_end: date | None = None
    for idx in range(len(reference) - 1):
        prev_p, prev_shares = reference[idx]
        next_p, next_shares = reference[idx + 1]
        prev_adj = prev_shares * _split_factor_between(prev_p.accepted_at, latest_acc, splits)
        next_adj = next_shares * _split_factor_between(next_p.accepted_at, latest_acc, splits)
        if prev_adj <= 0.0 or next_adj <= 0.0:
            continue
        ratio = next_adj / prev_adj
        if ratio > _UNVERIFIED_SHARE_JUMP_HIGH or ratio < _UNVERIFIED_SHARE_JUMP_LOW:
            logger.warning(
                "sec_xbrl_unverified_share_discontinuity",
                extra={
                    "instrument_id": prev_p.instrument_id,
                    "from_period_end": prev_p.fiscal_period_end.isoformat(),
                    "to_period_end": next_p.fiscal_period_end.isoformat(),
                    "adjusted_ratio": round(ratio, 4),
                },
            )
            unverified_before = (
                next_p.accepted_at
                if unverified_before is None
                else max(unverified_before, next_p.accepted_at)
            )
            unverified_before_end = (
                next_p.fiscal_period_end
                if unverified_before_end is None
                else max(unverified_before_end, next_p.fiscal_period_end)
            )
    if unverified_before is None or unverified_before_end is None:
        return periods
    return [
        replace(p, split_basis_verified=False)
        if p.fiscal_period_end < unverified_before_end or p.accepted_at < unverified_before
        else p
        for p in periods
    ]


def extract_fundamental_periods(
    facts: dict[str, list[SecFactEntry]],
    instrument_id: str,
    start: date,
    end: date,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> tuple[list[SecFundamentalPeriod], tuple[SecSplitEvent, ...]]:
    """Extract all annual, quarterly, and TTM fundamental periods plus verified split events."""
    canonical_id = canonical_sec_instrument_id(instrument_id)
    splits = detect_split_events(facts, acceptance_by_accn)
    clean_facts = _without_quarterly_rate_dividends(facts, acceptance_by_accn, splits)
    period_ends = sorted(
        {
            e["end"]
            for tag in _PERIOD_DISCOVERY_TAGS
            for e in clean_facts.get(tag, [])
            if start <= date.fromisoformat(e["end"]) <= end
        }
    )
    ctx = _ExtractionContext(
        clean_facts,
        canonical_id,
        acceptance_by_accn,
        splits,
        dividend_presence_facts=facts,
    )
    periods: list[SecFundamentalPeriod] = []
    for period_end in period_ends:
        form = _period_form_for_end(clean_facts, period_end, acceptance_by_accn)
        if form is None:
            continue
        if form == "10-K":
            periods.extend(_build_annual_periods(ctx, period_end))
        periods.extend(_build_quarterly_periods(ctx, period_end, form))
        periods.extend(_build_ttm_periods(ctx, period_end, form))
    checked = _mark_unverified_split_discontinuities(periods, splits)
    return checked, splits


def fundamental_periods_between(
    holders: list[FundamentalHolderFacts],
    instrument_id: str,
    start: date,
    end: date,
) -> tuple[list[SecFundamentalPeriod] | None, tuple[SecSplitEvent, ...]]:
    """Extract fundamental periods and splits across symbol-ledger holders inside their windows."""
    if all(holder.facts is None for holder in holders):
        return None, ()
    kept: list[SecFundamentalPeriod] = []
    all_splits: list[SecSplitEvent] = []
    next_holder_earliest: datetime | None = None
    for holder in reversed(holders):
        if holder.facts is None:
            continue
        holder_periods, holder_splits = extract_fundamental_periods(
            holder.facts, instrument_id, start, end, holder.acceptance_by_accn
        )
        covered_periods = [p for p in holder_periods if holder.window.covers(p.filing_date)]
        surviving = [
            p
            for p in covered_periods
            if next_holder_earliest is None or p.accepted_at < next_holder_earliest
        ]
        if surviving:
            kept.extend(surviving)
            earliest_here = min(p.accepted_at for p in surviving)
            next_holder_earliest = (
                earliest_here
                if next_holder_earliest is None
                else min(next_holder_earliest, earliest_here)
            )
            all_splits.extend(s for s in holder_splits if holder.window.covers(s.split_filing_date))
    ordered = sorted(kept, key=lambda p: (p.period_type.value, p.fiscal_period_end, p.accepted_at))
    unique_splits = tuple(sorted(set(all_splits), key=lambda event: event.split_accepted_at))
    return ordered, unique_splits


def extract_cover_shares(
    facts: Mapping[str, list[SecFactEntry]],
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> tuple[SecCoverShareObservation, ...]:
    """Extract point-in-time cover-page share observations from ``facts[_COVER_SHARES_TAG]``."""
    by_filing_and_date: dict[tuple[date, date], SecCoverShareObservation] = {}
    for entry in facts.get(_COVER_SHARES_TAG, []):
        raw_val = entry.get("val")
        if not isinstance(raw_val, (int, float)):
            continue
        shares = float(raw_val)
        if not math.isfinite(shares) or shares <= 0.0:
            continue
        if entry["end"] > entry["filed"]:
            continue
        as_of_day = date.fromisoformat(entry["end"])
        filed_day = date.fromisoformat(entry["filed"])
        accepted_at = _entry_accepted_at(entry, acceptance_by_accn)
        obs = SecCoverShareObservation(
            as_of_date=as_of_day,
            filing_date=filed_day,
            accepted_at=accepted_at,
            shares=shares,
        )
        key = (filed_day, as_of_day)
        prev = by_filing_and_date.get(key)
        if prev is None or accepted_at >= prev.accepted_at:
            by_filing_and_date[key] = obs
    return tuple(
        sorted(
            by_filing_and_date.values(),
            key=lambda item: (item.as_of_date, item.filing_date, item.accepted_at),
        )
    )


def cover_shares_between(
    holders: list[FundamentalHolderFacts],
) -> tuple[SecCoverShareObservation, ...]:
    """Extract cover-page share observations across symbol-ledger holders inside their windows."""
    kept: list[SecCoverShareObservation] = []
    next_holder_earliest: datetime | None = None
    for holder in reversed(holders):
        if holder.facts is None:
            continue
        holder_covers = extract_cover_shares(holder.facts, holder.acceptance_by_accn)
        covered = [c for c in holder_covers if holder.window.covers(c.filing_date)]
        surviving = [
            c
            for c in covered
            if next_holder_earliest is None or c.accepted_at < next_holder_earliest
        ]
        if surviving:
            kept.extend(surviving)
            earliest_here = min(c.accepted_at for c in surviving)
            next_holder_earliest = (
                earliest_here
                if next_holder_earliest is None
                else min(next_holder_earliest, earliest_here)
            )
    return tuple(
        sorted(set(kept), key=lambda item: (item.as_of_date, item.filing_date, item.accepted_at))
    )


def latest_company_metadata(holders: list[FundamentalHolderFacts]) -> SecCompanyMetadata | None:
    """Return issuer SIC metadata from the latest symbol-ledger holder that reported it."""
    for holder in reversed(holders):
        if holder.company_metadata is not None:
            return holder.company_metadata
    return None


def fundamental_facts_from_companyfacts(
    companyfacts: SecCompanyFacts,
    *,
    omitted_facts: dict[str, list[SecFactEntry]] | None = None,
    enrichment_client: SecFilingDocumentsClient | None = None,
    enrichment_request: FilingEnrichmentRequest | None = None,
    submissions_sweep: CikSubmissionsSweep | None = None,
) -> dict[str, list[SecFactEntry]]:
    """Filter one CIK's raw companyfacts (plus omitted-filing and selective iXBRL enrichment)."""
    raw_facts = extract_raw_fundamental_facts(companyfacts)
    if omitted_facts is not None:
        raw_facts = _merge_raw_facts(raw_facts, omitted_facts)
    if enrichment_client is not None and enrichment_request is not None:
        raw_facts = enrich_fundamental_raw_facts(
            enrichment_client,
            raw_facts,
            companyfacts,
            enrichment_request,
            submissions_sweep=submissions_sweep,
        )
    return finalize_fundamental_facts(raw_facts)


def fetch_fundamental_holders(
    client: SecXbrlClient,
    windows: tuple[FilerWindow, ...],
    start: date,
    end: date,
    *,
    instrument_id: str = "",
) -> tuple[list[FundamentalHolderFacts], list[int]]:
    """Fetch filtered fundamental facts + acceptance maps for every holder in ``windows``."""
    holders: list[FundamentalHolderFacts] = []
    missing_ciks: list[int] = []
    submissions_client = client if isinstance(client, SubmissionsPageClient) else None
    docs_client = client if isinstance(client, SecFilingDocumentsClient) else None
    for window in windows:
        found: list[dict[str, list[SecFactEntry]]] = []
        sweeps: dict[int, CikSubmissionsSweep] = {}
        for cik in window.ciks:
            companyfacts = client.fetch_companyfacts(cik)
            if companyfacts is None:
                missing_ciks.append(cik)
                continue
            sweep = (
                CikSubmissionsSweep(submissions_client, cik)
                if submissions_client is not None
                else None
            )
            if sweep is not None:
                sweeps[cik] = sweep
            cik_docs_client = (
                CachedFilingDocumentsClient(docs_client) if docs_client is not None else None
            )
            cik_meta = company_metadata_from_submissions(submissions_client, (cik,), sweeps=sweeps)
            omitted = (
                fetch_omitted_filing_facts(
                    cik_docs_client,
                    cik=cik,
                    companyfacts=companyfacts,
                    request=OmittedFilingRequest(
                        window=window,
                        start=start,
                        end=end,
                        accepted_forms=_ACCEPTED_FORMS,
                        tags=FUNDAMENTAL_FILING_TAG_SPEC,
                    ),
                    submissions_sweep=sweep,
                )
                if cik_docs_client is not None
                else None
            )
            enrichment_req = (
                FilingEnrichmentRequest(
                    cik=cik,
                    window=window,
                    start=start,
                    end=end,
                    accepted_forms=_ACCEPTED_FORMS,
                    instrument_id=instrument_id,
                    sic=None if cik_meta is None else cik_meta.sic,
                )
                if cik_docs_client is not None
                else None
            )
            found.append(
                fundamental_facts_from_companyfacts(
                    companyfacts,
                    omitted_facts=omitted,
                    enrichment_client=cik_docs_client,
                    enrichment_request=enrichment_req,
                    submissions_sweep=sweep,
                )
            )
        if not found:
            holders.append(
                FundamentalHolderFacts(
                    window=window, facts=None, acceptance_by_accn=_EMPTY_ACCEPTANCE
                )
            )
            continue
        merged = functools.reduce(_merge_facts, found)
        acceptance_by_accn: Mapping[str, datetime] = (
            _resolve_acceptance_times(submissions_client, window, merged, sweeps, (start, end))
            if submissions_client is not None
            else _EMPTY_ACCEPTANCE
        )
        holders.append(
            FundamentalHolderFacts(
                window=window,
                facts=merged,
                acceptance_by_accn=acceptance_by_accn,
                company_metadata=company_metadata_from_submissions(
                    submissions_client, window.ciks, sweeps=sweeps
                ),
            )
        )
    return holders, missing_ciks


def extract_company_fundamentals_with_metadata(
    client: SecXbrlClient,
    instrument_id: str,
    *,
    start: date = XBRL_HISTORY_START,
    end: date | None = None,
) -> tuple[list[SecFundamentalPeriod] | None, tuple[SecSplitEvent, ...], SecCompanyMetadata | None]:
    """Resolve ``instrument_id`` and extract periods, splits, and SEC issuer metadata (SIC)."""
    resolved_end = end if end is not None else datetime.now(timezone.utc).date()
    windows = resolve_filers(client, instrument_id)
    holders, _ = fetch_fundamental_holders(
        client, windows, start, resolved_end, instrument_id=instrument_id
    )
    periods, splits = fundamental_periods_between(holders, instrument_id, start, resolved_end)
    return periods, splits, latest_company_metadata(holders)


def extract_company_fundamentals(
    client: SecXbrlClient,
    instrument_id: str,
    *,
    start: date = XBRL_HISTORY_START,
    end: date | None = None,
) -> tuple[list[SecFundamentalPeriod] | None, tuple[SecSplitEvent, ...]]:
    """Resolve ``instrument_id`` and extract its full annual, quarterly, and TTM history."""
    periods, splits, _ = extract_company_fundamentals_with_metadata(
        client, instrument_id, start=start, end=end
    )
    return periods, splits


def build_company_fundamentals(
    client: SecXbrlClient,
    fundamentals_store: SecFundamentalsStore,
    instruments: Collection[str],
    *,
    start: date = XBRL_HISTORY_START,
    end: date | None = None,
) -> list[FundamentalBuildResult]:
    """Extract and persist the 17-field SEC fundamental history for named ``instruments``."""
    resolved_end = end if end is not None else datetime.now(timezone.utc).date()
    results: list[FundamentalBuildResult] = []
    for raw_id in instruments:
        instrument_id = canonical_sec_instrument_id(raw_id)
        try:
            windows = resolve_filers(client, raw_id)
            holders, _ = fetch_fundamental_holders(
                client, windows, start, resolved_end, instrument_id=raw_id
            )
            periods, splits = fundamental_periods_between(holders, raw_id, start, resolved_end)
            if not periods:
                results.append(
                    FundamentalBuildResult(instrument_id, FundamentalBuildStatus.BLOCKED)
                )
                continue
            fundamentals_store.write(
                instrument_id,
                periods,
                splits,
                metadata=latest_company_metadata(holders),
                cover_shares=cover_shares_between(holders),
            )
            results.append(FundamentalBuildResult(instrument_id, FundamentalBuildStatus.BUILT))
        except SourceCannotServeInstrumentError:
            results.append(FundamentalBuildResult(instrument_id, FundamentalBuildStatus.BLOCKED))
        except SOURCE_ISOLATED_ERRORS as exc:
            error = stored_class_name(exc)
            logger.exception(
                "sec_xbrl_fundamentals_build_failed",
                extra={"instrument_id": instrument_id, "error_type": error},
                exc_info=None,
            )
            results.append(
                FundamentalBuildResult(instrument_id, FundamentalBuildStatus.FAILED, error)
            )
    return results
