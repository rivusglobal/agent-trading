"""The next SEC XBRL method: the figures of ``xbrl_job``, with the rules below changed.

Revenue also comes from ``RegulatedAndUnregulatedOperatingRevenue``. A 10-K's off-calendar flows
(its restated earlier quarters) serve the restatement check and are never a period or a value.
A revenue total is still built when the 10-K states no quarter but restated the year before, and
the comparative moved by that same ratio from a 10-Q still on the first-filed basis.
ROE bridges ``NetIncomeLoss`` and ``ProfitLoss`` across filings only when noncontrolling interest
is verified zero across the bridged periods and spans.

Only what differs is defined here; everything else is imported from ``xbrl_job``, which this
method replaces in a later release.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from rivus.adapters.sec.submission_filings import (
    CikSubmissionsSweep,
    SubmissionsPageClient,
)
from rivus.adapters.sec.symbol_ledger import FilerWindow
from rivus.adapters.sec.types import (
    SecCompanyFacts,
    SecFactEntry,
    SecTrailingTotal,
)
from rivus.adapters.sec.xbrl_client import SecXbrlClient
from rivus.adapters.sec.xbrl_equity import (
    book_value_equity_for_period,
)
from rivus.adapters.sec.xbrl_equity import (
    equity_for_roe_basis as _equity_for_roe_basis,
)
from rivus.adapters.sec.xbrl_equity import (
    has_noncontrolling_interest as _has_noncontrolling_interest,
)
from rivus.adapters.sec.xbrl_filing_facts import (
    FilingTagSpec,
    OmittedFilingRequest,
    fetch_omitted_filing_facts,
)
from rivus.adapters.sec.xbrl_filing_shares import (
    FilingSharesRequest,
    SecFilingDocumentsClient,
    fetch_filing_share_facts,
)
from rivus.adapters.sec.xbrl_job import (
    _ACCEPTED_FORMS,
    _CALENDAR_DRIFT_DAYS,
    _CFO_TAGS,
    _COVER_SHARES_TAG,
    _EARNINGS_BASES,
    _EMPTY_ACCEPTANCE,
    _EQUITY_TAGS,
    _EXCISE_ROUNDING,
    _EXCISE_TAG,
    _INSTANT_TAGS,
    _MIN_QUARTER_SPAN_DAYS,
    _NET_INCOME_TAGS,
    _PERIOD_END_TAGS,
    _PIT_REFUSAL_LOOKBACK_DAYS,
    _SHARES_TAGS,
    _TAX_INCLUSIVE_REVENUE_TAG,
    _TEMPORARY_EQUITY_TAGS,
    _WEEK_53_DRIFT_DAYS,
    _WHOLLY_OWNED_BASES,
    _XBRL_FIELD_TO_RECORD_ATTR,
    _YEAR_SPAN_DAYS,
    _days_between,
    _differs,
    _entry_accepted_at,
    _filing_key,
    _filings_disagree,
    _first_filed_spans,
    _HolderFacts,
    _latest_filed_near_before,
    _merge_facts,
    _merge_filing_shares,
    _merge_raw_facts,
    _missing_share_filing_dates,
    _own_period,
    _record,
    _record_timestamp,
    _resolve_acceptance_times,
    _RoeBasisCandidate,
    _same_filing,
    _shares_for_period,
    _shown_equal,
    _span_days,
)
from rivus.adapters.sec.xbrl_job import (
    _prior_benchmark_value as _job_prior_benchmark_value,
)
from rivus.core.market_data.fields.ingestion.sec.types import SecXbrlRecord

logger = logging.getLogger(__name__)


_REVENUE_TAGS: tuple[str, ...] = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    _TAX_INCLUSIVE_REVENUE_TAG,
    "SalesRevenueNet",
    "RevenuesNetOfInterestExpense",
    "RegulatedAndUnregulatedOperatingRevenue",
)


# Keys a 10-K's off-calendar flows (its restated quarters) apart from the filings' own periods.
_RESTATED_SUFFIX = "@10-K-quarters"


# Income-statement NCI flow tags: non-zero values prove consolidated ProfitLoss != parent
# NetIncomeLoss even when balance-sheet MinorityInterest is zero or mezzanine-classified.
_NCI_INCOME_TAGS: tuple[str, ...] = (
    "NetIncomeLossAttributableToNoncontrollingInterest",
    "NetIncomeLossAttributableToRedeemableNoncontrollingInterest",
    "NetIncomeLossAttributableToNonredeemableNoncontrollingInterest",
    "IncomeLossFromContinuingOperationsAttributableToNoncontrollingEntity",
)


_USD_TAGS: tuple[str, ...] = (
    *_PERIOD_END_TAGS,
    *_EQUITY_TAGS,
    *_REVENUE_TAGS,
    *_CFO_TAGS,
    _EXCISE_TAG,
    "MinorityInterest",
    *_TEMPORARY_EQUITY_TAGS,
    *_NCI_INCOME_TAGS,
)


# The us-gaap unit key each tag reports under (USD for money, shares for counts).
_TAG_UNIT_KEY: dict[str, str] = {
    **{tag: "USD" for tag in _USD_TAGS},
    **{tag: "shares" for tag in _SHARES_TAGS},
}


_FILING_TAG_SPEC = FilingTagSpec(
    tag_unit_key=_TAG_UNIT_KEY,
    instant_tags=_INSTANT_TAGS,
    cover_shares_tag=_COVER_SHARES_TAG,
)


def _without_gross_sales(
    facts: dict[str, list[SecFactEntry]],
) -> dict[str, list[SecFactEntry]]:
    """Drop each revenue figure that its own filing shows to include excise tax.

    The tag does not say: some filers put gross sales under the excluding-assessed-tax tag.
    """
    reported: dict[tuple[str, str, str], set[float]] = {}
    for tag in _REVENUE_TAGS:
        for e in facts[tag]:
            reported.setdefault((_filing_key(e), e["start"], e["end"]), set()).add(e["val"])
    gross: set[tuple[str, str, str, float]] = set()
    for tax in facts[_EXCISE_TAG]:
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
                for e in facts[tag]
                if (_filing_key(e), e["start"], e["end"], e["val"]) not in gross
            ]
            for tag in _REVENUE_TAGS
        },
    }


def _revenue_flows_only(facts: dict[str, list[SecFactEntry]]) -> dict[str, list[SecFactEntry]]:
    """Drop revenue and excise-tax entries filed with no ``start``: a flow has no span without it.

    Some filers tag one such figure as a point in time; it is named, not allowed to stop the series.
    """
    flows = {**facts}
    for tag in (*_REVENUE_TAGS, _EXCISE_TAG):
        flows[tag] = [e for e in facts[tag] if "start" in e]
        if dropped := [e["filed"] for e in facts[tag] if "start" not in e]:
            logger.warning(
                "sec_xbrl_flow_fact_without_start_dropped",
                extra={"tag": tag, "count": len(dropped), "filed": sorted(dropped)},
            )
    return flows


def _statement_facts(facts: dict[str, list[SecFactEntry]]) -> dict[str, list[SecFactEntry]]:
    """Only the figures a filing reports for its own periods, and per span its consolidated revenue.

    A flow ending off the filing's fiscal calendar is not one of its periods (an acquiree's or
    a pro forma year). Where one filing reports a revenue span with different values, the
    smaller ones are parts (a segment, a joint venture, a zero line) of the consolidated
    total and are dropped.
    """
    facts = _revenue_flows_only(facts)
    period_ends: dict[str, str] = {}
    for tag, entries in facts.items():
        if tag == _COVER_SHARES_TAG or tag in _TEMPORARY_EQUITY_TAGS:
            continue
        for entry in entries:
            key = _filing_key(entry)
            period_ends[key] = max(period_ends.get(key, ""), entry["end"])
    own = _consolidated(
        {tag: [e for e in es if _own_period(e, period_ends)] for tag, es in facts.items()}
    )
    quarters = _consolidated(
        {
            tag: [e for e in es if e["form"] == "10-K" and not _own_period(e, period_ends)]
            for tag, es in facts.items()
        }
    )
    return own | {f"{tag}{_RESTATED_SUFFIX}": es for tag, es in quarters.items()}


def _consolidated(facts: dict[str, list[SecFactEntry]]) -> dict[str, list[SecFactEntry]]:
    """Net revenue only, and per filing and span its largest value."""
    net = _without_gross_sales(facts)
    for tag in _REVENUE_TAGS:
        totals: dict[tuple[str, str, str], float] = {}
        for e in net[tag]:
            span_key = (_filing_key(e), e["start"], e["end"])
            totals[span_key] = max(totals.get(span_key, e["val"]), e["val"])
        net[tag] = [
            e for e in net[tag] if e["val"] == totals[(_filing_key(e), e["start"], e["end"])]
        ]
    return net


def _extract_raw_facts(companyfacts: SecCompanyFacts) -> dict[str, list[SecFactEntry]]:
    """Raw 10-Q/10-K us-gaap and dei cover-share entries from ``companyfacts``."""
    us_gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    facts: dict[str, list[SecFactEntry]] = {}
    for tag, unit_key in _TAG_UNIT_KEY.items():
        entries = us_gaap.get(tag, {}).get("units", {}).get(unit_key, [])
        facts[tag] = [e for e in entries if e.get("form") in _ACCEPTED_FORMS]
    dei = companyfacts.get("facts", {}).get("dei", {})
    cover = dei.get(_COVER_SHARES_TAG, {}).get("units", {}).get("shares", [])
    facts[_COVER_SHARES_TAG] = [e for e in cover if e.get("form") in _ACCEPTED_FORMS]
    return facts


def _finalize_facts(raw_facts: dict[str, list[SecFactEntry]]) -> dict[str, list[SecFactEntry]]:
    """Run statement filtering over us-gaap tags while keeping dei cover shares intact."""
    cover = raw_facts[_COVER_SHARES_TAG]
    facts = _statement_facts({tag: raw_facts[tag] for tag in _TAG_UNIT_KEY})
    facts[_COVER_SHARES_TAG] = cover
    return facts


def filter_us_gaap_facts(companyfacts: SecCompanyFacts) -> dict[str, list[SecFactEntry]]:
    """The us-gaap facts this job reads from 10-Q/10-K forms, as filed for their own periods."""
    return _finalize_facts(_extract_raw_facts(companyfacts))


def _with_quarters(facts: dict[str, list[SecFactEntry]], tag: str) -> list[SecFactEntry]:
    return facts.get(tag, []) + facts.get(f"{tag}{_RESTATED_SUFFIX}", [])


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
    """Whether ``prior`` is the old comparative restated the way the 10-K restated the year before.

    Only where the 10-K states no quarter of its own (those would decide). The old comparative
    must come from a 10-Q whose own year-earlier figure is still as first filed.
    """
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


def _latest_bs_in_window(
    entries: list[SecFactEntry],
    bounds: tuple[str, str],
    as_of: datetime,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> dict[str, tuple[datetime, float]]:
    """Latest instant value per ``end`` in ``[lo, hi]``, accepted by ``as_of``."""
    lo, hi = bounds
    latest: dict[str, tuple[datetime, float]] = {}
    for entry in entries:
        end = entry["end"]
        if not (lo <= end <= hi):
            continue
        entry_acc = _entry_accepted_at(entry, acceptance_by_accn)
        if entry_acc > as_of:
            continue
        val = float(entry["val"])
        prev = latest.get(end)
        if (
            prev is None
            or entry_acc > prev[0]
            or (entry_acc == prev[0] and not (abs(val) <= abs(prev[1])))
        ):
            latest[end] = (entry_acc, val)
    return latest


def _latest_flows_in_window(
    entries: list[SecFactEntry],
    bounds: tuple[str, str],
    as_of: datetime,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> dict[tuple[str, str], tuple[datetime, float]]:
    """Latest flow value per ``(start, end)`` with ``lo < end <= hi``, accepted by ``as_of``."""
    lo, hi = bounds
    latest: dict[tuple[str, str], tuple[datetime, float]] = {}
    for entry in entries:
        if "start" not in entry or not (lo < entry["end"] <= hi):
            continue
        entry_acc = _entry_accepted_at(entry, acceptance_by_accn)
        if entry_acc > as_of:
            continue
        val = float(entry["val"])
        key = (entry["start"], entry["end"])
        prev = latest.get(key)
        if (
            prev is None
            or entry_acc > prev[0]
            or (entry_acc == prev[0] and not (abs(val) <= abs(prev[1])))
        ):
            latest[key] = (entry_acc, val)
    return latest


def _has_nci_in_window(
    facts: dict[str, list[SecFactEntry]],
    window: tuple[str, str],
    as_of: datetime,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> bool:
    """Whether ``window`` shows NCI or lacks zero-NCI proof on an equity-tag switch."""
    window_start, window_end = window
    bs_lo = (date.fromisoformat(window_start) - timedelta(days=_CALENDAR_DRIFT_DAYS)).isoformat()
    hi = (date.fromisoformat(window_end) + timedelta(days=_CALENDAR_DRIFT_DAYS)).isoformat()
    bs_bounds = (bs_lo, hi)
    flow_bounds = (window_start, hi)

    nci_bs = _latest_bs_in_window(
        facts.get("MinorityInterest", []), bs_bounds, as_of, acceptance_by_accn
    )
    if any(val != 0.0 for _, val in nci_bs.values()):
        return True

    parent_eq = _latest_bs_in_window(
        facts.get("StockholdersEquity", []), bs_bounds, as_of, acceptance_by_accn
    )
    total_eq = _latest_bs_in_window(
        facts.get("StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", []),
        bs_bounds,
        as_of,
        acceptance_by_accn,
    )
    shared_eq_dates = parent_eq.keys() & total_eq.keys()
    if any(parent_eq[end][1] != total_eq[end][1] for end in shared_eq_dates):
        return True

    has_explicit_zero_nci_flow = False
    for tag in _NCI_INCOME_TAGS:
        nci_flows = _latest_flows_in_window(
            _with_quarters(facts, tag), flow_bounds, as_of, acceptance_by_accn
        )
        if any(val != 0.0 for _, val in nci_flows.values()):
            return True
        if nci_flows:
            has_explicit_zero_nci_flow = True

    parent_inc = _latest_flows_in_window(
        _with_quarters(facts, "NetIncomeLoss"), flow_bounds, as_of, acceptance_by_accn
    )
    total_inc = _latest_flows_in_window(
        _with_quarters(facts, "ProfitLoss"), flow_bounds, as_of, acceptance_by_accn
    )
    shared_inc_spans = parent_inc.keys() & total_inc.keys()
    if any(parent_inc[span][1] != total_inc[span][1] for span in shared_inc_spans):
        return True

    # If filings switch equity bases (SE <-> SE_NCI) without sharing a date, require at least one
    # explicit zero-NCI signal in the window rather than bridging blindly on absence of tags.
    if parent_eq and total_eq and not shared_eq_dates:
        return not (nci_bs or has_explicit_zero_nci_flow or shared_inc_spans)
    return False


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
        # Only a year-to-date fact starts right after a fiscal year; a lone quarter never does.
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
            # Revenue tags are different concepts: joined only once seen to be the same figure.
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


def _bridged_income_ttm_outcome(
    facts: dict[str, list[SecFactEntry]],
    tag: str,
    period_end: str,
    min_asof: datetime,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> tuple[SecTrailingTotal | None, list[tuple[str, datetime]]]:
    """Cross-tag ``NetIncomeLoss`` <-> ``ProfitLoss`` TTM built only when NCI is zero."""
    other_tag = next(other for other in _NET_INCOME_TAGS if other != tag)
    spans = {
        name: _first_filed_spans(facts.get(name, []), acceptance_by_accn)
        for name in (tag, other_tag)
    }
    built: list[SecTrailingTotal] = []
    refused: list[tuple[str, datetime]] = []
    for current in (e for e in spans[tag].values() if e["end"] == period_end):
        if _span_days(current) in _YEAR_SPAN_DAYS:
            continue
        current_acc = _entry_accepted_at(current, acceptance_by_accn)
        same_years = [
            year
            for year in spans[tag].values()
            if _span_days(year) in _YEAR_SPAN_DAYS
            and 0 < _days_between(year["end"], current["start"]) <= _CALENDAR_DRIFT_DAYS
        ]
        other_years = [
            year
            for year in spans[other_tag].values()
            if _span_days(year) in _YEAR_SPAN_DAYS
            and 0 < _days_between(year["end"], current["start"]) <= _CALENDAR_DRIFT_DAYS
        ]
        for year in other_years:
            total = float(year["val"])
            year_acc = _entry_accepted_at(year, acceptance_by_accn)
            effective_filed = max(current["filed"], year["filed"])
            effective_acc = max(current_acc, year_acc)
            # Never borrow the alternate tag when ``tag`` already has its own fiscal year on file.
            if any(_entry_accepted_at(y, acceptance_by_accn) <= effective_acc for y in same_years):
                continue
            filing_keys = {_filing_key(current), _filing_key(year)}
            if _filings_disagree(facts, (tag, other_tag), filing_keys, total):
                continue
            check_asof = max(effective_acc, min_asof)
            if _has_nci_in_window(
                facts, (year["start"], current["end"]), check_asof, acceptance_by_accn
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
                    facts, (tag, other_tag), _NET_INCOME_TAGS, (year, prior), acceptance_by_accn
                )
                if benchmark is not None and _differs(benchmark, float(prior["val"]), total):
                    logger.info(
                        "sec_xbrl_restated_year_refused",
                        extra={"tag": tag, "period_end": period_end, "filed": current["filed"]},
                    )
                    refused.append((effective_filed, effective_acc))
                    continue
                value = float(current["val"]) + total - float(prior["val"])
                built.append(SecTrailingTotal(value, effective_filed, effective_acc))
    return min(built, key=lambda total: total.accepted_at, default=None), refused


def _ttm_for_tag(
    facts: dict[str, list[SecFactEntry]],
    tag: str,
    tags: tuple[str, ...],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> SecTrailingTotal | None:
    """The earliest-buildable twelve months ending on ``period_end`` with ``tag`` current."""
    total, _ = _ttm_outcome_for_tag(facts, tag, tags, period_end, acceptance_by_accn)
    return total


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


def _roe_basis_candidates(
    facts: dict[str, list[SecFactEntry]],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime],
) -> tuple[list[_RoeBasisCandidate], list[tuple[str, datetime]]]:
    same_candidates: list[_RoeBasisCandidate] = []
    same_refused: list[tuple[str, datetime]] = []
    equities: list[tuple[str, SecFactEntry, datetime]] = []
    # Judged per period/filing as of ``accepted_at`` (strictly PIT, never global across history).
    for income_tag, equity_tag in (*_EARNINGS_BASES, *_WHOLLY_OWNED_BASES):
        wholly_owned = (income_tag, equity_tag) in _WHOLLY_OWNED_BASES
        equity_found, derived_equity = _equity_for_roe_basis(
            facts,
            equity_tag,
            period_end,
            acceptance_by_accn,
            allow_derived_parent=not wholly_owned,
        )
        if equity_found is None:
            continue
        equity_acc = _entry_accepted_at(equity_found, acceptance_by_accn)
        if not derived_equity:
            equities.append((income_tag, equity_found, equity_acc))
        income_found, tag_refused = _ttm_outcome_for_period(
            facts, (income_tag,), period_end, acceptance_by_accn
        )
        if income_found is None:
            if not tag_refused or float(equity_found["val"]) == 0.0:
                continue
            ref_asof = max(max(acc for _, acc in tag_refused), equity_acc)
            if not wholly_owned or not _has_noncontrolling_interest(
                facts, period_end, ref_asof, acceptance_by_accn
            ):
                same_refused.extend(tag_refused)
            continue
        asof = max(income_found.accepted_at, equity_acc)
        if not wholly_owned or not _has_noncontrolling_interest(
            facts, period_end, asof, acceptance_by_accn
        ):
            same_candidates.append(_RoeBasisCandidate(income_found, equity_found, derived_equity))

    earliest_same = min(
        (
            max(c.income.accepted_at, _entry_accepted_at(c.equity, acceptance_by_accn))
            for c in same_candidates
        ),
        default=None,
    )
    earliest_same_refusal = min((acc for _, acc in same_refused), default=None)

    bridged_candidates: list[_RoeBasisCandidate] = []
    bridged_refused: list[tuple[str, datetime]] = []
    for income_tag, equity_found, equity_acc in equities:
        income_found, tag_refused = _bridged_income_ttm_outcome(
            facts, income_tag, period_end, equity_acc, acceptance_by_accn
        )
        if income_found is not None:
            asof = max(income_found.accepted_at, equity_acc)
            if earliest_same is not None and earliest_same <= asof:
                continue
            if earliest_same_refusal is not None and earliest_same_refusal <= asof:
                continue
            bridged_candidates.append(_RoeBasisCandidate(income_found, equity_found))
        elif tag_refused and float(equity_found["val"]) != 0.0:
            bridged_refused.extend(tag_refused)
    return [*same_candidates, *bridged_candidates], [*same_refused, *bridged_refused]


def _period_values_with_refusals(
    facts: dict[str, list[SecFactEntry]],
    instrument_id: str,
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> tuple[dict[str, tuple[float, str, datetime]], dict[str, tuple[date, datetime]]]:
    """Return ``(values, pit_refusals)`` for ``period_end``."""
    values: dict[str, tuple[float, str, datetime]] = {}
    pit_refusals: dict[str, tuple[date, datetime]] = {}
    shares_entry = _shares_for_period(facts, instrument_id, period_end, acceptance_by_accn)
    shares_acc = (
        _entry_accepted_at(shares_entry, acceptance_by_accn) if shares_entry is not None else None
    )
    if shares_entry is not None and shares_acc is not None:
        values["shares_outstanding"] = (
            float(shares_entry["val"]),
            shares_entry["filed"],
            shares_acc,
        )

    sales_total, sales_refused = _revenue_ttm_outcome_for_period(
        facts, period_end, acceptance_by_accn
    )
    cfo_total, cfo_refused = _ttm_outcome_for_period(
        facts, _CFO_TAGS, period_end, acceptance_by_accn
    )
    for attr, total, refused_list in (
        ("sales_ps", sales_total, sales_refused),
        ("cfo_ps", cfo_total, cfo_refused),
    ):
        if total is not None and shares_entry is not None and shares_acc is not None:
            filed = max(total.filed, shares_entry["filed"])
            accepted_at = max(total.accepted_at, shares_acc)
            values[attr] = (total.value / float(shares_entry["val"]), filed, accepted_at)
        elif total is None and shares_entry is not None and refused_list:
            ref_filed, ref_acc = max(refused_list, key=lambda item: (item[1], item[0]))
            pit_refusals[attr] = (date.fromisoformat(ref_filed), ref_acc)

    basis_candidates, roe_refused = _roe_basis_candidates(facts, period_end, acceptance_by_accn)
    basis = min(
        basis_candidates,
        key=lambda c: (
            max(c.income.accepted_at, _entry_accepted_at(c.equity, acceptance_by_accn)),
            c.derived_equity,
        ),
        default=None,
    )
    bv_equity_entry = book_value_equity_for_period(
        facts,
        period_end,
        None if basis is None else basis.equity,
        acceptance_by_accn,
    )
    if (
        bv_equity_entry is not None
        and float(bv_equity_entry["val"]) != 0
        and shares_entry is not None
        and shares_acc is not None
    ):
        bv_acc = _entry_accepted_at(bv_equity_entry, acceptance_by_accn)
        filed = max(bv_equity_entry["filed"], shares_entry["filed"])
        values["book_value_ps"] = (
            float(bv_equity_entry["val"]) / float(shares_entry["val"]),
            filed,
            max(bv_acc, shares_acc),
        )
    if basis is not None:
        if float(basis.equity["val"]) != 0:
            roe_acc = _entry_accepted_at(basis.equity, acceptance_by_accn)
            filed = max(basis.income.filed, basis.equity["filed"])
            values["roe"] = (
                basis.income.value / float(basis.equity["val"]),
                filed,
                max(basis.income.accepted_at, roe_acc),
            )
    elif roe_refused:
        ref_filed, ref_acc = max(roe_refused, key=lambda item: (item[1], item[0]))
        pit_refusals["roe"] = (date.fromisoformat(ref_filed), ref_acc)

    if absent := sorted(set(_XBRL_FIELD_TO_RECORD_ATTR.values()) - values.keys()):
        logger.info(
            "sec_xbrl_period_excluded",
            extra={"period_end": period_end, "instrument_id": instrument_id, "absent": absent},
        )
    return values, pit_refusals


def _period_values(
    facts: dict[str, list[SecFactEntry]],
    instrument_id: str,
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> dict[str, tuple[float, str, datetime]]:
    """Attribute -> (value, latest filed date, latest accepted_at UTC), for buildable fields."""
    values, _ = _period_values_with_refusals(facts, instrument_id, period_end, acceptance_by_accn)
    return values


def build_period_record(
    facts: dict[str, list[SecFactEntry]],
    instrument_id: str,
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> SecXbrlRecord | None:
    """Everything buildable for ``period_end``, stamped when all of it was public."""
    values = _period_values(facts, instrument_id, period_end, acceptance_by_accn)
    if not values:
        return None
    filed = max(f for _, f, _ in values.values())
    accepted_at = max(acc for _, _, acc in values.values())
    return _record(
        instrument_id, period_end, filed, accepted_at, {k: v for k, (v, _, _) in values.items()}
    )


def _records_for_instrument(
    facts: dict[str, list[SecFactEntry]],
    instrument_id: str,
    start: date,
    end: date,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> list[SecXbrlRecord]:
    """Acceptance-time-ascending records holding the values first public at each instant."""
    period_ends = sorted(
        {
            e["end"]
            for tag in _PERIOD_END_TAGS
            for e in facts.get(tag, [])
            if start <= date.fromisoformat(e["end"]) <= end
        }
    )
    by_stamp: dict[datetime, tuple[str, str, dict[str, float]]] = {}
    shown_from: dict[str, datetime] = {}
    for period_end in reversed(period_ends):
        values = _period_values(facts, instrument_id, period_end, acceptance_by_accn)
        absent = sorted(set(_XBRL_FIELD_TO_RECORD_ATTR.values()) - values.keys())
        if absent and period_end == period_ends[-1]:
            logger.warning(
                "sec_xbrl_latest_period_incomplete",
                extra={"instrument_id": instrument_id, "period_end": period_end, "absent": absent},
            )
        for attr, (value, filed, accepted_at) in values.items():
            claimed = by_stamp.get(accepted_at)
            # An acceptance instant belongs to its newest period: an older one never fills its gaps.
            if (attr in shown_from and accepted_at >= shown_from[attr]) or (
                claimed is not None and claimed[0] != period_end
            ):
                logger.info(
                    "sec_xbrl_older_period_superseded",
                    extra={"instrument_id": instrument_id, "period_end": period_end, "field": attr},
                )
                continue
            shown_from[attr] = accepted_at
            if claimed is None:
                by_stamp[accepted_at] = (period_end, filed, {attr: value})
            else:
                claimed_end, claimed_filed, claimed_vals = claimed
                claimed_vals[attr] = value
                if filed > claimed_filed:
                    by_stamp[accepted_at] = (claimed_end, filed, claimed_vals)
    return [
        _record(instrument_id, period_end, filed, accepted_at, values)
        for accepted_at, (period_end, filed, values) in sorted(by_stamp.items())
    ]


@dataclass(frozen=True)
class _CikShareFallback:
    """Context for optional Archives share-count recovery on one CIK."""

    docs_client: SecFilingDocumentsClient | None
    cik: int
    window: FilerWindow
    bounds: tuple[date, date]
    sweep: CikSubmissionsSweep | None


def _facts_from_companyfacts(
    companyfacts: SecCompanyFacts,
    omitted_facts: dict[str, list[SecFactEntry]] | None,
    share_fallback: _CikShareFallback,
) -> dict[str, list[SecFactEntry]]:
    """Filter one CIK's companyfacts (plus omitted-filing and missing-share fallbacks)."""
    raw_facts = _extract_raw_facts(companyfacts)
    if omitted_facts is not None:
        raw_facts = _merge_raw_facts(raw_facts, omitted_facts)
    facts = _finalize_facts(raw_facts)
    docs_client = share_fallback.docs_client
    if docs_client is not None:
        start, end = share_fallback.bounds
        missing_dates = _missing_share_filing_dates(facts, share_fallback.window, start, end)
        if missing_dates:
            extra_shares = fetch_filing_share_facts(
                docs_client,
                request=FilingSharesRequest(
                    cik=share_fallback.cik,
                    filing_dates=missing_dates,
                    accepted_forms=_ACCEPTED_FORMS,
                    share_tags=_SHARES_TAGS,
                ),
                submissions_sweep=share_fallback.sweep,
            )
            facts = _merge_filing_shares(facts, extra_shares)
    return facts


def _filer_facts(
    client: SecXbrlClient, window: FilerWindow, start: date, end: date
) -> tuple[_HolderFacts, list[int]]:
    """One holder's facts + per-accession acceptance map, and its CIKs without companyfacts."""
    found: list[dict[str, list[SecFactEntry]]] = []
    missing: list[int] = []
    sweeps: dict[int, CikSubmissionsSweep] = {}
    submissions_client = client if isinstance(client, SubmissionsPageClient) else None
    docs_client = client if isinstance(client, SecFilingDocumentsClient) else None

    for cik in window.ciks:
        companyfacts = client.fetch_companyfacts(cik)
        if companyfacts is None:
            missing.append(cik)
            continue
        sweep = (
            CikSubmissionsSweep(submissions_client, cik) if submissions_client is not None else None
        )
        if sweep is not None:
            sweeps[cik] = sweep
        omitted_facts = (
            fetch_omitted_filing_facts(
                docs_client,
                cik=cik,
                companyfacts=companyfacts,
                request=OmittedFilingRequest(
                    window=window,
                    start=start,
                    end=end,
                    accepted_forms=_ACCEPTED_FORMS,
                    tags=_FILING_TAG_SPEC,
                ),
                submissions_sweep=sweep,
            )
            if docs_client is not None
            else None
        )
        found.append(
            _facts_from_companyfacts(
                companyfacts,
                omitted_facts,
                _CikShareFallback(docs_client, cik, window, (start, end), sweep),
            )
        )

    if not found:
        empty = _HolderFacts(window=window, facts=None, acceptance_by_accn=_EMPTY_ACCEPTANCE)
        return empty, missing

    merged = functools.reduce(_merge_facts, found)
    acceptance_by_accn: Mapping[str, datetime] = (
        _resolve_acceptance_times(submissions_client, window, merged, sweeps, (start, end))
        if submissions_client is not None
        else _EMPTY_ACCEPTANCE
    )
    return _HolderFacts(window=window, facts=merged, acceptance_by_accn=acceptance_by_accn), missing


def _records_between(
    holders: list[_HolderFacts],
    instrument_id: str,
    start: date,
    end: date,
) -> list[SecXbrlRecord] | None:
    """Each holder's records dated inside its window, strictly increasing by ``accepted_at``;
    ``None`` when no holder has facts.
    """
    if all(holder.facts is None for holder in holders):
        return None
    kept: list[SecXbrlRecord] = []
    next_holder_earliest: datetime | None = None
    for holder in reversed(holders):
        if holder.facts is None:
            continue
        holder_records = [
            record
            for record in _records_for_instrument(
                holder.facts, instrument_id, start, end, holder.acceptance_by_accn
            )
            if holder.window.covers(record.filing_date)
        ]
        surviving: list[SecXbrlRecord] = []
        for record in holder_records:
            record_ts = _record_timestamp(record)
            if next_holder_earliest is not None and record_ts >= next_holder_earliest:
                logger.info(
                    "sec_xbrl_earlier_holder_record_superseded",
                    extra={
                        "instrument_id": instrument_id,
                        "cik": holder.window.cik,
                        "filing_date": record.filing_date.isoformat(),
                        "accepted_at": record_ts.isoformat(),
                    },
                )
                continue
            surviving.append(record)
        if surviving:
            kept.extend(surviving)
            earliest_here = _record_timestamp(surviving[0])
            next_holder_earliest = (
                earliest_here
                if next_holder_earliest is None
                else min(next_holder_earliest, earliest_here)
            )
    return sorted(kept, key=_record_timestamp)


def _holder_facts(
    client: SecXbrlClient, windows: tuple[FilerWindow, ...], start: date, end: date
) -> tuple[list[_HolderFacts], list[int]]:
    """Every holder's facts and acceptance map, and the CIKs that had none."""
    fetched = [_filer_facts(client, window, start, end) for window in windows]
    return (
        [holder for holder, _ in fetched],
        [cik for _, missing in fetched for cik in missing],
    )


def _latest_pit_refusals(
    holders: list[_HolderFacts],
    instrument_id: str,
    start: date,
    end: date,
) -> dict[str, tuple[date, datetime]]:
    """Deliberate PIT refusals on the latest evaluated filing per active holder up to ``end``."""
    eval_start = min(start, end - timedelta(days=_PIT_REFUSAL_LOOKBACK_DAYS))
    refusals: dict[str, tuple[date, datetime]] = {}
    for holder in reversed(holders):
        if holder.facts is None:
            continue
        period_ends = sorted(
            {
                e["end"]
                for tag in _PERIOD_END_TAGS
                for e in holder.facts.get(tag, [])
                if eval_start <= date.fromisoformat(e["end"]) <= end
            }
        )
        for period_end in reversed(period_ends):
            values, period_refusals = _period_values_with_refusals(
                holder.facts, instrument_id, period_end, holder.acceptance_by_accn
            )
            covered_refusals = {
                attr: (filed_date, acc_at)
                for attr, (filed_date, acc_at) in period_refusals.items()
                if holder.window.covers(filed_date) and filed_date <= end
            }
            covered_values = any(
                holder.window.covers(date.fromisoformat(filed)) and date.fromisoformat(filed) <= end
                for _, filed, _ in values.values()
            )
            if covered_refusals or covered_values:
                for attr, pair in covered_refusals.items():
                    refusals.setdefault(attr, pair)
                break
    return refusals


def instrument_records_with_pit_refusals(
    client: SecXbrlClient,
    windows: tuple[FilerWindow, ...],
    instrument_id: str,
    start: date,
    end: date,
) -> tuple[list[SecXbrlRecord] | None, list[int], dict[str, tuple[date, datetime]]]:
    """Like :func:`instrument_records`, also returning deliberate latest-period PIT refusals."""
    holders, missing = _holder_facts(client, windows, start, end)
    records = _records_between(holders, instrument_id, start, end)
    pit_refusals = (
        _latest_pit_refusals(holders, instrument_id, start, end) if records is not None else {}
    )
    return records, missing, pit_refusals
