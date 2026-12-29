"""SEC EDGAR XBRL fundamentals ingestion job (QUARTERLY / FFILL).

Point-in-time contract: every value is stamped with the LATEST SEC UTC
``acceptanceDateTime`` among the facts it is computed from (resolved per accession
from the submissions feed, falling back to ``23:59 America/New_York`` -> UTC when
blank or absent, never ``20:00 UTC`` and NEVER the fiscal ``period_end``). A
quarter-end value that is not accepted until weeks later must not be visible on the
quarter-end date, and an after-hours 10-Q/10-K is never visible at the 16:00 ET close.
Each field is stamped and present on its own, so a flow that cannot be built never
hides book value. Idempotent on re-run.

Duration-fact disambiguation: SEC companyfacts can carry several entries sharing
one ``end`` — a true single quarter alongside a YTD/cumulative figure, or a
comparative column repeated in a later filing. :func:`select_fact_entry` takes the
first-accepted copy, and among entries accepted at the same instant the shortest
start-to-end span. A share count 100x or more away from its own filing's cover page
(without one, from both the latest cover page and earlier filings) is a scale error
or a shell's shares: refused, logged, never stored.
Across alternate tags the earliest acceptance wins too, so a primary tag first
seen in a later filing never delays a period; tag order only breaks same-instant ties.
SEC's ``frame`` tag is ignored: it marks the last-filed copy.

Net income, CFO and revenue are TRAILING TWELVE MONTHS ending on the period
end: the year itself, or year-to-date + prior fiscal year - the prior
year-to-date printed in the SAME filing as the current one. Spans are never mixed
or annualised. If that comparative differs from the figure on file by the year's
filing date (including a 10-K's reconciled quarterly breakdown), the year on file
may predate the restatement: the total is refused. The year may sit
under an alternate tag unless either filing reports both tags differently; a
revenue tag is bridged only once both have reported one span alike.

Validation-before-division (charter: no ``try/except`` around deterministic
math): a value is stored only when all of its own facts are present and its
denominator is usable; otherwise that field is absent and logged.

One value per acceptance instant and field (the store appends strictly increasing
timestamps): the newest period wins, and an older period accepted on or after a newer
one's instant (including re-accepted historical filings) is never shown over it, nor
in place of a field the newer one lacks.

Only a filing's own statement figures are read: a flow must end on the filing's period
end or a whole number of years before it (an acquiree's or pro forma year does not). A
revenue figure that is another one of the same filing and span plus that filing's excise
tax is gross sales and is dropped, whatever its tag says. Of the other different values the
consolidated total is the largest; the smaller ones are its parts.
Series are ``xbrl_``-prefixed and never blended with a vendor's same-named field: methodology and
restatement timing differ.
"""

from __future__ import annotations

import functools
import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import median

from rivus.adapters.sec.constant import (
    SEC_XBRL_OUTCOME_SCHEMA_VERSION,
    XBRL_BOOK_VALUE_PS,
    XBRL_CFO_PS,
    XBRL_FETCH_FIELD_ID,
    XBRL_FUNDAMENTAL_FIELD_NAMES,
    XBRL_ROE,
    XBRL_SALES_PS,
    XBRL_SHARES_OUTSTANDING,
)
from rivus.adapters.sec.submission_filings import (
    CikSubmissionsSweep,
    SubmissionsPageClient,
    overflow_pages_for_window,
)
from rivus.adapters.sec.symbol_ledger import FilerWindow
from rivus.adapters.sec.types import (
    SecCompanyFacts,
    SecFactEntry,
    SecFilingArrays,
    SecTrailingTotal,
)
from rivus.adapters.sec.xbrl_client import SecXbrlClient, shared_sec_edgar_client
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
from rivus.adapters.sec.xbrl_outcomes import (
    NO_VALID_OBSERVATIONS_REASON,
    PIT_REFUSED_NO_PRIOR_SERIES_REASON,
    STALE_METHODOLOGY_REASON,
    SecXbrlFieldOutcome,
    SecXbrlInstrumentOutcome,
    bound_reason,
    sec_xbrl_outcomes_dir,
    write_sec_xbrl_outcome,
)
from rivus.adapters.sec.xbrl_source import xbrl_field_definitions
from rivus.core.market_data.catalog.canonical import canonical_field_instrument_id
from rivus.core.market_data.catalog.field_client_availability import (
    FieldPitExclusion,
    PitExclusionReason,
)
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.store import FieldStore
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import CLIENT_SEC_XBRL
from rivus.core.market_data.fields.ingestion.errors import (
    SourceCannotServeInstrumentError,
    StaleMethodologySeriesError,
)
from rivus.core.market_data.fields.ingestion.field.filing_observations import (
    acceptance_timestamp,
    end_of_filing_day_timestamp,
    observations_for_field,
)
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    capture_field_series_writes,
    read_full_series,
    write_field_series,
)
from rivus.core.market_data.fields.ingestion.sec.types import SecXbrlRecord
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
    windowed_job_scope,
)

logger = logging.getLogger(__name__)


# EDGAR's first XBRL filings are from 2009.
XBRL_HISTORY_START = date(2000, 1, 1)
_EDGAR_XBRL_START = date(2009, 1, 1)
_ACCEPTANCE_LOOKBACK_DAYS = 450
_ACCEPTANCE_LOOKAHEAD_DAYS = 120
_PIT_REFUSAL_LOOKBACK_DAYS = 200
_OVERFLOW_BOUNDARY_BUFFER_DAYS = 3
_EMPTY_ACCEPTANCE: Mapping[str, datetime] = {}

# SEC us-gaap tags the job reads, per field, in PREFERENCE order: it decides between tags first
# accepted at the same instant, so a filer's primary tag is never displaced within a filing. Every
# alternate is a real reported fact of the same filing; nothing is estimated. A period with no
# fact under ANY alternate is still skipped.
# ROE pairs a net-income tag with the equity tag of the SAME basis, so one record never mixes
# bases: parent income over parent equity, else total income over total (noncontrolling-
# interest-inclusive) equity, which is what filers such as XOM, PG and UNH report.
_EQUITY_PARENT_TAG = "StockholdersEquity"
_EQUITY_TOTAL_TAG = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
# Mezzanine/temporary equity sits outside permanent SE_NCI (ASC 480-10-S99); tracked only to
# refuse subtraction if a filer duplicates a mezzanine amount into MinorityInterest.
_TEMPORARY_EQUITY_TAGS: tuple[str, ...] = (
    "TemporaryEquityCarryingAmountIncludingPortionAttributableToNoncontrollingInterests",
    "TemporaryEquityCarryingAmountAttributableToParent",
    "RedeemableNoncontrollingInterestEquityCarryingAmount",
    "RedeemableNoncontrollingInterestEquityCommonCarryingAmount",
)
_EARNINGS_BASES: tuple[tuple[str, str], ...] = (
    ("NetIncomeLoss", _EQUITY_PARENT_TAG),
    ("ProfitLoss", _EQUITY_TOTAL_TAG),
)
# When a period/filing shows no noncontrolling interest, parent and total bases coincide.
_WHOLLY_OWNED_BASES: tuple[tuple[str, str], ...] = (
    ("ProfitLoss", _EQUITY_PARENT_TAG),
    ("NetIncomeLoss", _EQUITY_TOTAL_TAG),
)
_NET_INCOME_TAGS: tuple[str, ...] = tuple(income for income, _ in _EARNINGS_BASES)
_EQUITY_TAGS: tuple[str, ...] = tuple(equity for _, equity in _EARNINGS_BASES)
_INSTANT_TAGS: frozenset[str] = frozenset(
    {*_EQUITY_TAGS, "MinorityInterest", *_TEMPORARY_EQUITY_TAGS}
)
# Names the periods only: some filers reported no other income tag for years. Never a value.
_PERIOD_ONLY_INCOME_TAG = "NetIncomeLossAvailableToCommonStockholdersBasic"
_PERIOD_END_TAGS: tuple[str, ...] = (*_NET_INCOME_TAGS, _PERIOD_ONLY_INCOME_TAG)
_SHARES_TAGS: tuple[str, ...] = (
    "WeightedAverageNumberOfSharesOutstandingBasic",
    "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
    "WeightedAverageNumberOfSharesIssuedBasic",
)
_TAX_INCLUSIVE_REVENUE_TAG = "RevenueFromContractWithCustomerIncludingAssessedTax"
_REVENUE_TAGS: tuple[str, ...] = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    _TAX_INCLUSIVE_REVENUE_TAG,
    "SalesRevenueNet",
    "RevenuesNetOfInterestExpense",
)
_EXCISE_TAG = "ExciseAndSalesTaxes"
# Gross less excise misses net by no more than this share of gross: each figure is rounded.
_EXCISE_ROUNDING = 0.001
_CFO_TAGS: tuple[str, ...] = (
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
)

# dei cover-page count, read only to check the scale of the weighted-average counts.
_COVER_SHARES_TAG = "EntityCommonStockSharesOutstanding"
# Real counts of one filer agree within this factor; unit errors are 1,000x and up.
_SHARE_SCALE_LIMIT = 100.0

_USD_TAGS: tuple[str, ...] = (
    *_PERIOD_END_TAGS,
    *_EQUITY_TAGS,
    *_REVENUE_TAGS,
    *_CFO_TAGS,
    _EXCISE_TAG,
    "MinorityInterest",
    *_TEMPORARY_EQUITY_TAGS,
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

# A fiscal year is 52 or 53 weeks, or a calendar year.
_YEAR_SPAN_DAYS = range(350, 381)
# Minimum sub-span length accepted in a 10-K quarterly breakdown (excludes footnote stubs).
_MIN_QUARTER_SPAN_DAYS = 45
# Slack between a year's end and the next year-to-date start, and between two starts.
_CALENDAR_DRIFT_DAYS = 7
_DAYS_PER_YEAR = 365.25
# A 53-week year makes one year-to-date a week longer than its prior-year twin.
_WEEK_53_DRIFT_DAYS = 10
# Figures this close, as a share of the largest of them and the year, are one basis.
_SAME_BASIS_TOLERANCE = 0.02

# Only periodic reports are ingested (exclude 8-K, S-1, etc.).
_ACCEPTED_FORMS: frozenset[str] = frozenset({"10-Q", "10-K"})

# Maps each xbrl_* field name to the SecXbrlRecord attribute carrying its value.
_XBRL_FIELD_TO_RECORD_ATTR: dict[str, str] = {
    XBRL_ROE: "roe",
    XBRL_BOOK_VALUE_PS: "book_value_ps",
    XBRL_CFO_PS: "cfo_ps",
    XBRL_SALES_PS: "sales_ps",
    XBRL_SHARES_OUTSTANDING: "shares_outstanding",
}


@dataclass(frozen=True)
class _HolderFacts:
    window: FilerWindow
    facts: dict[str, list[SecFactEntry]] | None
    acceptance_by_accn: Mapping[str, datetime]


def _filing_key(entry: SecFactEntry) -> str:
    """Intra-filing identity key: accession number when present, else filing date."""
    return entry.get("accn") or entry["filed"]


def _same_filing(first: SecFactEntry, second: SecFactEntry) -> bool:
    """Whether two fact entries belong to the same filing."""
    first_accn = first.get("accn")
    second_accn = second.get("accn")
    if first_accn and second_accn:
        return first_accn == second_accn
    return first["filed"] == second["filed"]


def _entry_accepted_at(entry: SecFactEntry, acceptance_by_accn: Mapping[str, datetime]) -> datetime:
    """UTC availability instant for one fact entry (zero-lookahead fallback when absent)."""
    accn = entry.get("accn")
    if accn:
        accepted = acceptance_by_accn.get(accn)
        if accepted is not None:
            return accepted
    return end_of_filing_day_timestamp(date.fromisoformat(entry["filed"]))


def _on_or_before_filing(
    entry: SecFactEntry, ref: SecFactEntry, acceptance_by_accn: Mapping[str, datetime]
) -> bool:
    if _same_filing(entry, ref):
        return True
    if entry["filed"] != ref["filed"]:
        return entry["filed"] < ref["filed"]
    return _entry_accepted_at(entry, acceptance_by_accn) <= _entry_accepted_at(
        ref, acceptance_by_accn
    )


def _strictly_before_filing(
    entry: SecFactEntry, ref: SecFactEntry, acceptance_by_accn: Mapping[str, datetime]
) -> bool:
    if _same_filing(entry, ref):
        return False
    if entry["filed"] != ref["filed"]:
        return entry["filed"] < ref["filed"]
    return _entry_accepted_at(entry, acceptance_by_accn) < _entry_accepted_at(
        ref, acceptance_by_accn
    )


def _record_timestamp(record: SecXbrlRecord) -> datetime:
    if record.accepted_at is not None:
        return record.accepted_at
    return end_of_filing_day_timestamp(record.filing_date)


def _merge_facts(
    older: dict[str, list[SecFactEntry]], newer: dict[str, list[SecFactEntry]]
) -> dict[str, list[SecFactEntry]]:
    """Per tag, the predecessor registrant's entries followed by the successor's."""
    return {tag: older[tag] + newer[tag] for tag in newer}


def _on_filing_calendar(entry: SecFactEntry, period_end: str) -> bool:
    """Whether ``entry`` ends on its filing's period end or a whole number of years before it."""
    days = _days_between(entry["end"], period_end)
    return abs(days - round(days / _DAYS_PER_YEAR) * _DAYS_PER_YEAR) <= _CALENDAR_DRIFT_DAYS


def _own_period(entry: SecFactEntry, period_ends: dict[str, str]) -> bool:
    return "start" not in entry or _on_filing_calendar(entry, period_ends[_filing_key(entry)])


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
    own = _without_gross_sales(
        {tag: [e for e in es if _own_period(e, period_ends)] for tag, es in facts.items()}
    )
    for tag in _REVENUE_TAGS:
        totals: dict[tuple[str, str, str], float] = {}
        for e in own[tag]:
            span_key = (_filing_key(e), e["start"], e["end"])
            totals[span_key] = max(totals.get(span_key, e["val"]), e["val"])
        own[tag] = [
            e for e in own[tag] if e["val"] == totals[(_filing_key(e), e["start"], e["end"])]
        ]
    return own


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


def _merge_raw_facts(
    existing: dict[str, list[SecFactEntry]], extra: dict[str, list[SecFactEntry]]
) -> dict[str, list[SecFactEntry]]:
    """Merge Archives-recovered facts into raw companyfacts, deduplicating exact rows."""
    merged: dict[str, list[SecFactEntry]] = {}
    for tag, entries in existing.items():
        combined = list(entries)
        seen = {
            (e.get("accn"), e.get("start"), e["end"], float(e["val"]), e["filed"], e["form"])
            for e in combined
        }
        for entry in extra.get(tag, []):
            key = (
                entry.get("accn"),
                entry.get("start"),
                entry["end"],
                float(entry["val"]),
                entry["filed"],
                entry["form"],
            )
            if key not in seen:
                seen.add(key)
                combined.append(entry)
        merged[tag] = combined
    return merged


def filter_us_gaap_facts(companyfacts: SecCompanyFacts) -> dict[str, list[SecFactEntry]]:
    """The us-gaap facts this job reads from 10-Q/10-K forms, as filed for their own periods."""
    return _finalize_facts(_extract_raw_facts(companyfacts))


def _days_between(first: str, second: str) -> int:
    return (date.fromisoformat(second) - date.fromisoformat(first)).days


def _span_days(entry: SecFactEntry) -> int:
    return _days_between(entry["start"], entry["end"])


def select_fact_entry(
    entries: list[SecFactEntry],
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> SecFactEntry | None:
    """Disambiguate multiple entries sharing one ``end`` (see module docstring)."""
    return min(
        entries,
        key=lambda e: (
            _entry_accepted_at(e, acceptance_by_accn),
            _span_days(e) if "start" in e else 0,
        ),
        default=None,
    )


def _entry_for_period(
    facts: dict[str, list[SecFactEntry]],
    tags: tuple[str, ...],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> SecFactEntry | None:
    """The earliest-accepted entry ending on ``period_end``; ``tags`` order breaks ties."""
    per_tag = (
        select_fact_entry(
            [e for e in facts.get(tag, []) if e.get("end") == period_end],
            acceptance_by_accn,
        )
        for tag in tags
    )
    return min(
        (e for e in per_tag if e),
        key=lambda e: _entry_accepted_at(e, acceptance_by_accn),
        default=None,
    )


def _share_references(
    facts: dict[str, list[SecFactEntry]],
    entry: SecFactEntry,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> list[float]:
    """What a share count is checked against, using nothing accepted later.

    The same filing's cover page decides alone: earlier filings may be a shell's. Without one,
    the latest cover page and the median of earlier filings.
    """
    cover_all = [e for e in facts.get(_COVER_SHARES_TAG, []) if e["val"] > 0]
    if own := [float(e["val"]) for e in cover_all if _same_filing(e, entry)]:
        return own
    entry_acc = _entry_accepted_at(entry, acceptance_by_accn)
    cover = [e for e in cover_all if _entry_accepted_at(e, acceptance_by_accn) <= entry_acc]
    earlier = [
        float(e["val"])
        for tag in _SHARES_TAGS
        for e in facts.get(tag, [])
        if e["val"] > 0
        and not _same_filing(e, entry)
        and _entry_accepted_at(e, acceptance_by_accn) < entry_acc
    ]
    references = (
        [float(max(cover, key=lambda e: _entry_accepted_at(e, acceptance_by_accn))["val"])]
        if cover
        else []
    )
    return references + ([median(earlier)] if earlier else [])


def _plausible_share_count(
    facts: dict[str, list[SecFactEntry]],
    entry: SecFactEntry,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> bool:
    shares = float(entry["val"])
    if shares <= 0:
        return False
    references = _share_references(facts, entry, acceptance_by_accn)
    return not references or any(
        max(shares / reference, reference / shares) < _SHARE_SCALE_LIMIT for reference in references
    )


def _shares_for_period(
    facts: dict[str, list[SecFactEntry]],
    instrument_id: str,
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> SecFactEntry | None:
    """The first-accepted plausible share count; each refused one accepted before it is reported."""
    ranked = sorted(
        (
            (
                _entry_accepted_at(entry, acceptance_by_accn),
                rank,
                _span_days(entry) if "start" in entry else 0,
                tag,
                entry,
            )
            for rank, tag in enumerate(_SHARES_TAGS)
            for entry in facts.get(tag, [])
            if entry["end"] == period_end
        ),
        key=lambda row: row[:3],
    )
    for _, _, _, tag, entry in ranked:
        if _plausible_share_count(facts, entry, acceptance_by_accn):
            return entry
        logger.warning(
            "sec_xbrl_share_count_refused",
            extra={
                "instrument_id": instrument_id,
                "period_end": period_end,
                "tag": tag,
                "filed": entry["filed"],
                "value": entry["val"],
                "references": _share_references(facts, entry, acceptance_by_accn),
            },
        )
    return None


def _first_filed_spans(
    entries: list[SecFactEntry],
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> dict[tuple[str, str], SecFactEntry]:
    spans: dict[tuple[str, str], SecFactEntry] = {}
    for entry in sorted(entries, key=lambda e: _entry_accepted_at(e, acceptance_by_accn)):
        if "start" in entry:
            spans.setdefault((entry["start"], entry["end"]), entry)
    return spans


def _differs(first: float, second: float, year: float) -> bool:
    scale = max(abs(first), abs(second), abs(year))
    return abs(first - second) > _SAME_BASIS_TOLERANCE * scale


def _latest_filed_near_before(
    entries: Iterable[SecFactEntry],
    span: SecFactEntry,
    *,
    max_ref: SecFactEntry,
    strictly_before_ref: SecFactEntry,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> SecFactEntry | None:
    """Latest entry matching ``span`` on/before ``max_ref`` and before ``strictly_before_ref``."""
    matches = [
        entry
        for entry in entries
        if "start" in entry
        and _on_or_before_filing(entry, max_ref, acceptance_by_accn)
        and _strictly_before_filing(entry, strictly_before_ref, acceptance_by_accn)
        and abs(_days_between(span["start"], entry["start"])) <= _CALENDAR_DRIFT_DAYS
        and abs(_days_between(span["end"], entry["end"])) <= _CALENDAR_DRIFT_DAYS
    ]
    return max(
        matches,
        key=lambda e: (e["filed"], _entry_accepted_at(e, acceptance_by_accn)),
        default=None,
    )


def _contiguous_span_sums(
    sub_spans: list[tuple[str, str, float]],
    target_start: str,
    target_end: str,
    *,
    min_parts: int,
) -> list[float]:
    """Sums of contiguous non-overlapping chains in ``sub_spans`` covering ``target``."""
    sums: list[float] = []

    def walk(curr_end: str, running: float, count: int) -> None:
        if count >= min_parts and abs(_days_between(curr_end, target_end)) <= _CALENDAR_DRIFT_DAYS:
            sums.append(running)
            return
        if _days_between(curr_end, target_end) < -_CALENDAR_DRIFT_DAYS:
            return
        for start, end, val in sub_spans:
            gap = _days_between(curr_end, start)
            if (
                0 < gap <= _CALENDAR_DRIFT_DAYS
                and _days_between(end, target_end) >= -_CALENDAR_DRIFT_DAYS
            ):
                walk(end, running + val, count + 1)

    for start, end, val in sub_spans:
        if (
            abs(_days_between(target_start, start)) <= _CALENDAR_DRIFT_DAYS
            and _days_between(end, target_end) >= -_CALENDAR_DRIFT_DAYS
        ):
            walk(end, val, 1)
    return sums


def _ten_k_quarterly_table_value(
    entries: list[SecFactEntry],
    year: SecFactEntry,
    prior: SecFactEntry,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
    *,
    allow_complement: bool = True,
) -> float | None:
    """Reconciled 10-K prior-YTD value from prefix sub-spans or ``year - remainder``."""
    if not _strictly_before_filing(year, prior, acceptance_by_accn):
        return None
    prior_span = _span_days(prior)
    year_val = float(year["val"])
    by_span: dict[tuple[str, str], set[float]] = {}
    for entry in entries:
        if not _same_filing(entry, year) or "start" not in entry:
            continue
        span_days = _span_days(entry)
        if span_days < _MIN_QUARTER_SPAN_DAYS or span_days >= prior_span - _WEEK_53_DRIFT_DAYS:
            continue
        if (
            _days_between(year["start"], entry["start"]) < -_CALENDAR_DRIFT_DAYS
            or _days_between(entry["end"], year["end"]) < -_CALENDAR_DRIFT_DAYS
        ):
            continue
        by_span.setdefault((entry["start"], entry["end"]), set()).add(float(entry["val"]))

    if not by_span or any(len(vals) != 1 for vals in by_span.values()):
        return None
    sub_spans = [(start, end, next(iter(vals))) for (start, end), vals in by_span.items()]

    prefix_sums = _contiguous_span_sums(sub_spans, prior["start"], prior["end"], min_parts=2)
    if prefix_sums and any(_differs(s, prefix_sums[0], year_val) for s in prefix_sums):
        return None

    # Check the remaining period to ``year["end"]`` (e.g. Q4) both to reconcile full quarterly
    # tables against ``year["val"]`` and to derive exact ``year - remainder`` complements when the
    # 10-K omits prefix quarters.
    remainder_starts = sorted(
        {
            start
            for start, _, _ in sub_spans
            if 0 < _days_between(prior["end"], start) <= _CALENDAR_DRIFT_DAYS
        }
    )
    rem_sums = [
        s
        for rem_start in remainder_starts
        for s in _contiguous_span_sums(sub_spans, rem_start, year["end"], min_parts=1)
    ]
    if rem_sums and any(_differs(r, rem_sums[0], year_val) for r in rem_sums):
        return None

    if prefix_sums:
        prefix_val = prefix_sums[0]
        if rem_sums and any(_differs(prefix_val + r, year_val, year_val) for r in rem_sums):
            return None
        return prefix_val
    if allow_complement and rem_sums:
        return year_val - rem_sums[0]
    return None


_XBRL_SCALE_MISMATCH_FACTORS: tuple[float, ...] = (1e3, 1e6, 1e-3, 1e-6)


def _ten_k_remainder_sums(
    entries: list[SecFactEntry],
    year: SecFactEntry,
    direct: SecFactEntry,
) -> list[float] | None:
    """Contiguous 10-K sub-span sums covering ``(direct["end"], year["end"]]``.

    Returns ``None`` when the 10-K reports conflicting values for a remainder sub-span or
    contradictory remainder paths; returns ``[]`` when no remainder sub-spans exist.
    """
    year_span = _span_days(year)
    year_val = float(year["val"])
    by_span: dict[tuple[str, str], set[float]] = {}
    for entry in entries:
        if not _same_filing(entry, year) or "start" not in entry:
            continue
        span_days = _span_days(entry)
        if span_days < _MIN_QUARTER_SPAN_DAYS or span_days >= year_span - _WEEK_53_DRIFT_DAYS:
            continue
        if (
            _days_between(direct["end"], entry["start"]) <= 0
            or _days_between(entry["end"], year["end"]) < -_CALENDAR_DRIFT_DAYS
        ):
            continue
        by_span.setdefault((entry["start"], entry["end"]), set()).add(float(entry["val"]))

    if not by_span:
        return []
    if any(len(vals) != 1 for vals in by_span.values()):
        return None
    sub_spans = [(start, end, next(iter(vals))) for (start, end), vals in by_span.items()]
    remainder_starts = sorted(
        {
            start
            for start, _, _ in sub_spans
            if 0 < _days_between(direct["end"], start) <= _CALENDAR_DRIFT_DAYS
        }
    )
    rem_sums = [
        s
        for rem_start in remainder_starts
        for s in _contiguous_span_sums(sub_spans, rem_start, year["end"], min_parts=1)
    ]
    if rem_sums and any(_differs(r, rem_sums[0], year_val) for r in rem_sums):
        return None
    return rem_sums


def _is_scale_mismatch(direct_val: float, q_val: float, year_val: float) -> bool:
    """Whether ``direct_val`` is off by a 10^3 / 10^6 XBRL scale factor from ``q_val``
    while ``q_val`` sits closer in order of magnitude to ``year_val``."""
    if direct_val == 0.0 or q_val == 0.0 or year_val == 0.0:
        return False
    if not any(
        not _differs(direct_val * factor, q_val, 0.0) for factor in _XBRL_SCALE_MISMATCH_FACTORS
    ):
        return False
    return abs(math.log10(abs(q_val / year_val))) < abs(math.log10(abs(direct_val / year_val)))


def _ten_k_direct_is_reconciled(
    entries: list[SecFactEntry],
    year_and_prior: tuple[SecFactEntry, SecFactEntry],
    direct: SecFactEntry,
    direct_10q: SecFactEntry | None,
) -> bool:
    """Whether a direct 10-K prior-YTD entry reconciles with the 10-K's full-year total."""
    year, prior = year_and_prior
    same_span_vals = {
        float(entry["val"])
        for entry in entries
        if _same_filing(entry, year)
        and "start" in entry
        and abs(_days_between(direct["start"], entry["start"])) <= _CALENDAR_DRIFT_DAYS
        and abs(_days_between(direct["end"], entry["end"])) <= _CALENDAR_DRIFT_DAYS
    }
    if len(same_span_vals) != 1:
        return False
    year_val = float(year["val"])
    direct_val = float(direct["val"])
    rem_sums = _ten_k_remainder_sums(entries, year, direct)
    if rem_sums is None:
        return False
    if rem_sums:
        return not _differs(direct_val + rem_sums[0], year_val, year_val)
    if (
        direct_10q is not None
        and not _differs(float(direct_10q["val"]), float(prior["val"]), year_val)
        and _is_scale_mismatch(direct_val, float(direct_10q["val"]), year_val)
    ):
        return False
    return True


def _prior_benchmark_value(
    facts: Mapping[str, list[SecFactEntry]],
    tag_pair: tuple[str, str],
    tags: tuple[str, ...],
    year_and_prior: tuple[SecFactEntry, SecFactEntry],
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> float | None:
    """Prior-YTD benchmark as of ``year``'s filing (strictly before ``prior``'s filing)."""
    tag, year_tag = tag_pair
    year, prior = year_and_prior
    year_val = float(year["val"])
    tag_entries = facts.get(tag, [])
    direct = _latest_filed_near_before(
        tag_entries,
        prior,
        max_ref=year,
        strictly_before_ref=prior,
        acceptance_by_accn=acceptance_by_accn,
    )
    prior_direct = direct
    if direct is not None and _same_filing(direct, year):
        prior_direct = _latest_filed_near_before(
            (e for e in tag_entries if not _same_filing(e, year)),
            prior,
            max_ref=year,
            strictly_before_ref=prior,
            acceptance_by_accn=acceptance_by_accn,
        )
        if _ten_k_direct_is_reconciled(tag_entries, (year, prior), direct, prior_direct):
            return float(direct["val"])
    for candidate_tag in (tag, year_tag) if year_tag != tag else (tag,):
        table_val = _ten_k_quarterly_table_value(
            facts.get(candidate_tag, []),
            year,
            prior,
            acceptance_by_accn,
            allow_complement=False,
        )
        if table_val is not None:
            return table_val
    if prior_direct is None or _differs(float(prior_direct["val"]), float(prior["val"]), year_val):
        complement = _ten_k_quarterly_table_value(
            facts.get(year_tag, []),
            year,
            prior,
            acceptance_by_accn,
            allow_complement=True,
        )
        if complement is not None:
            return complement
    if prior_direct is not None:
        return float(prior_direct["val"])
    alt_entries = [e for other in tags if other != tag for e in facts.get(other, [])]
    alt_direct = _latest_filed_near_before(
        alt_entries,
        prior,
        max_ref=year,
        strictly_before_ref=prior,
        acceptance_by_accn=acceptance_by_accn,
    )
    return None if alt_direct is None else float(alt_direct["val"])


def _shown_equal(
    mine: dict[tuple[str, str], SecFactEntry],
    theirs: dict[tuple[str, str], SecFactEntry],
    accepted_at: datetime,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> bool:
    """Whether, by ``accepted_at``, two tags have reported one span with the same value."""
    return any(
        max(
            _entry_accepted_at(mine[key], acceptance_by_accn),
            _entry_accepted_at(theirs[key], acceptance_by_accn),
        )
        <= accepted_at
        and not _differs(float(mine[key]["val"]), float(theirs[key]["val"]), 0.0)
        for key in mine.keys() & theirs.keys()
    )


def _filings_disagree(
    facts: dict[str, list[SecFactEntry]],
    tags: tuple[str, str],
    filing_keys: set[str],
    year: float,
) -> bool:
    """Whether one of ``filing_keys`` reports both ``tags`` for a span with different values."""
    mine, theirs = (
        {
            (e["start"], e["end"], _filing_key(e)): float(e["val"])
            for e in facts.get(tag, [])
            if _filing_key(e) in filing_keys and "start" in e
        }
        for tag in tags
    )
    return any(_differs(mine[key], theirs[key], year) for key in mine.keys() & theirs.keys())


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


def _latest_values_by_end(
    entries: list[SecFactEntry],
    period_end: str,
    as_of: datetime,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> dict[str, tuple[datetime, float]]:
    latest: dict[str, tuple[datetime, float]] = {}
    for entry in entries:
        entry_acc = _entry_accepted_at(entry, acceptance_by_accn)
        if entry_acc > as_of or (entry["end"] != period_end and entry_acc != as_of):
            continue
        prev = latest.get(entry["end"])
        if prev is None or entry_acc > prev[0]:
            latest[entry["end"]] = (entry_acc, float(entry["val"]))
    return latest


def _latest_values_by_span(
    entries: list[SecFactEntry],
    period_end: str,
    as_of: datetime,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> dict[tuple[str, str], tuple[datetime, float]]:
    latest: dict[tuple[str, str], tuple[datetime, float]] = {}
    for entry in entries:
        entry_acc = _entry_accepted_at(entry, acceptance_by_accn)
        if (
            "start" not in entry
            or entry_acc > as_of
            or (entry["end"] != period_end and entry_acc != as_of)
        ):
            continue
        key = (entry["start"], entry["end"])
        prev = latest.get(key)
        if prev is None or entry_acc > prev[0]:
            latest[key] = (entry_acc, float(entry["val"]))
    return latest


def _has_noncontrolling_interest(
    facts: dict[str, list[SecFactEntry]],
    period_end: str,
    as_of: datetime,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> bool:
    """Whether filings accepted up to ``as_of`` show noncontrolling interest."""
    nci_values = _latest_values_by_end(
        facts.get("MinorityInterest", []), period_end, as_of, acceptance_by_accn
    )
    if any(val != 0.0 for _, val in nci_values.values()):
        return True
    parent_eq = _latest_values_by_end(
        facts.get("StockholdersEquity", []), period_end, as_of, acceptance_by_accn
    )
    total_eq = _latest_values_by_end(
        facts.get("StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", []),
        period_end,
        as_of,
        acceptance_by_accn,
    )
    if any(parent_eq[end][1] != total_eq[end][1] for end in parent_eq.keys() & total_eq.keys()):
        return True
    parent_inc = _latest_values_by_span(
        facts.get("NetIncomeLoss", []), period_end, as_of, acceptance_by_accn
    )
    total_inc = _latest_values_by_span(
        facts.get("ProfitLoss", []), period_end, as_of, acceptance_by_accn
    )
    return any(
        parent_inc[span][1] != total_inc[span][1] for span in parent_inc.keys() & total_inc.keys()
    )


@dataclass(frozen=True)
class _RoeBasisCandidate:
    """One same-basis (income TTM, equity) pair for ROE; derived equity keeps BVPS unchanged."""

    income: SecTrailingTotal
    equity: SecFactEntry
    derived_equity: bool = False


def _same_filing_unambiguous_instants(
    entries: list[SecFactEntry],
    period_end: str,
) -> dict[str, tuple[SecFactEntry, float]]:
    """Map ``_filing_key`` -> ``(entry, value)`` when a filing reports one unambiguous instant."""
    by_filing: dict[str, list[SecFactEntry]] = {}
    for entry in entries:
        if entry.get("end") == period_end and "start" not in entry:
            by_filing.setdefault(_filing_key(entry), []).append(entry)
    unambiguous: dict[str, tuple[SecFactEntry, float]] = {}
    for fkey, group in by_filing.items():
        vals = {float(e["val"]) for e in group}
        if len(vals) == 1:
            unambiguous[fkey] = (group[0], next(iter(vals)))
    return unambiguous


def _matches_temporary_equity(
    facts: dict[str, list[SecFactEntry]],
    period_end: str,
    minority_val: float,
    as_of: datetime,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> bool:
    """Whether any PIT temporary/mezzanine equity at ``period_end`` equals ``minority_val``.

    Temporary equity sits outside permanent ``SE_NCI`` (ASC 480-10-S99); refusing subtraction
    when a filing accepted on or before ``as_of`` reports that same mezzanine amount prevents
    double subtraction even if a later comparative omits the mezzanine tag.
    """
    if minority_val == 0.0:
        return False
    return any(
        entry.get("end") == period_end
        and "start" not in entry
        and _entry_accepted_at(entry, acceptance_by_accn) <= as_of
        and float(entry["val"]) == minority_val
        for tag in _TEMPORARY_EQUITY_TAGS
        for entry in facts.get(tag, [])
    )


def _derived_parent_equity_for_period(
    facts: dict[str, list[SecFactEntry]],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> SecFactEntry | None:
    """Derive parent equity ``SE_NCI - MinorityInterest`` from the earliest unambiguous filing.

    Both tags carry US-GAAP credit-balance sign convention (ASC 810-10-45-16), so subtraction
    recovers exact parent equity for both positive NCI balances and negative NCI deficits
    (ASC 810-10-45-21) without cross-filing mixing.
    """
    se_by_filing = _same_filing_unambiguous_instants(facts.get(_EQUITY_TOTAL_TAG, []), period_end)
    mi_by_filing = _same_filing_unambiguous_instants(facts.get("MinorityInterest", []), period_end)
    derived: list[tuple[datetime, SecFactEntry]] = []
    for fkey in sorted(se_by_filing.keys() & mi_by_filing.keys()):
        se_entry, se_val = se_by_filing[fkey]
        mi_entry, mi_val = mi_by_filing[fkey]
        parent_val = se_val - mi_val
        if parent_val == 0.0:
            continue
        entry: SecFactEntry = {
            "end": period_end,
            "val": parent_val,
            "filed": max(se_entry["filed"], mi_entry["filed"]),
            "form": se_entry["form"],
        }
        accn = se_entry.get("accn") or mi_entry.get("accn")
        if accn:
            entry["accn"] = accn
        candidate_acc = _entry_accepted_at(entry, acceptance_by_accn)
        if _matches_temporary_equity(facts, period_end, mi_val, candidate_acc, acceptance_by_accn):
            continue
        derived.append((candidate_acc, entry))
    if not derived:
        return None
    _, earliest = min(
        derived, key=lambda item: (item[0], item[1]["filed"], item[1].get("accn", ""))
    )
    return earliest


def _equity_for_roe_basis(
    facts: dict[str, list[SecFactEntry]],
    equity_tag: str,
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime],
    *,
    allow_derived_parent: bool,
) -> tuple[SecFactEntry | None, bool]:
    """Resolve ROE equity for ``equity_tag``; direct ``StockholdersEquity`` wins on ties/earlier."""
    direct = _entry_for_period(facts, (equity_tag,), period_end, acceptance_by_accn)
    if not allow_derived_parent or equity_tag != _EQUITY_PARENT_TAG:
        return direct, False
    derived = _derived_parent_equity_for_period(facts, period_end, acceptance_by_accn)
    if direct is None:
        return derived, derived is not None
    if derived is not None and _entry_accepted_at(derived, acceptance_by_accn) < _entry_accepted_at(
        direct, acceptance_by_accn
    ):
        return derived, True
    return direct, False


def _roe_basis_candidates(
    facts: dict[str, list[SecFactEntry]],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime],
) -> tuple[list[_RoeBasisCandidate], list[tuple[str, datetime]]]:
    candidates: list[_RoeBasisCandidate] = []
    roe_refused: list[tuple[str, datetime]] = []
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
                roe_refused.extend(tag_refused)
            continue
        asof = max(income_found.accepted_at, equity_acc)
        if not wholly_owned or not _has_noncontrolling_interest(
            facts, period_end, asof, acceptance_by_accn
        ):
            candidates.append(_RoeBasisCandidate(income_found, equity_found, derived_equity))
    return candidates, roe_refused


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
    bv_equity_entry = (
        basis.equity
        if basis is not None and not basis.derived_equity
        else _entry_for_period(facts, _EQUITY_TAGS, period_end, acceptance_by_accn)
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


def _record(
    instrument_id: str,
    period_end: str,
    filed: str,
    accepted_at: datetime,
    values: dict[str, float],
) -> SecXbrlRecord:
    return SecXbrlRecord(
        instrument_id=instrument_id,
        fiscal_period_end=date.fromisoformat(period_end),
        filing_date=date.fromisoformat(filed),
        roe=values.get("roe"),
        book_value_ps=values.get("book_value_ps"),
        cfo_ps=values.get("cfo_ps"),
        sales_ps=values.get("sales_ps"),
        shares_outstanding=values.get("shares_outstanding"),
        accepted_at=accepted_at,
    )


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


def resolve_filers(client: SecXbrlClient, instrument_id: str) -> tuple[FilerWindow, ...]:
    # The ONE narrow reclassification: a symbol the dated ledger never saw is a
    # vendor-coverage fact, not a failure, and is certain at catalog scale. Exactly
    # this statement, exactly this exception type; everything after it still propagates raw.
    try:
        return client.filers(instrument_id)
    except KeyError as exc:
        raise SourceCannotServeInstrumentError(
            client=CLIENT_SEC_XBRL,
            instrument_id=instrument_id,
            reason="SEC symbol ledger has no filer for this symbol",
        ) from exc


def _has_timely_plausible_shares(
    facts: dict[str, list[SecFactEntry]], period_end: str, first_filed: str
) -> bool:
    """Whether ``facts`` has a plausible share count for ``period_end`` by ``first_filed``."""
    return any(
        entry["end"] == period_end
        and entry["filed"] <= first_filed
        and _plausible_share_count(facts, entry)
        for tag in _SHARES_TAGS
        for entry in facts.get(tag, [])
    )


def _missing_share_filing_dates(
    facts: dict[str, list[SecFactEntry]],
    window: FilerWindow,
    start: date,
    end: date,
) -> set[str]:
    """Original filing dates in ``[start, end]`` lacking a timely plausible share count."""
    period_first_filed: dict[str, str] = {}
    for tag in _PERIOD_END_TAGS:
        for entry in facts.get(tag, []):
            period_end = entry["end"]
            if start <= date.fromisoformat(period_end) <= end:
                prev = period_first_filed.get(period_end)
                if prev is None or entry["filed"] < prev:
                    period_first_filed[period_end] = entry["filed"]
    return {
        first_filed
        for period_end, first_filed in period_first_filed.items()
        if window.covers(date.fromisoformat(first_filed))
        and not _has_timely_plausible_shares(facts, period_end, first_filed)
    }


def _merge_filing_shares(
    facts: dict[str, list[SecFactEntry]], extra_shares: dict[str, list[SecFactEntry]]
) -> dict[str, list[SecFactEntry]]:
    """Merge filing-level share facts on the filing's own calendar, deduplicating exact rows."""
    period_ends_by_accn: dict[str, str] = {}
    period_ends_by_filed: dict[str, str] = {}
    for tag, entries in facts.items():
        if tag == _COVER_SHARES_TAG:
            continue
        for entry in entries:
            accn = entry.get("accn")
            if accn:
                period_ends_by_accn[accn] = max(period_ends_by_accn.get(accn, ""), entry["end"])
            else:
                filed = entry["filed"]
                period_ends_by_filed[filed] = max(period_ends_by_filed.get(filed, ""), entry["end"])
    merged = {**facts}
    for tag in _SHARES_TAGS:
        existing = list(facts.get(tag, []))
        seen = {
            (e.get("accn"), e.get("start"), e["end"], float(e["val"]), e["filed"], e["form"])
            for e in existing
        }
        for entry in extra_shares.get(tag, []):
            accn = entry.get("accn")
            filing_end = (
                period_ends_by_accn.get(accn) if accn else None
            ) or period_ends_by_filed.get(entry["filed"])
            if filing_end is None or not _on_filing_calendar(entry, filing_end):
                continue
            key = (
                accn,
                entry.get("start"),
                entry["end"],
                float(entry["val"]),
                entry["filed"],
                entry["form"],
            )
            if key not in seen:
                seen.add(key)
                existing.append(entry)
        merged[tag] = existing
    return merged


class _AcceptanceResolver:
    """Selectively parses ``acceptanceDateTime`` across shared per-CIK submissions sweeps."""

    def __init__(self, all_accns: Mapping[str, set[str]]) -> None:
        self._all_accns = all_accns
        self.resolved: dict[str, datetime] = {}
        self.blank_hits: dict[str, tuple[int, str]] = {}

    def extract_arrays(self, cik: int, arrays: SecFilingArrays) -> None:
        accns = arrays["accessionNumber"]
        accepted_times = arrays["acceptanceDateTime"]
        filing_dates = arrays["filingDate"]
        if not (len(accns) == len(accepted_times) == len(filing_dates)):
            raise ValueError(
                f"SEC submissions arrays length mismatch for CIK {cik}: "
                f"accessionNumber={len(accns)}, acceptanceDateTime={len(accepted_times)}, "
                f"filingDate={len(filing_dates)}"
            )
        for accn, raw_accepted, filed in zip(accns, accepted_times, filing_dates, strict=True):
            if accn not in self._all_accns or accn in self.resolved:
                continue
            stripped = (raw_accepted or "").strip()
            if not stripped:
                self.blank_hits.setdefault(accn, (cik, filed))
                continue
            self.resolved[accn] = acceptance_timestamp(stripped)

    def unresolved(self, candidates: Mapping[str, set[str]]) -> dict[str, set[str]]:
        return {
            accn: dates
            for accn, dates in candidates.items()
            if accn not in self.resolved and accn not in self.blank_hits
        }

    def scan_overflow(
        self, cik: int, sweep: CikSubmissionsSweep, remaining: dict[str, set[str]]
    ) -> dict[str, set[str]]:
        if not remaining:
            return remaining
        all_dates = [date.fromisoformat(d) for dates in remaining.values() for d in dates]
        min_filed = min(all_dates) - timedelta(days=_OVERFLOW_BOUNDARY_BUFFER_DAYS)
        max_filed = max(all_dates) + timedelta(days=_OVERFLOW_BOUNDARY_BUFFER_DAYS)
        for page_name in overflow_pages_for_window(
            sweep.submissions()["filings"]["files"], min_filed, max_filed
        ):
            if sweep.has_page(page_name):
                continue
            self.extract_arrays(cik, sweep.page(page_name))
            remaining = self.unresolved(remaining)
            if not remaining:
                break
        return remaining


def _collect_needed_accessions(
    facts: dict[str, list[SecFactEntry]],
    window: FilerWindow,
    start: date,
    end: date,
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Return ``(all_accns, active_accns)`` mapping accession number -> set of ``filed`` dates."""
    filing_start = max(_EDGAR_XBRL_START, start - timedelta(days=_ACCEPTANCE_LOOKBACK_DAYS))
    if window.filed_from is not None:
        filing_start = max(
            filing_start, window.filed_from - timedelta(days=_ACCEPTANCE_LOOKBACK_DAYS)
        )
    filing_end = end + timedelta(days=_ACCEPTANCE_LOOKAHEAD_DAYS)
    if window.filed_before is not None:
        filing_end = min(filing_end, window.filed_before - timedelta(days=1))

    all_accns: dict[str, set[str]] = {}
    active_accns: dict[str, set[str]] = {}
    for entries in facts.values():
        for entry in entries:
            accn = entry.get("accn")
            if not accn:
                continue
            filed = entry["filed"]
            all_accns.setdefault(accn, set()).add(filed)
            filed_date = date.fromisoformat(filed)
            end_date = date.fromisoformat(entry["end"])
            if (filing_start <= filed_date <= filing_end) or (
                start <= end_date <= end and window.covers(filed_date)
            ):
                active_accns.setdefault(accn, set()).add(filed)
    return all_accns, active_accns


def _resolve_acceptance_times(
    client: SubmissionsPageClient,
    window: FilerWindow,
    facts: dict[str, list[SecFactEntry]],
    sweeps: dict[int, CikSubmissionsSweep],
    bounds: tuple[date, date],
) -> dict[str, datetime]:
    """Resolve per-accession UTC ``acceptanceDateTime`` using the shared per-CIK sweeps."""
    start, end = bounds
    all_accns, active_accns = _collect_needed_accessions(facts, window, start, end)
    if not all_accns:
        return {}

    resolver = _AcceptanceResolver(all_accns)
    for cik, sweep in sweeps.items():
        resolver.extract_arrays(cik, sweep.submissions()["filings"]["recent"])
        for page in sweep.cached_pages():
            resolver.extract_arrays(cik, page)

    remaining = resolver.unresolved(active_accns)
    for cik, sweep in sweeps.items():
        if not remaining:
            break
        remaining = resolver.scan_overflow(cik, sweep, remaining)

    for cik in window.ciks:
        if not remaining:
            break
        if cik in sweeps:
            continue
        extra_sweep = CikSubmissionsSweep(client, cik)
        sweeps[cik] = extra_sweep
        resolver.extract_arrays(cik, extra_sweep.submissions()["filings"]["recent"])
        remaining = resolver.scan_overflow(cik, extra_sweep, resolver.unresolved(remaining))

    for accn, (hit_cik, hit_filed) in sorted(resolver.blank_hits.items()):
        if accn not in resolver.resolved:
            logger.warning(
                "sec_xbrl_missing_acceptance_time",
                extra={"cik": hit_cik, "accn": accn, "filed": hit_filed},
            )

    for accn, dates in sorted(remaining.items()):
        logger.warning(
            "sec_xbrl_accession_not_in_submissions",
            extra={"cik": window.cik, "accn": accn, "filed": sorted(dates)},
        )

    return resolver.resolved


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
        raw_facts = _extract_raw_facts(companyfacts)
        if docs_client is not None:
            omitted_facts = fetch_omitted_filing_facts(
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
            raw_facts = _merge_raw_facts(raw_facts, omitted_facts)
        facts = _finalize_facts(raw_facts)
        if docs_client is not None:
            missing_dates = _missing_share_filing_dates(facts, window, start, end)
            if missing_dates:
                extra_shares = fetch_filing_share_facts(
                    docs_client,
                    request=FilingSharesRequest(
                        cik=cik,
                        filing_dates=missing_dates,
                        accepted_forms=_ACCEPTED_FORMS,
                        share_tags=_SHARES_TAGS,
                    ),
                    submissions_sweep=sweep,
                )
                facts = _merge_filing_shares(facts, extra_shares)
        found.append(facts)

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


def _stored_under_other_methodology(
    scope: FieldJobScope, field_name: str, instrument_id: str
) -> bool:
    """Whether the stored series was built another way, so writing would mix two methods.

    The store never rewrites a row, so such a series is left as it is until it is removed and
    ingested again whole.
    """
    canonical_id = canonical_field_instrument_id(instrument_id)
    stored = scope.catalog.get_availability(field_name, canonical_id, CLIENT_SEC_XBRL)
    if (
        stored is None
        or stored.fetch_field_id == XBRL_FETCH_FIELD_ID[field_name]
        or not scope.store.series_exists(field_name, canonical_id)
    ):
        return False
    logger.warning(
        "sec_xbrl_series_methodology_stale",
        extra={
            "field_name": field_name,
            "instrument_id": canonical_id,
            "stored": stored.fetch_field_id,
            "current": XBRL_FETCH_FIELD_ID[field_name],
        },
    )
    return True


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


def pit_exclusion_for_field(
    pit_refusals: Mapping[str, tuple[date, datetime]],
    field_name: str,
    latest_obs_ts: datetime | None,
    checked_at: datetime,
) -> FieldPitExclusion | None:
    """Build a verified deliberate PIT exclusion when ``field_name`` refused a newer filing."""
    if latest_obs_ts is None:
        return None
    attr = _XBRL_FIELD_TO_RECORD_ATTR[field_name]
    refusal = pit_refusals.get(attr)
    if refusal is None:
        return None
    refusal_filing_date, refusal_accepted_at = refusal
    if refusal_accepted_at <= latest_obs_ts or refusal_filing_date > checked_at.date():
        return None
    return FieldPitExclusion(
        latest_filing_date=refusal_filing_date,
        latest_filing_checked_at=checked_at,
        latest_filing_reason=PitExclusionReason.RESTATED_YEAR_REFUSED,
    )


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


def instrument_records(
    client: SecXbrlClient,
    windows: tuple[FilerWindow, ...],
    instrument_id: str,
    start: date,
    end: date,
) -> tuple[list[SecXbrlRecord] | None, list[int]]:
    """Every holder's records, acceptance-timestamp ascending, and the CIKs that had no facts.

    The records are ``None`` when no holder has facts.
    """
    holders, missing = _holder_facts(client, windows, start, end)
    return _records_between(holders, instrument_id, start, end), missing


def field_observations(records: list[SecXbrlRecord], field_name: str) -> list[FieldObservation]:
    attr = _XBRL_FIELD_TO_RECORD_ATTR[field_name]
    return observations_for_field(
        [record for record in records if getattr(record, attr) is not None],
        attr=attr,
        timestamp_of=_record_timestamp,
    )


def _resolve_outcome_root(scope: FieldJobScope, outcome_root: Path | None) -> Path | None:
    if outcome_root is not None:
        return outcome_root
    if isinstance(scope.store, FieldStore):
        return sec_xbrl_outcomes_dir(scope.store.root)
    return None


@dataclass(frozen=True)
class _OutcomeSink:
    root: Path | None
    scope: FieldJobScope
    checked_at: datetime

    def write(
        self,
        instrument_id: str,
        field_outcomes: tuple[SecXbrlFieldOutcome, ...],
        instrument_reason: str | None = None,
    ) -> None:
        if self.root is None:
            return
        canonical_id = canonical_field_instrument_id(instrument_id)
        served = any(item.served for item in field_outcomes)
        if served:
            cannot_serve_reason = None
        elif instrument_reason is not None:
            cannot_serve_reason = bound_reason(instrument_reason)
        else:
            distinct = tuple(
                dict.fromkeys(
                    item.cannot_serve_reason
                    for item in field_outcomes
                    if item.cannot_serve_reason is not None
                )
            )
            cannot_serve_reason = bound_reason("; ".join(distinct) or NO_VALID_OBSERVATIONS_REASON)
        outcome = SecXbrlInstrumentOutcome(
            schema_version=SEC_XBRL_OUTCOME_SCHEMA_VERSION,
            client=CLIENT_SEC_XBRL,
            run_date=self.checked_at.date(),
            recorded_at=self.checked_at,
            instrument=canonical_id,
            window_start=self.scope.start,
            window_end=self.scope.end,
            planned=True,
            served=served,
            cannot_serve_reason=cannot_serve_reason,
            fields=field_outcomes,
        )
        path = write_sec_xbrl_outcome(self.root, outcome)
        logger.info(
            "sec_xbrl_job_outcome_recorded",
            extra={
                "instrument_id": canonical_id,
                "run_date": outcome.run_date.isoformat(),
                "served": outcome.served,
                "fields_served": sum(1 for item in field_outcomes if item.served),
                "fields_cannot_serve": sum(1 for item in field_outcomes if not item.served),
                "rows_written": sum(item.rows_written for item in field_outcomes),
                "path": str(path),
            },
        )

    def write_cannot_serve(self, instrument_id: str, reason: str) -> None:
        if self.root is None:
            return
        canonical_id = canonical_field_instrument_id(instrument_id)
        bounded = bound_reason(reason)
        fields = tuple(
            SecXbrlFieldOutcome(
                instrument=canonical_id,
                field=field_name,
                planned=True,
                served=False,
                cannot_serve_reason=bounded,
                rows_written=0,
                series_start=None,
                series_end=None,
            )
            for field_name in XBRL_FUNDAMENTAL_FIELD_NAMES
        )
        self.write(canonical_id, fields, instrument_reason=bounded)


def _empty_field_reason(pit_refusals: Mapping[str, tuple[date, datetime]], field_name: str) -> str:
    attr = _XBRL_FIELD_TO_RECORD_ATTR[field_name]
    if attr in pit_refusals:
        return PIT_REFUSED_NO_PRIOR_SERIES_REASON
    return NO_VALID_OBSERVATIONS_REASON


def run_sec_xbrl_job(
    *,
    client: SecXbrlClient,
    scope: FieldJobScope,
    outcome_root: Path | None = None,
) -> None:
    """Run SEC XBRL fundamentals ingestion over ``scope``."""
    scope = FieldJobScope(
        store=scope.store.with_literal_storage_names(),
        catalog=scope.catalog,
        instruments=scope.instruments,
        start=scope.start,
        end=scope.end,
        write_mode=scope.write_mode,
    )
    register_definitions(scope.catalog, xbrl_field_definitions())
    checked_at = datetime.now(timezone.utc)
    resolved_outcome_root = _resolve_outcome_root(scope, outcome_root)
    sink = _OutcomeSink(root=resolved_outcome_root, scope=scope, checked_at=checked_at)

    # Every symbol is resolved before the first fetch: the executor re-runs a batch once per
    # unmappable member, and a lookup failure must cost no vendor call.
    filers: dict[str, tuple[FilerWindow, ...]] = {}
    for instrument_id in scope.instruments:
        try:
            filers[instrument_id] = resolve_filers(client, instrument_id)
        except SourceCannotServeInstrumentError as exc:
            sink.write_cannot_serve(instrument_id, exc.reason)
            raise
    skipped: list[tuple[str, str]] = []
    for instrument_id, windows in filers.items():
        # A field with nothing stored (new, or retired) gets its whole history, not the window.
        canonical_id = canonical_field_instrument_id(instrument_id)
        unstored = {
            name
            for name in XBRL_FUNDAMENTAL_FIELD_NAMES
            if not scope.store.series_exists(name, canonical_id)
        }
        fetch_start = XBRL_HISTORY_START if unstored else scope.start
        holders, _ = _holder_facts(client, windows, fetch_start, scope.end)
        records = _records_between(holders, instrument_id, scope.start, scope.end)
        if records is None:
            # HTTP 404: the registrant has a CIK but EDGAR publishes no companyfacts
            # document (closed-end funds). A single-instrument entry raises so the executor
            # records UNAVAILABLE; in a batch the others must still be ingested, so skip loudly.
            no_facts_reason = "SEC EDGAR has no companyfacts document for this CIK (HTTP 404)"
            sink.write_cannot_serve(instrument_id, no_facts_reason)
            if len(scope.instruments) == 1:
                raise SourceCannotServeInstrumentError(
                    client=CLIENT_SEC_XBRL,
                    instrument_id=instrument_id,
                    reason=no_facts_reason,
                )
            logger.warning(
                "sec_xbrl_job_instrument_skipped", extra={"instrument_id": instrument_id}
            )
            continue
        pit_refusals = _latest_pit_refusals(holders, instrument_id, scope.start, scope.end)
        logger.info(
            "sec_xbrl_job_fetched",
            extra={
                "instrument_id": instrument_id,
                "cik": windows[-1].cik,
                "records": len(records),
                "start": scope.start.isoformat(),
                "end": scope.end.isoformat(),
            },
        )
        history = (
            _records_between(holders, instrument_id, XBRL_HISTORY_START, scope.end)
            if unstored
            else None
        )
        field_outcomes: list[SecXbrlFieldOutcome] = []
        for field_name in XBRL_FUNDAMENTAL_FIELD_NAMES:
            observations = field_observations(
                history if field_name in unstored and history is not None else records, field_name
            )
            if _stored_under_other_methodology(scope, field_name, instrument_id):
                if observations:
                    skipped.append((field_name, instrument_id))
                existing_span = (
                    read_full_series(scope.store, instrument_id, field_name)
                    if resolved_outcome_root is not None
                    else []
                )
                field_outcomes.append(
                    SecXbrlFieldOutcome(
                        instrument=canonical_id,
                        field=field_name,
                        planned=True,
                        served=False,
                        cannot_serve_reason=STALE_METHODOLOGY_REASON,
                        rows_written=0,
                        series_start=existing_span[0].timestamp.date() if existing_span else None,
                        series_end=existing_span[-1].timestamp.date() if existing_span else None,
                    )
                )
                continue
            with capture_field_series_writes() as write_results:
                earliest_ts, latest_ts = write_field_series(
                    scope.store, instrument_id, field_name, observations, scope.write_mode
                )
            rows_written = write_results[-1].rows_written if write_results else 0
            pit_exclusion = pit_exclusion_for_field(pit_refusals, field_name, latest_ts, checked_at)
            write_availability(
                scope.catalog,
                AvailabilityWrite(
                    field_name=field_name,
                    instrument_id=instrument_id,
                    client=CLIENT_SEC_XBRL,
                    earliest_obs=earliest_ts.date() if earliest_ts else None,
                    latest_obs=latest_ts.date() if latest_ts else None,
                    status=(
                        AvailabilityStatus.UNAVAILABLE
                        if latest_ts is None
                        else AvailabilityStatus.CACHED
                    ),
                    fetch_field_id=XBRL_FETCH_FIELD_ID[field_name],
                    pit_exclusion=pit_exclusion,
                ),
            )
            if earliest_ts is not None and latest_ts is not None:
                field_outcomes.append(
                    SecXbrlFieldOutcome(
                        instrument=canonical_id,
                        field=field_name,
                        planned=True,
                        served=True,
                        cannot_serve_reason=None,
                        rows_written=rows_written,
                        series_start=earliest_ts.date(),
                        series_end=latest_ts.date(),
                        pit_exclusion_reason=(
                            pit_exclusion.latest_filing_reason.value
                            if pit_exclusion is not None
                            else None
                        ),
                    )
                )
            else:
                field_outcomes.append(
                    SecXbrlFieldOutcome(
                        instrument=canonical_id,
                        field=field_name,
                        planned=True,
                        served=False,
                        cannot_serve_reason=_empty_field_reason(pit_refusals, field_name),
                        rows_written=0,
                        series_start=None,
                        series_end=None,
                    )
                )
        sink.write(instrument_id, tuple(field_outcomes))
    # Raised last, so one old series never costs another series its write.
    if skipped:
        raise StaleMethodologySeriesError(skipped)


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam.

    Uses the shared EDGAR client from ``ctx.clients`` so all SEC sources share ONE throttle.
    """
    scope = windowed_job_scope("sec_xbrl", request, ctx, write_mode=ctx.write_mode)
    client = shared_sec_edgar_client(ctx.clients)
    run_sec_xbrl_job(
        client=client,
        scope=scope,
    )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_SEC_XBRL,
        field_names=XBRL_FUNDAMENTAL_FIELD_NAMES,
        instruments=request.instruments,
    )
