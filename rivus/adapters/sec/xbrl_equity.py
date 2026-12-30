"""Shared ASC 810/480 parent stockholders' equity resolution from SEC XBRL filings.

Derives same-filing parent equity ``SE_NCI - MinorityInterest`` when direct
``StockholdersEquity`` is absent, refusing cross-filing mixing, comparative-only
NCI, ambiguous same-filing ``MinorityInterest``, and mezzanine/temporary equity
duplications (ASC 480-10-S99).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from types import MappingProxyType

from rivus.adapters.sec.types import SecFactEntry
from rivus.core.market_data.fields.ingestion.field.filing_observations import (
    end_of_filing_day_timestamp,
)

EQUITY_PARENT_TAG = "StockholdersEquity"
EQUITY_TOTAL_TAG = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
MINORITY_INTEREST_TAG = "MinorityInterest"
# Mezzanine/temporary equity sits outside permanent SE_NCI (ASC 480-10-S99); tracked only to
# refuse subtraction if a filer duplicates a mezzanine amount into MinorityInterest.
TEMPORARY_EQUITY_TAGS: tuple[str, ...] = (
    "TemporaryEquityCarryingAmountIncludingPortionAttributableToNoncontrollingInterests",
    "TemporaryEquityCarryingAmountAttributableToParent",
    "RedeemableNoncontrollingInterestEquityCarryingAmount",
    "RedeemableNoncontrollingInterestEquityCommonCarryingAmount",
)
_EMPTY_ACCEPTANCE: Mapping[str, datetime] = MappingProxyType({})


def _filing_key(entry: SecFactEntry) -> str:
    """Intra-filing identity key: accession number when present, else filing date."""
    return entry.get("accn") or entry["filed"]


def _entry_accepted_at(
    entry: SecFactEntry,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> datetime:
    """UTC availability instant for one fact entry (zero-lookahead fallback when absent)."""
    accn = entry.get("accn")
    if accn:
        accepted = acceptance_by_accn.get(accn)
        if accepted is not None:
            return accepted
    return end_of_filing_day_timestamp(date.fromisoformat(entry["filed"]))


def _span_days(entry: SecFactEntry) -> int:
    return (date.fromisoformat(entry["end"]) - date.fromisoformat(entry["start"])).days


def _earliest_entry_for_period(
    entries: list[SecFactEntry],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
    *,
    required_form: str | None = None,
) -> SecFactEntry | None:
    matching = [
        e
        for e in entries
        if e.get("end") == period_end and (required_form is None or e.get("form") == required_form)
    ]
    return min(
        matching,
        key=lambda e: (
            _entry_accepted_at(e, acceptance_by_accn),
            _span_days(e) if "start" in e else 0,
        ),
        default=None,
    )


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


def has_noncontrolling_interest(
    facts: Mapping[str, list[SecFactEntry]],
    period_end: str,
    as_of: datetime,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> bool:
    """Whether filings accepted up to ``as_of`` show noncontrolling interest."""
    nci_values = _latest_values_by_end(
        facts.get(MINORITY_INTEREST_TAG, []), period_end, as_of, acceptance_by_accn
    )
    if any(val != 0.0 for _, val in nci_values.values()):
        return True
    parent_eq = _latest_values_by_end(
        facts.get(EQUITY_PARENT_TAG, []), period_end, as_of, acceptance_by_accn
    )
    total_eq = _latest_values_by_end(
        facts.get(EQUITY_TOTAL_TAG, []), period_end, as_of, acceptance_by_accn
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


def _same_filing_unambiguous_instants(
    entries: list[SecFactEntry],
    period_end: str,
    *,
    required_form: str | None = None,
) -> dict[str, tuple[SecFactEntry, float]]:
    """Map ``_filing_key`` -> ``(entry, value)`` when a filing reports one unambiguous instant."""
    by_filing: dict[str, list[SecFactEntry]] = {}
    for entry in entries:
        if entry.get("end") != period_end or "start" in entry:
            continue
        if required_form is not None and entry.get("form") != required_form:
            continue
        by_filing.setdefault(_filing_key(entry), []).append(entry)
    unambiguous: dict[str, tuple[SecFactEntry, float]] = {}
    for fkey, group in by_filing.items():
        vals = {float(e["val"]) for e in group}
        if len(vals) == 1:
            unambiguous[fkey] = (group[0], next(iter(vals)))
    return unambiguous


def _matches_temporary_equity(
    facts: Mapping[str, list[SecFactEntry]],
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
        for tag in TEMPORARY_EQUITY_TAGS
        for entry in facts.get(tag, [])
    )


def derived_parent_equity_by_filing(
    facts: Mapping[str, list[SecFactEntry]],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
    *,
    required_form: str | None = None,
) -> dict[str, tuple[datetime, SecFactEntry]]:
    """Derive same-filing parent equity ``SE_NCI - MinorityInterest`` per unambiguous filing.

    Both tags carry US-GAAP credit-balance sign convention (ASC 810-10-45-16), so subtraction
    recovers exact parent equity for both positive NCI balances and negative NCI deficits
    (ASC 810-10-45-21) without cross-filing mixing.
    """
    se_by_filing = _same_filing_unambiguous_instants(
        facts.get(EQUITY_TOTAL_TAG, []), period_end, required_form=required_form
    )
    mi_by_filing = _same_filing_unambiguous_instants(
        facts.get(MINORITY_INTEREST_TAG, []), period_end, required_form=required_form
    )
    derived: dict[str, tuple[datetime, SecFactEntry]] = {}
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
        derived[fkey] = (candidate_acc, entry)
    return derived


def derived_parent_equity_for_period(
    facts: Mapping[str, list[SecFactEntry]],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
    *,
    required_form: str | None = None,
) -> SecFactEntry | None:
    """Derive parent equity ``SE_NCI - MinorityInterest`` from the earliest unambiguous filing."""
    derived = derived_parent_equity_by_filing(
        facts, period_end, acceptance_by_accn, required_form=required_form
    )
    if not derived:
        return None
    _, earliest = min(
        derived.values(),
        key=lambda item: (item[0], item[1]["filed"], item[1].get("accn", "")),
    )
    return earliest


_derived_parent_equity_for_period = derived_parent_equity_for_period


def equity_for_roe_basis(
    facts: Mapping[str, list[SecFactEntry]],
    equity_tag: str,
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
    *,
    allow_derived_parent: bool,
) -> tuple[SecFactEntry | None, bool]:
    """Resolve ROE equity for ``equity_tag``; direct ``StockholdersEquity`` wins on ties/earlier."""
    direct = _earliest_entry_for_period(facts.get(equity_tag, []), period_end, acceptance_by_accn)
    if not allow_derived_parent or equity_tag != EQUITY_PARENT_TAG:
        return direct, False
    derived = derived_parent_equity_for_period(facts, period_end, acceptance_by_accn)
    if direct is None:
        return derived, derived is not None
    if derived is not None and _entry_accepted_at(derived, acceptance_by_accn) < _entry_accepted_at(
        direct, acceptance_by_accn
    ):
        return derived, True
    return direct, False


def parent_equity_for_period(
    facts: Mapping[str, list[SecFactEntry]],
    period_end: str,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
    *,
    required_form: str | None = None,
) -> SecFactEntry | None:
    """Earliest-accepted parent equity: direct SE, derived SE_NCI - MI, or wholly-owned SE_NCI."""
    candidates: list[tuple[datetime, int, SecFactEntry]] = []

    direct = _earliest_entry_for_period(
        facts.get(EQUITY_PARENT_TAG, []),
        period_end,
        acceptance_by_accn,
        required_form=required_form,
    )
    if direct is not None:
        candidates.append((_entry_accepted_at(direct, acceptance_by_accn), 0, direct))

    derived = derived_parent_equity_for_period(
        facts, period_end, acceptance_by_accn, required_form=required_form
    )
    if derived is not None:
        candidates.append((_entry_accepted_at(derived, acceptance_by_accn), 1, derived))

    total = _earliest_entry_for_period(
        facts.get(EQUITY_TOTAL_TAG, []),
        period_end,
        acceptance_by_accn,
        required_form=required_form,
    )
    if total is not None:
        total_acc = _entry_accepted_at(total, acceptance_by_accn)
        if not has_noncontrolling_interest(facts, period_end, total_acc, acceptance_by_accn):
            candidates.append((total_acc, 2, total))

    if not candidates:
        return None
    _, _, chosen = min(candidates, key=lambda item: (item[0], item[1]))
    return chosen


def book_value_equity_for_period(
    facts: Mapping[str, list[SecFactEntry]],
    period_end: str,
    basis_equity: SecFactEntry | None,
    acceptance_by_accn: Mapping[str, datetime] = _EMPTY_ACCEPTANCE,
) -> SecFactEntry | None:
    """Resolve equity for ``xbrl_book_value_ps`` without delaying an earlier ROE basis equity.

    Prefers direct ``StockholdersEquity`` or same-filing derived ``SE_NCI - MinorityInterest``
    whenever available on or before ``basis_equity``; falls back to ``basis_equity`` only when
    an earlier total-basis ``(ProfitLoss, SE_NCI)`` filing precedes direct parent equity.
    """
    parent_equity = parent_equity_for_period(facts, period_end, acceptance_by_accn)
    if basis_equity is None:
        return parent_equity
    if parent_equity is not None and _entry_accepted_at(
        parent_equity, acceptance_by_accn
    ) <= _entry_accepted_at(basis_equity, acceptance_by_accn):
        return parent_equity
    return basis_equity
