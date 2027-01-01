"""Calculation-linkbase-guided XBRL filing enrichment for segmented debt and operating revenue.

Handles two filing-level XBRL structures that flat ``companyfacts`` cannot represent cleanly:

1. **Segmented balance-sheet debt (finance-arm manufacturers/autos):** Companies such as
   Caterpillar, Ford, and GM present consolidated debt split across operating and financial
   services segments (``srt:ProductOrServiceAxis``, ``us-gaap:StatementBusinessSegmentsAxis``,
   or ``*BusinessGroupAxis``) with no undimensioned consolidated total in ``companyfacts``.
   Using the filing's ``_cal.xml`` balance-sheet calculation arcs, we sum strictly single-axis
   segment members for debt tags rolling into ``LiabilitiesCurrent`` / ``Liabilities``,
   rejecting multi-axis VIE, fair-value, and instrument-type sub-disclosures.

2. **Non-operating income folded into ``us-gaap:Revenues``:** Some energy filers tag a
   ``Total Revenues and Other Income`` subtotal as ``us-gaap:Revenues`` whose ``_cal.xml``
   adds equity-affiliate income, non-operating income, or asset-disposition gains onto
   operating sales. When ``_cal.xml`` confirms non-operating ``+1.0`` children under
   ``us-gaap:Revenues``, we subtract those exact children from ``Revenues`` while leaving
   legitimate operating rollups (e.g. non-ASC-606 operating revenue, leases, membership fees,
   finance revenue) untouched.
"""

from __future__ import annotations

import io
import logging
import math
import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from xml.etree import ElementTree  # Element type hints and ParseError only; parsed via defusedxml

from defusedxml import DefusedXmlException
from defusedxml import ElementTree as SafeElementTree

from rivus.adapters.sec.submission_filings import CikSubmissionsSweep, overflow_pages_for_window
from rivus.adapters.sec.symbol_ledger import FilerWindow
from rivus.adapters.sec.types import SecCompanyFacts, SecFactEntry, SecFilingArrays
from rivus.adapters.sec.xbrl_filing_shares import (
    ARCHIVES_DIR_URL_TEMPLATE,
    ATTR_XSI_NIL,
    SEC_CIK_SCHEME,
    TAG_CONTEXT,
    TAG_END_DATE,
    TAG_ENTITY,
    TAG_FOREVER,
    TAG_IDENTIFIER,
    TAG_INSTANT,
    TAG_MEASURE,
    TAG_PERIOD,
    TAG_SCENARIO,
    TAG_SEGMENT,
    TAG_START_DATE,
    TAG_UNIT,
    TAG_XBRL,
    US_GAAP_NS_PREFIX,
    FilingDescriptor,
    SecFilingDocumentsClient,
    clear_subtree_ns,
    extract_class_of_stock_filing_facts,
    is_valid_decimals,
    parse_index_filenames,
    parse_iso_date,
    resolve_qname,
    select_xbrl_instance_filename,
    split_clark_tag,
    target_share_class_from_instrument,
)

logger = logging.getLogger(__name__)

_ISO4217_NS = "http://www.xbrl.org/2003/iso4217"
_XBRLDI_NS = "http://xbrl.org/2006/xbrldi"
_LINK_NS = "http://www.xbrl.org/2003/linkbase"
_XLINK_NS = "http://www.w3.org/1999/xlink"
_SRT_NS_PREFIX = "http://fasb.org/srt/"

_TAG_EXPLICIT_MEMBER = f"{{{_XBRLDI_NS}}}explicitMember"
_TAG_CALC_LINK = f"{{{_LINK_NS}}}calculationLink"
_TAG_LOC = f"{{{_LINK_NS}}}loc"
_TAG_CALC_ARC = f"{{{_LINK_NS}}}calculationArc"
_ATTR_XLINK_LABEL = f"{{{_XLINK_NS}}}label"
_ATTR_XLINK_HREF = f"{{{_XLINK_NS}}}href"
_ATTR_XLINK_FROM = f"{{{_XLINK_NS}}}from"
_ATTR_XLINK_TO = f"{{{_XLINK_NS}}}to"

_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MAX_CAL_XML_BYTES = 16 * 1024 * 1024

_BS_ST_DEBT_TAGS: frozenset[str] = frozenset(
    {
        "ShortTermBorrowings",
        "CommercialPaper",
        "OtherShortTermBorrowings",
        "DebtCurrent",
        "LongTermDebtCurrent",
        "LongTermDebtAndCapitalLeaseObligationsCurrent",
        "NotesPayableCurrent",
    }
)
_BS_LT_DEBT_TAGS: frozenset[str] = frozenset(
    {
        "LongTermDebtNoncurrent",
        "LongTermDebtAndCapitalLeaseObligations",
        "LongTermDebtAndFinanceLeasesNoncurrent",
        "LongTermNotesPayable",
        "LongTermNotesAndLoans",
        "ConvertibleDebtNoncurrent",
    }
)

_NONOPERATING_REVENUE_CHILD_PATTERNS: tuple[str, ...] = (
    "EquityMethodInvestmentIncome",
    "IncomeLossFromEquityMethodInvestments",
    "NonoperatingIncome",
    "GainLossOnDispositionOfAssets",
    "GainLossOnSaleOf",
)


_STANDARD_NON_EXTENSION_PREFIXES: frozenset[str] = frozenset(
    {
        "us-gaap",
        "srt",
        "dei",
        "ifrs-full",
        "ecd",
        "ffd",
        "country",
        "currency",
        "exch",
        "invest",
        "naics",
        "sic",
        "stpr",
    }
)
_DEI_NS_PREFIX = "http://xbrl.sec.gov/dei/"
_SEC_XSD_NS_PREFIX = "http://xbrl.sec.gov/"
_IFRS_NS_PREFIX = "https://xbrl.ifrs.org/"
_FASB_NS_PREFIX = "http://fasb.org/"


@dataclass(frozen=True)
class _CalDebtTags:
    short_term: frozenset[str]
    long_term: frozenset[str]
    ext_short_term: frozenset[tuple[str, str]] = frozenset()
    ext_long_term: frozenset[tuple[str, str]] = frozenset()

    @property
    def all_tags(self) -> frozenset[str]:
        return (
            self.short_term
            | self.long_term
            | frozenset(local for _, local in self.ext_short_term | self.ext_long_term)
        )


@dataclass(frozen=True)
class _SegmentInstantContext:
    instant: str
    axis: str | None
    member: str | None


@dataclass(frozen=True)
class _DurationContext:
    start: str
    end: str


@dataclass(frozen=True)
class _RawUsdFact:
    ns_uri: str
    local: str
    context_ref: str
    unit_ref: str
    value: float
    bound_prefixes: frozenset[str] = frozenset()


def _is_safe_name(name: str) -> bool:
    return bool(name) and ".." not in name and _SAFE_NAME_RE.match(name) is not None


def select_xbrl_calculation_filename(filenames: Iterable[str], primary_document: str) -> str | None:
    """Pick the filing's ``_cal.xml`` calculation linkbase from an EDGAR ``index.json`` listing."""
    safe_names = [name for name in filenames if _is_safe_name(name)]
    by_lower = {name.lower(): name for name in safe_names}
    primary_lower = primary_document.strip().lower()
    if primary_lower.endswith((".htm", ".html")):
        expected = f"{Path(primary_document.strip()).stem}_cal.xml".lower()
        if expected in by_lower:
            return by_lower[expected]
    cal_xmls = sorted(name for name in safe_names if name.lower().endswith("_cal.xml"))
    return cal_xmls[0] if len(cal_xmls) == 1 else None


def _parse_finite_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not _NUMBER_RE.match(stripped):
        return None
    value = float(stripped)
    return value if math.isfinite(value) else None


def _is_usd_unit(
    unit_elem: ElementTree.Element, ns_by_elem: Mapping[ElementTree.Element, dict[str, str]]
) -> bool:
    children = list(unit_elem)
    if len(children) != 1 or children[0].tag != TAG_MEASURE:
        return False
    measure = children[0]
    resolved = resolve_qname(measure.text or "", ns_by_elem.get(measure, {}), use_default_ns=True)
    return resolved == (_ISO4217_NS, "USD")


def _concept_local_from_href(href: str) -> tuple[str, str]:
    """Split ``...#prefix_LocalName`` into ``(prefix, LocalName)``."""
    frag = href.rsplit("#", 1)[-1]
    if "_" in frag:
        prefix, local = frag.split("_", 1)
        return prefix, local
    return "", frag


def _parse_calculation_arcs(
    cal_bytes: bytes,
) -> list[list[tuple[tuple[str, str], tuple[str, str], float]]]:
    """Parse ``_cal.xml`` into per-link lists of ``(parent_pair, child_pair, weight)``."""
    if len(cal_bytes) > _MAX_CAL_XML_BYTES:
        raise ValueError(
            f"XBRL calculation linkbase exceeds {_MAX_CAL_XML_BYTES} bytes ({len(cal_bytes)})"
        )
    try:
        root = SafeElementTree.fromstring(cal_bytes)
    except (ElementTree.ParseError, DefusedXmlException) as exc:
        raise ValueError("Malformed or unsafe XBRL calculation linkbase XML") from exc

    links: list[list[tuple[tuple[str, str], tuple[str, str], float]]] = []
    for link in root.iter(_TAG_CALC_LINK):
        locs: dict[str, tuple[str, str]] = {}
        for loc in link.iter(_TAG_LOC):
            label = loc.attrib.get(_ATTR_XLINK_LABEL, "").strip()
            href = loc.attrib.get(_ATTR_XLINK_HREF, "").strip()
            if label and href:
                locs[label] = _concept_local_from_href(href)
        arcs: list[tuple[tuple[str, str], tuple[str, str], float]] = []
        for arc in link.iter(_TAG_CALC_ARC):
            if arc.attrib.get("use", "").strip().lower() == "prohibited":
                continue
            parent = locs.get(arc.attrib.get(_ATTR_XLINK_FROM, "").strip())
            child = locs.get(arc.attrib.get(_ATTR_XLINK_TO, "").strip())
            weight = _parse_finite_float(arc.attrib.get("weight"))
            if parent is not None and child is not None and weight is not None:
                arcs.append((parent, child, weight))
        if arcs:
            links.append(arcs)
    return links


def balance_sheet_debt_tags_from_cal(cal_bytes: bytes) -> _CalDebtTags:
    """Identify ST and LT debt tags rolling into Balance Sheet liabilities in ``_cal.xml``."""
    short_term: set[str] = set()
    long_term: set[str] = set()
    ext_short_term: set[tuple[str, str]] = set()
    ext_long_term: set[tuple[str, str]] = set()
    for arcs in _parse_calculation_arcs(cal_bytes):
        parents = {parent[1] for parent, _, _ in arcs}
        if not (
            parents & {"Liabilities", "LiabilitiesCurrent", "LiabilitiesAndStockholdersEquity"}
        ):
            continue
        for (p_prefix, p_local), (c_prefix, c_local), weight in arcs:
            if weight <= 0.0 or p_prefix != "us-gaap" or not c_prefix:
                continue
            is_us_gaap = c_prefix == "us-gaap"
            is_ext = (not is_us_gaap) and (c_prefix not in _STANDARD_NON_EXTENSION_PREFIXES)
            if not is_us_gaap and not (is_ext and math.isclose(weight, 1.0)):
                continue
            if p_local == "LiabilitiesCurrent" and c_local in _BS_ST_DEBT_TAGS:
                if is_us_gaap:
                    short_term.add(c_local)
                else:
                    ext_short_term.add((c_prefix, c_local))
            elif (
                p_local in ("Liabilities", "LiabilitiesNoncurrent") and c_local in _BS_LT_DEBT_TAGS
            ):
                if is_us_gaap:
                    long_term.add(c_local)
                else:
                    ext_long_term.add((c_prefix, c_local))
    return _CalDebtTags(
        frozenset(short_term),
        frozenset(long_term),
        frozenset(ext_short_term),
        frozenset(ext_long_term),
    )


def nonoperating_revenue_children_from_cal(cal_bytes: bytes) -> frozenset[str]:
    """Return local names of non-operating ``+1.0`` children of ``us-gaap:Revenues``."""
    flagged: set[str] = set()
    for arcs in _parse_calculation_arcs(cal_bytes):
        for (p_prefix, p_local), (_, c_local), weight in arcs:
            if weight <= 0.0 or p_prefix != "us-gaap" or p_local != "Revenues":
                continue
            if any(pat in c_local for pat in _NONOPERATING_REVENUE_CHILD_PATTERNS):
                flagged.add(c_local)
    return frozenset(flagged)


def _is_allowed_segment_axis(dim_ns: str, dim_local: str) -> bool:
    if dim_ns.startswith(_SRT_NS_PREFIX) and dim_local == "ProductOrServiceAxis":
        return True
    if dim_ns.startswith(US_GAAP_NS_PREFIX) and dim_local == "StatementBusinessSegmentsAxis":
        return True
    return dim_local.endswith("BusinessGroupAxis")


def _classify_segment_instant_axis(
    entity_elem: ElementTree.Element,
    context_elem: ElementTree.Element,
    ns_by_elem: Mapping[ElementTree.Element, dict[str, str]],
) -> tuple[bool, str | None, str | None]:
    """Return ``(accepted, axis, member)``; ``(True, None, None)`` marks undimensioned contexts."""
    members: list[tuple[tuple[str, str], tuple[str, str]]] = []
    for container in (entity_elem.find(TAG_SEGMENT), context_elem.find(TAG_SCENARIO)):
        if container is None:
            continue
        for child in container:
            if child.tag != _TAG_EXPLICIT_MEMBER:
                return False, None, None
            child_ns = ns_by_elem.get(child, {})
            dim_qname = resolve_qname(
                child.attrib.get("dimension", ""), child_ns, use_default_ns=False
            )
            mem_qname = resolve_qname(child.text or "", child_ns, use_default_ns=True)
            if dim_qname is None or mem_qname is None:
                return False, None, None
            members.append((dim_qname, mem_qname))
    if not members:
        return True, None, None
    if len(members) != 1:
        return False, None, None
    (dim_ns, dim_local), (mem_ns, mem_local) = members[0]
    if not _is_allowed_segment_axis(dim_ns, dim_local) or mem_local.endswith("Domain"):
        return False, None, None
    return True, f"{dim_ns}#{dim_local}", f"{mem_ns}#{mem_local}"


def _matches_cik(entity_elem: ElementTree.Element, expected_cik: int) -> bool:
    identifier = entity_elem.find(TAG_IDENTIFIER)
    if identifier is None or identifier.text is None:
        return False
    scheme = identifier.attrib.get("scheme", "").strip()
    ident_text = identifier.text.strip()
    return scheme == SEC_CIK_SCHEME and ident_text.isdigit() and int(ident_text) == expected_cik


def _parse_segment_instant_context(
    context_elem: ElementTree.Element,
    expected_cik: int,
    filing_date_parsed: date,
    ns_by_elem: Mapping[ElementTree.Element, dict[str, str]],
) -> _SegmentInstantContext | None:
    entity = context_elem.find(TAG_ENTITY)
    period = context_elem.find(TAG_PERIOD)
    if entity is None or period is None or not _matches_cik(entity, expected_cik):
        return None
    if period.find(TAG_FOREVER) is not None:
        return None
    instant_el = period.find(TAG_INSTANT)
    if instant_el is None or period.find(TAG_START_DATE) is not None:
        return None
    instant_date = parse_iso_date(instant_el.text)
    if instant_date is None or instant_date > filing_date_parsed:
        return None
    accepted, axis, member = _classify_segment_instant_axis(entity, context_elem, ns_by_elem)
    if not accepted:
        return None
    return _SegmentInstantContext(instant=instant_date.isoformat(), axis=axis, member=member)


def _parse_undimensioned_duration_context(
    context_elem: ElementTree.Element,
    expected_cik: int,
    filing_date_parsed: date,
) -> _DurationContext | None:
    entity = context_elem.find(TAG_ENTITY)
    period = context_elem.find(TAG_PERIOD)
    if entity is None or period is None or not _matches_cik(entity, expected_cik):
        return None
    for container in (entity.find(TAG_SEGMENT), context_elem.find(TAG_SCENARIO)):
        if container is not None and len(container) > 0:
            return None
    if period.find(TAG_INSTANT) is not None or period.find(TAG_FOREVER) is not None:
        return None
    start_el = period.find(TAG_START_DATE)
    end_el = period.find(TAG_END_DATE)
    start_date = parse_iso_date(None if start_el is None else start_el.text)
    end_date = parse_iso_date(None if end_el is None else end_el.text)
    if (
        start_date is None
        or end_date is None
        or start_date >= end_date
        or end_date > filing_date_parsed
    ):
        return None
    return _DurationContext(start=start_date.isoformat(), end=end_date.isoformat())


def _parse_raw_usd_fact(
    elem: ElementTree.Element,
    target_locals: frozenset[str],
    *,
    us_gaap_only: bool,
    ns_map: Mapping[str, str] | None = None,
) -> _RawUsdFact | None:
    ns_uri, local = split_clark_tag(elem.tag)
    if local not in target_locals:
        return None
    if us_gaap_only and not ns_uri.startswith(US_GAAP_NS_PREFIX):
        return None
    if elem.attrib.get(ATTR_XSI_NIL, "").strip().lower() in ("true", "1"):
        return None
    if "scale" in elem.attrib or not is_valid_decimals(elem.attrib.get("decimals")):
        return None
    value = _parse_finite_float(elem.text)
    ctx_ref = elem.attrib.get("contextRef", "").strip()
    unit_ref = elem.attrib.get("unitRef", "").strip()
    if value is None or not ctx_ref or not unit_ref:
        return None
    bound = (
        frozenset(p for p, u in ns_map.items() if p and u == ns_uri)
        if (ns_map and ns_uri)
        else frozenset()
    )
    return _RawUsdFact(
        ns_uri=ns_uri,
        local=local,
        context_ref=ctx_ref,
        unit_ref=unit_ref,
        value=value,
        bound_prefixes=bound,
    )


def _record_usd_unit(
    elem: ElementTree.Element,
    ns_by_elem: Mapping[ElementTree.Element, dict[str, str]],
    seen_units: set[str],
    usd_units: set[str],
) -> None:
    uid = elem.attrib.get("id", "").strip()
    if not uid:
        return
    if uid in seen_units:
        usd_units.discard(uid)
        return
    seen_units.add(uid)
    if _is_usd_unit(elem, ns_by_elem):
        usd_units.add(uid)


def _record_segment_context(
    elem: ElementTree.Element,
    expected_cik: int,
    filing_date_parsed: date,
    ns_by_elem: Mapping[ElementTree.Element, dict[str, str]],
    state: tuple[set[str], dict[str, _SegmentInstantContext]],
) -> None:
    seen_ctxs, contexts = state
    cid = elem.attrib.get("id", "").strip()
    if not cid:
        return
    if cid in seen_ctxs:
        contexts.pop(cid, None)
        return
    seen_ctxs.add(cid)
    parsed = _parse_segment_instant_context(elem, expected_cik, filing_date_parsed, ns_by_elem)
    if parsed is not None:
        contexts[cid] = parsed


def _iterparse_segment_debt_xml(
    xml_bytes: bytes,
    *,
    expected_cik: int,
    filing_date_parsed: date,
    target_tags: frozenset[str],
    allow_extension_tags: bool = False,
) -> tuple[dict[str, _SegmentInstantContext], set[str], list[_RawUsdFact]]:
    contexts: dict[str, _SegmentInstantContext] = {}
    seen_ctxs: set[str] = set()
    usd_units: set[str] = set()
    seen_units: set[str] = set()
    raw_facts: list[_RawUsdFact] = []
    ns_stack: list[dict[str, str]] = [{}]
    pending_ns: dict[str, str] = {}
    ns_by_elem: dict[ElementTree.Element, dict[str, str]] = {}
    depth = 0
    in_meta = False

    try:
        iterator = SafeElementTree.iterparse(
            io.BytesIO(xml_bytes), events=("start", "end", "start-ns")
        )
        for event, payload in iterator:
            if event == "start-ns":
                pending_ns[payload[0]] = payload[1]
                continue
            elem: ElementTree.Element = payload
            if event == "start":
                curr_ns = {**ns_stack[-1], **pending_ns} if pending_ns else ns_stack[-1]
                pending_ns.clear()
                ns_stack.append(curr_ns)
                depth += 1
                if depth == 1 and elem.tag != TAG_XBRL:
                    raise ValueError(f"Expected XBRL root {TAG_XBRL!r}, got {elem.tag!r}")
                in_meta = in_meta or (depth == 2 and elem.tag in (TAG_CONTEXT, TAG_UNIT))
                if in_meta:
                    ns_by_elem[elem] = curr_ns
                continue
            elem_ns = ns_stack.pop()
            if depth == 2:
                if elem.tag == TAG_UNIT:
                    _record_usd_unit(elem, ns_by_elem, seen_units, usd_units)
                    clear_subtree_ns(elem, ns_by_elem)
                    in_meta = False
                elif elem.tag == TAG_CONTEXT:
                    _record_segment_context(
                        elem, expected_cik, filing_date_parsed, ns_by_elem, (seen_ctxs, contexts)
                    )
                    clear_subtree_ns(elem, ns_by_elem)
                    in_meta = False
                elif (
                    fact := _parse_raw_usd_fact(
                        elem,
                        target_tags,
                        us_gaap_only=not allow_extension_tags,
                        ns_map=elem_ns if allow_extension_tags else None,
                    )
                ) is not None:
                    raw_facts.append(fact)
                elem.clear()
            depth -= 1
    except (ElementTree.ParseError, DefusedXmlException) as exc:
        raise ValueError(f"Malformed or unsafe XBRL instance XML for CIK {expected_cik}") from exc

    return contexts, usd_units, raw_facts


def _sum_segment_members(
    members_map: Mapping[str, set[float]],
) -> float | None:
    if not members_map or any(len(vals) != 1 for vals in members_map.values()):
        return None
    values = [next(iter(vals)) for vals in members_map.values()]
    if not any(v > 0.0 for v in values):
        return None
    total = sum(values)
    return total if math.isfinite(total) and total >= 0.0 else None


def _collapse_segment_debt_totals(
    grouped: Mapping[tuple[str, str, str], Mapping[str, set[float]]],
    undim_tag_instants: frozenset[tuple[str, str]],
) -> dict[tuple[str, str], float]:
    best_by_tag_instant: dict[tuple[str, str], float] = {}
    for (tag, instant, _axis), members_map in sorted(grouped.items()):
        key = (tag, instant)
        if key in undim_tag_instants:
            continue
        total = _sum_segment_members(members_map)
        if total is None:
            continue
        prev = best_by_tag_instant.get(key)
        if prev is None or total > prev:
            best_by_tag_instant[key] = total
    return best_by_tag_instant


def _select_segment_target_tags(
    cal_bytes: bytes | None,
    *,
    include_short_term: bool,
    include_long_term: bool,
) -> tuple[frozenset[str], frozenset[tuple[str, str]]]:
    if cal_bytes is not None:
        cal_tags = balance_sheet_debt_tags_from_cal(cal_bytes)
        st_tags = cal_tags.short_term if include_short_term else frozenset()
        lt_tags = cal_tags.long_term if include_long_term else frozenset()
        ext_st = cal_tags.ext_short_term if include_short_term else frozenset()
        ext_lt = cal_tags.ext_long_term if include_long_term else frozenset()
        return st_tags | lt_tags, ext_st | ext_lt
    st_tags = _BS_ST_DEBT_TAGS if include_short_term else frozenset()
    lt_tags = _BS_LT_DEBT_TAGS if include_long_term else frozenset()
    return st_tags | lt_tags, frozenset()


def _is_valid_extension_ns(ns_uri: str) -> bool:
    return bool(ns_uri) and not ns_uri.startswith(
        (_SRT_NS_PREFIX, _DEI_NS_PREFIX, _SEC_XSD_NS_PREFIX, _IFRS_NS_PREFIX, _FASB_NS_PREFIX)
    )


def _collapse_extension_debt_totals(
    ext_undim: Mapping[tuple[str, str], Mapping[str, set[float]]],
    gaap_tag_instants: frozenset[tuple[str, str]],
) -> dict[tuple[str, str], float]:
    resolved: dict[tuple[str, str], float] = {}
    for key, ns_values in sorted(ext_undim.items()):
        if key in gaap_tag_instants or len(ns_values) != 1:
            continue
        vals = next(iter(ns_values.values()))
        if len(vals) != 1:
            continue
        value = next(iter(vals))
        if math.isfinite(value) and value > 0.0:
            resolved[key] = value
    return resolved


def _group_balance_sheet_debt_facts(
    raw_facts: Iterable[_RawUsdFact],
    contexts: Mapping[str, _SegmentInstantContext],
    usd_units: Collection[str],
    gaap_tags: frozenset[str],
    ext_pairs: frozenset[tuple[str, str]],
) -> tuple[
    dict[tuple[str, str, str], dict[str, set[float]]],
    dict[tuple[str, str], dict[str, set[float]]],
    frozenset[tuple[str, str]],
    frozenset[tuple[str, str]],
]:
    ext_locals = frozenset(local for _, local in ext_pairs)
    undim_tag_instants: set[tuple[str, str]] = set()
    gaap_tag_instants: set[tuple[str, str]] = set()
    grouped: dict[tuple[str, str, str], dict[str, set[float]]] = {}
    ext_undim: dict[tuple[str, str], dict[str, set[float]]] = {}
    for fact in raw_facts:
        ctx = contexts.get(fact.context_ref) if fact.unit_ref in usd_units else None
        if ctx is None:
            continue
        if fact.ns_uri.startswith(US_GAAP_NS_PREFIX):
            if fact.local in gaap_tags or fact.local in ext_locals:
                gaap_tag_instants.add((fact.local, ctx.instant))
            if ctx.axis is None:
                if fact.local in gaap_tags:
                    undim_tag_instants.add((fact.local, ctx.instant))
            elif fact.local in gaap_tags and ctx.member is not None:
                grouped.setdefault((fact.local, ctx.instant, ctx.axis), {}).setdefault(
                    ctx.member, set()
                ).add(fact.value)
        elif (
            ctx.axis is None
            and _is_valid_extension_ns(fact.ns_uri)
            and any((prefix, fact.local) in ext_pairs for prefix in fact.bound_prefixes)
        ):
            ext_undim.setdefault((fact.local, ctx.instant), {}).setdefault(fact.ns_uri, set()).add(
                fact.value
            )
    return grouped, ext_undim, frozenset(undim_tag_instants), frozenset(gaap_tag_instants)


def extract_segmented_balance_sheet_debt(
    cal_bytes: bytes | None,
    xml_bytes: bytes,
    *,
    filing: FilingDescriptor,
    include_short_term: bool = True,
    include_long_term: bool = True,
) -> dict[str, list[SecFactEntry]]:
    """Sum single-segment-axis Balance Sheet debt lines (and unambiguous undimensioned
    custom-namespace debt tags matching standard local names in ``_cal.xml``) from one
    10-Q/10-K filing."""
    filing_date_parsed = parse_iso_date(filing.filing_date)
    if filing_date_parsed is None:
        raise ValueError(f"Invalid filing_date {filing.filing_date!r}")
    if filing.form not in ("10-Q", "10-K"):
        return {}
    gaap_tags, ext_pairs = _select_segment_target_tags(
        cal_bytes,
        include_short_term=include_short_term,
        include_long_term=include_long_term,
    )
    target_tags = gaap_tags | frozenset(local for _, local in ext_pairs)
    if not target_tags:
        return {}

    contexts, usd_units, raw_facts = _iterparse_segment_debt_xml(
        xml_bytes,
        expected_cik=filing.cik,
        filing_date_parsed=filing_date_parsed,
        target_tags=target_tags,
        allow_extension_tags=bool(ext_pairs),
    )
    grouped, ext_undim, undim_frozen, gaap_seen = _group_balance_sheet_debt_facts(
        raw_facts, contexts, usd_units, gaap_tags, ext_pairs
    )
    collapsed = _collapse_segment_debt_totals(grouped, undim_frozen)
    for key, value in _collapse_extension_debt_totals(ext_undim, gaap_seen).items():
        collapsed.setdefault(key, value)
    extracted: dict[str, list[SecFactEntry]] = {}
    for (tag, instant), total in sorted(collapsed.items()):
        entry: SecFactEntry = {
            "end": instant,
            "val": total,
            "filed": filing.filing_date,
            "form": filing.form,
        }
        if filing.accession_number:
            entry["accn"] = filing.accession_number
        extracted.setdefault(tag, []).append(entry)
    return extracted


def _record_duration_context(
    elem: ElementTree.Element,
    expected_cik: int,
    filing_date_parsed: date,
    seen_ctxs: set[str],
    contexts: dict[str, _DurationContext],
) -> None:
    cid = elem.attrib.get("id", "").strip()
    if not cid:
        return
    if cid in seen_ctxs:
        contexts.pop(cid, None)
        return
    seen_ctxs.add(cid)
    parsed = _parse_undimensioned_duration_context(elem, expected_cik, filing_date_parsed)
    if parsed is not None:
        contexts[cid] = parsed


def _iterparse_undim_duration_usd_xml(
    xml_bytes: bytes,
    *,
    expected_cik: int,
    filing_date_parsed: date,
    target_locals: frozenset[str],
) -> tuple[dict[str, _DurationContext], set[str], list[_RawUsdFact]]:
    contexts: dict[str, _DurationContext] = {}
    seen_ctxs: set[str] = set()
    usd_units: set[str] = set()
    seen_units: set[str] = set()
    raw_facts: list[_RawUsdFact] = []
    ns_stack: list[dict[str, str]] = [{}]
    pending_ns: dict[str, str] = {}
    ns_by_elem: dict[ElementTree.Element, dict[str, str]] = {}
    depth = 0
    in_unit = False

    try:
        iterator = SafeElementTree.iterparse(
            io.BytesIO(xml_bytes), events=("start", "end", "start-ns")
        )
        for event, payload in iterator:
            if event == "start-ns":
                pending_ns[payload[0]] = payload[1]
                continue
            elem: ElementTree.Element = payload
            if event == "start":
                curr_ns = {**ns_stack[-1], **pending_ns} if pending_ns else ns_stack[-1]
                pending_ns.clear()
                ns_stack.append(curr_ns)
                depth += 1
                if depth == 1 and elem.tag != TAG_XBRL:
                    raise ValueError(f"Expected XBRL root {TAG_XBRL!r}, got {elem.tag!r}")
                in_unit = in_unit or (depth == 2 and elem.tag == TAG_UNIT)
                if in_unit:
                    ns_by_elem[elem] = curr_ns
                continue
            ns_stack.pop()
            if depth == 2:
                if elem.tag == TAG_UNIT:
                    _record_usd_unit(elem, ns_by_elem, seen_units, usd_units)
                    clear_subtree_ns(elem, ns_by_elem)
                    in_unit = False
                elif elem.tag == TAG_CONTEXT:
                    _record_duration_context(
                        elem, expected_cik, filing_date_parsed, seen_ctxs, contexts
                    )
                elif (
                    fact := _parse_raw_usd_fact(elem, target_locals, us_gaap_only=False)
                ) is not None:
                    raw_facts.append(fact)
                elem.clear()
            depth -= 1
    except (ElementTree.ParseError, DefusedXmlException) as exc:
        raise ValueError(f"Malformed or unsafe XBRL instance XML for CIK {expected_cik}") from exc

    return contexts, usd_units, raw_facts


def _net_operating_revenues(
    revenues_by_span: Mapping[tuple[str, str], float],
    nonop_by_span: Mapping[tuple[str, str], Mapping[str, set[float]]],
) -> dict[tuple[str, str], float]:
    adjusted: dict[tuple[str, str], float] = {}
    for span, rev_val in revenues_by_span.items():
        children = nonop_by_span.get(span)
        if not children or any(len(vals) != 1 for vals in children.values()):
            continue
        nonop_sum = sum(next(iter(vals)) for vals in children.values())
        net_op = rev_val - nonop_sum
        if math.isfinite(net_op) and net_op > 0.0 and not math.isclose(net_op, rev_val):
            adjusted[span] = net_op
    return adjusted


def extract_operating_revenues_adjustment(
    cal_bytes: bytes,
    xml_bytes: bytes,
    *,
    filing: FilingDescriptor,
) -> dict[tuple[str, str], float]:
    """Return ``(start, end) -> operating_revenue`` when ``us-gaap:Revenues`` includes non-operating
    children in ``_cal.xml``. Returns ``{}`` when ``us-gaap:Revenues`` has no non-operating
    children (leaving operating rollups untouched)."""
    filing_date_parsed = parse_iso_date(filing.filing_date)
    if filing_date_parsed is None:
        raise ValueError(f"Invalid filing_date {filing.filing_date!r}")
    if filing.form not in ("10-Q", "10-K"):
        return {}
    nonop_children = nonoperating_revenue_children_from_cal(cal_bytes)
    if not nonop_children:
        return {}

    contexts, usd_units, raw_facts = _iterparse_undim_duration_usd_xml(
        xml_bytes,
        expected_cik=filing.cik,
        filing_date_parsed=filing_date_parsed,
        target_locals=nonop_children | frozenset({"Revenues"}),
    )
    revenues_by_span: dict[tuple[str, str], float] = {}
    nonop_by_span: dict[tuple[str, str], dict[str, set[float]]] = {}
    for fact in raw_facts:
        if fact.unit_ref not in usd_units:
            continue
        ctx = contexts.get(fact.context_ref)
        if ctx is None:
            continue
        span = (ctx.start, ctx.end)
        if fact.local == "Revenues" and fact.ns_uri.startswith(US_GAAP_NS_PREFIX):
            prev = revenues_by_span.get(span)
            if prev is None or fact.value > prev:
                revenues_by_span[span] = fact.value
        elif fact.local in nonop_children:
            nonop_by_span.setdefault(span, {}).setdefault(fact.local, set()).add(fact.value)
    return _net_operating_revenues(revenues_by_span, nonop_by_span)


# ---------------------------------------------------------------------------
# Unified single-fetch per-filing iXBRL enrichment orchestrator.
# ---------------------------------------------------------------------------

_ENRICH_LOOKBACK_DAYS = 450
_ENRICH_LOOKAHEAD_DAYS = 120
_REVENUE_COLLISION_RATIO = 1.005
_BANK_INSURER_SIC_MIN = 6000
_BANK_INSURER_SIC_MAX = 6411
_FINANCIAL_REIT_SIC_MIN = 6000
_FINANCIAL_REIT_SIC_MAX = 6799
_REV_CONTRACT_EXCL = "RevenueFromContractWithCustomerExcludingAssessedTax"
_REV_CONTRACT_INCL = "RevenueFromContractWithCustomerIncludingAssessedTax"
_DISPOSITION_GAIN_TAG = "GainLossOnDispositionOfAssets1"


@dataclass(frozen=True)
class FilingEnrichmentRequest:
    """Bounds and issuer context for selective per-filing iXBRL enrichment."""

    cik: int
    window: FilerWindow
    start: date
    end: date
    accepted_forms: Collection[str]
    instrument_id: str = ""
    sic: str | None = None


@dataclass(frozen=True)
class _FilingNeeds:
    class_shares: bool
    segment_debt_st: bool
    segment_debt_lt: bool
    revenue_cal: bool

    @property
    def segment_debt(self) -> bool:
        return self.segment_debt_st or self.segment_debt_lt

    @property
    def any_needed(self) -> bool:
        return self.class_shares or self.segment_debt or self.revenue_cal


def _sic_in_range(sic: str | None, low: int, high: int) -> bool:
    if sic is None:
        return False
    digits = sic.strip()
    return digits.isdigit() and low <= int(digits) <= high


def _filing_accns_in_window(
    raw_facts: Mapping[str, list[SecFactEntry]],
    req: FilingEnrichmentRequest,
) -> set[str]:
    lo = req.start - timedelta(days=_ENRICH_LOOKBACK_DAYS)
    hi = req.end + timedelta(days=_ENRICH_LOOKAHEAD_DAYS)
    accns: set[str] = set()
    for entries in raw_facts.values():
        for e in entries:
            accn = e.get("accn")
            if not accn or e.get("form") not in req.accepted_forms:
                continue
            filed = parse_iso_date(e.get("filed"))
            if filed is not None and lo <= filed <= hi and req.window.covers(filed):
                accns.add(accn)
    return accns


def _needs_revenue_cal_check(
    accn: str,
    raw_facts: Mapping[str, list[SecFactEntry]],
    companyfacts: SecCompanyFacts,
    sic: str | None,
) -> bool:
    if _sic_in_range(sic, _FINANCIAL_REIT_SIC_MIN, _FINANCIAL_REIT_SIC_MAX):
        return False
    rev_by_span: dict[tuple[str, str], float] = {}
    for e in raw_facts.get("Revenues", []):
        if e.get("accn") == accn and "start" in e:
            span = (e["start"], e["end"])
            rev_by_span[span] = max(rev_by_span.get(span, float(e["val"])), float(e["val"]))
    if not rev_by_span:
        return False
    for e in raw_facts.get(_REV_CONTRACT_EXCL, []):
        if e.get("accn") == accn and "start" in e:
            rev = rev_by_span.get((e["start"], e["end"]))
            val = float(e["val"])
            if rev is not None and val > 0.0 and rev > val * _REVENUE_COLLISION_RATIO:
                return True
    if any(e.get("accn") == accn for e in raw_facts.get(_REV_CONTRACT_INCL, [])):
        return True
    us_gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    disp_entries = us_gaap.get(_DISPOSITION_GAIN_TAG, {}).get("units", {}).get("USD", [])
    return any(e.get("accn") == accn for e in disp_entries)


def _needs_for_accession(
    accn: str,
    raw_facts: Mapping[str, list[SecFactEntry]],
    companyfacts: SecCompanyFacts,
    request: FilingEnrichmentRequest,
) -> _FilingNeeds:
    has_cover = any(
        e.get("accn") == accn and float(e["val"]) > 0.0
        for e in raw_facts.get("EntityCommonStockSharesOutstanding", [])
    )
    has_dur_shares = any(
        e.get("accn") == accn and "start" in e and float(e["val"]) > 0.0
        for tag in (
            "WeightedAverageNumberOfSharesOutstandingBasic",
            "WeightedAverageNumberOfDilutedSharesOutstanding",
            "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
        )
        for e in raw_facts.get(tag, [])
    )
    has_any_eps = any(
        e.get("accn") == accn and "start" in e
        for tag in (
            "EarningsPerShareDiluted",
            "EarningsPerShareBasicAndDiluted",
            "EarningsPerShareBasic",
        )
        for e in raw_facts.get(tag, [])
    )
    has_dei_facts = bool(companyfacts.get("facts", {}).get("dei"))
    has_class_suffix = target_share_class_from_instrument(request.instrument_id) is not None
    need_class = (
        (not has_dur_shares)
        or (not has_any_eps)
        or ((not has_cover) and (has_dei_facts or has_class_suffix))
    )

    has_known_sic = request.sic is not None and request.sic.strip().isdigit()
    is_bank_insurer = _sic_in_range(request.sic, _BANK_INSURER_SIC_MIN, _BANK_INSURER_SIC_MAX)
    can_check_segment_debt = has_known_sic and not is_bank_insurer
    has_st = any(
        e.get("accn") == accn
        for tag in (
            *_BS_ST_DEBT_TAGS,
            "NotesAndLoansPayable",
            "LongTermDebtMaturitiesRepaymentsOfPrincipalInNextTwelveMonths",
        )
        for e in raw_facts.get(tag, [])
    )
    has_lt = any(
        e.get("accn") == accn
        for tag in (
            *_BS_LT_DEBT_TAGS,
            "LongTermDebt",
        )
        for e in raw_facts.get(tag, [])
    )
    need_rev = _needs_revenue_cal_check(accn, raw_facts, companyfacts, request.sic)
    return _FilingNeeds(
        class_shares=need_class,
        segment_debt_st=can_check_segment_debt and (not has_st),
        segment_debt_lt=can_check_segment_debt and (not has_lt),
        revenue_cal=need_rev,
    )


def _descriptors_by_accn(
    cik: int,
    arrays: SecFilingArrays,
    target_accns: frozenset[str],
    accepted_forms: frozenset[str],
) -> dict[str, FilingDescriptor]:
    out: dict[str, FilingDescriptor] = {}
    for form, filed, accn, doc in zip(
        arrays["form"],
        arrays["filingDate"],
        arrays["accessionNumber"],
        arrays["primaryDocument"],
        strict=True,
    ):
        if accn in target_accns and form in accepted_forms:
            out[accn] = FilingDescriptor(
                cik=cik,
                form=form,
                filing_date=filed,
                accession_number=accn,
                primary_document=doc,
            )
    return out


def _resolve_descriptors(
    client: SecFilingDocumentsClient,
    req: FilingEnrichmentRequest,
    target_accns: frozenset[str],
    submissions_sweep: CikSubmissionsSweep | None,
) -> list[FilingDescriptor]:
    accepted = frozenset(req.accepted_forms)
    sweep = (
        submissions_sweep if submissions_sweep is not None else CikSubmissionsSweep(client, req.cik)
    )
    submissions = sweep.submissions()
    by_accn = _descriptors_by_accn(
        req.cik, submissions["filings"]["recent"], target_accns, accepted
    )
    remaining = target_accns - by_accn.keys()
    if remaining:
        lo = req.start - timedelta(days=_ENRICH_LOOKBACK_DAYS)
        hi = req.end + timedelta(days=_ENRICH_LOOKAHEAD_DAYS)
        for page_name in overflow_pages_for_window(submissions["filings"]["files"], lo, hi):
            page = sweep.page(page_name)
            by_accn.update(_descriptors_by_accn(req.cik, page, remaining, accepted))
            remaining = target_accns - by_accn.keys()
            if not remaining:
                break
    return sorted(by_accn.values(), key=lambda f: (f.filing_date, f.accession_number))


def _merge_missing_entries(
    target: dict[str, list[SecFactEntry]],
    incoming: Mapping[str, list[SecFactEntry]],
    *,
    accn: str,
) -> None:
    for tag, entries in incoming.items():
        if not entries:
            continue
        existing = target.setdefault(tag, [])
        existing_keys = {
            (e.get("accn"), e.get("start"), e.get("end")) for e in existing if e.get("accn") == accn
        }
        for entry in entries:
            key = (entry.get("accn"), entry.get("start"), entry.get("end"))
            if key not in existing_keys:
                existing.append(entry)
                existing_keys.add(key)


def _apply_revenue_adjustments(
    raw_facts: dict[str, list[SecFactEntry]],
    accn: str,
    adjustments: Mapping[tuple[str, str], float],
) -> None:
    if not adjustments or "Revenues" not in raw_facts:
        return
    updated: list[SecFactEntry] = []
    for entry in raw_facts["Revenues"]:
        if entry.get("accn") == accn and "start" in entry:
            new_val = adjustments.get((entry["start"], entry["end"]))
            if new_val is not None:
                updated.append({**entry, "val": new_val})
                continue
        updated.append(entry)
    raw_facts["Revenues"] = updated


def _enrich_one_filing(
    client: SecFilingDocumentsClient,
    filing: FilingDescriptor,
    needs: _FilingNeeds,
    raw_facts: dict[str, list[SecFactEntry]],
    instrument_id: str,
) -> None:
    nodash = filing.accession_number.replace("-", "")
    if not nodash.isdigit():
        return
    base_url = ARCHIVES_DIR_URL_TEMPLATE.format(cik=filing.cik, accession_nodashes=nodash)
    index_bytes = client.fetch_raw_document(f"{base_url}/index.json")
    filenames = parse_index_filenames(index_bytes)
    instance_name = select_xbrl_instance_filename(filenames, filing.primary_document)
    if instance_name is None:
        return
    cal_name = (
        select_xbrl_calculation_filename(filenames, filing.primary_document)
        if (needs.segment_debt or needs.revenue_cal)
        else None
    )
    cal_bytes = (
        client.fetch_raw_document(f"{base_url}/{cal_name}") if cal_name is not None else None
    )
    debt_cal_actionable = False
    if needs.segment_debt:
        if cal_bytes is None:
            debt_cal_actionable = needs.segment_debt_st and needs.segment_debt_lt
        else:
            cal_tags = balance_sheet_debt_tags_from_cal(cal_bytes)
            debt_cal_actionable = (
                needs.segment_debt_st and bool(cal_tags.short_term | cal_tags.ext_short_term)
            ) or (needs.segment_debt_lt and bool(cal_tags.long_term | cal_tags.ext_long_term))
    rev_cal_actionable = (
        needs.revenue_cal
        and cal_bytes is not None
        and bool(nonoperating_revenue_children_from_cal(cal_bytes))
    )
    if not (needs.class_shares or debt_cal_actionable or rev_cal_actionable):
        return
    xml_bytes = client.fetch_raw_document(f"{base_url}/{instance_name}")
    if needs.class_shares:
        class_facts = extract_class_of_stock_filing_facts(
            xml_bytes, filing=filing, instrument_id=instrument_id
        )
        _merge_missing_entries(raw_facts, class_facts, accn=filing.accession_number)
    if debt_cal_actionable:
        debt_facts = extract_segmented_balance_sheet_debt(
            cal_bytes,
            xml_bytes,
            filing=filing,
            include_short_term=needs.segment_debt_st,
            include_long_term=needs.segment_debt_lt,
        )
        _merge_missing_entries(raw_facts, debt_facts, accn=filing.accession_number)
    if rev_cal_actionable and cal_bytes is not None:
        adjustments = extract_operating_revenues_adjustment(cal_bytes, xml_bytes, filing=filing)
        _apply_revenue_adjustments(raw_facts, filing.accession_number, adjustments)


def enrich_fundamental_raw_facts(
    client: SecFilingDocumentsClient,
    raw_facts: dict[str, list[SecFactEntry]],
    companyfacts: SecCompanyFacts,
    request: FilingEnrichmentRequest,
    *,
    submissions_sweep: CikSubmissionsSweep | None = None,
) -> dict[str, list[SecFactEntry]]:
    """Selectively enrich raw fundamental facts via single-fetch per-filing iXBRL/``_cal.xml``."""
    accns = _filing_accns_in_window(raw_facts, request)
    needs_by_accn: dict[str, _FilingNeeds] = {}
    for accn in accns:
        needs = _needs_for_accession(accn, raw_facts, companyfacts, request)
        if needs.any_needed:
            needs_by_accn[accn] = needs
    if not needs_by_accn:
        return raw_facts

    enriched: dict[str, list[SecFactEntry]] = {
        tag: list(entries) for tag, entries in raw_facts.items()
    }
    descriptors = _resolve_descriptors(
        client, request, frozenset(needs_by_accn.keys()), submissions_sweep
    )
    for filing in descriptors:
        filing_needs = needs_by_accn.get(filing.accession_number)
        if filing_needs is None:
            continue
        try:
            _enrich_one_filing(client, filing, filing_needs, enriched, request.instrument_id)
        except (ValueError, KeyError, TypeError) as exc:
            logger.warning(
                "sec_xbrl_filing_enrichment_skipped",
                extra={
                    "cik": filing.cik,
                    "accession_number": filing.accession_number,
                    "error_type": type(exc).__name__,
                },
            )
    return enriched
