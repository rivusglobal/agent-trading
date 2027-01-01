"""Filing-level SEC XBRL share-basis fallback for periods omitted from ``companyfacts``.

SEC's ``companyfacts`` API publishes only undimensioned entity-wide facts. Some filers (e.g. LYB)
report ``us-gaap:WeightedAverageNumberOfSharesOutstandingBasic`` solely on
``us-gaap:StatementOperatingActivitiesSegmentAxis`` (``SegmentContinuingOperationsMember`` /
``SegmentDiscontinuedOperationsMember``), so ``companyfacts`` omits those periods even though the
filing's XBRL instance carries the exact consolidated basic weighted-average share count.

Strict validation contract (fail closed, never substitute instant cover shares):
- Only ``10-Q`` / ``10-K`` filings (exact form match).
- Context entity identifier must match ``expected_cik`` under ``http://www.sec.gov/CIK``.
- Context period must be a strictly positive duration (``startDate < endDate``); instant/forever
  contexts are rejected.
- Context dimensions must be either undimensioned, explicit ``SegmentDomain``, or a single
  ``us-gaap:StatementOperatingActivitiesSegmentAxis`` dimension with
  ``SegmentContinuingOperationsMember`` / ``SegmentDiscontinuedOperationsMember``. Any other axis,
  multi-axis context, typed dimension, or non-dimensional segment/scenario content is rejected.
- Unit must be solely ``xbrli:shares`` (resolved by XML namespace URI, never currency or ratio).
- Per ``(tag, start, end)`` in a filing: undimensioned facts take precedence (all duplicates must
  agree); otherwise continuing-operations must be present and every continuing/discontinued fact
  for that span must agree identically, else the conflicting span is refused and logged.
- Every emitted fact is stamped with the filing's own ``filingDate`` (first-filed PIT semantics).
"""

from __future__ import annotations

import calendar
import io
import json
import logging
import math
import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Protocol, runtime_checkable
from xml.etree import ElementTree  # Element type hints and ParseError only; parsed via defusedxml

from defusedxml import DefusedXmlException
from defusedxml import ElementTree as SafeElementTree

from rivus.adapters.sec.submission_filings import CikSubmissionsSweep, overflow_pages_for_window
from rivus.adapters.sec.types import SecFactEntry, SecFilingArrays, SecSubmissions

logger = logging.getLogger(__name__)

ARCHIVES_DIR_URL_TEMPLATE = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodashes}"
XBRLI_NS = "http://www.xbrl.org/2003/instance"
_XBRLDI_NS = "http://xbrl.org/2006/xbrldi"
_XSI_NS = "http://www.w3.org/2001/XMLSchema-instance"
US_GAAP_NS_PREFIX = "http://fasb.org/us-gaap/"
SEC_CIK_SCHEME = "http://www.sec.gov/CIK"

TAG_XBRL = f"{{{XBRLI_NS}}}xbrl"
TAG_UNIT = f"{{{XBRLI_NS}}}unit"
TAG_MEASURE = f"{{{XBRLI_NS}}}measure"
TAG_CONTEXT = f"{{{XBRLI_NS}}}context"
TAG_ENTITY = f"{{{XBRLI_NS}}}entity"
TAG_IDENTIFIER = f"{{{XBRLI_NS}}}identifier"
TAG_SEGMENT = f"{{{XBRLI_NS}}}segment"
TAG_SCENARIO = f"{{{XBRLI_NS}}}scenario"
TAG_PERIOD = f"{{{XBRLI_NS}}}period"
TAG_START_DATE = f"{{{XBRLI_NS}}}startDate"
TAG_END_DATE = f"{{{XBRLI_NS}}}endDate"
TAG_INSTANT = f"{{{XBRLI_NS}}}instant"
TAG_FOREVER = f"{{{XBRLI_NS}}}forever"
TAG_DIVIDE = f"{{{XBRLI_NS}}}divide"
TAG_UNIT_NUMERATOR = f"{{{XBRLI_NS}}}unitNumerator"
TAG_UNIT_DENOMINATOR = f"{{{XBRLI_NS}}}unitDenominator"
_TAG_EXPLICIT_MEMBER = f"{{{_XBRLDI_NS}}}explicitMember"
ATTR_XSI_NIL = f"{{{_XSI_NS}}}nil"
_ISO4217_NS = "http://www.xbrl.org/2003/iso4217"
_DEI_NS_PREFIX = "http://xbrl.sec.gov/dei/"

_OPS_SEGMENT_AXIS = "StatementOperatingActivitiesSegmentAxis"
_CLASS_OF_STOCK_AXIS = "StatementClassOfStockAxis"
_SEGMENT_DOMAIN = "SegmentDomain"
_CONTINUING_MEMBER = "SegmentContinuingOperationsMember"
_DISCONTINUED_MEMBER = "SegmentDiscontinuedOperationsMember"
_EXCLUDED_CLASS_TOKENS: tuple[str, ...] = (
    "preferred",
    "treasury",
    "warrant",
    "option",
    "depositary",
    "redeemable",
)
_CLASS_LETTER_RE = re.compile(r"Class([A-Z])(?=[A-Z0-9_]|$)")
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_CLASS_EPS_TAGS: tuple[str, ...] = (
    "EarningsPerShareDiluted",
    "EarningsPerShareBasicAndDiluted",
    "EarningsPerShareBasic",
)
_CLASS_DURATION_SHARE_TAGS: tuple[str, ...] = (
    "WeightedAverageNumberOfSharesOutstandingBasic",
    "WeightedAverageNumberOfDilutedSharesOutstanding",
    "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
)
_CLASS_COVER_TAG = "EntityCommonStockSharesOutstanding"
_CLASS_NET_INCOME_TAG = "NetIncomeLoss"
_CLASS_RECONCILE_TOL = 0.02
_CLASS_EQUAL_EPS_TOL = 0.02
_CLASS_SUM_SANITY_TOL = 0.05
_CLASS_COVER_BAND_LOW = 0.75
_CLASS_COVER_BAND_HIGH = 1.25
_CLASS_MIN_EPS_FOR_RECON = 0.10
# Symmetric band around 1.0 treating dividend-tier EPS differences on 1:1 convertible classes
# (e.g. 90% dividend cap or 10% higher common dividend) as 1:1 rather than unequal conversion.
_CLASS_DIVIDEND_TIER_LOW = 0.85
_CLASS_DIVIDEND_TIER_HIGH = 1.0 / _CLASS_DIVIDEND_TIER_LOW
_CLASS_SNAP_REL_TOL = 0.002
_CLASS_CONVERSION_SNAP_TOL = 0.01
_CLASS_IF_CONVERTED_MIN_JUMP = 0.05
_CLASS_IF_CONVERTED_MIN_EPS_RATIO = 2.0

_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_DECIMALS_RE = re.compile(r"^[+-]?\d+$")
_REPORT_XML_RE = re.compile(r"^r\d+\.xml$", re.IGNORECASE)
_EXCLUDED_XML_SUFFIXES: tuple[str, ...] = (
    "_cal.xml",
    "_def.xml",
    "_lab.xml",
    "_pre.xml",
    "_htm.xml",
)
_EXCLUDED_XML_NAMES: frozenset[str] = frozenset(
    {"filingsummary.xml", "financial_report.xml", "metalinks.xml"}
)


_ShareSample = tuple[float, str | None]


class _ShareContextBasis(StrEnum):
    UNDIMENSIONED = "undimensioned"
    CONTINUING_OPERATIONS = "continuing_operations"
    DISCONTINUED_OPERATIONS = "discontinued_operations"


@dataclass(frozen=True)
class _ShareContext:
    start: str
    end: str
    basis: _ShareContextBasis


@dataclass(frozen=True)
class _RawShareFact:
    tag: str
    context_ref: str
    unit_ref: str
    value: float
    decimals: str | None = None


@dataclass(frozen=True, order=True)
class _DecimalsPrecision:
    is_infinite: bool
    digits: int

    def half_rounding_step(self) -> float:
        if self.is_infinite or self.digits > 300:
            return 0.0
        return 0.5 * (10.0 ** (-self.digits))


@dataclass(frozen=True)
class FilingDescriptor:
    """Identity of one SEC filing whose XBRL instance XML is being extracted."""

    cik: int
    form: str
    filing_date: str
    accession_number: str = ""
    primary_document: str = ""


@dataclass(frozen=True)
class FilingSharesRequest:
    """Target dates, forms, and share tags for filing-level share fallback."""

    cik: int
    filing_dates: Collection[str]
    accepted_forms: Collection[str]
    share_tags: Collection[str]


@runtime_checkable
class SecFilingDocumentsClient(Protocol):
    """EDGAR submissions + Archives document fetch capability (satisfied by HttpSecXbrlClient)."""

    def fetch_submissions(self, cik: int) -> SecSubmissions:
        """Return the main submissions document for ``cik``."""
        ...

    def fetch_submissions_page(self, document_name: str) -> SecFilingArrays:
        """Return one overflow submissions page."""
        ...

    def fetch_raw_document(self, url: str) -> bytes:
        """Fetch one ``www.sec.gov`` document through the run's SEC throttle."""
        ...


class CachedFilingDocumentsClient:
    """Per-CIK cache for EDGAR filing documents within a single extraction pass.

    Scoped strictly to one CIK pass (never process-global) so omitted-filing recovery,
    share-basis fallback, and filing enrichment reuse already-fetched ``index.json`` and
    filing XML bytes without duplicate SEC requests. Failed fetches are never cached.
    """

    def __init__(self, inner: SecFilingDocumentsClient) -> None:
        self._inner = inner
        self._raw_docs: dict[str, bytes] = {}

    def fetch_submissions(self, cik: int) -> SecSubmissions:
        return self._inner.fetch_submissions(cik)

    def fetch_submissions_page(self, document_name: str) -> SecFilingArrays:
        return self._inner.fetch_submissions_page(document_name)

    def fetch_raw_document(self, url: str) -> bytes:
        cached = self._raw_docs.get(url)
        if cached is not None:
            return cached
        payload = self._inner.fetch_raw_document(url)
        if payload is not None:
            self._raw_docs[url] = payload
        return payload


def _is_safe_filename(name: str) -> bool:
    return bool(name) and ".." not in name and _SAFE_FILENAME_RE.match(name) is not None


def select_xbrl_instance_filename(filenames: Iterable[str], primary_document: str) -> str | None:
    """Pick the filing's XBRL instance XML filename from an EDGAR ``index.json`` listing.

    Prefers the primary document's EDGAR-extracted ``<stem>_htm.xml`` for Inline XBRL filings,
    then a standalone ``<stem>.xml`` paired with ``<stem>.xsd`` for traditional XBRL filings.
    Returns ``None`` for pre-XBRL filings or ambiguous listings (never guesses).
    """
    safe_names = [name for name in filenames if _is_safe_filename(name)]
    by_lower = {name.lower(): name for name in safe_names}

    primary_lower = primary_document.strip().lower()
    if primary_lower.endswith((".htm", ".html")):
        expected_htm_xml = f"{Path(primary_document.strip()).stem}_htm.xml".lower()
        if expected_htm_xml in by_lower:
            return by_lower[expected_htm_xml]

    htm_xmls = sorted(name for name in safe_names if name.lower().endswith("_htm.xml"))
    if len(htm_xmls) == 1:
        return htm_xmls[0]
    if len(htm_xmls) > 1:
        logger.warning(
            "sec_xbrl_ambiguous_instance_xml",
            extra={"primary_document": primary_document, "candidates": htm_xmls},
        )
        return None

    xsd_stems = {Path(name).stem.lower() for name in safe_names if name.lower().endswith(".xsd")}
    candidates = sorted(
        name
        for name in safe_names
        if name.lower().endswith(".xml")
        and not name.lower().endswith(_EXCLUDED_XML_SUFFIXES)
        and name.lower() not in _EXCLUDED_XML_NAMES
        and not _REPORT_XML_RE.match(name)
    )
    if not candidates:
        return None

    xsd_matched = [name for name in candidates if Path(name).stem.lower() in xsd_stems]
    if len(xsd_matched) == 1:
        return xsd_matched[0]
    if len(candidates) == 1:
        return candidates[0]

    logger.warning(
        "sec_xbrl_ambiguous_instance_xml",
        extra={"primary_document": primary_document, "candidates": candidates},
    )
    return None


def split_clark_tag(tag: str) -> tuple[str, str]:
    if tag.startswith("{") and "}" in tag:
        ns, local = tag[1:].split("}", 1)
        return ns, local
    return "", tag


def resolve_qname(
    raw: str, ns_map: dict[str, str], *, use_default_ns: bool
) -> tuple[str, str] | None:
    stripped = raw.strip()
    if not stripped:
        return None
    if ":" in stripped:
        prefix, local = stripped.split(":", 1)
        if not prefix or not local or ":" in local:
            return None
        uri = ns_map.get(prefix)
        return (uri, local) if uri is not None else None
    if not use_default_ns:
        return None
    uri = ns_map.get("")
    return (uri, stripped) if uri is not None else None


def parse_iso_date(raw: str | None) -> date | None:
    if raw is None:
        return None
    match = _ISO_DATE_RE.match(raw.strip())
    if match is None:
        return None
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if not (1 <= month <= 12):
        return None
    if not (1 <= day <= calendar.monthrange(year, month)[1]):
        return None
    return date(year, month, day)


def _parse_positive_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not _NUMBER_RE.match(stripped):
        return None
    value = float(stripped)
    return value if math.isfinite(value) and value > 0.0 else None


def is_valid_decimals(raw: str | None) -> bool:
    if raw is None:
        return True
    stripped = raw.strip()
    return stripped == "INF" or _DECIMALS_RE.match(stripped) is not None


def _parse_decimals_precision(raw: str | int | None) -> _DecimalsPrecision | None:
    """Parse XBRL ``decimals`` (``"INF"`` or integer) into a sortable precision, else ``None``."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        digits = raw
    elif isinstance(raw, str):
        stripped = raw.strip()
        if stripped == "INF":
            return _DecimalsPrecision(is_infinite=True, digits=0)
        if _DECIMALS_RE.match(stripped) is None:
            return None
        digits = int(stripped)
    else:
        return None
    if digits < -300:
        return None
    return _DecimalsPrecision(is_infinite=False, digits=digits)


def resolve_consistent_share_value(
    samples: Iterable[tuple[float, str | int | None]],
) -> float | None:
    """Resolve duplicate share facts for one span, allowing XBRL rounding differences only.

    Identical values agree regardless of ``decimals``. Distinct values are accepted only when
    every fact declares a valid ``decimals``, facts at the same precision agree, and every coarser
    value lies within ``0.5 * 10**(-decimals_coarse)`` (plus float tolerance) of the unique
    highest-precision value. Any other disagreement fails closed (returns ``None``).
    """
    sample_list = list(samples)
    if not sample_list:
        return None
    distinct_values = {value for value, _ in sample_list}
    if len(distinct_values) == 1:
        return next(iter(distinct_values))

    by_precision: dict[_DecimalsPrecision, set[float]] = {}
    for value, raw_decimals in sample_list:
        prec = _parse_decimals_precision(raw_decimals)
        if prec is None:
            return None
        by_precision.setdefault(prec, set()).add(value)

    if any(len(vals) != 1 for vals in by_precision.values()):
        return None

    max_prec = max(by_precision)
    best_value = next(iter(by_precision[max_prec]))
    for prec, vals in by_precision.items():
        if prec == max_prec:
            continue
        coarse_value = next(iter(vals))
        half_step = prec.half_rounding_step()
        tol = 1e-12 * half_step + 1e-14 * max(abs(best_value), abs(coarse_value))
        if abs(best_value - coarse_value) > half_step + tol:
            return None
    return best_value


def _is_valid_shares_unit(
    unit_elem: ElementTree.Element, ns_by_elem: dict[ElementTree.Element, dict[str, str]]
) -> bool:
    children = list(unit_elem)
    if len(children) != 1 or children[0].tag != TAG_MEASURE:
        return False
    measure = children[0]
    resolved = resolve_qname(measure.text or "", ns_by_elem.get(measure, {}), use_default_ns=True)
    return resolved == (XBRLI_NS, "shares")


def _classify_context_basis(
    entity_elem: ElementTree.Element,
    context_elem: ElementTree.Element,
    ns_by_elem: dict[ElementTree.Element, dict[str, str]],
) -> _ShareContextBasis | None:
    dim_containers = [
        container
        for container in (entity_elem.find(TAG_SEGMENT), context_elem.find(TAG_SCENARIO))
        if container is not None
    ]
    members: list[tuple[tuple[str, str], tuple[str, str]]] = []
    for container in dim_containers:
        for child in container:
            if child.tag != _TAG_EXPLICIT_MEMBER:
                return None
            child_ns = ns_by_elem.get(child, {})
            dim_qname = resolve_qname(
                child.attrib.get("dimension", ""), child_ns, use_default_ns=False
            )
            mem_qname = resolve_qname(child.text or "", child_ns, use_default_ns=True)
            if dim_qname is None or mem_qname is None:
                return None
            members.append((dim_qname, mem_qname))

    if not members:
        return _ShareContextBasis.UNDIMENSIONED
    if len(members) != 1:
        return None

    (dim_ns, dim_local), (mem_ns, mem_local) = members[0]
    if not (
        dim_ns.startswith(US_GAAP_NS_PREFIX)
        and dim_local == _OPS_SEGMENT_AXIS
        and mem_ns.startswith(US_GAAP_NS_PREFIX)
    ):
        return None
    if mem_local == _SEGMENT_DOMAIN:
        return _ShareContextBasis.UNDIMENSIONED
    if mem_local == _CONTINUING_MEMBER:
        return _ShareContextBasis.CONTINUING_OPERATIONS
    if mem_local == _DISCONTINUED_MEMBER:
        return _ShareContextBasis.DISCONTINUED_OPERATIONS
    return None


def _parse_share_context(
    context_elem: ElementTree.Element,
    expected_cik: int,
    ns_by_elem: dict[ElementTree.Element, dict[str, str]],
) -> _ShareContext | None:
    entity = context_elem.find(TAG_ENTITY)
    period = context_elem.find(TAG_PERIOD)
    if entity is None or period is None:
        return None

    identifier = entity.find(TAG_IDENTIFIER)
    if identifier is None or identifier.text is None:
        return None
    scheme = identifier.attrib.get("scheme", "").strip()
    ident_text = identifier.text.strip()
    if scheme != SEC_CIK_SCHEME or not ident_text.isdigit() or int(ident_text) != expected_cik:
        return None

    if period.find(TAG_INSTANT) is not None or period.find(TAG_FOREVER) is not None:
        return None
    start_el = period.find(TAG_START_DATE)
    end_el = period.find(TAG_END_DATE)
    start_date = parse_iso_date(None if start_el is None else start_el.text)
    end_date = parse_iso_date(None if end_el is None else end_el.text)
    if start_date is None or end_date is None or start_date >= end_date:
        return None

    basis = _classify_context_basis(entity, context_elem, ns_by_elem)
    if basis is None:
        return None
    return _ShareContext(start=start_date.isoformat(), end=end_date.isoformat(), basis=basis)


def clear_subtree_ns(
    elem: ElementTree.Element, ns_by_elem: dict[ElementTree.Element, dict[str, str]]
) -> None:
    for node in elem.iter():
        ns_by_elem.pop(node, None)


def _parse_raw_share_fact(
    elem: ElementTree.Element, share_tag_set: frozenset[str]
) -> _RawShareFact | None:
    ns_uri, local = split_clark_tag(elem.tag)
    if not (ns_uri.startswith(US_GAAP_NS_PREFIX) and local in share_tag_set):
        return None
    if elem.attrib.get(ATTR_XSI_NIL, "").strip().lower() in ("true", "1"):
        return None
    raw_decimals = elem.attrib.get("decimals")
    if "scale" in elem.attrib or not is_valid_decimals(raw_decimals):
        return None
    value = _parse_positive_float(elem.text)
    ctx_ref = elem.attrib.get("contextRef", "").strip()
    unit_ref = elem.attrib.get("unitRef", "").strip()
    if value is None or not ctx_ref or not unit_ref:
        return None
    decimals = None if raw_decimals is None else raw_decimals.strip()
    return _RawShareFact(
        tag=local, context_ref=ctx_ref, unit_ref=unit_ref, value=value, decimals=decimals
    )


def _record_unit(
    elem: ElementTree.Element,
    ns_by_elem: dict[ElementTree.Element, dict[str, str]],
    seen_unit_ids: set[str],
    share_units: set[str],
) -> None:
    unit_id = elem.attrib.get("id", "").strip()
    if not unit_id:
        return
    if unit_id in seen_unit_ids:
        share_units.discard(unit_id)
        return
    seen_unit_ids.add(unit_id)
    if _is_valid_shares_unit(elem, ns_by_elem):
        share_units.add(unit_id)


def _record_context(
    elem: ElementTree.Element,
    expected_cik: int,
    ns_by_elem: dict[ElementTree.Element, dict[str, str]],
    seen_context_ids: set[str],
    contexts: dict[str, _ShareContext],
) -> None:
    ctx_id = elem.attrib.get("id", "").strip()
    if not ctx_id:
        return
    if ctx_id in seen_context_ids:
        contexts.pop(ctx_id, None)
        return
    seen_context_ids.add(ctx_id)
    parsed = _parse_share_context(elem, expected_cik, ns_by_elem)
    if parsed is not None:
        contexts[ctx_id] = parsed


def _parse_instance_xml(
    xml_bytes: bytes,
    *,
    expected_cik: int,
    share_tag_set: frozenset[str],
) -> tuple[dict[str, _ShareContext], set[str], list[_RawShareFact]]:
    contexts: dict[str, _ShareContext] = {}
    seen_context_ids: set[str] = set()
    share_units: set[str] = set()
    seen_unit_ids: set[str] = set()
    raw_facts: list[_RawShareFact] = []
    ns_stack: list[dict[str, str]] = [{}]
    pending_ns: dict[str, str] = {}
    ns_by_elem: dict[ElementTree.Element, dict[str, str]] = {}
    depth = 0
    in_meta_subtree = False

    try:
        iterator = SafeElementTree.iterparse(
            io.BytesIO(xml_bytes), events=("start", "end", "start-ns")
        )
        for event, payload in iterator:
            if event == "start-ns":
                prefix, uri = payload
                pending_ns[prefix] = uri
                continue
            elem: ElementTree.Element = payload
            if event == "start":
                current_ns = {**ns_stack[-1], **pending_ns} if pending_ns else ns_stack[-1]
                pending_ns.clear()
                ns_stack.append(current_ns)
                depth += 1
                if depth == 1 and elem.tag != TAG_XBRL:
                    raise ValueError(f"Expected XBRL root {TAG_XBRL!r}, got {elem.tag!r}")
                if depth == 2 and elem.tag in (TAG_CONTEXT, TAG_UNIT):
                    in_meta_subtree = True
                if in_meta_subtree:
                    ns_by_elem[elem] = current_ns
                continue

            ns_stack.pop()
            if depth == 2:
                if elem.tag == TAG_UNIT:
                    _record_unit(elem, ns_by_elem, seen_unit_ids, share_units)
                    clear_subtree_ns(elem, ns_by_elem)
                    in_meta_subtree = False
                elif elem.tag == TAG_CONTEXT:
                    _record_context(elem, expected_cik, ns_by_elem, seen_context_ids, contexts)
                    clear_subtree_ns(elem, ns_by_elem)
                    in_meta_subtree = False
                elif (raw_fact := _parse_raw_share_fact(elem, share_tag_set)) is not None:
                    raw_facts.append(raw_fact)
                elem.clear()
            depth -= 1
    except (ElementTree.ParseError, DefusedXmlException) as exc:
        raise ValueError(f"Malformed or unsafe XBRL instance XML for CIK {expected_cik}") from exc

    return contexts, share_units, raw_facts


def extract_filing_share_facts(
    xml_bytes: bytes,
    *,
    filing: FilingDescriptor,
    share_tags: Collection[str],
) -> dict[str, list[SecFactEntry]]:
    """Extract strictly validated weighted-average basic share facts from one XBRL instance XML."""
    share_tag_set = frozenset(share_tags)
    extracted: dict[str, list[SecFactEntry]] = {tag: [] for tag in share_tags}
    if parse_iso_date(filing.filing_date) is None:
        raise ValueError(f"Invalid filing_date {filing.filing_date!r}")
    if filing.form not in ("10-Q", "10-K"):
        return extracted

    contexts, share_units, raw_facts = _parse_instance_xml(
        xml_bytes, expected_cik=filing.cik, share_tag_set=share_tag_set
    )

    grouped: dict[tuple[str, str, str], dict[_ShareContextBasis, list[_ShareSample]]] = {}
    for fact in raw_facts:
        if fact.unit_ref not in share_units:
            continue
        ctx = contexts.get(fact.context_ref)
        if ctx is None:
            continue
        buckets = grouped.setdefault((fact.tag, ctx.start, ctx.end), {})
        buckets.setdefault(ctx.basis, []).append((fact.value, fact.decimals))

    for (tag, start, end), buckets in sorted(grouped.items()):
        undim = buckets.get(_ShareContextBasis.UNDIMENSIONED, [])
        if undim:
            chosen = resolve_consistent_share_value(undim)
            if chosen is None:
                logger.warning(
                    "sec_xbrl_filing_share_conflict",
                    extra={
                        "cik": filing.cik,
                        "filing_date": filing.filing_date,
                        "tag": tag,
                        "start": start,
                        "end": end,
                        "basis": _ShareContextBasis.UNDIMENSIONED.value,
                        "values": sorted({value for value, _ in undim}),
                    },
                )
                continue
        else:
            continuing = buckets.get(_ShareContextBasis.CONTINUING_OPERATIONS, [])
            discontinued = buckets.get(_ShareContextBasis.DISCONTINUED_OPERATIONS, [])
            if not continuing:
                continue
            combined = continuing + discontinued
            chosen = resolve_consistent_share_value(combined)
            if chosen is None:
                logger.warning(
                    "sec_xbrl_filing_share_conflict",
                    extra={
                        "cik": filing.cik,
                        "filing_date": filing.filing_date,
                        "tag": tag,
                        "start": start,
                        "end": end,
                        "basis": _ShareContextBasis.CONTINUING_OPERATIONS.value,
                        "values": sorted({value for value, _ in combined}),
                    },
                )
                continue

        entry: SecFactEntry = {
            "start": start,
            "end": end,
            "val": chosen,
            "filed": filing.filing_date,
            "form": filing.form,
        }
        if filing.accession_number:
            entry["accn"] = filing.accession_number
        extracted[tag].append(entry)
    return extracted


def _matched_filings_from_arrays(
    cik: int,
    arrays: SecFilingArrays,
    target_dates: frozenset[str],
    accepted_forms: frozenset[str],
) -> list[FilingDescriptor]:
    return [
        FilingDescriptor(
            cik=cik,
            form=form,
            filing_date=filing_date,
            accession_number=accession_number,
            primary_document=primary_document,
        )
        for form, filing_date, accession_number, primary_document in zip(
            arrays["form"],
            arrays["filingDate"],
            arrays["accessionNumber"],
            arrays["primaryDocument"],
            strict=True,
        )
        if form in accepted_forms and filing_date in target_dates
    ]


def parse_index_filenames(index_bytes: bytes) -> list[str]:
    payload = json.loads(index_bytes.decode("utf-8"))
    if not isinstance(payload, Mapping):
        raise TypeError("Malformed EDGAR index.json payload")
    directory = payload.get("directory")
    if not isinstance(directory, Mapping):
        raise TypeError("Malformed EDGAR index.json directory")
    items = directory.get("item")
    if not isinstance(items, list):
        raise TypeError("Malformed EDGAR index.json item list")
    return [
        item["name"]
        for item in items
        if isinstance(item, Mapping) and isinstance(item.get("name"), str)
    ]


def fetch_filing_share_facts(
    client: SecFilingDocumentsClient,
    *,
    request: FilingSharesRequest,
    submissions_sweep: CikSubmissionsSweep | None = None,
) -> dict[str, list[SecFactEntry]]:
    """Fetch and validate filing-level share facts for ``request.cik`` and ``filing_dates``."""
    extracted: dict[str, list[SecFactEntry]] = {tag: [] for tag in request.share_tags}
    target_dates = frozenset(request.filing_dates)
    if not target_dates:
        return extracted

    accepted_set = frozenset(request.accepted_forms)
    sweep = (
        submissions_sweep
        if submissions_sweep is not None
        else CikSubmissionsSweep(client, request.cik)
    )
    submissions = sweep.submissions()
    by_accession: dict[str, FilingDescriptor] = {}
    for filing in _matched_filings_from_arrays(
        request.cik, submissions["filings"]["recent"], target_dates, accepted_set
    ):
        by_accession[filing.accession_number] = filing

    min_date = date.fromisoformat(min(target_dates))
    max_date = date.fromisoformat(max(target_dates))
    for page_name in overflow_pages_for_window(submissions["filings"]["files"], min_date, max_date):
        page = sweep.page(page_name)
        for filing in _matched_filings_from_arrays(request.cik, page, target_dates, accepted_set):
            by_accession[filing.accession_number] = filing

    for filing in sorted(by_accession.values(), key=lambda f: (f.filing_date, f.accession_number)):
        accession_nodashes = filing.accession_number.replace("-", "")
        base_url = ARCHIVES_DIR_URL_TEMPLATE.format(
            cik=request.cik, accession_nodashes=accession_nodashes
        )
        index_bytes = client.fetch_raw_document(f"{base_url}/index.json")
        instance_name = select_xbrl_instance_filename(
            parse_index_filenames(index_bytes), filing.primary_document
        )
        if instance_name is None:
            logger.info(
                "sec_xbrl_filing_instance_absent",
                extra={
                    "cik": request.cik,
                    "accession_number": filing.accession_number,
                    "filing_date": filing.filing_date,
                },
            )
            continue
        xml_bytes = client.fetch_raw_document(f"{base_url}/{instance_name}")
        filing_facts = extract_filing_share_facts(
            xml_bytes,
            filing=filing,
            share_tags=request.share_tags,
        )
        for tag in request.share_tags:
            extracted[tag].extend(filing_facts[tag])
    return extracted


# ---------------------------------------------------------------------------
# Dimensional ``StatementClassOfStockAxis`` cover-share, share, and EPS extraction.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ClassContext:
    start: str | None
    end: str
    member: str | None  # None = undimensioned; else explicit member local name


@dataclass(frozen=True)
class _RawClassFact:
    tag: str
    context_ref: str
    unit_ref: str
    value: float
    expected_unit: str
    expect_instant: bool
    decimals: str | None = None


def target_share_class_from_instrument(instrument_id: str) -> str | None:
    """Extract single-letter share class suffix (e.g. ``'B'`` from ``us_equity:BRK-B``)."""
    bare = instrument_id.rsplit(":", 1)[-1].strip().upper()
    for sep in ("-", "."):
        if sep in bare:
            _, _, suffix = bare.rpartition(sep)
            if len(suffix) == 1 and suffix in ("A", "B", "C"):
                return suffix
    return None


def _is_excluded_class_member(member_local: str) -> bool:
    low = member_local.lower()
    return any(tok in low for tok in _EXCLUDED_CLASS_TOKENS)


def _member_class_letter(member_local: str) -> str | None:
    match = _CLASS_LETTER_RE.search(member_local)
    if match is not None:
        return match.group(1).upper()
    if "nonvoting" in member_local.lower():
        return "C"
    if "commonstock" in member_local.lower():
        return "COMMON"
    return None


def _is_equivalent_member(member_local: str) -> bool:
    return "equivalent" in member_local.lower()


def _parse_class_unit_key(
    unit_elem: ElementTree.Element, ns_by_elem: Mapping[ElementTree.Element, dict[str, str]]
) -> str | None:
    children = list(unit_elem)
    if len(children) == 1 and children[0].tag == TAG_MEASURE:
        m = children[0]
        qname = resolve_qname(m.text or "", ns_by_elem.get(m, {}), use_default_ns=True)
        if qname == (XBRLI_NS, "shares"):
            return "shares"
        if qname == (_ISO4217_NS, "USD"):
            return "USD"
        return None
    if len(children) == 1 and children[0].tag == TAG_DIVIDE:
        num = children[0].find(TAG_UNIT_NUMERATOR)
        den = children[0].find(TAG_UNIT_DENOMINATOR)
        if num is None or den is None:
            return None
        num_m, den_m = list(num), list(den)
        if len(num_m) != 1 or len(den_m) != 1:
            return None
        num_q = resolve_qname(
            num_m[0].text or "", ns_by_elem.get(num_m[0], {}), use_default_ns=True
        )
        den_q = resolve_qname(
            den_m[0].text or "", ns_by_elem.get(den_m[0], {}), use_default_ns=True
        )
        if num_q == (_ISO4217_NS, "USD") and den_q == (XBRLI_NS, "shares"):
            return "USD/shares"
    return None


def _classify_stock_axis_member(
    entity_elem: ElementTree.Element,
    context_elem: ElementTree.Element,
    ns_by_elem: Mapping[ElementTree.Element, dict[str, str]],
) -> tuple[bool, str | None]:
    """Return ``(accepted, member_local_or_None)`` for undimensioned or single class-axis."""
    members: list[tuple[tuple[str, str], tuple[str, str]]] = []
    for container in (entity_elem.find(TAG_SEGMENT), context_elem.find(TAG_SCENARIO)):
        if container is None:
            continue
        for child in container:
            if child.tag != _TAG_EXPLICIT_MEMBER:
                return False, None
            child_ns = ns_by_elem.get(child, {})
            dim_q = resolve_qname(child.attrib.get("dimension", ""), child_ns, use_default_ns=False)
            mem_q = resolve_qname(child.text or "", child_ns, use_default_ns=True)
            if dim_q is None or mem_q is None:
                return False, None
            members.append((dim_q, mem_q))
    if not members:
        return True, None
    if len(members) != 1:
        return False, None
    (dim_ns, dim_local), (_, mem_local) = members[0]
    if not (dim_ns.startswith(US_GAAP_NS_PREFIX) and dim_local == _CLASS_OF_STOCK_AXIS):
        return False, None
    if _is_excluded_class_member(mem_local):
        return False, None
    return True, mem_local


def _parse_class_context(
    context_elem: ElementTree.Element,
    expected_cik: int,
    filing_date_parsed: date,
    ns_by_elem: Mapping[ElementTree.Element, dict[str, str]],
) -> _ClassContext | None:
    entity = context_elem.find(TAG_ENTITY)
    period = context_elem.find(TAG_PERIOD)
    if entity is None or period is None:
        return None
    identifier = entity.find(TAG_IDENTIFIER)
    if identifier is None or identifier.text is None:
        return None
    scheme = identifier.attrib.get("scheme", "").strip()
    ident_text = identifier.text.strip()
    if scheme != SEC_CIK_SCHEME or not ident_text.isdigit() or int(ident_text) != expected_cik:
        return None
    if period.find(TAG_FOREVER) is not None:
        return None
    accepted, member = _classify_stock_axis_member(entity, context_elem, ns_by_elem)
    if not accepted:
        return None
    instant_el = period.find(TAG_INSTANT)
    if instant_el is not None:
        if period.find(TAG_START_DATE) is not None or period.find(TAG_END_DATE) is not None:
            return None
        inst = parse_iso_date(instant_el.text)
        if inst is None or inst > filing_date_parsed:
            return None
        return _ClassContext(start=None, end=inst.isoformat(), member=member)
    start_el, end_el = period.find(TAG_START_DATE), period.find(TAG_END_DATE)
    s_dt = parse_iso_date(None if start_el is None else start_el.text)
    e_dt = parse_iso_date(None if end_el is None else end_el.text)
    if s_dt is None or e_dt is None or s_dt >= e_dt or e_dt > filing_date_parsed:
        return None
    return _ClassContext(start=s_dt.isoformat(), end=e_dt.isoformat(), member=member)


def _parse_raw_class_fact(elem: ElementTree.Element) -> _RawClassFact | None:
    ns_uri, local = split_clark_tag(elem.tag)
    if ns_uri.startswith(_DEI_NS_PREFIX) and local == _CLASS_COVER_TAG:
        expected_unit, expect_instant = "shares", True
    elif ns_uri.startswith(US_GAAP_NS_PREFIX) and local in _CLASS_DURATION_SHARE_TAGS:
        expected_unit, expect_instant = "shares", False
    elif ns_uri.startswith(US_GAAP_NS_PREFIX) and local in _CLASS_EPS_TAGS:
        expected_unit, expect_instant = "USD/shares", False
    elif ns_uri.startswith(US_GAAP_NS_PREFIX) and local == _CLASS_NET_INCOME_TAG:
        expected_unit, expect_instant = "USD", False
    else:
        return None
    if elem.attrib.get(ATTR_XSI_NIL, "").strip().lower() in ("true", "1"):
        return None
    raw_dec = elem.attrib.get("decimals")
    if "scale" in elem.attrib or not is_valid_decimals(raw_dec):
        return None
    stripped = (elem.text or "").strip()
    if not _NUMBER_RE.match(stripped):
        return None
    value = float(stripped)
    if not math.isfinite(value) or (expected_unit == "shares" and value <= 0.0):
        return None
    ctx_ref = elem.attrib.get("contextRef", "").strip()
    unit_ref = elem.attrib.get("unitRef", "").strip()
    if not ctx_ref or not unit_ref:
        return None
    return _RawClassFact(
        tag=local,
        context_ref=ctx_ref,
        unit_ref=unit_ref,
        value=value,
        expected_unit=expected_unit,
        expect_instant=expect_instant,
        decimals=None if raw_dec is None else raw_dec.strip(),
    )


def _record_class_unit(
    elem: ElementTree.Element,
    ns_by_elem: Mapping[ElementTree.Element, dict[str, str]],
    seen: set[str],
    unit_keys: dict[str, str],
) -> None:
    uid = elem.attrib.get("id", "").strip()
    if not uid:
        return
    if uid in seen:
        unit_keys.pop(uid, None)
        return
    seen.add(uid)
    key = _parse_class_unit_key(elem, ns_by_elem)
    if key is not None:
        unit_keys[uid] = key


def _record_class_context(
    elem: ElementTree.Element,
    expected_cik: int,
    filing_date_parsed: date,
    ns_by_elem: Mapping[ElementTree.Element, dict[str, str]],
    state: tuple[set[str], dict[str, _ClassContext]],
) -> None:
    seen, contexts = state
    cid = elem.attrib.get("id", "").strip()
    if not cid:
        return
    if cid in seen:
        contexts.pop(cid, None)
        return
    seen.add(cid)
    parsed = _parse_class_context(elem, expected_cik, filing_date_parsed, ns_by_elem)
    if parsed is not None:
        contexts[cid] = parsed


def _parse_class_instance_xml(
    xml_bytes: bytes,
    *,
    expected_cik: int,
    filing_date_parsed: date,
) -> tuple[dict[str, _ClassContext], dict[str, str], list[_RawClassFact]]:
    contexts: dict[str, _ClassContext] = {}
    seen_ctxs: set[str] = set()
    unit_keys: dict[str, str] = {}
    seen_units: set[str] = set()
    raw_facts: list[_RawClassFact] = []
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
                prefix, uri = payload
                pending_ns[prefix] = uri
                continue
            elem: ElementTree.Element = payload
            if event == "start":
                curr_ns = {**ns_stack[-1], **pending_ns} if pending_ns else ns_stack[-1]
                pending_ns.clear()
                ns_stack.append(curr_ns)
                depth += 1
                if depth == 1 and elem.tag != TAG_XBRL:
                    raise ValueError(f"Expected XBRL root {TAG_XBRL!r}, got {elem.tag!r}")
                if depth == 2 and elem.tag in (TAG_CONTEXT, TAG_UNIT):
                    in_meta = True
                if in_meta:
                    ns_by_elem[elem] = curr_ns
                continue
            ns_stack.pop()
            if depth == 2:
                if elem.tag == TAG_UNIT:
                    _record_class_unit(elem, ns_by_elem, seen_units, unit_keys)
                    clear_subtree_ns(elem, ns_by_elem)
                    in_meta = False
                elif elem.tag == TAG_CONTEXT:
                    _record_class_context(
                        elem, expected_cik, filing_date_parsed, ns_by_elem, (seen_ctxs, contexts)
                    )
                    clear_subtree_ns(elem, ns_by_elem)
                    in_meta = False
                elif (raw_fact := _parse_raw_class_fact(elem)) is not None:
                    raw_facts.append(raw_fact)
                elem.clear()
            depth -= 1
    except (ElementTree.ParseError, DefusedXmlException) as exc:
        raise ValueError(f"Malformed or unsafe XBRL instance XML for CIK {expected_cik}") from exc

    return contexts, unit_keys, raw_facts


def _snap_class_ratio(raw_ratio: float) -> float:
    if not math.isfinite(raw_ratio) or raw_ratio <= 0.0:
        return raw_ratio
    if raw_ratio >= 1.0:
        scaled = raw_ratio * 2.0
        if math.isfinite(scaled):
            snapped = round(scaled) / 2.0
            if snapped >= 1.0 and abs(raw_ratio - snapped) / snapped <= _CLASS_SNAP_REL_TOL:
                return snapped
    else:
        inv = 1.0 / raw_ratio
        scaled_inv = inv * 2.0
        if math.isfinite(scaled_inv):
            snapped_inv = round(scaled_inv) / 2.0
            if snapped_inv >= 1.0 and abs(inv - snapped_inv) / snapped_inv <= _CLASS_SNAP_REL_TOL:
                return 1.0 / snapped_inv
    return raw_ratio


def _snap_conversion_ratio(raw_ratio: float) -> float | None:
    """Snap an if-converted share ratio (>= 1.0) within 1% of a clean multiple."""
    if not math.isfinite(raw_ratio) or raw_ratio < 1.0:
        return None
    if raw_ratio < 50.0:
        step = 1.0
    elif raw_ratio < 500.0:
        step = 10.0
    elif raw_ratio < 5000.0:
        step = 100.0
    else:
        step = 1000.0
    scaled = raw_ratio / step
    if not math.isfinite(scaled):
        return None
    snapped = round(scaled) * step
    if snapped >= 1.0 and abs(raw_ratio - snapped) / snapped <= _CLASS_CONVERSION_SNAP_TOL:
        return snapped
    return None


def _diluted_shares_for_member(
    span_shares: Mapping[str, Mapping[str, list[_ShareSample]]],
    member: str,
) -> tuple[str, float] | None:
    for dil_tag in (
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
    ):
        samples = span_shares.get(dil_tag, {}).get(member)
        if samples and (dval := _consistent_value(samples)) is not None and dval > 0.0:
            return dil_tag, dval
    return None


def _resolve_if_converted_span(
    context: tuple[
        Mapping[str, Mapping[str, list[_ShareSample]]],
        Mapping[str, float],
        Mapping[str, float],
    ],
    target_and_eps: tuple[str, str, float],
    ni: float | None,
) -> tuple[dict[str, float], dict[str, float]] | None:
    """Infer a 2-class conversion rate when ``diluted_shares`` proves ASC 260 if-converted."""
    span_shares, basic_by_mem, eps_by_mem = context
    target_mem, eps_tag_used, target_eps = target_and_eps
    if eps_tag_used not in ("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"):
        return None
    common_mems = set(basic_by_mem) & set(eps_by_mem)
    if len(common_mems) != 2 or target_mem not in common_mems:
        return None
    dil_info = _diluted_shares_for_member(span_shares, target_mem)
    if dil_info is None:
        return None
    dil_tag, dil_target = dil_info
    if not _reconciles_ni(ni, target_eps, dil_target, _CLASS_RECONCILE_TOL):
        return None
    other_mem = next(m for m in common_mems if m != target_mem)
    basic_target = basic_by_mem[target_mem]
    basic_other = basic_by_mem[other_mem]
    if basic_target <= 0.0 or basic_other <= 0.0:
        return None
    if (dil_target - basic_target) < _CLASS_IF_CONVERTED_MIN_JUMP * basic_target:
        return None
    conv_ratio = _snap_conversion_ratio((dil_target - basic_target) / basic_other)
    if conv_ratio is None:
        return None
    other_eps = eps_by_mem[other_mem]
    if target_eps <= 0.0 or other_eps <= 0.0:
        return None
    eps_ratio = other_eps / target_eps
    if not math.isfinite(eps_ratio):
        return None
    if conv_ratio == 1.0:
        if not (_CLASS_DIVIDEND_TIER_LOW <= eps_ratio <= _CLASS_DIVIDEND_TIER_HIGH):
            return None
    elif eps_ratio < _CLASS_IF_CONVERTED_MIN_EPS_RATIO:
        return None
    equiv_shares = basic_target + basic_other * conv_ratio
    out: dict[str, float] = {
        "WeightedAverageNumberOfSharesOutstandingBasic": equiv_shares,
        dil_tag: dil_target,
        eps_tag_used: target_eps,
    }
    return out, {target_mem: 1.0, other_mem: conv_ratio}


def _pick_target_member(members: Iterable[str], target_class: str | None) -> str | None:
    member_list = sorted(set(members))
    if not member_list:
        return None
    wanted = target_class or "A"
    for member in member_list:
        if _member_class_letter(member) == wanted:
            return member
    if target_class is None:
        for member in member_list:
            if _member_class_letter(member) == "COMMON":
                return member
    return member_list[0] if len(member_list) == 1 else None


def _reconciles_ni(ni: float | None, eps: float, shares: float, tol: float) -> bool:
    if ni is None or ni == 0.0 or abs(eps) < _CLASS_MIN_EPS_FOR_RECON or shares <= 0.0:
        return False
    implied = eps * shares
    if (ni > 0.0) != (implied > 0.0):
        return False
    return abs(ni / implied - 1.0) <= tol


def _make_entry(
    filing: FilingDescriptor,
    value: float,
    end: str,
    *,
    start: str | None = None,
) -> SecFactEntry:
    entry: SecFactEntry = {
        "end": end,
        "val": value,
        "filed": filing.filing_date,
        "form": filing.form,
    }
    if start is not None:
        entry["start"] = start
    if filing.accession_number:
        entry["accn"] = filing.accession_number
    return entry


def _consistent_value(samples: list[_ShareSample]) -> float | None:
    vals = {v for v, _ in samples}
    if len(vals) == 1:
        return next(iter(vals))
    return resolve_consistent_share_value(samples)


def _resolve_span_equivalent(
    span_shares: Mapping[str, Mapping[str, list[_ShareSample]]],
    span_eps: Mapping[str, Mapping[str, list[_ShareSample]]],
    ni: float | None,
    target_class: str | None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Resolve equivalent-class share/EPS facts and return ``(tag_vals, class_ratios)``."""
    out: dict[str, float] = {}
    ratios: dict[str, float] = {}
    basic_samples = span_shares.get("WeightedAverageNumberOfSharesOutstandingBasic", {})
    basic_by_mem = {
        m: val
        for m, samples in basic_samples.items()
        if _is_equivalent_member(m) and (val := _consistent_value(samples)) is not None
    }
    target_mem = _pick_target_member(basic_by_mem.keys(), target_class)
    if target_mem is None:
        return out, ratios
    target_shares = basic_by_mem[target_mem]
    out["WeightedAverageNumberOfSharesOutstandingBasic"] = target_shares
    for mem, sh_val in basic_by_mem.items():
        letter = _member_class_letter(mem)
        if letter is not None and sh_val > 0.0:
            ratios[letter] = _snap_class_ratio(target_shares / sh_val)

    for dil_tag in (
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
    ):
        samples = span_shares.get(dil_tag, {}).get(target_mem)
        if samples and (dval := _consistent_value(samples)) is not None:
            out[dil_tag] = dval

    for eps_tag in _CLASS_EPS_TAGS:
        samples = span_eps.get(eps_tag, {}).get(target_mem)
        if not samples:
            continue
        eps_val = _consistent_value(samples)
        if eps_val is None:
            continue
        if eps_tag != "EarningsPerShareBasic" or _reconciles_ni(
            ni, eps_val, target_shares, _CLASS_RECONCILE_TOL
        ):
            out[eps_tag] = eps_val
            break
    return out, ratios


def _resolve_equal_rights_span(
    span_shares: Mapping[str, Mapping[str, list[_ShareSample]]],
    basic_by_mem: Mapping[str, float],
    eps_tag_used: str | None,
    eps_vals: list[float],
    ni: float | None,
) -> dict[str, float]:
    out: dict[str, float] = {}
    avg_eps = (sum(eps_vals) / len(eps_vals)) if eps_vals else None
    if basic_by_mem:
        total_basic = sum(basic_by_mem.values())
        if (
            avg_eps is None
            or ni is None
            or _reconciles_ni(ni, avg_eps, total_basic, _CLASS_SUM_SANITY_TOL)
        ):
            out["WeightedAverageNumberOfSharesOutstandingBasic"] = total_basic
    for dil_tag in (
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
    ):
        d_mems = {
            m: val
            for m, samples in span_shares.get(dil_tag, {}).items()
            if not _is_equivalent_member(m) and (val := _consistent_value(samples)) is not None
        }
        if not d_mems:
            continue
        total_dil = sum(d_mems.values())
        if (
            avg_eps is None
            or ni is None
            or _reconciles_ni(ni, avg_eps, total_dil, _CLASS_SUM_SANITY_TOL)
        ):
            out[dil_tag] = total_dil
    if eps_tag_used is not None and avg_eps is not None:
        basic_tot = out.get("WeightedAverageNumberOfSharesOutstandingBasic")
        ref_tot = (
            basic_tot
            if eps_tag_used == "EarningsPerShareBasic"
            else (
                out.get("WeightedAverageNumberOfDilutedSharesOutstanding")
                or out.get("WeightedAverageNumberOfShareOutstandingBasicAndDiluted")
                or basic_tot
            )
        )
        if eps_tag_used == "EarningsPerShareBasic":
            if basic_tot is not None and _reconciles_ni(
                ni, avg_eps, basic_tot, _CLASS_RECONCILE_TOL
            ):
                out[eps_tag_used] = avg_eps
        elif (
            ni is None
            or ref_tot is None
            or _reconciles_ni(ni, avg_eps, ref_tot, _CLASS_SUM_SANITY_TOL)
        ):
            out[eps_tag_used] = avg_eps
    return out


def _resolve_unequal_per_class_span(
    context: tuple[
        Mapping[str, Mapping[str, list[_ShareSample]]],
        Mapping[str, float],
        Mapping[str, float],
    ],
    target_and_eps: tuple[str, str, float],
    ni: float | None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Resolve unequal-rights per-class shares/EPS, keeping dividend-tier ratios at 1:1."""
    span_shares, basic_by_mem, eps_by_mem = context
    target_mem, eps_tag_used, target_eps = target_and_eps
    common_mems = set(basic_by_mem) & set(eps_by_mem)
    member_ratios: dict[str, float] = {}
    all_unit_ratio = True
    for mem in common_mems:
        if mem == target_mem:
            member_ratios[mem] = 1.0
            continue
        raw_ratio = eps_by_mem[mem] / target_eps
        if not math.isfinite(raw_ratio) or raw_ratio < 0.0:
            return {}, {}
        if _CLASS_DIVIDEND_TIER_LOW <= raw_ratio <= _CLASS_DIVIDEND_TIER_HIGH:
            member_ratios[mem] = 1.0
        else:
            member_ratios[mem] = _snap_class_ratio(raw_ratio)
            all_unit_ratio = False
    equiv_shares = sum(basic_by_mem[m] * member_ratios[m] for m in common_mems)
    tol = _CLASS_SUM_SANITY_TOL if all_unit_ratio else _CLASS_RECONCILE_TOL
    if not _reconciles_ni(ni, target_eps, equiv_shares, tol):
        return {}, {}
    out: dict[str, float] = {
        "WeightedAverageNumberOfSharesOutstandingBasic": equiv_shares,
        eps_tag_used: target_eps,
    }
    if eps_tag_used in ("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"):
        dil_info = _diluted_shares_for_member(span_shares, target_mem)
        if dil_info is not None and _reconciles_ni(ni, target_eps, dil_info[1], tol):
            out[dil_info[0]] = dil_info[1]
    return out, member_ratios


def _resolve_span_per_class(
    span_shares: Mapping[str, Mapping[str, list[_ShareSample]]],
    span_eps: Mapping[str, Mapping[str, list[_ShareSample]]],
    ni: float | None,
    target_class: str | None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Resolve equal- or unequal-economic-rights per-class shares and EPS."""
    eps_tag_used: str | None = None
    eps_by_mem: dict[str, float] = {}
    for eps_tag in _CLASS_EPS_TAGS:
        resolved = {
            m: val
            for m, samples in span_eps.get(eps_tag, {}).items()
            if not _is_equivalent_member(m) and (val := _consistent_value(samples)) is not None
        }
        if resolved:
            eps_tag_used = eps_tag
            eps_by_mem = resolved
            break

    basic_samples = span_shares.get("WeightedAverageNumberOfSharesOutstandingBasic", {})
    basic_by_mem = {
        m: val
        for m, samples in basic_samples.items()
        if not _is_equivalent_member(m) and (val := _consistent_value(samples)) is not None
    }
    if not basic_by_mem and not eps_by_mem:
        return {}, {}

    eps_vals = list(eps_by_mem.values())
    max_abs_eps = max((abs(v) for v in eps_vals), default=0.0)
    equal_rights = (
        not eps_vals
        or max_abs_eps < _CLASS_MIN_EPS_FOR_RECON
        or (
            (min(eps_vals) > 0.0) == (max(eps_vals) > 0.0)
            and abs(max(eps_vals) - min(eps_vals)) <= _CLASS_EQUAL_EPS_TOL * max_abs_eps
        )
    )
    if equal_rights:
        return _resolve_equal_rights_span(span_shares, basic_by_mem, eps_tag_used, eps_vals, ni), {}

    target_mem = _pick_target_member(eps_by_mem.keys(), target_class)
    if target_mem is None or eps_tag_used is None:
        return {}, {}
    target_eps = eps_by_mem[target_mem]
    common_mems = set(basic_by_mem) & set(eps_by_mem)
    if abs(target_eps) < _CLASS_MIN_EPS_FOR_RECON or not common_mems:
        return {}, {}

    context = (span_shares, basic_by_mem, eps_by_mem)
    target_and_eps = (target_mem, eps_tag_used, target_eps)
    if (if_conv := _resolve_if_converted_span(context, target_and_eps, ni)) is not None:
        return if_conv
    return _resolve_unequal_per_class_span(context, target_and_eps, ni)


def _resolve_cover_instant(
    by_member: Mapping[str, list[_ShareSample]],
    class_ratios: Mapping[str, float],
    member_ratios: Mapping[str, float],
    ref_shares: float | None,
) -> float | None:
    resolved: dict[str, float] = {}
    for mem, samples in by_member.items():
        val = _consistent_value(samples)
        if val is None:
            return None
        resolved[mem] = val
    if not resolved:
        return None

    has_unequal = any(
        not math.isclose(r, 1.0, rel_tol=0.02)
        for r in (*class_ratios.values(), *member_ratios.values())
    )
    if has_unequal:
        total = 0.0
        for mem, val in resolved.items():
            ratio = member_ratios.get(mem)
            if ratio is None:
                letter = _member_class_letter(mem)
                ratio = None if letter is None else class_ratios.get(letter)
            if ratio is None:
                return None
            total += val * ratio
    else:
        total = sum(resolved.values())

    if ref_shares is not None and ref_shares > 0.0:
        rel = total / ref_shares
        if not (_CLASS_COVER_BAND_LOW <= rel <= _CLASS_COVER_BAND_HIGH):
            return None
    return total if math.isfinite(total) and total > 0.0 else None


@dataclass
class _ClassFactBuckets:
    undim_cover_instants: set[str]
    cover_by_instant: dict[str, dict[str, list[_ShareSample]]]
    undim_basic: list[tuple[str, float]]
    undim_ni: dict[tuple[str, str], float]
    dur_shares: dict[tuple[str, str], dict[str, dict[str, list[_ShareSample]]]]
    dur_eps: dict[tuple[str, str], dict[str, dict[str, list[_ShareSample]]]]


def _bucket_class_facts(
    raw_facts: list[_RawClassFact],
    contexts: Mapping[str, _ClassContext],
    unit_keys: Mapping[str, str],
) -> _ClassFactBuckets:
    buckets = _ClassFactBuckets(set(), {}, [], {}, {}, {})
    for fact in raw_facts:
        if unit_keys.get(fact.unit_ref) != fact.expected_unit:
            continue
        ctx = contexts.get(fact.context_ref)
        if ctx is None or (ctx.start is None) != fact.expect_instant:
            continue
        if fact.tag == _CLASS_COVER_TAG:
            if ctx.member is None:
                buckets.undim_cover_instants.add(ctx.end)
            else:
                buckets.cover_by_instant.setdefault(ctx.end, {}).setdefault(ctx.member, []).append(
                    (fact.value, fact.decimals)
                )
        elif fact.tag == _CLASS_NET_INCOME_TAG and ctx.member is None and ctx.start is not None:
            buckets.undim_ni[(ctx.start, ctx.end)] = fact.value
        elif fact.tag in _CLASS_DURATION_SHARE_TAGS and ctx.start is not None:
            if ctx.member is None:
                if fact.tag == "WeightedAverageNumberOfSharesOutstandingBasic":
                    buckets.undim_basic.append((ctx.end, fact.value))
            else:
                buckets.dur_shares.setdefault((ctx.start, ctx.end), {}).setdefault(
                    fact.tag, {}
                ).setdefault(ctx.member, []).append((fact.value, fact.decimals))
        elif fact.tag in _CLASS_EPS_TAGS and ctx.member is not None and ctx.start is not None:
            buckets.dur_eps.setdefault((ctx.start, ctx.end), {}).setdefault(
                fact.tag, {}
            ).setdefault(ctx.member, []).append((fact.value, fact.decimals))
    return buckets


def extract_class_of_stock_filing_facts(
    xml_bytes: bytes,
    *,
    filing: FilingDescriptor,
    instrument_id: str = "",
) -> dict[str, list[SecFactEntry]]:
    """Extract dimensional ``StatementClassOfStockAxis`` cover shares, shares, and EPS."""
    all_tags = (_CLASS_COVER_TAG, *_CLASS_DURATION_SHARE_TAGS, *_CLASS_EPS_TAGS)
    extracted: dict[str, list[SecFactEntry]] = {tag: [] for tag in all_tags}
    filing_date_parsed = parse_iso_date(filing.filing_date)
    if filing_date_parsed is None:
        raise ValueError(f"Invalid filing_date {filing.filing_date!r}")
    if filing.form not in ("10-Q", "10-K"):
        return extracted

    contexts, unit_keys, raw_facts = _parse_class_instance_xml(
        xml_bytes, expected_cik=filing.cik, filing_date_parsed=filing_date_parsed
    )
    buckets = _bucket_class_facts(raw_facts, contexts, unit_keys)
    target_class = target_share_class_from_instrument(instrument_id)

    class_ratios: dict[str, float] = {}
    member_ratios: dict[str, float] = {}
    resolved_basic_vals: list[float] = []
    for span in sorted(set(buckets.dur_shares) | set(buckets.dur_eps)):
        s_shares = buckets.dur_shares.get(span, {})
        s_eps = buckets.dur_eps.get(span, {})
        ni = buckets.undim_ni.get(span)
        has_equiv = any(_is_equivalent_member(m) for per_mem in s_shares.values() for m in per_mem)
        if has_equiv:
            span_vals, span_c_ratios = _resolve_span_equivalent(s_shares, s_eps, ni, target_class)
            class_ratios.update(span_c_ratios)
        else:
            span_vals, span_m_ratios = _resolve_span_per_class(s_shares, s_eps, ni, target_class)
            member_ratios.update(span_m_ratios)
        if "WeightedAverageNumberOfSharesOutstandingBasic" in span_vals:
            resolved_basic_vals.append(span_vals["WeightedAverageNumberOfSharesOutstandingBasic"])
        for tag, val in span_vals.items():
            extracted[tag].append(_make_entry(filing, val, span[1], start=span[0]))

    ref_shares = (
        resolved_basic_vals[-1]
        if resolved_basic_vals
        else (
            max(buckets.undim_basic, key=lambda item: item[0])[1] if buckets.undim_basic else None
        )
    )
    for instant, by_member in sorted(buckets.cover_by_instant.items()):
        if instant in buckets.undim_cover_instants:
            continue
        cover_total = _resolve_cover_instant(by_member, class_ratios, member_ratios, ref_shares)
        if cover_total is not None:
            extracted[_CLASS_COVER_TAG].append(_make_entry(filing, cover_total, instant))
    return extracted
