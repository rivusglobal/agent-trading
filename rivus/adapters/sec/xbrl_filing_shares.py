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
from collections.abc import Collection, Iterable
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
_TAG_EXPLICIT_MEMBER = f"{{{_XBRLDI_NS}}}explicitMember"
ATTR_XSI_NIL = f"{{{_XSI_NS}}}nil"

_OPS_SEGMENT_AXIS = "StatementOperatingActivitiesSegmentAxis"
_SEGMENT_DOMAIN = "SegmentDomain"
_CONTINUING_MEMBER = "SegmentContinuingOperationsMember"
_DISCONTINUED_MEMBER = "SegmentDiscontinuedOperationsMember"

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


def _is_safe_filename(name: str) -> bool:
    return bool(name) and "/" not in name and "\\" not in name and ".." not in name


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
    items = payload["directory"]["item"]
    return [item["name"] for item in items if isinstance(item.get("name"), str)]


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
