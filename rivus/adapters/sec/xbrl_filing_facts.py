"""Filing-level SEC XBRL fallback when ``companyfacts`` omits entire 10-Q/10-K accessions.

SEC's ``companyfacts`` API occasionally fails to index entire Inline XBRL ``10-Q`` / ``10-K``
filings (heavily affecting combined-filer utilities, UPREITs, and occasional single-filer
reports) even though ``submissions`` lists the filing and SEC Archives serves its complete
``*_htm.xml`` instance.

Strict validation contract (fail closed, PIT-preserving):
- Only ``10-Q`` / ``10-K`` filings (exact form match) with zero ``us-gaap`` facts present for
  that accession in ``companyfacts``.
- Parsed via ``defusedxml`` (XXE-safe streaming ``iterparse``); malformed or unsafe XML raises.
- Context entity identifier must match ``expected_cik`` under ``http://www.sec.gov/CIK``,
  isolating the requested registrant from subsidiary or operating-partnership facts in combined
  filings.
- Context must be strictly undimensioned (``dims=0``: empty or absent ``<segment>`` and
  ``<scenario>``).
- Context period must satisfy ``startDate < endDate <= filingDate`` (for duration tags) or
  ``instant <= filingDate`` (for instant balance-sheet / cover tags); ``<forever>`` and future
  lookahead dates are rejected.
- Units must be solely ``iso4217:USD`` (money tags) or ``xbrli:shares`` (share tags).
- Every emitted fact is stamped with the filing's own ``filingDate`` (strict PIT semantics).
"""

from __future__ import annotations

import io
import logging
import math
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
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
    XBRLI_NS,
    FilingDescriptor,
    SecFilingDocumentsClient,
    _ShareSample,
    clear_subtree_ns,
    is_valid_decimals,
    parse_index_filenames,
    parse_iso_date,
    resolve_consistent_share_value,
    resolve_qname,
    select_xbrl_instance_filename,
    split_clark_tag,
)

logger = logging.getLogger(__name__)

_ISO4217_NS = "http://www.xbrl.org/2003/iso4217"
_DEI_NS_PREFIX = "http://xbrl.sec.gov/dei/"
_EDGAR_XBRL_START = date(2009, 1, 1)
# Look back far enough before ``start`` to recover a prior fiscal year 10-K and prior-year
# comparative 10-Q needed to compute TTM for periods inside ``[start, end]``.
_OMITTED_FILING_LOOKBACK_DAYS = 450
# Filings for periods ending near ``end`` are filed up to ~90 days later.
_OMITTED_FILING_LOOKAHEAD_DAYS = 120
_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


@dataclass(frozen=True)
class FilingTagSpec:
    """Tags and unit/period expectations extracted from an omitted filing's XBRL instance."""

    tag_unit_key: Mapping[str, str]
    instant_tags: frozenset[str]
    cover_shares_tag: str

    @property
    def all_tags(self) -> tuple[str, ...]:
        return (*self.tag_unit_key.keys(), self.cover_shares_tag)


@dataclass(frozen=True)
class OmittedFilingRequest:
    """Bounds and tag contract for recovering omitted 10-Q/10-K filings for one CIK."""

    window: FilerWindow
    start: date
    end: date
    accepted_forms: frozenset[str]
    tags: FilingTagSpec


@dataclass(frozen=True)
class _OmittedSearchScope:
    filing_start: date
    filing_end: date
    accepted_forms: frozenset[str]
    seen_accessions: frozenset[str]
    seen_form_dates: frozenset[tuple[str, str]]


@dataclass(frozen=True)
class _UndimensionedContext:
    start: str | None
    end: str


@dataclass(frozen=True)
class _RawUndimensionedFact:
    tag: str
    context_ref: str
    unit_ref: str
    value: float
    expected_unit: str
    expect_instant: bool
    decimals: str | None = None


def _parse_finite_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not _NUMBER_RE.match(stripped):
        return None
    value = float(stripped)
    return value if math.isfinite(value) else None


def _parse_unit_key(
    unit_elem: ElementTree.Element, ns_by_elem: dict[ElementTree.Element, dict[str, str]]
) -> str | None:
    children = list(unit_elem)
    if len(children) != 1 or children[0].tag != TAG_MEASURE:
        return None
    measure = children[0]
    resolved = resolve_qname(measure.text or "", ns_by_elem.get(measure, {}), use_default_ns=True)
    if resolved == (XBRLI_NS, "shares"):
        return "shares"
    if resolved == (_ISO4217_NS, "USD"):
        return "USD"
    return None


def _is_strictly_undimensioned(
    entity_elem: ElementTree.Element, context_elem: ElementTree.Element
) -> bool:
    for container in (entity_elem.find(TAG_SEGMENT), context_elem.find(TAG_SCENARIO)):
        if container is not None and len(container) > 0:
            return False
    return True


def _parse_undimensioned_context(
    context_elem: ElementTree.Element,
    expected_cik: int,
    filing_date_parsed: date,
) -> _UndimensionedContext | None:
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

    if not _is_strictly_undimensioned(entity, context_elem):
        return None

    if period.find(TAG_FOREVER) is not None:
        return None
    instant_el = period.find(TAG_INSTANT)
    start_el = period.find(TAG_START_DATE)
    end_el = period.find(TAG_END_DATE)
    if instant_el is not None:
        if start_el is not None or end_el is not None:
            return None
        instant_date = parse_iso_date(instant_el.text)
        if instant_date is None or instant_date > filing_date_parsed:
            return None
        return _UndimensionedContext(start=None, end=instant_date.isoformat())

    start_date = parse_iso_date(None if start_el is None else start_el.text)
    end_date = parse_iso_date(None if end_el is None else end_el.text)
    if (
        start_date is None
        or end_date is None
        or start_date >= end_date
        or end_date > filing_date_parsed
    ):
        return None
    return _UndimensionedContext(start=start_date.isoformat(), end=end_date.isoformat())


def _parse_raw_fact(elem: ElementTree.Element, tags: FilingTagSpec) -> _RawUndimensionedFact | None:
    ns_uri, local = split_clark_tag(elem.tag)
    if ns_uri.startswith(US_GAAP_NS_PREFIX) and local in tags.tag_unit_key:
        expected_unit = tags.tag_unit_key[local]
        expect_instant = local in tags.instant_tags
    elif ns_uri.startswith(_DEI_NS_PREFIX) and local == tags.cover_shares_tag:
        expected_unit = "shares"
        expect_instant = True
    else:
        return None

    if elem.attrib.get(ATTR_XSI_NIL, "").strip().lower() in ("true", "1"):
        return None
    raw_decimals = elem.attrib.get("decimals")
    if "scale" in elem.attrib or not is_valid_decimals(raw_decimals):
        return None
    value = _parse_finite_float(elem.text)
    if value is None or (expected_unit == "shares" and value <= 0.0):
        return None
    ctx_ref = elem.attrib.get("contextRef", "").strip()
    unit_ref = elem.attrib.get("unitRef", "").strip()
    if not ctx_ref or not unit_ref:
        return None
    decimals = None if raw_decimals is None else raw_decimals.strip()
    return _RawUndimensionedFact(
        tag=local,
        context_ref=ctx_ref,
        unit_ref=unit_ref,
        value=value,
        expected_unit=expected_unit,
        expect_instant=expect_instant,
        decimals=decimals,
    )


def _record_unit(
    elem: ElementTree.Element,
    ns_by_elem: dict[ElementTree.Element, dict[str, str]],
    seen_unit_ids: set[str],
    unit_keys: dict[str, str],
) -> None:
    unit_id = elem.attrib.get("id", "").strip()
    if not unit_id:
        return
    if unit_id in seen_unit_ids:
        unit_keys.pop(unit_id, None)
        return
    seen_unit_ids.add(unit_id)
    unit_key = _parse_unit_key(elem, ns_by_elem)
    if unit_key is not None:
        unit_keys[unit_id] = unit_key


def _record_context(
    elem: ElementTree.Element,
    expected_cik: int,
    filing_date_parsed: date,
    seen_context_ids: set[str],
    contexts: dict[str, _UndimensionedContext],
) -> None:
    ctx_id = elem.attrib.get("id", "").strip()
    if not ctx_id:
        return
    if ctx_id in seen_context_ids:
        contexts.pop(ctx_id, None)
        return
    seen_context_ids.add(ctx_id)
    parsed = _parse_undimensioned_context(elem, expected_cik, filing_date_parsed)
    if parsed is not None:
        contexts[ctx_id] = parsed


def _parse_undimensioned_instance_xml(
    xml_bytes: bytes,
    *,
    expected_cik: int,
    filing_date_parsed: date,
    tags: FilingTagSpec,
) -> tuple[dict[str, _UndimensionedContext], dict[str, str], list[_RawUndimensionedFact]]:
    contexts: dict[str, _UndimensionedContext] = {}
    seen_context_ids: set[str] = set()
    unit_keys: dict[str, str] = {}
    seen_unit_ids: set[str] = set()
    raw_facts: list[_RawUndimensionedFact] = []
    ns_stack: list[dict[str, str]] = [{}]
    pending_ns: dict[str, str] = {}
    ns_by_elem: dict[ElementTree.Element, dict[str, str]] = {}
    depth = 0
    in_unit_subtree = False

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
                if depth == 2 and elem.tag == TAG_UNIT:
                    in_unit_subtree = True
                if in_unit_subtree:
                    ns_by_elem[elem] = current_ns
                continue

            ns_stack.pop()
            if depth == 2:
                if elem.tag == TAG_UNIT:
                    _record_unit(elem, ns_by_elem, seen_unit_ids, unit_keys)
                    clear_subtree_ns(elem, ns_by_elem)
                    in_unit_subtree = False
                elif elem.tag == TAG_CONTEXT:
                    _record_context(
                        elem, expected_cik, filing_date_parsed, seen_context_ids, contexts
                    )
                elif (raw_fact := _parse_raw_fact(elem, tags)) is not None:
                    raw_facts.append(raw_fact)
                elem.clear()
            depth -= 1
    except (ElementTree.ParseError, DefusedXmlException) as exc:
        raise ValueError(f"Malformed or unsafe XBRL instance XML for CIK {expected_cik}") from exc

    return contexts, unit_keys, raw_facts


def extract_undimensioned_filing_facts(
    xml_bytes: bytes,
    *,
    filing: FilingDescriptor,
    tags: FilingTagSpec,
) -> dict[str, list[SecFactEntry]]:
    """Extract strictly undimensioned ``us-gaap`` / ``dei`` facts from one XBRL instance XML."""
    extracted: dict[str, list[SecFactEntry]] = {tag: [] for tag in tags.all_tags}
    filing_date_parsed = parse_iso_date(filing.filing_date)
    if filing_date_parsed is None:
        raise ValueError(f"Invalid filing_date {filing.filing_date!r}")
    if filing.form not in ("10-Q", "10-K"):
        return extracted

    contexts, unit_keys, raw_facts = _parse_undimensioned_instance_xml(
        xml_bytes,
        expected_cik=filing.cik,
        filing_date_parsed=filing_date_parsed,
        tags=tags,
    )

    share_groups: dict[tuple[str, str, str], list[_ShareSample]] = {}
    seen_non_share: set[tuple[str, str | None, str, float]] = set()
    for fact in raw_facts:
        if unit_keys.get(fact.unit_ref) != fact.expected_unit:
            continue
        ctx = contexts.get(fact.context_ref)
        if ctx is None or (ctx.start is None) != fact.expect_instant:
            continue
        if fact.expected_unit == "shares" and not fact.expect_instant:
            assert ctx.start is not None
            share_groups.setdefault((fact.tag, ctx.start, ctx.end), []).append(
                (fact.value, fact.decimals)
            )
            continue
        dedup_key = (fact.tag, ctx.start, ctx.end, fact.value)
        if dedup_key in seen_non_share:
            continue
        seen_non_share.add(dedup_key)
        entry: SecFactEntry = {
            "end": ctx.end,
            "val": fact.value,
            "filed": filing.filing_date,
            "form": filing.form,
        }
        if ctx.start is not None:
            entry["start"] = ctx.start
        if filing.accession_number:
            entry["accn"] = filing.accession_number
        extracted[fact.tag].append(entry)

    for (tag, start, end), samples in sorted(share_groups.items()):
        chosen = resolve_consistent_share_value(samples)
        if chosen is None:
            logger.warning(
                "sec_xbrl_filing_share_conflict",
                extra={
                    "cik": filing.cik,
                    "filing_date": filing.filing_date,
                    "tag": tag,
                    "start": start,
                    "end": end,
                    "basis": "undimensioned",
                    "values": sorted({value for value, _ in samples}),
                },
            )
            continue
        share_entry: SecFactEntry = {
            "start": start,
            "end": end,
            "val": chosen,
            "filed": filing.filing_date,
            "form": filing.form,
        }
        if filing.accession_number:
            share_entry["accn"] = filing.accession_number
        extracted[tag].append(share_entry)
    return extracted


def companyfacts_seen_filings(
    companyfacts: SecCompanyFacts, accepted_forms: Collection[str]
) -> tuple[frozenset[str], frozenset[tuple[str, str]]]:
    """Return ``(seen_accessions, seen_form_dates_without_accn)`` across ``us-gaap`` facts."""
    accepted_set = frozenset(accepted_forms)
    us_gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    seen_accessions: set[str] = set()
    seen_form_dates: set[tuple[str, str]] = set()
    for tag_facts in us_gaap.values():
        for entries in tag_facts.get("units", {}).values():
            for entry in entries:
                form = entry.get("form")
                if form not in accepted_set:
                    continue
                accn = entry.get("accn")
                if accn:
                    seen_accessions.add(accn)
                else:
                    seen_form_dates.add((form, entry["filed"]))
    return frozenset(seen_accessions), frozenset(seen_form_dates)


def _omitted_filings_from_arrays(
    cik: int, arrays: SecFilingArrays, scope: _OmittedSearchScope
) -> list[FilingDescriptor]:
    is_xbrl = arrays.get("isXBRL")
    is_inline = arrays.get("isInlineXBRL")
    has_xbrl_flags = is_xbrl is not None or is_inline is not None
    rows = zip(
        arrays["form"],
        arrays["filingDate"],
        arrays["accessionNumber"],
        arrays["primaryDocument"],
        strict=True,
    )
    omitted: list[FilingDescriptor] = []
    for idx, (form, filing_date, accession_number, primary_document) in enumerate(rows):
        if form not in scope.accepted_forms:
            continue
        if has_xbrl_flags:
            xbrl_ok = (is_xbrl is not None and idx < len(is_xbrl) and bool(is_xbrl[idx])) or (
                is_inline is not None and idx < len(is_inline) and bool(is_inline[idx])
            )
            if not xbrl_ok:
                continue
        parsed_filed = parse_iso_date(filing_date)
        if parsed_filed is None or not (scope.filing_start <= parsed_filed <= scope.filing_end):
            continue
        if (
            accession_number in scope.seen_accessions
            or (form, filing_date) in scope.seen_form_dates
        ):
            continue
        omitted.append(
            FilingDescriptor(
                cik=cik,
                form=form,
                filing_date=filing_date,
                accession_number=accession_number,
                primary_document=primary_document,
            )
        )
    return omitted


def fetch_omitted_filing_facts(
    client: SecFilingDocumentsClient,
    *,
    cik: int,
    companyfacts: SecCompanyFacts,
    request: OmittedFilingRequest,
    submissions_sweep: CikSubmissionsSweep | None = None,
) -> dict[str, list[SecFactEntry]]:
    """Recover undimensioned ``us-gaap`` / ``dei`` facts for 10-Q/10-K filings omitted from
    ``companyfacts`` within the filing window needed to serve ``[request.start, request.end]``.
    """
    all_tags = request.tags.all_tags
    extracted: dict[str, list[SecFactEntry]] = {tag: [] for tag in all_tags}

    filing_start = max(
        _EDGAR_XBRL_START, request.start - timedelta(days=_OMITTED_FILING_LOOKBACK_DAYS)
    )
    if request.window.filed_from is not None:
        filing_start = max(
            filing_start, request.window.filed_from - timedelta(days=_OMITTED_FILING_LOOKBACK_DAYS)
        )
    filing_end = request.end + timedelta(days=_OMITTED_FILING_LOOKAHEAD_DAYS)
    if request.window.filed_before is not None:
        filing_end = min(filing_end, request.window.filed_before - timedelta(days=1))
    if filing_start > filing_end:
        return extracted

    seen_accessions, seen_form_dates = companyfacts_seen_filings(
        companyfacts, request.accepted_forms
    )
    search_scope = _OmittedSearchScope(
        filing_start=filing_start,
        filing_end=filing_end,
        accepted_forms=request.accepted_forms,
        seen_accessions=seen_accessions,
        seen_form_dates=seen_form_dates,
    )

    sweep = submissions_sweep if submissions_sweep is not None else CikSubmissionsSweep(client, cik)
    submissions = sweep.submissions()
    by_accession: dict[str, FilingDescriptor] = {}
    for filing in _omitted_filings_from_arrays(cik, submissions["filings"]["recent"], search_scope):
        by_accession[filing.accession_number] = filing

    for page_name in overflow_pages_for_window(
        submissions["filings"]["files"], filing_start, filing_end
    ):
        page = sweep.page(page_name)
        for filing in _omitted_filings_from_arrays(cik, page, search_scope):
            by_accession[filing.accession_number] = filing

    for filing in sorted(by_accession.values(), key=lambda f: (f.filing_date, f.accession_number)):
        accession_nodashes = filing.accession_number.replace("-", "")
        base_url = ARCHIVES_DIR_URL_TEMPLATE.format(cik=cik, accession_nodashes=accession_nodashes)
        index_bytes = client.fetch_raw_document(f"{base_url}/index.json")
        instance_name = select_xbrl_instance_filename(
            parse_index_filenames(index_bytes), filing.primary_document
        )
        if instance_name is None:
            logger.info(
                "sec_xbrl_filing_instance_absent",
                extra={
                    "cik": cik,
                    "accession_number": filing.accession_number,
                    "filing_date": filing.filing_date,
                },
            )
            continue
        xml_bytes = client.fetch_raw_document(f"{base_url}/{instance_name}")
        try:
            filing_facts = extract_undimensioned_filing_facts(
                xml_bytes,
                filing=filing,
                tags=request.tags,
            )
        except ValueError:
            logger.warning(
                "sec_xbrl_omitted_filing_xml_invalid",
                extra={
                    "cik": cik,
                    "accession_number": filing.accession_number,
                    "filing_date": filing.filing_date,
                    "instance_name": instance_name,
                },
            )
            continue
        fact_count = sum(len(entries) for entries in filing_facts.values())
        logger.info(
            "sec_xbrl_omitted_filing_recovered",
            extra={
                "cik": cik,
                "accession_number": filing.accession_number,
                "filing_date": filing.filing_date,
                "form": filing.form,
                "facts_extracted": fact_count,
            },
        )
        for tag in all_tags:
            extracted[tag].extend(filing_facts[tag])
    return extracted
