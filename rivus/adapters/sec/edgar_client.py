"""SEC EDGAR N-PORT-P client: fetch and parse ETF basket (constituent) filings.

Vendor-parse boundary adapter: dict-shaped intermediate rows only here. Unexpected shape
raises ``KeyError``/``ValueError``; no ``dict.get`` defaults for required fields.

N-PORT-P has NO ticker field, and the catalog (``us_equity_seed.csv``) has no CUSIP column.
Name matching is forbidden (no fallback), so CUSIPs resolve through the provenance-recorded
``nport_cusip_crosswalk.csv`` (``hand_verified`` | ``polygon``); an unknown CUSIP raises
``KeyError``, never a silent subset.

The parse is network-free. Enrichment (``crosswalk_store.resolve_missing_cusips``, Polygon)
runs in the publisher (``basket_publisher.publish_basket``) BEFORE parsing and passes the
resolver into :func:`parse_nport_primary_doc`. Hand-verified rows win on conflict; anything
still unresolved fails naming it. See ``docs/data/catalog.md``.
"""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from collections.abc import Callable
from datetime import date, datetime, timezone
from datetime import time as time_of_day
from xml.etree import ElementTree  # type hints and Comment/PI sentinels; parse via defusedxml
from zoneinfo import ZoneInfo

import requests
from defusedxml import ElementTree as SafeElementTree  # parsing entry point (XXE-safe)

from rivus.adapters.sec.cusip_crosswalk import (
    resolve_cusip_to_instrument_id as _resolve_cusip_to_instrument_id,
)
from rivus.adapters.sec.xbrl_client import sec_user_agent
from rivus.core.contracts.rivus_constant import ETF_CIK_BY_INSTRUMENT_ID
from rivus.core.market_data.bars.ensure.deadline import EnsureDeadline
from rivus.core.market_data.baskets.types import (
    BasketConstituent,
    BasketDefinition,
    BasketSource,
    NportAssetCategory,
)

logger = logging.getLogger(__name__)

_EDGAR_BROWSE_URL = "https://www.sec.gov/cgi-bin/browse-edgar"
_EDGAR_ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"
_INDEX_PAGE_SIZE = 100
_EASTERN = ZoneInfo("America/New_York")
_END_OF_FILING_DAY = time_of_day(23, 59)
_REQUEST_TIMEOUT_SECONDS = 30.0
_RATE_LIMIT_SLEEP = 0.15  # SEC EDGAR fair-access guideline: <=10 req/s


def _strip_namespaces(root: ElementTree.Element) -> None:
    """Drop the ``{uri}`` prefix from every tag in place, so namespaced and bare N-PORT-P
    documents share one lookup path (no local-name collisions).
    """
    for el in root.iter():
        if el.tag is ElementTree.Comment or el.tag is ElementTree.ProcessingInstruction:
            continue
        if el.tag.startswith("{"):
            el.tag = el.tag.split("}", 1)[1]


_PLACEHOLDER_CUSIP = "000000000"
_CUSIP_SHAPE = re.compile(r"[0-9A-Z*@#]{9}")
_ISIN_SHAPE = re.compile(r"[A-Z]{2}[0-9A-Z]{9}[0-9]")


def _require_text(parent: ElementTree.Element, tag: str, context: str) -> str:
    """Return the text of a required child element, or raise KeyError loudly."""
    child = parent.find(tag)
    if child is None or child.text is None:
        raise KeyError(f"N-PORT filing missing required field {tag!r} in {context}")
    return child.text.strip()


def _security_key(holding: ElementTree.Element) -> str:
    """The holding's CUSIP, or its ISIN when the filer reports
    the placeholder CUSIP ``000000000``.
    A 12-character key tells the resolvers it is an ISIN.
    """
    cusip = _require_text(holding, "cusip", "invstOrSec")
    if cusip != _PLACEHOLDER_CUSIP:
        if _CUSIP_SHAPE.fullmatch(cusip) is None:
            raise ValueError(f"N-PORT holding has a malformed CUSIP {cusip!r}")
        return cusip
    isin = holding.find("identifiers/isin")
    value = "" if isin is None else isin.get("value", "").strip().upper()
    if not value:
        raise KeyError("N-PORT holding has placeholder CUSIP 000000000 and no ISIN")
    if _ISIN_SHAPE.fullmatch(value) is None:
        raise ValueError(f"N-PORT holding has a malformed ISIN {value!r}")
    return value


def _optional_float(parent: ElementTree.Element, tag: str) -> float | None:
    """Return the float value of an optional child element, or None if absent."""
    child = parent.find(tag)
    if child is None or child.text is None:
        return None
    return float(child.text.strip())


def parse_nport_primary_doc(
    xml_text: str,
    *,
    etf_instrument_id: str,
    filed_at_date: date,
    accession_number: str,
    resolve_cusip: Callable[[str], str] = _resolve_cusip_to_instrument_id,
) -> BasketDefinition:
    """Parse one N-PORT-P ``primary_doc.xml`` payload into a ``BasketDefinition``.

    Parameters
    ----------
    xml_text:
        Raw XML content of the filing's ``primary_doc.xml``.
    etf_instrument_id:
        Catalog-normalized ETF instrument id, e.g. ``"us_equity:QQQ"``.
    filed_at_date:
        The EDGAR filing date (from the filing index, not the XML body). The index carries
        no acceptance time, so ``filed_at`` is that day's last minute in US-Eastern: EDGAR
        dates a filing by acceptance (after 17:30 ET rolls to the next day), so the filing
        is public by then and never before (the no-lookahead anchor).
    accession_number:
        SEC accession number for provenance / dedup key.
    resolve_cusip:
        CUSIP -> ``us_equity:<TICKER>`` resolver; raises ``KeyError`` on a miss. The
        packaged crosswalk by default; the publisher injects an overlay-aware one.

    Raises
    ------
    KeyError
        A required field is missing from the filing, or a holding's CUSIP is
        not present in the crosswalk (see module docstring).
    ValueError
        A field has an unexpected/unparseable value (e.g. non-numeric pctVal), a
        holding's ``assetCat`` is not a known :class:`NportAssetCategory`, or no
        equity-common holding remains.

    Only ``assetCat == EC`` holdings become constituents. Known
    non-equity categories are excluded and reported via one structured log per
    category (row count); their CUSIPs are never resolved.
    """
    root = SafeElementTree.fromstring(xml_text)
    _strip_namespaces(root)
    gen_info = root.find(".//genInfo")
    if gen_info is None:
        raise KeyError("N-PORT filing missing required <genInfo> block")
    rep_pd_date_str = _require_text(gen_info, "repPdDate", "genInfo")
    period_end = date.fromisoformat(rep_pd_date_str)

    holdings = root.findall(".//invstOrSecs/invstOrSec")
    if not holdings:
        raise ValueError("N-PORT filing contains no <invstOrSec> holdings")

    constituents: list[BasketConstituent] = []
    excluded_count: Counter[NportAssetCategory] = Counter()
    for holding in holdings:
        name = _require_text(holding, "name", "invstOrSec")
        asset_category = NportAssetCategory(_require_text(holding, "assetCat", "invstOrSec"))
        if asset_category is not NportAssetCategory.EQUITY_COMMON:
            excluded_count[asset_category] += 1
            continue
        cusip = _security_key(holding)
        pct_val_str = _require_text(holding, "pctVal", "invstOrSec")
        weight = float(pct_val_str) / 100.0

        instrument_id = resolve_cusip(cusip)
        shares = _optional_float(holding, "balance")
        market_value_usd = _optional_float(holding, "valUSD")

        constituents.append(
            BasketConstituent(
                instrument_id=instrument_id,
                weight=weight,
                shares=shares,
                market_value_usd=market_value_usd,
            )
        )
        logger.debug(
            "nport_holding_parsed",
            extra={"issuer_name": name, "cusip": cusip, "instrument_id": instrument_id},
        )

    for category, count in excluded_count.items():
        logger.info(
            "nport_non_equity_holdings_excluded",
            extra={
                "etf_instrument_id": etf_instrument_id,
                "accession_number": accession_number,
                "asset_category": str(category),
                "n_excluded": count,
            },
        )
    if not constituents:
        raise ValueError(
            f"N-PORT filing {accession_number!r} has no equity-common (assetCat=EC) holdings"
        )

    filed_at = datetime.combine(filed_at_date, _END_OF_FILING_DAY, tzinfo=_EASTERN).astimezone(
        timezone.utc
    )

    return BasketDefinition(
        etf_instrument_id=etf_instrument_id,
        period_end=period_end,
        filed_at=filed_at,
        source=BasketSource.SEC_NPORT,
        constituents=tuple(constituents),
        accession_number=accession_number,
    )


def equity_common_cusips(xml_text: str) -> list[str]:
    """Every ``assetCat == EC`` CUSIP of one filing (the ones :func:`parse_nport_primary_doc`
    resolves)."""
    root = SafeElementTree.fromstring(xml_text)
    _strip_namespaces(root)
    return [
        _security_key(holding)
        for holding in root.findall(".//invstOrSecs/invstOrSec")
        if NportAssetCategory(_require_text(holding, "assetCat", "invstOrSec"))
        is NportAssetCategory.EQUITY_COMMON
    ]


def _fetch_filing_index(cik: str, offset: int, deadline: EnsureDeadline) -> str:
    """Fetch one page (``_INDEX_PAGE_SIZE`` rows from ``offset``) of the NPORT-P Atom feed."""
    params = {
        "action": "getcompany",
        "CIK": cik,
        "type": "NPORT-P",
        "dateb": "",
        "owner": "include",
        "count": str(_INDEX_PAGE_SIZE),
        "start": str(offset),
        "output": "atom",
    }
    time.sleep(_RATE_LIMIT_SLEEP)
    resp = requests.get(
        _EDGAR_BROWSE_URL,
        params=params,
        headers={"User-Agent": sec_user_agent()},
        timeout=deadline.request_timeout(_REQUEST_TIMEOUT_SECONDS, "EDGAR"),
    )
    resp.raise_for_status()
    return resp.text


def _parse_filing_index(atom_xml: str) -> list[tuple[str, date]]:
    """Parse the Atom feed into ``(accession_number, filing_date)`` pairs.

    An entry missing either field raises: skipping it silently once left whole backfills
    empty.
    """
    root = SafeElementTree.fromstring(atom_xml)
    _strip_namespaces(root)
    out: list[tuple[str, date]] = []
    for entry in root.findall("entry"):
        content = entry.find("content")
        accession_el = None if content is None else content.find("accession-number")
        filing_date_el = None if content is None else content.find("filing-date")
        if (
            accession_el is None
            or accession_el.text is None
            or filing_date_el is None
            or filing_date_el.text is None
        ):
            raise KeyError("EDGAR filing index entry missing accession-number or filing-date")
        out.append((accession_el.text.strip(), date.fromisoformat(filing_date_el.text.strip())))
    return out


def _list_all_filings(cik: str, deadline: EnsureDeadline) -> list[tuple[str, date]]:
    """Page through the whole filing index until an empty page is returned."""
    filings: list[tuple[str, date]] = []
    seen: set[str] = set()
    offset = 0
    while True:
        page = _parse_filing_index(_fetch_filing_index(cik, offset, deadline))
        if not page:
            return filings
        repeated = [a for a, _ in page if a in seen]
        if repeated:
            raise RuntimeError(
                f"EDGAR filing index for CIK {cik} repeated accession {repeated[0]!r} at offset "
                f"{offset}; pagination is not advancing"
            )
        seen.update(a for a, _ in page)
        filings.extend(page)
        offset += _INDEX_PAGE_SIZE


def _fetch_primary_doc(cik: str, accession_number: str, deadline: EnsureDeadline) -> str:
    """Fetch one filing's primary_doc.xml. Real network I/O."""
    accession_nodash = accession_number.replace("-", "")
    cik_int = str(int(cik))
    url = f"{_EDGAR_ARCHIVES_BASE}/{cik_int}/{accession_nodash}/primary_doc.xml"
    time.sleep(_RATE_LIMIT_SLEEP)
    resp = requests.get(
        url,
        headers={"User-Agent": sec_user_agent()},
        timeout=deadline.request_timeout(_REQUEST_TIMEOUT_SECONDS, "EDGAR"),
    )
    resp.raise_for_status()
    return resp.text


def nport_cik(etf_instrument_id: str) -> str:
    """The SEC CIK of one ETF's N-PORT-P filer."""
    cik = ETF_CIK_BY_INSTRUMENT_ID.get(etf_instrument_id)
    if cik is None:
        raise KeyError(
            f"No known SEC CIK for {etf_instrument_id!r}. Confirmed N-PORT-P filers: "
            f"{sorted(ETF_CIK_BY_INSTRUMENT_ID)}. See docs/data/catalog.md for coverage."
        )
    return cik


def list_nport_filings(
    etf_instrument_id: str, *, start: date, end: date, deadline: EnsureDeadline
) -> list[tuple[str, date]]:
    """``(accession_number, filing_date)`` of every N-PORT-P filing of one ETF within
    ``[start, end]``.

    Real network I/O: called by the trusted parent (``publish_basket``) within its
    deadline, never from the sandboxed eval child.
    """
    filings = _list_all_filings(nport_cik(etf_instrument_id), deadline)
    return [(a, d) for a, d in filings if start <= d <= end]


def fetch_nport_primary_doc(
    etf_instrument_id: str, accession_number: str, deadline: EnsureDeadline
) -> str:
    """One filing's ``primary_doc.xml``. Real network I/O (SEC EDGAR)."""
    return _fetch_primary_doc(nport_cik(etf_instrument_id), accession_number, deadline)
