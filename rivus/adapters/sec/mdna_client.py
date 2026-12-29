"""SEC filing full-text / MD&A ``PeriodFetchSource`` client.

Shares the run's one throttled EDGAR client (SEC's 10 req/s ceiling).
"""

from __future__ import annotations

import html
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

import pyarrow as pa

from rivus.adapters.sec.period_cache import is_period_final_or_fresh, stamp_fetched_at, utc_now
from rivus.adapters.sec.submission_filings import quarter_bounds, quarter_filings
from rivus.adapters.sec.xbrl_client import HttpSecXbrlClient, shared_sec_edgar_client
from rivus.core.market_data.bars.sources.period_fetch_source import (
    CachePeriod,
    PeriodFetchSource,
    PeriodGrain,
)
from rivus.core.market_data.fields.ingestion.constant import CLIENT_SEC_MDNA
from rivus.core.market_data.fields.ingestion.source_manifest import SharedClientPool

logger = logging.getLogger(__name__)

_ARCHIVES_URL_TEMPLATE = (
    "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodashes}/{primary_document}"
)
_MDNA_FORM_TYPES = ("10-Q", "10-K")

# Block-level HTML stripping (stdlib only): drop hidden metadata/script/style blocks, turn block
# boundaries into newlines, table cells into spaces (keeping 2-cell heading rows intact), and strip
# inline tags (<span>, <font>, <b>, <ix:...>) to "" so words are never split mid-token.
_DROP_BLOCK_RE = re.compile(
    r"<!--.*?-->|<(script|style|ix:header|ix:hidden)\b[^>]*>.*?</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_BLOCK_TAG_RE = re.compile(
    r"</?(?:address|article|aside|blockquote|br|caption|center|dd|div|dl|dt|fieldset|"
    r"figcaption|figure|footer|form|h[1-6]|header|hr|li|main|nav|ol|p|pre|section|table|"
    r"tbody|tfoot|thead|title|tr|ul)\b[^>]*>",
    re.IGNORECASE,
)
_CELL_TAG_RE = re.compile(r"</?(?:td|th)\b[^>]*>", re.IGNORECASE)
_ANY_TAG_RE = re.compile(r"<[^>]+>")
_RAW_NEWLINE_RE = re.compile(r"[\r\n]+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\xad]")
_HSPACE_RE = re.compile(r"[ \t\r\f\v\u00a0\u2000-\u200a\u202f\u205f\u3000]+")

# Every standard 10-K / 10-Q carries a block-anchored "Item 7" / "Item 2" MD&A heading (Regulation
# S-K Item 303), followed by the form's next mandated item (7A/8 on 10-K; 3/4/4T on 10-Q).
# Standalone headings without Item 7/2 (integrated reports such as INTC/GE/C/MS/CVX) are
# intentionally excluded: those reports freely reorder sections (e.g. Risk Factors between MD&A
# and Financial Statements/Market Risk), which causes silent non-MD&A overruns.
_SEP = r"[ \t.:|\-\u2013\u2014]*"
_ITEM_SEP = r"[ \t.:|\-\u2013\u2014]*(?:\n[ \t]*)?"
# Permit an optional short issuer subheader line (e.g. "Item 7. Bank of America Corporation\nMD&A")
# only across a newline so same-line prose ("Item 7. See 'Management's Discussion...'") won't match.
_START_SEP = rf"(?:{_ITEM_SEP}|[ \t.:|\-\u2013\u2014]+[^\"\u201c\n]{{1,80}}\n[ \t]*)"
_MDNA_TITLE = r"management\s*['\u2018\u2019`]?\s*s\s+discussion\s+and\s+analysis"

_START_RE: dict[str, re.Pattern[str]] = {
    "10-K": re.compile(
        rf"^(?:part\s+ii{_SEP})?item\s*7(?![a-z0-9]){_START_SEP}{_MDNA_TITLE}[^\n]{{0,120}}$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "10-Q": re.compile(
        rf"^(?:part\s+i{_SEP})?item\s*2(?![a-z0-9]){_START_SEP}{_MDNA_TITLE}[^\n]{{0,120}}$",
        re.IGNORECASE | re.MULTILINE,
    ),
}
_END_RE: dict[str, re.Pattern[str]] = {
    "10-K": re.compile(
        rf"^(?:part\s+ii{_SEP})?item\s*(?:7a|8)(?![a-z0-9]){_ITEM_SEP}"
        r"(?:quantitative|qualitative|market\s+risk|(?:consolidated\s+)?financial\s+statements)"
        r"[^\n]{0,120}$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "10-Q": re.compile(
        rf"^(?:part\s+i{_SEP})?item\s*(?:3|4(?:\s*\(?t\)?)?)(?![a-z0-9]){_ITEM_SEP}"
        r"(?:quantitative|qualitative|market\s+risk|(?:disclosure\s+)?controls\s+and)"
        r"[^\n]{0,120}$",
        re.IGNORECASE | re.MULTILINE,
    ),
}
_NEXT_ITEM_STUB_RE: dict[str, re.Pattern[str]] = {
    "10-K": re.compile(
        rf"^(?:part\s+ii{_SEP})?item\s*(?:7a|8)(?![a-z0-9])", re.IGNORECASE | re.MULTILINE
    ),
    "10-Q": re.compile(
        rf"^(?:part\s+i{_SEP})?item\s*(?:3|4(?:\s*\(?t\)?)?)(?![a-z0-9])",
        re.IGNORECASE | re.MULTILINE,
    ),
}
_EARLIER_ITEM_RE: dict[str, re.Pattern[str]] = {
    "10-K": re.compile(
        rf"^(?:part\s+i{_SEP})?item\s*1[ab]?(?![a-z0-9])", re.IGNORECASE | re.MULTILINE
    ),
    "10-Q": re.compile(rf"^(?:part\s+i{_SEP})?item\s*1(?![a-z0-9])", re.IGNORECASE | re.MULTILINE),
}

_TOC_PAGE_RE = re.compile(
    r"(?:\.{2,}|[ \t])(?:[A-Z]-)?\d{1,4}(?:\s*[-\u2013,]\s*(?:[A-Z]-)?\d{1,4})*$"
)
_CONTINUED_RE = re.compile(r"\(continued\)\s*$", re.IGNORECASE)
_PROSE_TAIL_RE = re.compile(
    r"\b(?:is\s+incorporated|of\s+this\s+(?:form|annual|quarterly|report)|"
    r"in\s+this\s+form|see\s+(?:note|item|page))\b",
    re.IGNORECASE,
)
# Table-of-contents lines and "see pages 46-167" stubs stay under ~800 chars; real MD&A is longer.
_MIN_SECTION_CHARS = 1_000

_EMPTY_TABLE_SCHEMA = pa.schema(
    [
        ("symbol", pa.string()),
        ("accession_number", pa.string()),
        ("form_type", pa.string()),
        ("filing_date", pa.string()),
        ("accepted_at", pa.timestamp("us", tz="UTC")),
        ("mdna_text", pa.string()),
        ("full_text_length", pa.int64()),
    ]
)


def _strip_html(raw: bytes) -> str:
    """Convert SEC HTML bytes to newline-delimited block text without splitting tagged words."""
    text = raw.decode("utf-8", errors="replace")
    text = _DROP_BLOCK_RE.sub(" ", text)
    # Raw HTML source line-wraps are inline whitespace, never block breaks.
    text = _RAW_NEWLINE_RE.sub(" ", text)
    text = _BLOCK_TAG_RE.sub("\n", text)
    text = _CELL_TAG_RE.sub(" ", text)
    text = _ANY_TAG_RE.sub("", text)
    text = _ZERO_WIDTH_RE.sub("", html.unescape(text))
    lines = [_HSPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _is_heading_line(line: str) -> bool:
    return not (
        _TOC_PAGE_RE.search(line) or _CONTINUED_RE.search(line) or _PROSE_TAIL_RE.search(line)
    )


def _extract_mdna_section(full_text: str, form_type: str) -> str | None:
    """Return the MD&A section of ``full_text`` for ``form_type`` (10-K/10-Q), or ``None``.

    Both start and end headings must sit at block/line start and belong to ``form_type``.
    Table-of-contents entries and stubs under ``_MIN_SECTION_CHARS`` are rejected.
    """
    if form_type not in _START_RE:
        raise ValueError(f"unsupported SEC MD&A form_type: {form_type!r}")
    starts = [m for m in _START_RE[form_type].finditer(full_text) if _is_heading_line(m.group(0))]
    ends = [m for m in _END_RE[form_type].finditer(full_text) if _is_heading_line(m.group(0))]
    if not starts or not ends:
        return None
    next_stub_re = _NEXT_ITEM_STUB_RE[form_type]
    earlier_re = _EARLIER_ITEM_RE[form_type]

    candidates: list[str] = []
    for idx, start in enumerate(starts):
        # An immediate next-item heading marks a TOC/index stub even with a non-standard title.
        if next_stub_re.search(full_text, start.end(), start.end() + _MIN_SECTION_CHARS):
            continue
        end = next((e for e in ends if e.start() > start.end()), None)
        if end is None:
            continue
        # Another MD&A start before `end` with Part I Item 1 between means `start` is front-matter.
        later_start = next((s for s in starts[idx + 1 :] if s.start() < end.start()), None)
        if later_start is not None and earlier_re.search(
            full_text, start.end(), later_start.start()
        ):
            continue
        section = full_text[start.start() : end.start()].strip()
        if len(section) >= _MIN_SECTION_CHARS:
            candidates.append(section)
    return max(candidates, key=len, default=None)


@dataclass(frozen=True)
class SecMdnaClient(PeriodFetchSource):
    """`PeriodFetchSource` for SEC 10-Q/10-K filing full text + MD&A extract."""

    clients: SharedClientPool
    # Cache namespace, not the availability client: a new one per cached-schema change, because
    # a closed quarter is served without a schema check.
    source_id: str = f"{CLIENT_SEC_MDNA}_accepted_at_sections"
    period_grain: PeriodGrain = PeriodGrain.QUARTER
    artifact_suffix: str = ".parquet"
    clock: Callable[[], datetime] = utc_now

    def _edgar(self) -> HttpSecXbrlClient:
        return shared_sec_edgar_client(self.clients)

    def fetch_period(self, symbol: str, period: CachePeriod) -> pa.Table:
        edgar = self._edgar()
        windows = edgar.filers(symbol)

        rows: list[dict[str, object]] = []
        for filing in quarter_filings(edgar, windows, period):
            if filing.form not in _MDNA_FORM_TYPES:
                continue
            accession, filing_date_str = filing.accession_number, filing.filing_date
            accession_nodashes = accession.replace("-", "")
            doc_url = _ARCHIVES_URL_TEMPLATE.format(
                cik=filing.cik,
                accession_nodashes=accession_nodashes,
                primary_document=filing.primary_document,
            )
            raw_html = edgar.fetch_raw_document(doc_url)
            full_text = _strip_html(raw_html)
            mdna_text = _extract_mdna_section(full_text, filing.form)
            if mdna_text is None:
                # The row is kept without text, so a repair can tell this filing from no filing.
                logger.warning(
                    "sec_mdna_section_not_found",
                    extra={"symbol": symbol, "accession_number": accession},
                )
            rows.append(
                {
                    "symbol": symbol,
                    "accession_number": accession,
                    "form_type": filing.form,
                    "filing_date": filing_date_str,
                    "accepted_at": filing.accepted_at,
                    "mdna_text": mdna_text,
                    "full_text_length": len(full_text),
                }
            )

        return stamp_fetched_at(
            pa.Table.from_pylist(rows, schema=_EMPTY_TABLE_SCHEMA), self.clock()
        )

    def is_period_satisfied(self, symbol: str, period: CachePeriod, table: pa.Table) -> bool:
        # SEC's submissions feed is exhaustive per CIK, so an empty table is a confirmed
        # answer -- but only once the quarter is final (is_period_satisfied contract).
        _, period_end = quarter_bounds(period)
        return is_period_final_or_fresh(table, period_end, self.clock())
