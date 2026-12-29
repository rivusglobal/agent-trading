"""AShareFundamentalsAdapter: China A-share fundamentals from ban-safe sources.

Each source fails independently. Code prefixes always come from
``CanonicalSymbol.from_ashare_symbol(...).to_tencent_code()`` (Tencent and Sina
share the grammar). Sina statement values stay raw strings (not uniformly numeric);
consensus EPS is typed. ``get_institutional`` / ``get_sector`` return ``{}``: no
ban-safe source (no EastMoney, no akshare).
"""

import io
import math
import numbers
import re
from decimal import Decimal
from typing import List, Never, Optional

import pandas as pd
import requests

from rivus.adapters.local.http import require_http_success
from rivus.core.infra.log.constant import get_logger
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.clients.symbology import CanonicalSymbol
from rivus.core.market_data.fetch.errors import TransientVenueError
from rivus.core.market_data.fundamentals.constant import CellValue
from rivus.core.market_data.fundamentals.constants import (
    ASHARE_FUND_TIMEOUT_SECONDS,
    ASHARE_TENCENT_FIELD_FLOAT_MCAP_YI,
    ASHARE_TENCENT_FIELD_MCAP_YI,
    ASHARE_TENCENT_FIELD_NAME,
    ASHARE_TENCENT_FIELD_PB,
    ASHARE_TENCENT_FIELD_PE_STATIC,
    ASHARE_TENCENT_FIELD_PE_TTM,
    ASHARE_TENCENT_FIELD_PRICE,
    ASHARE_TENCENT_FIELD_SEPARATOR,
    ASHARE_TENCENT_FIELD_TURNOVER_PCT,
    ASHARE_TENCENT_MIN_FIELD_COUNT,
    ASHARE_TENCENT_QUOTE_URL_TEMPLATE,
    ASHARE_TENCENT_VALUE_PREFIX_SEPARATOR,
    ASHARE_TENCENT_VALUE_SUFFIX_CHARS,
    SINA_FINANCE_REPORT_URL,
    SINA_REPORT_PAGE,
    SINA_REPORT_TYPE,
    SINA_STATEMENT_NUM_PERIODS,
    SINA_TONGBI_SUFFIX,
    THS_EPS_COLUMN_ANALYST_COUNT,
    THS_EPS_COLUMN_MAX,
    THS_EPS_COLUMN_MEAN,
    THS_EPS_COLUMN_MIN,
    THS_EPS_COLUMN_YEAR,
    THS_EPS_TABLE_MARKER_COLUMNS,
    THS_REFERER,
    THS_USER_AGENT,
    THS_WORTH_URL_TEMPLATE,
    SinaReportSource,
)
from rivus.core.market_data.fundamentals.vendor_errors import (
    VENUE_FAULT_EXCEPTION_NAMES,
    vendor_errors,
)

logger = get_logger(__name__)

_VALUATION_FIELD_KEYS = (
    "pe_ttm",
    "pe_static",
    "pb",
    "market_cap_yi",
    "float_market_cap_yi",
    "turnover_rate",
    "name",
    "current_price",
)


_FLOAT_RE = re.compile(r"^[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?)$", re.I)


def _to_float_or_none(value: CellValue) -> Optional[float]:
    """Coerce a vendor cell to float, returning None for NaN/empty/non-numeric."""
    if value is None or value == "":
        return None
    if isinstance(value, Decimal):
        return None if value.is_nan() else float(value)
    if isinstance(value, numbers.Real):
        f = float(value)
        return None if math.isnan(f) else f
    if isinstance(value, str):
        text = value.strip()
        if _FLOAT_RE.fullmatch(text) is None:
            return None
        return float(text)
    return None


def _to_int_or_none(value: CellValue) -> Optional[int]:
    """Coerce a vendor cell to int, returning None for NaN/empty/non-numeric."""
    f = _to_float_or_none(value)
    if f is None:
        return None
    return int(f)


def _empty_valuation() -> dict[str, JsonValue]:
    return dict.fromkeys(_VALUATION_FIELD_KEYS)


class AShareFundamentalsAdapter:
    """Ban-safe ``FundamentalsProvider`` for Chinese A-shares (Tencent/Sina/THS)."""

    def __init__(self, session: requests.Session | None = None) -> None:
        self._session = session or requests.Session()

    def get_fundamentals(self, symbol: str) -> dict[str, JsonValue]:
        """Return combined Tencent valuation + Sina statements + THS consensus EPS.

        Keys: pe_ttm, pe_static, pb, market_cap_yi, float_market_cap_yi,
        turnover_rate, name, current_price (Tencent valuation, all
        ``Optional[float]`` except ``name``: ``Optional[str]``);
        income_statement, balance_sheet, cash_flow_statement (Sina, each
        ``list[dict[str, str]]``, newest period first); consensus_eps (THS,
        one record per forecast year). Any failed
        section degrades independently (see module docstring) — never a
        partial mix of real and placeholder values within one section.
        """
        valuation = self._fetch_valuation(symbol)
        statements = self._fetch_statements(symbol)
        consensus = self._fetch_consensus_eps(symbol)
        return {**valuation, **statements, "consensus_eps": consensus}

    def get_institutional(self, symbol: str) -> dict[str, Never]:
        """Institutional holdings: no ban-safe A-share source in this tier."""
        return {}

    def get_sector(self, symbol: str) -> dict[str, Never]:
        """Sector/industry: no ban-safe A-share source in this tier."""
        return {}

    def _fetch_valuation(self, symbol: str) -> dict[str, JsonValue]:
        """Fetch Tencent's realtime quote+valuation line for ``symbol``."""
        code = CanonicalSymbol.from_ashare_symbol(symbol).to_tencent_code()
        try:
            response = self._session.get(
                ASHARE_TENCENT_QUOTE_URL_TEMPLATE.format(code=code),
                timeout=ASHARE_FUND_TIMEOUT_SECONDS,
            )
            require_http_success("ashare_fundamentals", response)
            text = response.content.decode("gbk")
            fields = _parse_tencent_fields(text, code)
        except vendor_errors(*VENUE_FAULT_EXCEPTION_NAMES) as exc:
            logger.warning(
                "AShareFundamentalsAdapter: valuation fetch failed for %s: %s", symbol, exc
            )
            return _empty_valuation()

        return {
            "pe_ttm": _to_float_or_none(fields[ASHARE_TENCENT_FIELD_PE_TTM]),
            "pe_static": _to_float_or_none(fields[ASHARE_TENCENT_FIELD_PE_STATIC]),
            "pb": _to_float_or_none(fields[ASHARE_TENCENT_FIELD_PB]),
            "market_cap_yi": _to_float_or_none(fields[ASHARE_TENCENT_FIELD_MCAP_YI]),
            "float_market_cap_yi": _to_float_or_none(fields[ASHARE_TENCENT_FIELD_FLOAT_MCAP_YI]),
            "turnover_rate": _to_float_or_none(fields[ASHARE_TENCENT_FIELD_TURNOVER_PCT]),
            "name": fields[ASHARE_TENCENT_FIELD_NAME] or None,
            "current_price": _to_float_or_none(fields[ASHARE_TENCENT_FIELD_PRICE]),
        }

    def _fetch_statements(self, symbol: str) -> dict[str, JsonValue]:
        """Fetch all three Sina statements, each isolated by its own try/except."""
        code = CanonicalSymbol.from_ashare_symbol(symbol).to_tencent_code()
        return {
            "income_statement": self._fetch_one_statement(code, SinaReportSource.LRB),
            "balance_sheet": self._fetch_one_statement(code, SinaReportSource.FZB),
            "cash_flow_statement": self._fetch_one_statement(code, SinaReportSource.LLB),
        }

    def _fetch_one_statement(self, paper_code: str, source: SinaReportSource) -> list[JsonValue]:
        """Fetch one Sina statement's periods, newest first, capped at
        ``SINA_STATEMENT_NUM_PERIODS``.

        Each record is ``{"report_date", "<item_title>": value, "<item_title>_yoy": ...}``
        (``_yoy`` only when non-empty). HTTP/vendor failure logs and returns ``[]``.
        """
        try:
            response = self._session.get(
                SINA_FINANCE_REPORT_URL,
                params={
                    "paperCode": paper_code,
                    "source": source.value,
                    "type": SINA_REPORT_TYPE,
                    "page": SINA_REPORT_PAGE,
                    "num": str(SINA_STATEMENT_NUM_PERIODS),
                },
                timeout=ASHARE_FUND_TIMEOUT_SECONDS,
            )
            require_http_success("ashare_fundamentals", response)
            payload = response.json()
            report_list: dict[str, dict[str, list[dict[str, JsonValue]]]] = payload["result"][
                "data"
            ]["report_list"]
        except (
            requests.RequestException,
            ConnectionError,
            TransientVenueError,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            logger.warning(
                "AShareFundamentalsAdapter: %s statement fetch failed for %s: %s",
                source.value,
                paper_code,
                exc,
            )
            return []

        periods = sorted(report_list.keys(), reverse=True)[:SINA_STATEMENT_NUM_PERIODS]
        records: list[JsonValue] = []
        skipped_items = 0
        skipped_periods = 0
        sample_error: Optional[str] = None
        for period in periods:
            # Standing order 13: one malformed statement item (or period) is skipped loudly
            # and counted; the rest of the statement is still returned. A period with no
            # usable item is dropped; nothing usable at all degrades to [] like a fetch fault.
            try:
                record: dict[str, JsonValue] = {
                    "report_date": f"{period[0:4]}-{period[4:6]}-{period[6:8]}"
                }
                items = list(report_list[period]["data"])
            except (KeyError, TypeError, ValueError) as exc:
                skipped_periods += 1
                sample_error = sample_error or f"{type(exc).__name__}: {exc}"[:200]
                continue
            usable_items = 0
            for item in items:
                try:
                    title = item["item_title"]
                    field = item["item_field"]
                    value = item["item_value"]
                    tongbi = item["item_tongbi"]
                except (KeyError, TypeError) as exc:
                    skipped_items += 1
                    sample_error = sample_error or f"{type(exc).__name__}: {exc}"[:200]
                    continue
                usable_items += 1
                key = str(title)
                if key in record:
                    # Sina sometimes repeats a display title at a different
                    # statement group/level (e.g. 利息收入 appears once as its
                    # own line and again nested under it) — disambiguate by
                    # the vendor's unique item_field rather than silently
                    # overwriting the first value with the second.
                    key = f"{title}[{field}]"
                    logger.warning(
                        "AShareFundamentalsAdapter: duplicate Sina item_title %r in "
                        "%s period %s; disambiguated as %r",
                        title,
                        source.value,
                        period,
                        key,
                    )
                record[key] = "" if value is None else str(value)
                if tongbi != "" and tongbi is not None:
                    record[f"{key}{SINA_TONGBI_SUFFIX}"] = str(tongbi)
            if items and usable_items == 0:
                skipped_periods += 1
                continue
            records.append(record)
        if skipped_items or skipped_periods:
            logger.warning(
                "AShareFundamentalsAdapter: skipped %d malformed %s statement item(s) and %d "
                "unusable period(s) for %s (first error: %s)",
                skipped_items,
                source.value,
                skipped_periods,
                paper_code,
                sample_error,
            )
        return records

    def _fetch_consensus_eps(self, symbol: str) -> list[JsonValue]:
        """Fetch THS consensus EPS: one record per forecast year (``year``, ``analyst_count``,
        ``eps_min``/``mean``/``max``).

        HTTP failure or no matching table logs and returns ``[]``; never fall back to
        another table on the page.
        """
        code = CanonicalSymbol.from_ashare_symbol(symbol).base
        try:
            response = self._session.get(
                THS_WORTH_URL_TEMPLATE.format(code=code),
                headers={"User-Agent": THS_USER_AGENT, "Referer": THS_REFERER},
                timeout=ASHARE_FUND_TIMEOUT_SECONDS,
            )
            require_http_success("ashare_fundamentals", response)
            text = response.content.decode("gbk")
            tables = pd.read_html(io.StringIO(text))
        except vendor_errors(*VENUE_FAULT_EXCEPTION_NAMES) as exc:
            logger.warning(
                "AShareFundamentalsAdapter: consensus EPS fetch failed for %s: %s", symbol, exc
            )
            return []

        matches = [
            table
            for table in tables
            if all(
                marker in {str(c) for c in table.columns} for marker in THS_EPS_TABLE_MARKER_COLUMNS
            )
        ]
        if not matches:
            logger.warning("AShareFundamentalsAdapter: no consensus EPS table found for %s", symbol)
            return []
        if len(matches) > 1:
            # worth.html also has a same-shaped 净利润 (net profit) consensus
            # table with identical column names; the EPS table is normally
            # first in document order, but that is page-layout coupling, not
            # a real contract — log loudly so a 同花顺 template change (which
            # would silently mislabel net-profit figures as EPS) is visible.
            logger.warning(
                "AShareFundamentalsAdapter: %d tables matched the EPS marker "
                "columns for %s (expected 1) — using the first in document "
                "order; verify 同花顺's worth.html layout hasn't changed",
                len(matches),
                symbol,
            )
        eps_table = matches[0]

        return [
            {
                "year": str(_to_int_or_none(row[THS_EPS_COLUMN_YEAR])),
                "analyst_count": _to_int_or_none(row[THS_EPS_COLUMN_ANALYST_COUNT]),
                "eps_min": _to_float_or_none(row[THS_EPS_COLUMN_MIN]),
                "eps_mean": _to_float_or_none(row[THS_EPS_COLUMN_MEAN]),
                "eps_max": _to_float_or_none(row[THS_EPS_COLUMN_MAX]),
            }
            for _, row in eps_table.iterrows()
        ]


def _parse_tencent_fields(text: str, code: str) -> List[str]:
    """Parse the ``v_<code>="...";`` envelope into its ``~``-separated fields."""
    marker = f"v_{code}"
    if marker not in text:
        raise ValueError(f"ashare fundamentals payload missing {marker!r} entry: {text[:120]!r}")
    _, _, remainder = text.partition(marker)
    _, separator, value = remainder.partition(ASHARE_TENCENT_VALUE_PREFIX_SEPARATOR)
    if not separator:
        raise ValueError(f"ashare fundamentals payload malformed for {code}: {remainder[:120]!r}")
    value = value.split(";", 1)[0].rstrip(ASHARE_TENCENT_VALUE_SUFFIX_CHARS)
    fields = value.split(ASHARE_TENCENT_FIELD_SEPARATOR)
    if len(fields) < ASHARE_TENCENT_MIN_FIELD_COUNT:
        raise ValueError(
            f"ashare fundamentals payload for {code} has {len(fields)} fields, "
            f"expected at least {ASHARE_TENCENT_MIN_FIELD_COUNT}"
        )
    return fields
