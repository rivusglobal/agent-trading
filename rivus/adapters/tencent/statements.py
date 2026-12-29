"""A-share quarterly statements (Sina) with their announcement dates.

Sina's ``getFinanceReport2022`` (``type=0``) returns, per statement and fiscal period, the items
and the ``publish_date`` they were announced. Observations are stamped at that date (08:00Z =
16:00 China time, after the 15:00 close, safe for daily/weekly/monthly A-share bars), never at
the fiscal period end. The three statements of one period can carry different dates (a restated
statement is re-announced), so every field takes the date of its own statement. Both
income-statement (``lrb``) and cash-flow (``llb``) flow items are cumulative year to date
(Q1, H1, 9M, FY), as reported under PRC GAAP (ASBE); balance-sheet (``fzb``) items are
period-end balances.
Values are as Sina currently shows them, so a restated period carries its restated value
(basis unverified).
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from time import sleep
from typing import Final, Protocol

import requests

from rivus.adapters.local.http import require_http_success, require_json_object
from rivus.core.market_data.bars.ensure.vendor_text import redact_vendor_text
from rivus.core.market_data.clients.errors import VendorPayloadShapeError
from rivus.core.market_data.clients.symbology import CanonicalSymbol
from rivus.core.market_data.fetch.errors import VenueRateLimitError
from rivus.core.market_data.fundamentals.constants import (
    ASHARE_FUND_TIMEOUT_SECONDS,
    SINA_FINANCE_REPORT_URL,
    SINA_REPORT_PAGE,
    SINA_REPORT_TYPE,
    SinaReportSource,
)

logger = logging.getLogger(__name__)

# 16:00 China time, after the 15:00 close: a bar of the announcement day cannot see the value, the
# next session's bar can.
ANNOUNCEMENT_TIME_UTC: Final = time(8, 0)
STATEMENT_PERIODS: Final = 60  # fifteen years of quarters
# Sina answers a burst with an error page; one name is three requests.
REQUEST_PAUSE_SECONDS: Final = 1.0
_SINA_FETCH_LOCK: Final = threading.Lock()
_SAMPLE_ERROR_MAX_CHARS: Final = 200
_SINA_RATE_LIMIT_CODES: Final = frozenset({429, "429"})
_SINA_RATE_LIMIT_MARKERS: Final = ("rate", "limit", "frequent", "too many", "频繁", "限流")


@dataclass(frozen=True)
class AShareStatementField:
    field_name: str
    source: SinaReportSource
    item_field: str
    description: str


def _spec(name: str, source: SinaReportSource, item_field: str, text: str) -> AShareStatementField:
    return AShareStatementField(
        f"ashare_{name}",
        source,
        item_field,
        f"{text} (CNY, raw; quarterly). Stamped at the announcement date (Sina publish_date); "
        "restatement semantics unverified.",
    )


_BS, _IS, _CF = SinaReportSource.FZB, SinaReportSource.LRB, SinaReportSource.LLB

ASHARE_STATEMENT_FIELDS: Final = (
    _spec("total_assets", _BS, "TOTASSET", "Total assets"),
    _spec("total_liabilities", _BS, "TOTLIAB", "Total liabilities"),
    _spec("parent_equity", _BS, "PARESHARRIGH", "Equity attributable to the parent"),
    _spec("cash", _BS, "CURFDS", "Cash and bank balances"),
    _spec("current_assets", _BS, "TOTCURRASSET", "Current assets"),
    _spec("current_liabilities", _BS, "TOTALCURRLIAB", "Current liabilities"),
    _spec(
        "revenue",
        _IS,
        "BIZTOTINCO",
        "Total operating revenue, cumulative year to date (Q1, H1, 9M, FY), as reported",
    ),
    _spec(
        "operating_profit",
        _IS,
        "PERPROFIT",
        "Operating profit, cumulative year to date (Q1, H1, 9M, FY), as reported",
    ),
    _spec(
        "net_income",
        _IS,
        "NETPROFIT",
        "Net profit, cumulative year to date (Q1, H1, 9M, FY), as reported",
    ),
    _spec(
        "net_income_parent",
        _IS,
        "PARENETP",
        "Net profit attributable to the parent, cumulative year to date (Q1, H1, 9M, FY), "
        "as reported",
    ),
    _spec(
        "basic_eps",
        _IS,
        "BASICEPS",
        "Basic earnings per share, cumulative year to date (Q1, H1, 9M, FY), as reported "
        "(CNY per share)",
    ),
    _spec(
        "operating_cash_flow",
        _CF,
        "MANANETR",
        "Operating cash flow, cumulative year to date (Q1, H1, 9M, FY), as reported",
    ),
    _spec(
        "capex",
        _CF,
        "ACQUASSETCASH",
        "Cash paid for long-term assets, cumulative year to date (Q1, H1, 9M, FY), as reported",
    ),
)


def _validate_statement_fields(specs: tuple[AShareStatementField, ...]) -> None:
    names = [spec.field_name for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate A-share statement field names: {sorted(names)}")
    pairs = [(spec.source, spec.item_field) for spec in specs]
    duplicates = sorted({pair for pair in pairs if pairs.count(pair) > 1})
    if duplicates:
        raise ValueError(f"duplicate A-share (source, item_field) pairs: {duplicates}")


_validate_statement_fields(ASHARE_STATEMENT_FIELDS)


@dataclass(frozen=True)
class AShareStatementRecord:
    """One announced fiscal period of one statement; ``filing_date`` is the announcement date."""

    report_date: date
    filing_date: date
    values: tuple[tuple[str, float], ...]  # (field_name, value); an empty item is absent


def announcement_timestamp(announced: date) -> datetime:
    return datetime.combine(announced, ANNOUNCEMENT_TIME_UTC, tzinfo=timezone.utc)


def _yyyymmdd(text: object) -> date:
    if not isinstance(text, str) or len(text) != 8 or not text.isascii() or not text.isdigit():
        raise ValueError(f"expected 8-digit YYYYMMDD date string, got {text!r}")
    return date(int(text[0:4]), int(text[4:6]), int(text[6:8]))


def _is_sina_rate_limit(code: object, message: object) -> bool:
    if not isinstance(code, bool) and code in _SINA_RATE_LIMIT_CODES:
        return True
    if isinstance(message, str):
        lowered = message.lower()
        return any(marker in lowered for marker in _SINA_RATE_LIMIT_MARKERS)
    return False


def _extract_report_list(
    payload: object, *, paper_code: str, source: SinaReportSource, http_status: int
) -> object:
    require_json_object("ashare_statements", payload)
    if not isinstance(payload, dict):
        raise VendorPayloadShapeError(
            f"ashare_statements payload is not a JSON object: got {type(payload).__name__}"
        )
    result = payload.get("result")
    if not isinstance(result, dict):
        raise VendorPayloadShapeError(
            f"ashare_statements Sina {source.value} missing object 'result' for {paper_code}: "
            f"got {type(result).__name__}"
        )
    status_block = result.get("status")
    if not isinstance(status_block, dict):
        raise VendorPayloadShapeError(
            f"ashare_statements Sina {source.value} missing object 'result.status' for "
            f"{paper_code}: got {type(status_block).__name__}"
        )
    code = status_block.get("code")
    msg = status_block.get("msg")
    if isinstance(code, bool) or code not in (0, "0"):
        if _is_sina_rate_limit(code, msg):
            raise VenueRateLimitError(
                f"ashare_statements Sina {source.value} rate-limited for {paper_code}: "
                f"code={code!r} msg={redact_vendor_text(str(msg))[:120]!r}",
                http_status=http_status,
            )
        raise VendorPayloadShapeError(
            f"ashare_statements Sina {source.value} returned error status for {paper_code}: "
            f"code={code!r} msg={redact_vendor_text(str(msg))[:120]!r}"
        )
    data = result.get("data")
    if not isinstance(data, dict):
        raise VendorPayloadShapeError(
            f"ashare_statements Sina {source.value} missing object 'result.data' for "
            f"{paper_code}: got {type(data).__name__}"
        )
    report_list = data.get("report_list")
    if isinstance(report_list, list) and not report_list:
        return {}
    if not isinstance(report_list, dict):
        raise VendorPayloadShapeError(
            f"ashare_statements Sina {source.value} invalid 'report_list' for {paper_code}: "
            f"got {type(report_list).__name__}"
        )
    return report_list


def _parse_finite_float(raw_value: object, item_field: str) -> float:
    if isinstance(raw_value, bool) or not isinstance(raw_value, (str, int, float)):
        raise VendorPayloadShapeError(f"non-numeric item_value {raw_value!r} for {item_field}")
    numeric = float(raw_value)
    if not math.isfinite(numeric):
        raise ValueError(f"non-finite item_value {raw_value!r} for {item_field}")
    return numeric


def _parse_period_header(period: object, body: object) -> tuple[date, date, list[object]]:
    report_date = _yyyymmdd(period)
    if not isinstance(body, dict):
        raise VendorPayloadShapeError(
            f"period {period!r} body is {type(body).__name__}, expected dict"
        )
    if "publish_date" not in body:
        raise ValueError(f"period {period!r} missing publish_date")
    publish_date = _yyyymmdd(body["publish_date"])
    if publish_date < report_date:
        raise ValueError(
            f"period {period!r} publish_date {publish_date.isoformat()} precedes "
            f"report_date {report_date.isoformat()}"
        )
    raw_items = body.get("data")
    if not isinstance(raw_items, list):
        raise VendorPayloadShapeError(
            f"period {period!r} data is {type(raw_items).__name__}, expected list"
        )
    return report_date, publish_date, raw_items


def _parse_period_items(
    period: object, raw_items: list[object], wanted: dict[str, str]
) -> tuple[tuple[tuple[str, float], ...], int, str | None]:
    parsed_values: list[tuple[str, float]] = []
    skipped_items = 0
    sample_error: str | None = None
    for item in raw_items:
        if not isinstance(item, dict):
            skipped_items += 1
            sample_error = sample_error or (
                f"period {period!r} item is {type(item).__name__}, expected dict"
            )
            continue
        item_field = item.get("item_field")
        if not isinstance(item_field, str):
            skipped_items += 1
            sample_error = sample_error or f"period {period!r} item missing string item_field"
            continue
        if item_field not in wanted:
            continue
        raw_value = item.get("item_value")
        if raw_value is None or raw_value == "":
            continue
        try:
            numeric = _parse_finite_float(raw_value, item_field)
        except ValueError as exc:
            skipped_items += 1
            sample_error = sample_error or f"{type(exc).__name__}: {exc}"[:_SAMPLE_ERROR_MAX_CHARS]
            continue
        parsed_values.append((wanted[item_field], numeric))
    return tuple(parsed_values), skipped_items, sample_error


def parse_statement(
    report_list: object, fields: tuple[AShareStatementField, ...]
) -> list[AShareStatementRecord]:
    """The periods of one statement, ascending by report date, with ``fields`` as values.

    Malformed individual periods (including missing/invalid ``publish_date`` or
    ``publish_date < report_date``) and non-finite/non-numeric item values are skipped loudly
    with structured logging and never fall back to ``report_date``. If a non-empty
    ``report_list`` yields zero usable periods, raises :class:`VendorPayloadShapeError`.
    """
    if isinstance(report_list, list) and not report_list:
        return []
    if not isinstance(report_list, dict):
        raise VendorPayloadShapeError(
            "ashare_statements report_list must be a JSON object or empty list, "
            f"got {type(report_list).__name__}"
        )

    wanted = {f.item_field: f.field_name for f in fields}
    records: list[AShareStatementRecord] = []
    skipped_periods = 0
    skipped_items = 0
    sample_error: str | None = None

    for period, body in sorted(report_list.items(), key=lambda kv: str(kv[0])):
        try:
            report_date, publish_date, raw_items = _parse_period_header(period, body)
        except ValueError as exc:
            skipped_periods += 1
            sample_error = sample_error or f"{type(exc).__name__}: {exc}"[:_SAMPLE_ERROR_MAX_CHARS]
            continue

        values, period_skipped_items, item_error = _parse_period_items(period, raw_items, wanted)
        skipped_items += period_skipped_items
        sample_error = sample_error or item_error
        records.append(AShareStatementRecord(report_date, publish_date, values))

    if skipped_periods or skipped_items:
        logger.warning(
            "ashare_statements_malformed_entries_skipped",
            extra={
                "skipped_periods": skipped_periods,
                "skipped_items": skipped_items,
                "sample_error": sample_error,
            },
        )
    if report_list and not records:
        raise VendorPayloadShapeError(
            f"ashare_statements report_list had {len(report_list)} period(s) and none were usable "
            f"(first error: {sample_error})"
        )
    records.sort(key=lambda record: record.report_date)
    return records


class StatementSource(Protocol):
    def fetch(self, fetch_symbol: str) -> dict[SinaReportSource, list[AShareStatementRecord]]: ...


class SinaStatementClient:
    """Fetches the announced quarterly statements of one A-share name."""

    def __init__(
        self, session: requests.Session | None = None, pause_seconds: float = REQUEST_PAUSE_SECONDS
    ) -> None:
        self._owns_session = session is None
        self._session = requests.Session() if session is None else session
        self._pause_seconds = pause_seconds

    def close(self) -> None:
        """Close the HTTP session when this client created it."""
        if self._owns_session:
            self._session.close()

    def __enter__(self) -> SinaStatementClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def fetch(self, fetch_symbol: str) -> dict[SinaReportSource, list[AShareStatementRecord]]:
        """Each statement's records; a vendor failure raises (nothing is defaulted)."""
        paper_code = CanonicalSymbol.from_ashare_symbol(fetch_symbol).to_tencent_code()
        out: dict[SinaReportSource, list[AShareStatementRecord]] = {}
        with _SINA_FETCH_LOCK:
            for source in SinaReportSource:
                response = self._session.get(
                    SINA_FINANCE_REPORT_URL,
                    params={
                        "paperCode": paper_code,
                        "source": source.value,
                        "type": SINA_REPORT_TYPE,
                        "page": SINA_REPORT_PAGE,
                        "num": str(STATEMENT_PERIODS),
                    },
                    timeout=ASHARE_FUND_TIMEOUT_SECONDS,
                )
                require_http_success("ashare_statements", response)
                try:
                    payload: object = response.json()
                except ValueError as exc:
                    body_prefix = redact_vendor_text(response.text)[:240]
                    raise VenueRateLimitError(
                        f"ashare_statements Sina {source.value} returned non-JSON HTTP "
                        f"{response.status_code} for {paper_code}: {body_prefix}",
                        http_status=response.status_code,
                    ) from exc
                report_list = _extract_report_list(
                    payload,
                    paper_code=paper_code,
                    source=source,
                    http_status=response.status_code,
                )
                fields = tuple(f for f in ASHARE_STATEMENT_FIELDS if f.source is source)
                out[source] = parse_statement(report_list, fields)
                if self._pause_seconds > 0:
                    sleep(self._pause_seconds)
        return out
