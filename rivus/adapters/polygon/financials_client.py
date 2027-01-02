"""Polygon (Massive) Stock Financials + dividends client: per-share fundamentals.

Availability: every derived record is stamped with its public availability date
(``filing_date`` for statement records; ``ex_dividend_date`` for dividend-only records when
financial-statement endpoints are not entitled on the account's plan tier), NEVER an earlier
fiscal ``period_end``. Rows without ``filing_date`` are skipped loudly.

Statements use Massive's normalized ``/stocks/financials/v1/{income-statements,balance-sheets,
cash-flow-statements}`` endpoints (replacing the retired ``/vX/reference/financials`` 404).
Per-share basis divides by ``basic_shares_outstanding`` of the same ``(filing_date, period_end)``
filing. ``div_ttm_ps`` comes from ``/v3/reference/dividends`` (per-share ``cash_amount`` summed
over ``as_of - 365d < ex_dividend_date <= as_of``; no lookahead).

Plan-tier entitlement: when ``/stocks/financials/v1/*`` returns HTTP 403 (not entitled on the
current plan tier), the client logs one warning, caches statement non-entitlement for the
client's lifetime, and returns ``div_ttm_ps``-only records with ``None`` for the four
unentitled statement fields (never fabricated zeros). When ``/v3/reference/splits`` returns
HTTP 403, the client logs one warning, caches split non-entitlement, and suppresses
``div_ttm_ps`` (``None`` — never summing unadjusted pre/post-split payments) while still
emitting entitled statement fields; if statements are also unentitled, it returns ``[]``.
Every other HTTP error (401/404/5xx) raises loudly.

Requests are paced through a :class:`RollingWindowRateLimiter` (5 req / 61 s by default) and
HTTP 429 is retried honoring ``Retry-After`` plus exponential backoff up to ``max_attempts``.
Pagination follows ``next_url`` until absent (re-appending ``apiKey``, which it omits).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Annotated, Any, Callable, Protocol, runtime_checkable
from urllib.parse import urlsplit

import requests
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
)

from rivus.adapters.local.http import vendor_key
from rivus.adapters.local.rate_limit_retry_get import (
    JsonGetRequest,
    RateLimitRetryTransport,
    RequestPacing,
    exponential_rate_limit_policy,
    get_retrying_rate_limit,
)
from rivus.adapters.polygon.constant import (
    HTTP_STATUS_FORBIDDEN,
    POLYGON_MAX_REQUESTS_PER_WINDOW,
    POLYGON_RATE_LIMIT_WINDOW_SECONDS,
)
from rivus.adapters.polygon.reference_client import (
    POLYGON_RATE_LIMIT_ENDPOINT,
    polygon_ticker_of,
    to_decimal,
)
from rivus.adapters.polygon.types import PolygonFundamentalRecord
from rivus.core.market_data.bars.ensure.vendor_text import redact_vendor_text
from rivus.core.market_data.fetch.pacer import RollingWindowRateLimiter
from rivus.core.market_data.fields.ingestion.constant import (
    BOOK_VALUE_PS,
    CFO_PS,
    CLIENT_POLYGON_FUNDAMENTALS,
    DIV_TTM_PS,
    POLYGON_API_KEY_ENV,
    ROE,
    SALES_PS,
)
from rivus.core.market_data.fields.ingestion.errors import (
    CredentialsNotConfiguredError,
    HttpStatusError,
)

logger = logging.getLogger(__name__)

POLYGON_INCOME_STATEMENTS_URL = "https://api.polygon.io/stocks/financials/v1/income-statements"
POLYGON_BALANCE_SHEETS_URL = "https://api.polygon.io/stocks/financials/v1/balance-sheets"
POLYGON_CASH_FLOW_STATEMENTS_URL = (
    "https://api.polygon.io/stocks/financials/v1/cash-flow-statements"
)
POLYGON_DIVIDENDS_URL = "https://api.polygon.io/v3/reference/dividends"
POLYGON_SPLITS_URL = "https://api.polygon.io/v3/reference/splits"
_POLYGON_ALLOWED_NEXT_URL_HOSTS: frozenset[str] = frozenset({"api.polygon.io", "api.massive.com"})

_DEFAULT_MAX_ATTEMPTS = 5
_DEFAULT_BACKOFF_BASE_SECONDS = 15.0
_FINANCIALS_TIMEFRAME = "quarterly"

# Trailing-twelve-month window length for the dividend sum.
_TTM_DAYS = 365

# Normalized v1 statement keys.
_FILING_DATE_KEY = "filing_date"
_PERIOD_END_KEY = "period_end"
_EQUITY_PARENT_KEY = "total_equity_attributable_to_parent"
_NET_INCOME_KEY = "consolidated_net_income_loss"
_REVENUE_KEY = "revenue"
_CFO_KEY = "net_cash_from_operating_activities"
_BASIC_SHARES_KEY = "basic_shares_outstanding"

# Dividends and splits payload keys.
_DIV_EX_DATE_KEY = "ex_dividend_date"
_SPLIT_EXECUTION_DATE_KEY = "execution_date"

# Pagination / query params.
_NEXT_URL_KEY = "next_url"
_SORT_ORDER_ASC = "asc"
_STATEMENT_SORT_ASC = "period_end.asc"
_FILING_DATE_GTE_PARAM = "filing_date.gte"
_EX_DIVIDEND_DATE_GTE_PARAM = "ex_dividend_date.gte"
_SPLIT_EXECUTION_DATE_GTE_PARAM = "execution_date.gte"
_FINANCIALS_PAGE_LIMIT = 100
_DIVIDENDS_PAGE_LIMIT = 1000
# Margin (days) subtracted from `start` when fetching dividends, so the
# earliest filing's trailing-12-month `div_ttm_ps` window is fully covered.
_DIVIDEND_FETCH_MARGIN_DAYS = 366
# Hard ceiling on next_url follow-ups per fetch. Real result sets are far
# smaller (a century of quarterly filings is ~4 pages at limit=100); the cap
# exists so a repeating/buggy vendor cursor fails loudly instead of hanging an
# unattended backfill job forever.
_MAX_PAGES = 500


def _noop() -> None:
    return None


@dataclass(frozen=True)
class _DividendSchedule:
    """Dividend payments and stock splits fetched for one ticker, ascending by date."""

    dividends: tuple[tuple[date, Decimal], ...]
    splits: tuple[tuple[date, Decimal], ...] = ()
    splits_entitled: bool = True


@dataclass(frozen=True)
class _SplitBundle:
    """Stock-split events fetched for one ticker, or unentitled."""

    entitled: bool
    splits: tuple[tuple[date, Decimal], ...] = ()


@dataclass(frozen=True)
class _StatementBundle:
    """Three v1 financial-statement streams fetched for one ticker, or unentitled."""

    entitled: bool
    income: tuple[dict[str, Any], ...] = ()
    balance: tuple[dict[str, Any], ...] = ()
    cash_flow: tuple[dict[str, Any], ...] = ()


@runtime_checkable
class PolygonFinancialsClient(Protocol):
    """Fetches Polygon-derived quarterly per-share fundamentals for an instrument."""

    def fetch_fundamentals(
        self, instrument_id: str, start: date, end: date
    ) -> list[PolygonFundamentalRecord]:
        """Return derived records with availability date in ``[start, end]``.

        Oldest first by ``filing_date``; statement rows without a filing date or usable share
        count are skipped and logged.
        """
        ...


class HttpPolygonFinancialsClient:
    """Real Polygon/Massive Stock Financials v1 + v3 dividends HTTP client (credential-gated)."""

    def __init__(
        self,
        api_key: str | None = None,
        session: requests.Session | None = None,
        *,
        max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
        backoff_base_seconds: float = _DEFAULT_BACKOFF_BASE_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved = api_key if api_key is not None else os.environ.get(POLYGON_API_KEY_ENV)
        if not resolved:
            raise CredentialsNotConfiguredError(
                vendor=CLIENT_POLYGON_FUNDAMENTALS, env_var=POLYGON_API_KEY_ENV
            )
        if max_attempts <= 0:
            raise ValueError(f"max_attempts must be positive, got {max_attempts}")
        self._api_key = vendor_key(resolved)
        self._session = session or requests.Session()
        self._retry_policy = exponential_rate_limit_policy(max_attempts, backoff_base_seconds)
        self._sleep = sleep
        self._rate_limiter = RollingWindowRateLimiter(
            max_requests=POLYGON_MAX_REQUESTS_PER_WINDOW,
            window_seconds=POLYGON_RATE_LIMIT_WINDOW_SECONDS,
        )
        self._lock = threading.Lock()
        self._statements_entitled: bool | None = None
        self._splits_entitled: bool | None = None

    @property
    def statements_entitled(self) -> bool | None:
        """``True`` if v1 statements returned 200, ``False`` on 403, ``None`` before probe."""
        return self._statements_entitled

    @property
    def splits_entitled(self) -> bool | None:
        """``True`` if v3 splits returned 200, ``False`` on 403, ``None`` before probe."""
        return self._splits_entitled

    def fetch_fundamentals(
        self, instrument_id: str, start: date, end: date
    ) -> list[PolygonFundamentalRecord]:
        ticker = polygon_ticker_of(instrument_id)
        with self._lock:
            dividends = self._fetch_dividends(ticker, start)
            splits = self._fetch_splits(ticker, start) if dividends else _SplitBundle(entitled=True)
            statements = self._fetch_v1_statements(ticker, start)
        if not statements.entitled:
            if not splits.entitled:
                return []
            return _derive_dividend_only_records(
                instrument_id, dividends, start, end, splits.splits
            )

        balance_by_key = _index_statement_rows(statements.balance)
        cash_flow_by_key = _index_statement_rows(statements.cash_flow)
        schedule = _DividendSchedule(
            tuple(dividends),
            splits.splits,
            splits_entitled=splits.entitled,
        )
        records: list[PolygonFundamentalRecord] = []
        for income_row in statements.income:
            record = _derive_v1_record(
                instrument_id, income_row, balance_by_key, cash_flow_by_key, schedule
            )
            if record is None:
                continue
            if start <= record.filing_date <= end:
                records.append(record)
        return sorted(records, key=lambda r: r.filing_date)

    # -- HTTP fetches ------------------------------------------------------ #

    def _fetch_v1_statements(self, ticker: str, start: date) -> _StatementBundle:
        if self._statements_entitled is False:
            return _StatementBundle(entitled=False)
        # try/except confined to the HTTP entitlement boundary (HTTP 403 only).
        try:
            income = tuple(self._fetch_statement_rows(POLYGON_INCOME_STATEMENTS_URL, ticker, start))
            balance = tuple(self._fetch_statement_rows(POLYGON_BALANCE_SHEETS_URL, ticker, start))
            cash_flow = tuple(
                self._fetch_statement_rows(POLYGON_CASH_FLOW_STATEMENTS_URL, ticker, start)
            )
        except HttpStatusError as exc:
            if exc.http_status != HTTP_STATUS_FORBIDDEN:
                raise
            self._statements_entitled = False
            logger.warning(
                "polygon_financials_statements_not_entitled",
                extra={
                    "ticker": ticker,
                    "http_status": exc.http_status,
                    "unentitled_fields": [ROE, BOOK_VALUE_PS, CFO_PS, SALES_PS],
                    "entitled_fields": [DIV_TTM_PS],
                },
            )
            return _StatementBundle(entitled=False)
        self._statements_entitled = True
        return _StatementBundle(entitled=True, income=income, balance=balance, cash_flow=cash_flow)

    def _fetch_statement_rows(self, url: str, ticker: str, start: date) -> list[dict[str, Any]]:
        params = {
            "tickers": ticker,
            "timeframe": _FINANCIALS_TIMEFRAME,
            "limit": str(_FINANCIALS_PAGE_LIMIT),
            "sort": _STATEMENT_SORT_ASC,
            _FILING_DATE_GTE_PARAM: start.isoformat(),
            "apiKey": self._api_key,
        }
        return self._fetch_all_pages(url, params)

    def _fetch_dividends(self, ticker: str, start: date) -> list[tuple[date, Decimal]]:
        """Return (ex_dividend_date, per-share cash_amount) pairs, ex-date ascending."""
        window_start = start - timedelta(days=_DIVIDEND_FETCH_MARGIN_DAYS)
        params = {
            "ticker": ticker,
            "limit": str(_DIVIDENDS_PAGE_LIMIT),
            "sort": _DIV_EX_DATE_KEY,
            "order": _SORT_ORDER_ASC,
            _EX_DIVIDEND_DATE_GTE_PARAM: window_start.isoformat(),
            "apiKey": self._api_key,
        }
        results = self._fetch_all_pages(POLYGON_DIVIDENDS_URL, params)
        pairs: list[tuple[date, Decimal]] = []
        for entry in results:
            try:
                dividend = _Dividend.model_validate(entry)
            except ValidationError:
                continue
            amount = to_decimal(dividend.cash_amount)
            if amount is None:
                continue
            pairs.append((date.fromisoformat(dividend.ex_dividend_date[:10]), amount))
        return sorted(pairs, key=lambda pair: pair[0])

    def _fetch_splits(self, ticker: str, start: date) -> _SplitBundle:
        """Return ``(execution_date, split_to / split_from)`` pairs, or unentitled on HTTP 403."""
        if self._splits_entitled is False:
            return _SplitBundle(entitled=False)
        window_start = start - timedelta(days=_DIVIDEND_FETCH_MARGIN_DAYS)
        params = {
            "ticker": ticker,
            "limit": str(_DIVIDENDS_PAGE_LIMIT),
            "sort": _SPLIT_EXECUTION_DATE_KEY,
            "order": _SORT_ORDER_ASC,
            _SPLIT_EXECUTION_DATE_GTE_PARAM: window_start.isoformat(),
            "apiKey": self._api_key,
        }
        # try/except confined to the HTTP entitlement boundary (HTTP 403 only).
        try:
            results = self._fetch_all_pages(POLYGON_SPLITS_URL, params)
        except HttpStatusError as exc:
            if exc.http_status != HTTP_STATUS_FORBIDDEN:
                raise
            self._splits_entitled = False
            logger.warning(
                "polygon_financials_splits_not_entitled",
                extra={
                    "ticker": ticker,
                    "http_status": exc.http_status,
                    "suppressed_fields": [DIV_TTM_PS],
                },
            )
            return _SplitBundle(entitled=False)
        self._splits_entitled = True
        pairs: list[tuple[date, Decimal]] = []
        for entry in results:
            split = _Split.model_validate(entry)
            split_from = to_decimal(split.split_from)
            split_to = to_decimal(split.split_to)
            if (
                split_from is None
                or split_to is None
                or not split_from.is_finite()
                or not split_to.is_finite()
                or split_from <= 0
                or split_to <= 0
            ):
                raise ValueError(
                    f"Polygon split row for {ticker!r} on {split.execution_date!r} has "
                    f"invalid ratio split_from={split.split_from!r}, "
                    f"split_to={split.split_to!r}"
                )
            ratio = split_to / split_from
            if not ratio.is_finite() or ratio <= 0:
                raise ValueError(
                    f"Polygon split row for {ticker!r} on {split.execution_date!r} has "
                    f"non-finite ratio split_from={split.split_from!r}, "
                    f"split_to={split.split_to!r}"
                )
            pairs.append((date.fromisoformat(split.execution_date[:10]), ratio))
        return _SplitBundle(entitled=True, splits=tuple(sorted(pairs, key=lambda pair: pair[0])))

    def _fetch_all_pages(self, url: str, params: dict[str, str]) -> list[dict[str, Any]]:
        """Follow ``next_url`` pagination, stitching ``results``.

        Later requests use ``next_url`` verbatim with only ``apiKey`` re-appended after verifying
        an ``https`` scheme and allowed host. A malformed or off-origin ``next_url`` or a chain
        over ``_MAX_PAGES`` raises rather than truncating.
        """
        rows: list[dict[str, Any]] = []
        current_url = url
        current_params: dict[str, str] = params
        for _page in range(_MAX_PAGES):
            payload: dict[str, object] = self._get_with_backoff(current_url, current_params).json()
            page = _decode_page(payload, current_url)
            rows.extend(row for row in page.results or () if row is not None)
            if page.next_url is None:
                return rows
            current_url = _validate_next_url(page.next_url, expected_origin_url=url)
            current_params = {"apiKey": self._api_key}
        raise ValueError(
            f"Polygon pagination for {url} exceeded {_MAX_PAGES} pages without exhausting "
            "next_url — repeating or buggy vendor cursor; refusing to loop forever."
        )

    def _get_with_backoff(self, url: str, params: dict[str, str]) -> requests.Response:
        return get_retrying_rate_limit(
            POLYGON_RATE_LIMIT_ENDPOINT,
            JsonGetRequest(url=url, params=params, subject=url),
            RateLimitRetryTransport(
                session=self._session,
                policy=self._retry_policy,
                sleep=self._sleep,
                pacing=RequestPacing(
                    before_request=lambda: self._rate_limiter.wait(self._sleep),
                    after_response=_noop,
                ),
            ),
        )


class _Dividend(BaseModel):
    """A dividend row carrying a text ex-date and a numeric or text cash amount, else skipped."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    ex_dividend_date: StrictStr
    cash_amount: StrictInt | StrictFloat | StrictStr


class _Split(BaseModel):
    """One Polygon stock-split row carrying execution date and positive ratio components."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    execution_date: StrictStr
    split_from: StrictInt | StrictFloat | StrictStr
    split_to: StrictInt | StrictFloat | StrictStr


def _skipped(_: object) -> None:
    return None


_Skipped = Annotated[None, BeforeValidator(_skipped)]


class _Page(BaseModel):
    """One Polygon list payload, decoded once: its dict rows and the cursor to the next page.

    ``results`` that is not a list reads as no rows and a non-dict row is dropped (Polygon
    interleaves nothing else, so a stray value is noise); ``next_url`` is absent/null (last
    page) or a non-empty string, anything else is refused.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    results: Annotated[
        tuple[Annotated[dict[str, object] | _Skipped, Field(union_mode="left_to_right")], ...]
        | _Skipped,
        Field(union_mode="left_to_right"),
    ] = None
    next_url: Annotated[StrictStr, Field(min_length=1)] | None = None


def _validate_next_url(next_url: str, *, expected_origin_url: str) -> str:
    """Require ``https``, no embedded credentials, and an allowed API host on ``next_url``."""
    expected = urlsplit(expected_origin_url)
    candidate = urlsplit(next_url)
    expected_host = expected.hostname.lower() if expected.hostname is not None else None
    candidate_host = candidate.hostname.lower() if candidate.hostname is not None else None
    allowed_hosts = (
        _POLYGON_ALLOWED_NEXT_URL_HOSTS
        if expected_host in _POLYGON_ALLOWED_NEXT_URL_HOSTS
        else (frozenset({expected_host}) if expected_host is not None else frozenset())
    )
    if (
        candidate.scheme.lower() != "https"
        or candidate.username is not None
        or candidate.password is not None
        or candidate_host is None
        or candidate_host not in allowed_hosts
        or candidate.port != expected.port
    ):
        raise ValueError(
            "Polygon returned an untrusted next_url for "
            f"{expected_origin_url.partition('?')[0]}: "
            f"{redact_vendor_text(next_url.partition('?')[0])}"
        )
    return next_url


def _decode_page(payload: Mapping[str, object], url: str) -> _Page:
    try:
        return _Page.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(
            "Polygon returned a malformed next_url for "
            f"{url.partition('?')[0]}: {redact_vendor_text(repr(payload.get(_NEXT_URL_KEY)))}"
        ) from exc


def _parse_iso_date(row: Mapping[str, object], key: str) -> date | None:
    raw = row.get(key)
    if not isinstance(raw, str) or not raw:
        return None
    return date.fromisoformat(raw[:10])


def _index_statement_rows(
    rows: tuple[dict[str, Any], ...],
) -> dict[tuple[date, date], dict[str, Any]]:
    indexed: dict[tuple[date, date], dict[str, Any]] = {}
    for row in rows:
        filing = _parse_iso_date(row, _FILING_DATE_KEY)
        period = _parse_iso_date(row, _PERIOD_END_KEY)
        if filing is not None and period is not None:
            indexed[(filing, period)] = row
    return indexed


def _derive_dividend_only_records(
    instrument_id: str,
    dividends: list[tuple[date, Decimal]],
    start: date,
    end: date,
    splits: Sequence[tuple[date, Decimal]] = (),
) -> list[PolygonFundamentalRecord]:
    """Emit ``div_ttm_ps``-only records on each ex-date and each ``ex_date + 365d`` exit date.

    Used only when v1 financial-statement endpoints return HTTP 403 (plan tier not entitled).
    Exit records drop expired payments on the exact day they leave the 365-day trailing window,
    so 364-day-spaced quarterly payments revert to four payments and stopped payers fall to zero.
    Statement fields stay ``None`` so the job never fabricates zeros or writes fake cached rows.
    """
    event_dates: set[date] = set()
    for ex_date, _ in dividends:
        if start <= ex_date <= end:
            event_dates.add(ex_date)
        exit_date = ex_date + timedelta(days=_TTM_DAYS)
        if start <= exit_date <= end:
            event_dates.add(exit_date)
    return [
        PolygonFundamentalRecord(
            instrument_id=instrument_id,
            fiscal_period_end=event_date,
            filing_date=event_date,
            roe=None,
            book_value_ps=None,
            cfo_ps=None,
            sales_ps=None,
            div_ttm_ps=float(_ttm_dividend_ps(dividends, event_date, splits)),
        )
        for event_date in sorted(event_dates)
    ]


def _derive_v1_record(
    instrument_id: str,
    income_row: dict[str, Any],
    balance_by_key: Mapping[tuple[date, date], dict[str, Any]],
    cash_flow_by_key: Mapping[tuple[date, date], dict[str, Any]],
    schedule: _DividendSchedule,
) -> PolygonFundamentalRecord | None:
    """Derive one per-share record from joined v1 statement rows, or skip it loudly."""
    filing_date = _parse_iso_date(income_row, _FILING_DATE_KEY)
    if filing_date is None:
        logger.warning(
            "polygon_financials_row_skipped_no_filing_date",
            extra={"instrument_id": instrument_id, "period_end": income_row.get(_PERIOD_END_KEY)},
        )
        return None
    fiscal_period_end = _parse_iso_date(income_row, _PERIOD_END_KEY)
    if fiscal_period_end is None:
        logger.warning(
            "polygon_financials_row_skipped_no_end_date",
            extra={"instrument_id": instrument_id, "filing_date": filing_date.isoformat()},
        )
        return None

    key = (filing_date, fiscal_period_end)
    balance_row = balance_by_key.get(key)
    cash_flow_row = cash_flow_by_key.get(key)
    if balance_row is None or cash_flow_row is None:
        logger.warning(
            "polygon_financials_row_skipped_missing_statement",
            extra={
                "instrument_id": instrument_id,
                "filing_date": filing_date.isoformat(),
                "has_balance_sheet": balance_row is not None,
                "has_cash_flow": cash_flow_row is not None,
            },
        )
        return None

    equity = to_decimal(balance_row.get(_EQUITY_PARENT_KEY))
    net_income = to_decimal(income_row.get(_NET_INCOME_KEY))
    revenues = to_decimal(income_row.get(_REVENUE_KEY))
    cfo = to_decimal(cash_flow_row.get(_CFO_KEY))
    shares = to_decimal(income_row.get(_BASIC_SHARES_KEY))

    if shares is None or shares <= 0:
        logger.warning(
            "polygon_financials_row_skipped_no_share_count",
            extra={"instrument_id": instrument_id, "filing_date": filing_date.isoformat()},
        )
        return None
    if equity is None or equity == 0 or net_income is None or revenues is None or cfo is None:
        logger.warning(
            "polygon_financials_row_skipped_missing_line_item",
            extra={
                "instrument_id": instrument_id,
                "filing_date": filing_date.isoformat(),
                "has_equity": equity is not None,
                "has_net_income": net_income is not None,
                "has_revenues": revenues is not None,
                "has_cfo": cfo is not None,
            },
        )
        return None

    roe = net_income / equity
    book_value_ps = equity / shares
    cfo_ps = cfo / shares
    sales_ps = revenues / shares
    div_ttm_ps = (
        float(_ttm_dividend_ps(schedule.dividends, filing_date, schedule.splits))
        if schedule.splits_entitled
        else None
    )

    logger.info(
        "polygon_financials_record_derived",
        extra={
            "instrument_id": instrument_id,
            "filing_date": filing_date.isoformat(),
            "fiscal_period_end": fiscal_period_end.isoformat(),
        },
    )
    return PolygonFundamentalRecord(
        instrument_id=instrument_id,
        fiscal_period_end=fiscal_period_end,
        filing_date=filing_date,
        roe=float(roe),
        book_value_ps=float(book_value_ps),
        cfo_ps=float(cfo_ps),
        sales_ps=float(sales_ps),
        div_ttm_ps=div_ttm_ps,
    )


def _split_factor_between(
    splits: Sequence[tuple[date, Decimal]],
    ex_date: date,
    as_of: date,
) -> Decimal:
    """Product of stock-split ratios with ``ex_date < execution_date <= as_of``."""
    factor = Decimal("1")
    for execution_date, ratio in splits:
        if ex_date < execution_date <= as_of:
            factor *= ratio
    return factor


def _ttm_dividend_ps(
    dividends: Sequence[tuple[date, Decimal]],
    as_of: date,
    splits: Sequence[tuple[date, Decimal]] = (),
) -> Decimal:
    """Sum per-share cash dividends with ``as_of - 365d < ex_date <= as_of``.

    Each payment is divided by any stock splits with ``ex_date < execution_date <= as_of``
    before summing so the total sits on ``as_of``'s share basis with no lookahead.
    """
    window_start = as_of - timedelta(days=_TTM_DAYS)
    total = Decimal("0")
    for ex_date, amount in dividends:
        if window_start < ex_date <= as_of:
            total += amount / _split_factor_between(splits, ex_date, as_of)
    return total
