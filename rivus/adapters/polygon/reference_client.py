"""Polygon (Massive) reference-API client: CUSIP->ticker and shares outstanding.

Share counts are filing-derived: they step at filing-period boundaries and the daily field
forward-fills between filings. A ``date`` before the earliest filing period returns None (no
retroactive fill; ``etf_premium`` refuses those dates, see docs/data/catalog.md). ``date``
matches the filing's period of report, not its publication date.

HTTP 429 is retried with exponential backoff up to ``max_attempts`` (injectable ``sleep``),
then raises :class:`PolygonRateLimitError`. ``try/except`` is confined to the HTTP boundary.

A CUSIP with no match is absent from the returned mapping; enrichment raises on any CUSIP
still unresolved.
"""

from __future__ import annotations

import copy
import logging
import math
import os
import re
import time
from datetime import date
from decimal import Decimal
from typing import Callable, NotRequired, Protocol, TypedDict, runtime_checkable

import requests

from rivus.adapters.local.deadline_bound_session import DeadlineBoundSession
from rivus.adapters.local.http import vendor_key
from rivus.adapters.local.rate_limit_retry_get import (
    JsonGetRequest,
    RateLimitRetryEndpoint,
    RateLimitRetryTransport,
    RequestPacing,
    exponential_rate_limit_policy,
    get_retrying_rate_limit,
)
from rivus.adapters.polygon.constant import (
    CLIENT_POLYGON_REFERENCE,
    HTTP_STATUS_NOT_FOUND,
    POLYGON_MAX_REQUESTS_PER_WINDOW,
    POLYGON_RATE_LIMIT_WINDOW_SECONDS,
)
from rivus.core.market_data.bars.ensure.deadline import EnsureDeadline
from rivus.core.market_data.catalog.canonical import us_equity_ticker_from_canonical
from rivus.core.market_data.fetch.pacer import RollingWindowRateLimiter
from rivus.core.market_data.fields.ingestion.constant import POLYGON_API_KEY_ENV
from rivus.core.market_data.fields.ingestion.errors import (
    CredentialsNotConfiguredError,
    HttpStatusError,
)
from rivus.core.market_data.fields.ingestion.types import SharesOutstandingRecord

logger = logging.getLogger(__name__)

POLYGON_TICKERS_URL = "https://api.polygon.io/v3/reference/tickers"
POLYGON_TICKER_DETAILS_URL_TEMPLATE = "https://api.polygon.io/v3/reference/tickers/{ticker}"

_DEFAULT_MAX_ATTEMPTS = 5
_DEFAULT_BACKOFF_BASE_SECONDS = 15.0
_COMMON_STOCK_TYPE = "CS"

_SHARES_FIELD = "share_class_shares_outstanding"
_PREFIX = "us_equity:"

# Canonical US class-share tickers use a single-letter hyphen suffix (``BRK-B``, ``BF-A``);
# Polygon's wire convention uses a dot (``BRK.B``, ``BF.A``).
_CLASS_SHARE_SUFFIX_RE = re.compile(r"^([A-Z]+)-([A-Z])$")


def polygon_ticker_of(instrument_id: str) -> str:
    """Return the Polygon wire ticker for a canonical US-equity ``instrument_id``.

    Resolves registered crypto-collision aliases (``ATOM-EQ`` -> ``ATOM``, ``XLE-EQ`` -> ``XLE``)
    and rewrites single-letter class-share hyphens to dots (``BRK-B`` -> ``BRK.B``). Unregistered
    ``-EQ`` suffixes fail loudly rather than sending a synthetic id to Polygon.
    """
    symbol = (
        instrument_id.removeprefix(_PREFIX) if instrument_id.startswith(_PREFIX) else instrument_id
    )
    resolved = us_equity_ticker_from_canonical(symbol)
    if resolved.endswith("-EQ"):
        raise ValueError(
            f"{symbol!r} is an unregistered -EQ alias id, not a Polygon-fetchable ticker"
        )
    match = _CLASS_SHARE_SUFFIX_RE.fullmatch(resolved)
    return f"{match.group(1)}.{match.group(2)}" if match else resolved


def _noop() -> None:
    return None


class _TickersReply(TypedDict):
    results: NotRequired[list[dict[str, object]] | None]


class _OverviewReply(TypedDict):
    results: NotRequired[object]


class PolygonRateLimitError(RuntimeError):
    """Polygon kept returning HTTP 429 after the retry budget was exhausted."""

    def __init__(self, attempts: int) -> None:
        self.attempts = attempts
        super().__init__(
            f"Polygon reference API still rate-limited (HTTP 429) after {attempts} attempts; "
            "refusing to proceed. Retry later or lower the request rate."
        )


POLYGON_RATE_LIMIT_ENDPOINT = RateLimitRetryEndpoint(
    vendor="Polygon",
    rate_limit_error=PolygonRateLimitError,
    logger=logger,
    backoff_log_event="polygon_rate_limited_backing_off",
    body_error=None,
)


@runtime_checkable
class SharesOutstandingClient(Protocol):
    """Fetches an ETF's fund-wide shares outstanding as of a point-in-time date."""

    def fetch_shares_outstanding(self, etf_id: str, as_of: date) -> SharesOutstandingRecord | None:
        """Return the record known as of ``as_of``, or ``None`` if not yet covered."""
        ...


class HttpPolygonReferenceClient:
    """Real Polygon reference-API client (credential-gated, rate-limit-aware)."""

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
                vendor=CLIENT_POLYGON_REFERENCE, env_var=POLYGON_API_KEY_ENV
            )
        if max_attempts <= 0:
            raise ValueError(f"max_attempts must be positive, got {max_attempts}")
        self._api_key = vendor_key(resolved)
        self._session: requests.Session | DeadlineBoundSession = session or requests.Session()
        self._retry_policy = exponential_rate_limit_policy(max_attempts, backoff_base_seconds)
        self._sleep = sleep
        self._rate_limiter = RollingWindowRateLimiter(
            max_requests=POLYGON_MAX_REQUESTS_PER_WINDOW,
            window_seconds=POLYGON_RATE_LIMIT_WINDOW_SECONDS,
        )

    def with_rate_limiter(
        self, rate_limiter: RollingWindowRateLimiter
    ) -> "HttpPolygonReferenceClient":
        """Return a copy paced by ``rate_limiter`` (injectable clock/window)."""
        paced = copy.copy(self)
        paced._rate_limiter = rate_limiter
        return paced

    def bounded_by(self, deadline: EnsureDeadline) -> "HttpPolygonReferenceClient":
        """A copy whose request timeouts and backoff sleeps never exceed ``deadline``'s budget."""
        bounded = copy.copy(self)
        bounded._session = DeadlineBoundSession(self._session, deadline, "Polygon")
        bounded._sleep = lambda seconds: self._sleep(deadline.sleep_budget(seconds))
        return bounded

    # -- CUSIP mapping ----------------------------------------------------- #

    def map_cusips(self, cusips: list[str]) -> dict[str, str]:
        resolved: dict[str, str] = {}
        for cusip in dict.fromkeys(cusips):
            ticker = self._map_one_cusip(cusip)
            if ticker is not None:
                resolved[cusip] = ticker
        return resolved

    def _map_one_cusip(self, cusip: str) -> str | None:
        for active in ("true", "false"):
            params = {"cusip": cusip, "apiKey": self._api_key}
            if active == "false":
                params["active"] = "false"
            payload: _TickersReply = self._get_with_backoff(POLYGON_TICKERS_URL, params).json()
            results = payload.get("results")
            if not results:
                continue
            ticker = _pick_ticker(results)
            if ticker is not None:
                logger.info(
                    "polygon_cusip_mapped",
                    extra={"cusip": cusip, "ticker": ticker, "active": active == "true"},
                )
                return ticker
        return None

    # -- Shares outstanding ------------------------------------------------ #

    def fetch_shares_outstanding(self, etf_id: str, as_of: date) -> SharesOutstandingRecord | None:
        ticker = polygon_ticker_of(etf_id)
        url = POLYGON_TICKER_DETAILS_URL_TEMPLATE.format(ticker=ticker)
        # try/except confined to the HTTP boundary: HTTP 404 on /v3/reference/tickers/{ticker}
        # means the ticker is unknown or inactive as of `as_of`; every other status propagates.
        try:
            reply: _OverviewReply = self._get_with_backoff(
                url, {"date": as_of.isoformat(), "apiKey": self._api_key}
            ).json()
        except HttpStatusError as exc:
            if exc.http_status != HTTP_STATUS_NOT_FOUND:
                raise
            logger.info(
                "polygon_shares_outstanding_not_found",
                extra={"etf_id": etf_id, "ticker": ticker, "as_of": as_of.isoformat()},
            )
            return None
        result = reply.get("results")
        if not isinstance(result, dict):
            return None
        raw_shares = result.get(_SHARES_FIELD)
        if raw_shares is None:
            return None
        shares = to_decimal(raw_shares)
        if shares is None or shares <= 0:
            return None
        logger.info(
            "polygon_shares_outstanding_fetched",
            extra={"etf_id": etf_id, "as_of": as_of.isoformat(), "shares": str(shares)},
        )
        return SharesOutstandingRecord(etf_id=etf_id, as_of_date=as_of, shares=shares)

    # -- HTTP with backoff ------------------------------------------------- #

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


def _pick_ticker(results: list[dict[str, object]]) -> str | None:
    for item in results:
        if item.get("type") == _COMMON_STOCK_TYPE:
            ticker = item.get("ticker")
            if isinstance(ticker, str) and ticker:
                return ticker
    ticker = results[0].get("ticker")
    if isinstance(ticker, str) and ticker:
        return ticker
    return None


_DECIMAL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE]([+-]?\d+))?$")
_MAX_DECIMAL_EXP_DIGITS = 15


def to_decimal(value: object) -> Decimal | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return Decimal(str(value))
    if isinstance(value, str):
        text = value.strip()
        match = _DECIMAL_RE.fullmatch(text)
        if match is None:
            return None
        exp = match.group(1)
        if exp is not None and len(exp.lstrip("+-0")) > _MAX_DECIMAL_EXP_DIGITS:
            return None
        return Decimal(text)
    return None
