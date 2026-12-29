"""Deribit public options client: book-summary snapshot + local Black-Scholes delta.

The response is a JSON-RPC 2.0 envelope: ``{"jsonrpc": "2.0", "usIn": ..., "usOut": ...,
"result": [...]}`` on success, or ``{"jsonrpc": "2.0", "id": ..., "error": {"code": ...,
"message": ...}}`` on failure -- ALSO HTTP 200 (a JSON-RPC error is never a non-2xx status).
``usOut`` is Deribit's own fetch-completion timestamp in microseconds since epoch; it is the
honest AVAILABILITY stamp for every observation this snapshot produces (never
``datetime.now()``, so a replayed fixture reproduces the same stamp).

Each ``result`` row's ``instrument_name`` follows Deribit's
``<CCY>-<D|DD><MMM><YY>-<STRIKE>-<C|P>`` convention (e.g. ``BTC-27DEC26-100000-C``,
``BTC-4DEC26-62000-P``: the day is NOT zero-padded);
:func:`parse_deribit_instrument_name` is a pure parser for that shape. A
malformed name is a deterministic parse failure -- ``ValueError``/``IndexError``
propagate raw, mirroring ``finra_short_interest_client.py``'s
``_to_decimal`` convention.

The vendor HTTP boundary (``session.get``) is the only permitted try/except
site here; :func:`black_scholes_delta` and the instrument-name parser are
plain deterministic code.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, Callable, Protocol, TypedDict, runtime_checkable

import requests

from rivus.adapters.local.rate_limit_retry_get import (
    JsonGetRequest,
    RateLimitRetryEndpoint,
    RateLimitRetryTransport,
    exponential_rate_limit_policy,
    get_retrying_rate_limit,
)
from rivus.core.market_data.fields.ingestion.vendor_decimal import parse_vendor_decimal

logger = logging.getLogger(__name__)

DERIBIT_BOOK_SUMMARY_URL = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"

_DEFAULT_MAX_ATTEMPTS = 5
_DEFAULT_BACKOFF_BASE_SECONDS = 1.0

_EXPIRY_PATTERN = re.compile(r"(\d{1,2})([A-Za-z]{3})(\d{2})")

_MONTH_ABBR: dict[str, int] = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}


class DeribitRateLimitError(RuntimeError):
    """Deribit kept returning HTTP 429 after the retry budget was exhausted."""

    def __init__(self, attempts: int) -> None:
        self.attempts = attempts
        super().__init__(
            f"Deribit book-summary request still rate-limited (HTTP 429) after "
            f"{attempts} attempts; refusing to proceed. Retry later or lower the "
            "request rate."
        )


class _BookSummaryReply(TypedDict):
    usOut: int
    result: list[dict[str, Any]]


def _deribit_body_error(body: Mapping[str, object], subject: str) -> str | None:
    # JSON-RPC error-in-body check: Deribit returns HTTP 200 with an "error" key on
    # failure, so this runs after the status check, not instead of it.
    if "error" in body:
        return f"Deribit JSON-RPC error for {subject}: {body['error']}"
    return None


_DERIBIT_RATE_LIMIT_ENDPOINT = RateLimitRetryEndpoint(
    vendor="Deribit",
    rate_limit_error=DeribitRateLimitError,
    logger=logger,
    backoff_log_event="deribit_rate_limited_backing_off",
    body_error=_deribit_body_error,
)


@dataclass(frozen=True)
class DeribitOptionSummary:
    """One option instrument's book-summary row for one Deribit fetch."""

    instrument_name: str
    mark_iv_pct: Decimal
    underlying_price: Decimal
    open_interest: Decimal

    def __post_init__(self) -> None:
        if self.mark_iv_pct < 0:
            raise ValueError(
                f"mark_iv_pct for {self.instrument_name!r} must be non-negative, "
                f"got {self.mark_iv_pct}"
            )
        if self.underlying_price <= 0:
            raise ValueError(
                f"underlying_price for {self.instrument_name!r} must be positive, "
                f"got {self.underlying_price}"
            )


@dataclass(frozen=True)
class DeribitInstrumentKey:
    """The parsed ``<CCY>-<DDMMMYY>-<STRIKE>-<C|P>`` shape of a Deribit option name."""

    currency: str
    expiry: date
    strike: Decimal
    is_call: bool


def parse_deribit_instrument_name(name: str) -> DeribitInstrumentKey:
    """Parse a Deribit option ``instrument_name`` into its four components.

    A malformed name (wrong segment count, unknown month abbreviation, a
    non-numeric strike, or a side letter other than C/P) is a deterministic
    parse failure -- ``ValueError``/``IndexError`` propagate raw, never wrapped.
    """
    currency, expiry_raw, strike_raw, side_raw = name.split("-")
    expiry_match = _EXPIRY_PATTERN.fullmatch(expiry_raw)
    if expiry_match is None:
        raise ValueError(f"Unparseable expiry {expiry_raw!r} in instrument name {name!r}")
    day = int(expiry_match.group(1))
    month = _MONTH_ABBR[expiry_match.group(2).upper()]
    year_2d = int(expiry_match.group(3))
    expiry = date(2000 + year_2d, month, day)
    strike = parse_vendor_decimal(strike_raw, field="strike")
    if side_raw == "C":
        is_call = True
    elif side_raw == "P":
        is_call = False
    else:
        raise ValueError(f"Unknown option side {side_raw!r} in instrument name {name!r}")
    return DeribitInstrumentKey(currency=currency, expiry=expiry, strike=strike, is_call=is_call)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_delta(
    *, spot: float, strike: float, years_to_expiry: float, iv: float, is_call: bool
) -> float:
    """Black-Scholes delta with ``r=0`` (no risk-free-rate input, no new dependency)."""
    # ponytail: r=0 risk-free-rate proxy (standard for crypto vol surfaces);
    # add a real funding-implied rate if delta accuracy near-the-money becomes
    # load-bearing.
    d1 = (math.log(spot / strike) + 0.5 * iv * iv * years_to_expiry) / (
        iv * math.sqrt(years_to_expiry)
    )
    return _norm_cdf(d1) if is_call else _norm_cdf(d1) - 1.0


@runtime_checkable
class DeribitOptionsClient(Protocol):
    """Fetches Deribit's whole-market options book summary for one currency."""

    def fetch_snapshot(self, currency: str) -> tuple[datetime, list[DeribitOptionSummary]]:
        """Return ``(fetch_time, summaries)`` for ``currency`` (``"BTC"``/``"ETH"``).

        ``fetch_time`` is Deribit's own ``usOut`` fetch-completion instant
        (tz-aware UTC), never ``datetime.now()``.
        """
        ...


class HttpDeribitOptionsClient:
    """Real Deribit public book-summary client. No credential; ``session`` injectable."""

    def __init__(
        self,
        session: requests.Session | None = None,
        *,
        max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
        backoff_base_seconds: float = _DEFAULT_BACKOFF_BASE_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_attempts <= 0:
            raise ValueError(f"max_attempts must be positive, got {max_attempts}")
        self._session = session or requests.Session()
        self._retry_policy = exponential_rate_limit_policy(max_attempts, backoff_base_seconds)
        self._sleep = sleep

    def fetch_snapshot(self, currency: str) -> tuple[datetime, list[DeribitOptionSummary]]:
        payload: _BookSummaryReply = self._get_with_backoff(currency).json()
        fetch_time = datetime.fromtimestamp(payload["usOut"] / 1_000_000, tz=timezone.utc)
        summaries = [_summary_from_row(row) for row in payload["result"]]
        logger.info(
            "deribit_options_snapshot_fetched",
            extra={"currency": currency, "rows": len(summaries)},
        )
        return fetch_time, summaries

    def _get_with_backoff(self, currency: str) -> requests.Response:
        return get_retrying_rate_limit(
            _DERIBIT_RATE_LIMIT_ENDPOINT,
            JsonGetRequest(
                url=DERIBIT_BOOK_SUMMARY_URL,
                params={"kind": "option", "currency": currency},
                subject=f"currency={currency}",
            ),
            RateLimitRetryTransport(
                session=self._session,
                policy=self._retry_policy,
                sleep=self._sleep,
                pacing=None,
            ),
        )


def _summary_from_row(row: dict[str, Any]) -> DeribitOptionSummary:
    return DeribitOptionSummary(
        instrument_name=row["instrument_name"],
        mark_iv_pct=parse_vendor_decimal(row["mark_iv"], field="mark_iv"),
        underlying_price=parse_vendor_decimal(row["underlying_price"], field="underlying_price"),
        open_interest=parse_vendor_decimal(row["open_interest"], field="open_interest"),
    )
