"""Tushare Pro JSON POST HTTP client, error mapping, pagination, and A-share symbol helpers."""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Final, Generic, Protocol, TypeVar, runtime_checkable

import exchange_calendars as xcals
import pandas as pd
import requests
from exchange_calendars.exchange_calendar import ExchangeCalendar

from rivus.adapters.local.http import (
    require_http_success,
    require_json_object,
    send_without_url_secrets,
    vendor_key,
)
from rivus.adapters.tushare.constant import (
    ASHARE_ETF_CODE_PREFIXES,
    DAILY_BASIC_API_FIELDS,
    DAILY_BASIC_API_NAME,
    HK_HOLD_API_FIELDS,
    HK_HOLD_API_NAME,
    HK_HOLD_NORTHBOUND_EXCHANGES,
    HK_HOLD_QUARTERLY_CUTOVER_DATE,
    HK_HOLD_QUARTERLY_PUBLICATION_LAG_NORTHBOUND_DAYS,
    MARGIN_DETAIL_API_FIELDS,
    MARGIN_DETAIL_API_NAME,
    STOCK_BASIC_API_FIELDS,
    STOCK_BASIC_API_NAME,
    STOCK_BASIC_LIST_STATUSES,
    TUSHARE_API_URL,
    TUSHARE_AUTH_ERROR_CODES,
    TUSHARE_AUTH_MARKERS,
    TUSHARE_BULK_CACHE_MAX_DATES,
    TUSHARE_BULK_TRADE_DATE_MAX_SESSIONS,
    TUSHARE_BULK_TRADE_DATE_MIN_INSTRUMENTS,
    TUSHARE_CODE_OK,
    TUSHARE_CODE_RATE_LIMIT,
    TUSHARE_DEFAULT_MAX_ATTEMPTS,
    TUSHARE_DEFAULT_PAGE_LIMIT,
    TUSHARE_DEFAULT_PAUSE_SECONDS,
    TUSHARE_MAX_PAGES,
    TUSHARE_PERCENT_TO_RATIO,
    TUSHARE_POST_CLOSE_TIME_UTC,
    TUSHARE_PREOPEN_TIME_UTC,
    TUSHARE_PROVIDER_NAME,
    TUSHARE_RATE_LIMIT_MARKERS,
    TUSHARE_TIMEOUT_SECONDS,
    TUSHARE_WAN_MULTIPLIER,
)
from rivus.core.infra.process.state import ProcessCache
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bars.ensure.vendor_text import redact_vendor_text
from rivus.core.market_data.clients.constant import A_SHARE_SUFFIXES, ASHARE_VENUE
from rivus.core.market_data.clients.errors import VendorPayloadShapeError
from rivus.core.market_data.clients.symbology import (
    ASHARE_CODE_PREFIX_TO_SUFFIX,
    CanonicalSymbol,
)
from rivus.core.market_data.fetch.errors import (
    TransientVenueError,
    VenueHTTPError,
    VenueRateLimitError,
)
from rivus.core.market_data.fetch.retry import RetryHooks, VenueRetryPolicy, retry_transient
from rivus.core.market_data.fields.ingestion.constant import TUSHARE_TOKEN_ENV
from rivus.core.market_data.fields.ingestion.errors import CredentialsNotConfiguredError
from rivus.core.market_data.fields.ingestion.source_manifest import ClientKey, SharedClientPool
from rivus.core.market_data.trading_calendar import (
    MarketCalendar,
    calendar_through,
    last_expected_session,
    next_expected_session,
)

logger = logging.getLogger(__name__)

_ASHARE_CALENDAR_ANCHOR: Final = f"{ASHARE_VENUE}:600519.SH"
_XHKG_CALENDAR_CODE: Final = "XHKG"
_NORTHBOUND_LOOKAHEAD_CALENDAR_DAYS: Final = 45
_XHKG_CALENDAR_CACHE: ProcessCache[str, ExchangeCalendar] = ProcessCache(
    "rivus.adapters.tushare.client._XHKG_CALENDAR_CACHE"
)
_DEFAULT_RATE_LIMIT_BACKOFF_SECONDS: Final[tuple[float, ...]] = (5.0, 15.0, 30.0)
_DEFAULT_TRANSIENT_BACKOFF_SECONDS: Final[tuple[float, ...]] = (1.0, 2.0, 4.0)
_DEFAULT_RETRY_AFTER_CAP_SECONDS: Final = 60.0
_MAX_ERROR_MSG_CHARS: Final = 200
_NUMERIC_CHARS: Final = frozenset("0123456789+-eE.")
_RecordT = TypeVar("_RecordT")


@dataclass(frozen=True)
class _CachedTradeDateSnapshot(Generic[_RecordT]):
    records_by_ts_code: dict[str, _RecordT]
    fetched_at: datetime


@dataclass(frozen=True)
class _TradeDateEndpointSpec(Generic[_RecordT]):
    api_name: str
    fields: str
    parser: Callable[[list[dict[str, object]], date], dict[str, _RecordT]]
    publication_instant: Callable[[date], datetime]


class TushareAuthError(VenueHTTPError):
    """Non-retryable Tushare Pro authentication, token, or points-entitlement error."""


@dataclass(frozen=True)
class DailyBasicRecord:
    """One trading day's valuation and float-share record from ``daily_basic``."""

    ts_code: str
    trade_date: date
    float_market_cap_cny: float | None
    float_shares: float | None
    turnover_rate_f: float | None
    pe_ttm: float | None
    pb: float | None


@dataclass(frozen=True)
class MarginDetailRecord:
    """One trading day's security-level margin/short record from ``margin_detail``."""

    ts_code: str
    trade_date: date
    margin_balance_cny: float | None
    margin_buy_cny: float | None
    short_balance_cny: float | None
    short_volume_shares: float | None


@dataclass(frozen=True)
class StockBasicRecord:
    """One A-share listing master row from ``stock_basic``."""

    ts_code: str
    symbol: str
    industry: str | None
    market: str | None
    list_status: str | None
    list_date: date | None
    delist_date: date | None
    name: str | None = None


@dataclass(frozen=True)
class HkHoldRecord:
    """One Stock Connect northbound holding disclosure row from ``hk_hold``."""

    ts_code: str
    trade_date: date
    hold_ratio: float | None
    hold_shares: float | None
    exchange: str


def to_tushare_ts_code(instrument_id: str) -> tuple[str, str]:
    """Convert a Rivus A-share id to ``(canonical_6digit_code, ts_code)``.

    Accepts ``ashare_equity:600519.SH``, ``600519.SH``, or bare ``600519`` (plus ``.SZ`` / ``.BJ``
    equivalents). Rejects non-A-share or mismatched prefix/suffix inputs loudly with ``ValueError``.
    """
    cleaned = instrument_id.strip()
    if not cleaned:
        raise ValueError("Empty A-share instrument_id")
    if ":" in cleaned:
        canonical = CanonicalSymbol.from_instrument_id(cleaned)
        if canonical.venue != ASHARE_VENUE:
            raise ValueError(f"Expected {ASHARE_VENUE!r} instrument_id, got {instrument_id!r}")
        suffix = _suffix_for_code(canonical.base)
        return canonical.base, f"{canonical.base}{suffix}"
    if cleaned.upper().endswith(A_SHARE_SUFFIXES):
        canonical = CanonicalSymbol.from_ashare_symbol(cleaned)
        suffix = _suffix_for_code(canonical.base)
        return canonical.base, f"{canonical.base}{suffix}"
    if len(cleaned) == 6 and cleaned.isascii() and cleaned.isdigit():
        suffix = _suffix_for_code(cleaned)
        canonical = CanonicalSymbol.from_ashare_symbol(f"{cleaned}{suffix}")
        return canonical.base, f"{canonical.base}{suffix}"
    raise ValueError(f"Unrecognized A-share instrument_id: {instrument_id!r}")


def from_tushare_ts_code(ts_code: str) -> str:
    """Convert a Tushare ``ts_code`` (e.g. ``600519.SH``) to ``ashare_equity:600519.SH``."""
    return CanonicalSymbol.from_ashare_symbol(ts_code.strip()).to_ashare_instrument_id()


def is_ashare_etf_code(canonical_code: str) -> bool:
    """True when ``canonical_code`` (6 digits) belongs to an SSE/SZSE ETF prefix."""
    return canonical_code.startswith(ASHARE_ETF_CODE_PREFIXES)


def _suffix_for_code(code: str) -> str:
    prefix = code[:2]
    for known_prefix, suffix in ASHARE_CODE_PREFIX_TO_SUFFIX:
        if prefix == known_prefix:
            return suffix
    raise ValueError(f"Invalid A-share code (unrecognised exchange prefix): {code!r}")


def parse_tushare_date(raw: object) -> date:
    """Parse Tushare's 8-digit ``YYYYMMDD`` date string strictly."""
    if not isinstance(raw, str):
        raise VendorPayloadShapeError(f"tushare expected YYYYMMDD string, got {type(raw).__name__}")
    cleaned = raw.strip()
    if len(cleaned) != 8 or not cleaned.isascii() or not cleaned.isdigit():
        raise VendorPayloadShapeError(f"tushare expected 8-digit YYYYMMDD date, got {raw!r}")
    return date(int(cleaned[0:4]), int(cleaned[4:6]), int(cleaned[6:8]))


def parse_optional_tushare_date(raw: object) -> date | None:
    """Parse an optional Tushare ``YYYYMMDD`` field (``None`` or blank returns ``None``)."""
    if raw is None:
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    return parse_tushare_date(raw)


def _is_parsable_number_string(text: str) -> bool:
    stripped = text.strip()
    if not stripped or not stripped.isascii():
        return False
    if any(ch not in _NUMERIC_CHARS for ch in stripped):
        return False
    lowered = stripped.lower()
    if lowered.count("e") > 1 or lowered.count(".") > 1:
        return False
    mantissa, sep, exponent = lowered.partition("e")
    if not mantissa or mantissa in ("+", "-", ".", "+.", "-."):
        return False
    if mantissa[0] in "+-":
        mantissa = mantissa[1:]
    if "+" in mantissa or "-" in mantissa or not any(ch.isdigit() for ch in mantissa):
        return False
    if sep:
        if not exponent or exponent in ("+", "-"):
            return False
        exp_digits = exponent[1:] if exponent[0] in "+-" else exponent
        if not exp_digits.isdigit():
            return False
    return True


def parse_optional_finite_float(raw: object, *, scale: float = 1.0) -> tuple[float | None, bool]:
    """Parse an optional numeric Tushare cell and multiply by ``scale``.

    Returns ``(value, is_malformed)``. ``None`` or blank string returns ``(None, False)``;
    booleans, non-numeric strings, or NaN/Inf return ``(None, True)`` so callers log loudly.
    """
    if raw is None:
        return None, False
    if isinstance(raw, bool):
        return None, True
    if isinstance(raw, (int, float)):
        numeric = float(raw) * scale
        if not math.isfinite(numeric):
            return None, True
        return numeric, False
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return None, False
        if not _is_parsable_number_string(cleaned):
            return None, True
        numeric = float(cleaned) * scale
        if not math.isfinite(numeric):
            return None, True
        return numeric, False
    return None, True


def post_close_timestamp(trade_day: date) -> datetime:
    """16:00 CST (08:00 UTC) on ``trade_day`` — after the 15:00 CST A-share close."""
    return datetime.combine(trade_day, TUSHARE_POST_CLOSE_TIME_UTC, tzinfo=timezone.utc)


def last_session_date(day: date) -> date:
    """The latest XSHG trading session date on or before ``day``."""
    return last_expected_session(
        _ASHARE_CALENDAR_ANCHOR,
        datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc),
    ).date()


def next_session_preopen_timestamp(trade_day: date) -> datetime:
    """08:30 CST (00:30 UTC) on the next XSHG trading day strictly after ``trade_day``."""
    next_cal_day = datetime.combine(
        trade_day + timedelta(days=1),
        datetime.min.time(),
        tzinfo=timezone.utc,
    )
    next_session = next_expected_session(_ASHARE_CALENDAR_ANCHOR, next_cal_day)
    return datetime.combine(next_session.date(), TUSHARE_PREOPEN_TIME_UTC, tzinfo=timezone.utc)


def _xhkg_calendar() -> ExchangeCalendar:
    return _XHKG_CALENDAR_CACHE.memo(
        _XHKG_CALENDAR_CODE, lambda: xcals.get_calendar(_XHKG_CALENDAR_CODE)
    )


def xshg_sessions_in_window(start: date, end: date) -> tuple[date, ...]:
    """Sorted XSHG trading session dates inside inclusive ``[start, end]``."""
    if end < start:
        return ()
    xshg = calendar_through(
        MarketCalendar.XSHG,
        datetime.combine(end, datetime.min.time(), tzinfo=timezone.utc),
    )
    sessions = xshg.sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))
    return tuple(ts.date() for ts in sessions)


def hk_hold_sessions_in_window(start: date, end: date) -> tuple[date, ...]:
    """Sorted XSHG ∪ XHKG trading dates inside inclusive ``[start, end]`` for ``hk_hold``."""
    if end < start:
        return ()
    xshg = calendar_through(
        MarketCalendar.XSHG,
        datetime.combine(end, datetime.min.time(), tzinfo=timezone.utc),
    )
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    sessions = xshg.sessions_in_range(start_ts, end_ts).union(
        _xhkg_calendar().sessions_in_range(start_ts, end_ts)
    )
    return tuple(sorted(ts.date() for ts in sessions))


def hk_hold_quarterly_disclosure_timestamp(trade_day: date) -> datetime:
    """Post-close (08:00 UTC / 16:00 CST) of the 5th Northbound trading day after ``trade_day``.

    A Northbound Stock Connect trading day requires both ``XSHG`` and ``XHKG`` to be open
    (respecting both Mainland and Hong Kong exchange holidays, e.g. Chung Yeung Festival).
    """
    window_start = trade_day + timedelta(days=1)
    window_end = trade_day + timedelta(days=_NORTHBOUND_LOOKAHEAD_CALENDAR_DAYS)
    xshg = calendar_through(
        MarketCalendar.XSHG,
        datetime.combine(window_end, datetime.min.time(), tzinfo=timezone.utc),
    )
    xhkg = _xhkg_calendar()
    start_ts = pd.Timestamp(window_start)
    end_ts = pd.Timestamp(window_end)
    xshg_sessions = xshg.sessions_in_range(start_ts, end_ts)
    xhkg_sessions = xhkg.sessions_in_range(start_ts, end_ts)
    northbound_sessions = xshg_sessions.intersection(xhkg_sessions)
    if len(northbound_sessions) < HK_HOLD_QUARTERLY_PUBLICATION_LAG_NORTHBOUND_DAYS:
        raise ValueError(
            f"fewer than {HK_HOLD_QUARTERLY_PUBLICATION_LAG_NORTHBOUND_DAYS} Northbound "
            f"(XSHG & XHKG) trading days found in {window_start.isoformat()}.."
            f"{window_end.isoformat()}"
        )
    pub_session = northbound_sessions[HK_HOLD_QUARTERLY_PUBLICATION_LAG_NORTHBOUND_DAYS - 1]
    return post_close_timestamp(pub_session.date())


def hk_hold_availability_timestamp(trade_day: date) -> datetime:
    """PIT availability stamp for a ``hk_hold`` row on ``trade_day``.

    Daily disclosures before ``HK_HOLD_QUARTERLY_CUTOVER_DATE`` use T+1 XSHG
    pre-open (00:30 UTC / 08:30 CST); quarterly disclosures on or after that
    date use the 5th Northbound (XSHG & XHKG) trading day post-close (08:00 UTC).
    """
    if trade_day >= HK_HOLD_QUARTERLY_CUTOVER_DATE:
        return hk_hold_quarterly_disclosure_timestamp(trade_day)
    return next_session_preopen_timestamp(trade_day)


def _format_tushare_date(day: date) -> str:
    return day.strftime("%Y%m%d")


def _classify_tushare_error(code: object, msg: object, *, http_status: int) -> Exception:
    redacted_msg = redact_vendor_text(str(msg or ""))[:_MAX_ERROR_MSG_CHARS]
    lowered = redacted_msg.lower()
    int_code = code if isinstance(code, int) and not isinstance(code, bool) else None
    code_display = (
        repr(int_code)
        if int_code is not None
        else repr(redact_vendor_text(str(code))[:_MAX_ERROR_MSG_CHARS])
    )
    if int_code == TUSHARE_CODE_RATE_LIMIT or any(
        marker in lowered for marker in TUSHARE_RATE_LIMIT_MARKERS
    ):
        return VenueRateLimitError(
            f"tushare rate-limited: code={code_display} msg={redacted_msg!r}",
            http_status=http_status,
        )
    if int_code in TUSHARE_AUTH_ERROR_CODES or any(
        marker in lowered for marker in TUSHARE_AUTH_MARKERS
    ):
        status = 403 if ("权限" in redacted_msg or "积分" in redacted_msg) else 401
        return TushareAuthError(
            f"tushare authentication/entitlement error: code={code_display} msg={redacted_msg!r}",
            http_status=status,
        )
    return VendorPayloadShapeError(
        f"tushare returned error status: code={code_display} msg={redacted_msg!r}"
    )


def _decode_tushare_table(
    payload: object, *, api_name: str, http_status: int
) -> tuple[list[dict[str, object]], bool | None]:
    require_json_object(TUSHARE_PROVIDER_NAME, payload)
    if not isinstance(payload, dict):
        raise VendorPayloadShapeError(
            f"tushare {api_name} payload is not a JSON object: got {type(payload).__name__}"
        )
    code = payload.get("code")
    if isinstance(code, bool) or code != TUSHARE_CODE_OK:
        raise _classify_tushare_error(code, payload.get("msg"), http_status=http_status)
    data = payload.get("data")
    if data is None:
        return [], False
    if not isinstance(data, dict):
        raise VendorPayloadShapeError(
            f"tushare {api_name} missing object 'data': got {type(data).__name__}"
        )
    raw_fields = data.get("fields")
    raw_items = data.get("items")
    if not isinstance(raw_fields, list) or not all(isinstance(f, str) for f in raw_fields):
        raise VendorPayloadShapeError(
            f"tushare {api_name} invalid 'data.fields': got {type(raw_fields).__name__}"
        )
    if not isinstance(raw_items, list):
        raise VendorPayloadShapeError(
            f"tushare {api_name} invalid 'data.items': got {type(raw_items).__name__}"
        )
    has_more_raw = data.get("has_more")
    has_more: bool | None = has_more_raw if isinstance(has_more_raw, bool) else None
    rows: list[dict[str, object]] = []
    for item in raw_items:
        if not isinstance(item, list) or len(item) != len(raw_fields):
            raise VendorPayloadShapeError(
                f"tushare {api_name} row shape mismatch: expected {len(raw_fields)} columns"
            )
        rows.append(dict(zip(raw_fields, item, strict=True)))
    return rows, has_more


def _default_retry_policy(max_attempts: int) -> VenueRetryPolicy:
    needed = max(0, max_attempts - 1)
    rate_delays = tuple(
        _DEFAULT_RATE_LIMIT_BACKOFF_SECONDS[min(i, len(_DEFAULT_RATE_LIMIT_BACKOFF_SECONDS) - 1)]
        for i in range(needed)
    )
    transient_delays = tuple(
        _DEFAULT_TRANSIENT_BACKOFF_SECONDS[min(i, len(_DEFAULT_TRANSIENT_BACKOFF_SECONDS) - 1)]
        for i in range(needed)
    )
    return VenueRetryPolicy(
        max_attempts=max_attempts,
        rate_limit_backoff_seconds=rate_delays,
        transient_backoff_seconds=transient_delays,
        retry_after_cap_seconds=_DEFAULT_RETRY_AFTER_CAP_SECONDS,
    )


@runtime_checkable
class TushareSource(Protocol):
    """Typed boundary for the four Tushare Pro A-share non-OHLCV endpoints."""

    def fetch_daily_basic(self, ts_code: str, start: date, end: date) -> list[DailyBasicRecord]: ...

    def fetch_margin_detail(
        self, ts_code: str, start: date, end: date
    ) -> list[MarginDetailRecord]: ...

    def fetch_stock_basic_catalog(self) -> Mapping[str, StockBasicRecord]: ...

    def fetch_hk_hold(self, ts_code: str, start: date, end: date) -> list[HkHoldRecord]: ...


@dataclass(frozen=True)
class TushareClientConfig:
    """Transport, pagination, bulk-fetch, and retry settings for :class:`HttpTushareClient`."""

    api_url: str = TUSHARE_API_URL
    timeout_seconds: float = TUSHARE_TIMEOUT_SECONDS
    page_limit: int = TUSHARE_DEFAULT_PAGE_LIMIT
    max_attempts: int = TUSHARE_DEFAULT_MAX_ATTEMPTS
    pause_seconds: float = TUSHARE_DEFAULT_PAUSE_SECONDS
    bulk_trade_date_max_sessions: int = TUSHARE_BULK_TRADE_DATE_MAX_SESSIONS
    bulk_trade_date_min_instruments: int = TUSHARE_BULK_TRADE_DATE_MIN_INSTRUMENTS
    bulk_cache_max_dates: int = TUSHARE_BULK_CACHE_MAX_DATES


_DEFAULT_CLIENT_CONFIG: Final = TushareClientConfig()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class HttpTushareClient:
    """Plain JSON POST client for ``https://api.tushare.pro`` (no third-party SDK)."""

    def __init__(
        self,
        api_token: str | None = None,
        *,
        session: requests.Session | None = None,
        config: TushareClientConfig = _DEFAULT_CLIENT_CONFIG,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = _utc_now,
    ) -> None:
        resolved = api_token if api_token is not None else os.environ.get(TUSHARE_TOKEN_ENV)
        if not resolved or not resolved.strip():
            raise CredentialsNotConfiguredError(
                vendor=TUSHARE_PROVIDER_NAME, env_var=TUSHARE_TOKEN_ENV
            )
        if config.page_limit < 1:
            raise ValueError(f"page_limit must be >= 1, got {config.page_limit}")
        if config.bulk_trade_date_max_sessions < 0:
            raise ValueError(
                f"bulk_trade_date_max_sessions must be >= 0, got "
                f"{config.bulk_trade_date_max_sessions}"
            )
        if config.bulk_trade_date_min_instruments < 1:
            raise ValueError(
                f"bulk_trade_date_min_instruments must be >= 1, got "
                f"{config.bulk_trade_date_min_instruments}"
            )
        if config.bulk_cache_max_dates < 1:
            raise ValueError(
                f"bulk_cache_max_dates must be >= 1, got {config.bulk_cache_max_dates}"
            )
        self._token = vendor_key(resolved)
        self._owns_session = session is None
        self._session = requests.Session() if session is None else session
        self._api_url = config.api_url
        self._timeout_seconds = config.timeout_seconds
        self._page_limit = config.page_limit
        self._retry_policy = _default_retry_policy(config.max_attempts)
        self._pause_seconds = config.pause_seconds
        self._bulk_max_sessions = config.bulk_trade_date_max_sessions
        self._bulk_min_instruments = config.bulk_trade_date_min_instruments
        self._bulk_cache_max_dates = config.bulk_cache_max_dates
        self._sleep = sleep
        self._now = now
        self._lock = threading.RLock()
        self._http_lock = threading.Lock()
        self._stock_basic_cache: dict[str, StockBasicRecord] | None = None
        self._daily_basic_seen_codes: set[str] = set()
        self._daily_basic_by_date: OrderedDict[date, _CachedTradeDateSnapshot[DailyBasicRecord]] = (
            OrderedDict()
        )
        self._margin_detail_seen_codes: set[str] = set()
        self._margin_detail_by_date: OrderedDict[
            date, _CachedTradeDateSnapshot[MarginDetailRecord]
        ] = OrderedDict()
        self._hk_hold_seen_codes: set[str] = set()
        self._hk_hold_by_date: OrderedDict[date, _CachedTradeDateSnapshot[HkHoldRecord]] = (
            OrderedDict()
        )

    def close(self) -> None:
        if self._owns_session:
            self._session.close()

    def __enter__(self) -> HttpTushareClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def query_table(
        self,
        api_name: str,
        *,
        params: Mapping[str, JsonValue],
        fields: str,
    ) -> list[dict[str, object]]:
        """Query a paginated Tushare Pro endpoint and return all rows."""
        all_rows: list[dict[str, object]] = []
        offset = 0
        for _page in range(TUSHARE_MAX_PAGES):
            paged_params: dict[str, JsonValue] = {
                **params,
                "limit": self._page_limit,
                "offset": offset,
            }
            page_rows, has_more = self._post_page(api_name, paged_params, fields)
            all_rows.extend(page_rows)
            if not page_rows or has_more is False:
                return all_rows
            if has_more is None and len(page_rows) < self._page_limit:
                return all_rows
            offset += len(page_rows)
        raise VendorPayloadShapeError(
            f"tushare {api_name} pagination exceeded {TUSHARE_MAX_PAGES} pages without completing"
        )

    def _post_page(
        self,
        api_name: str,
        params: Mapping[str, JsonValue],
        fields: str,
    ) -> tuple[list[dict[str, object]], bool | None]:
        body: dict[str, JsonValue] = {
            "api_name": api_name,
            "token": self._token,
            "params": dict(params),
            "fields": fields,
        }

        def _once() -> tuple[list[dict[str, object]], bool | None]:
            if self._pause_seconds > 0:
                self._sleep(self._pause_seconds)
            response = send_without_url_secrets(
                lambda: self._session.post(
                    self._api_url,
                    json=body,
                    timeout=self._timeout_seconds,
                )
            )
            require_http_success(TUSHARE_PROVIDER_NAME, response)
            try:
                payload: object = response.json()
            except ValueError:
                prefix = redact_vendor_text(response.text)[:_MAX_ERROR_MSG_CHARS]
                raise VendorPayloadShapeError(
                    f"tushare {api_name} returned non-JSON HTTP {response.status_code}: {prefix}"
                ) from None
            return _decode_tushare_table(
                payload, api_name=api_name, http_status=response.status_code
            )

        def _on_exhausted(attempts: int, last_error: BaseException) -> BaseException:
            if isinstance(last_error, VenueRateLimitError):
                return last_error
            if isinstance(last_error, TransientVenueError):
                return last_error
            return TransientVenueError(
                f"tushare {api_name} failed after {attempts} attempts: "
                f"{redact_vendor_text(str(last_error))[:_MAX_ERROR_MSG_CHARS]}"
            )

        def _on_retry(attempt: int, exc: BaseException, delay_s: float) -> None:
            logger.warning(
                "tushare_request_retrying",
                extra={
                    "api_name": api_name,
                    "attempt": attempt,
                    "delay_s": delay_s,
                    "error_type": type(exc).__name__,
                },
            )

        with self._http_lock:
            return retry_transient(
                _once,
                policy=self._retry_policy,
                transient_errors=(
                    VenueRateLimitError,
                    TransientVenueError,
                    requests.RequestException,
                ),
                on_exhausted=_on_exhausted,
                hooks=RetryHooks(sleep=self._sleep, on_retry=_on_retry),
            )

    def _should_bulk_fetch(self, seen_codes: set[str], ts_code: str) -> bool:
        with self._lock:
            seen_codes.add(ts_code)
            return self._bulk_max_sessions > 0 and len(seen_codes) >= self._bulk_min_instruments

    def _get_or_fetch_trade_date(
        self,
        cache: OrderedDict[date, _CachedTradeDateSnapshot[_RecordT]],
        trade_day: date,
        spec: _TradeDateEndpointSpec[_RecordT],
    ) -> Mapping[str, _RecordT]:
        with self._lock:
            current = self._now()
            cached = cache.get(trade_day)
            if cached is not None:
                stale_pre_publish_empty = (
                    not cached.records_by_ts_code
                    and cached.fetched_at < spec.publication_instant(trade_day) <= current
                )
                if not stale_pre_publish_empty:
                    cache.move_to_end(trade_day)
                    return cached.records_by_ts_code
            fetched_at = self._now()
            rows = self.query_table(
                spec.api_name,
                params={"trade_date": _format_tushare_date(trade_day)},
                fields=spec.fields,
            )
            snapshot = spec.parser(rows, trade_day)
            cache[trade_day] = _CachedTradeDateSnapshot(
                records_by_ts_code=snapshot,
                fetched_at=fetched_at,
            )
            cache.move_to_end(trade_day)
            while len(cache) > self._bulk_cache_max_dates:
                cache.popitem(last=False)
            return snapshot

    def fetch_daily_basic_by_trade_date(self, trade_day: date) -> Mapping[str, DailyBasicRecord]:
        """Fetch and LRU-cache the whole-market ``daily_basic`` snapshot for ``trade_day``."""
        return self._get_or_fetch_trade_date(
            self._daily_basic_by_date,
            trade_day,
            _TradeDateEndpointSpec(
                api_name=DAILY_BASIC_API_NAME,
                fields=DAILY_BASIC_API_FIELDS,
                parser=lambda rows, day: parse_daily_basic_by_ts_code(
                    rows, expected_trade_date=day
                ),
                publication_instant=post_close_timestamp,
            ),
        )

    def fetch_margin_detail_by_trade_date(
        self, trade_day: date
    ) -> Mapping[str, MarginDetailRecord]:
        """Fetch and LRU-cache the whole-market ``margin_detail`` snapshot for ``trade_day``."""
        return self._get_or_fetch_trade_date(
            self._margin_detail_by_date,
            trade_day,
            _TradeDateEndpointSpec(
                api_name=MARGIN_DETAIL_API_NAME,
                fields=MARGIN_DETAIL_API_FIELDS,
                parser=lambda rows, day: parse_margin_detail_by_ts_code(
                    rows, expected_trade_date=day
                ),
                publication_instant=next_session_preopen_timestamp,
            ),
        )

    def fetch_hk_hold_by_trade_date(self, trade_day: date) -> Mapping[str, HkHoldRecord]:
        """Fetch and LRU-cache the northbound ``hk_hold`` snapshot for ``trade_day``."""
        return self._get_or_fetch_trade_date(
            self._hk_hold_by_date,
            trade_day,
            _TradeDateEndpointSpec(
                api_name=HK_HOLD_API_NAME,
                fields=HK_HOLD_API_FIELDS,
                parser=lambda rows, day: parse_hk_hold_by_ts_code(rows, expected_trade_date=day),
                publication_instant=hk_hold_availability_timestamp,
            ),
        )

    def fetch_daily_basic(self, ts_code: str, start: date, end: date) -> list[DailyBasicRecord]:
        target = ts_code.strip().upper()
        if self._should_bulk_fetch(self._daily_basic_seen_codes, target):
            sessions = xshg_sessions_in_window(start, end)
            if len(sessions) <= self._bulk_max_sessions:
                records: list[DailyBasicRecord] = []
                for session_day in sessions:
                    record = self.fetch_daily_basic_by_trade_date(session_day).get(target)
                    if record is not None:
                        records.append(record)
                return records
        rows = self.query_table(
            DAILY_BASIC_API_NAME,
            params={
                "ts_code": ts_code,
                "start_date": _format_tushare_date(start),
                "end_date": _format_tushare_date(end),
            },
            fields=DAILY_BASIC_API_FIELDS,
        )
        return parse_daily_basic_rows(rows, expected_ts_code=ts_code)

    def fetch_margin_detail(self, ts_code: str, start: date, end: date) -> list[MarginDetailRecord]:
        target = ts_code.strip().upper()
        if self._should_bulk_fetch(self._margin_detail_seen_codes, target):
            sessions = xshg_sessions_in_window(start, end)
            if len(sessions) <= self._bulk_max_sessions:
                records: list[MarginDetailRecord] = []
                for session_day in sessions:
                    record = self.fetch_margin_detail_by_trade_date(session_day).get(target)
                    if record is not None:
                        records.append(record)
                return records
        rows = self.query_table(
            MARGIN_DETAIL_API_NAME,
            params={
                "ts_code": ts_code,
                "start_date": _format_tushare_date(start),
                "end_date": _format_tushare_date(end),
            },
            fields=MARGIN_DETAIL_API_FIELDS,
        )
        return parse_margin_detail_rows(rows, expected_ts_code=ts_code)

    def fetch_stock_basic_catalog(self) -> Mapping[str, StockBasicRecord]:
        with self._lock:
            if self._stock_basic_cache is not None:
                return self._stock_basic_cache
            by_ts_code: dict[str, StockBasicRecord] = {}
            for status in STOCK_BASIC_LIST_STATUSES:
                rows = self.query_table(
                    STOCK_BASIC_API_NAME,
                    params={"list_status": status},
                    fields=STOCK_BASIC_API_FIELDS,
                )
                for record in parse_stock_basic_rows(rows):
                    # Prefer listed ('L') over delisted/paused if a code appears twice.
                    if record.ts_code not in by_ts_code:
                        by_ts_code[record.ts_code] = record
            self._stock_basic_cache = by_ts_code
            return by_ts_code

    def fetch_hk_hold(self, ts_code: str, start: date, end: date) -> list[HkHoldRecord]:
        target = ts_code.strip().upper()
        if self._should_bulk_fetch(self._hk_hold_seen_codes, target):
            sessions = hk_hold_sessions_in_window(start, end)
            if len(sessions) <= self._bulk_max_sessions:
                records: list[HkHoldRecord] = []
                for session_day in sessions:
                    record = self.fetch_hk_hold_by_trade_date(session_day).get(target)
                    if record is not None:
                        records.append(record)
                return records
        rows = self.query_table(
            HK_HOLD_API_NAME,
            params={
                "ts_code": ts_code,
                "start_date": _format_tushare_date(start),
                "end_date": _format_tushare_date(end),
            },
            fields=HK_HOLD_API_FIELDS,
        )
        return parse_hk_hold_rows(rows, expected_ts_code=ts_code)


def _parse_daily_basic_row(row: dict[str, object], *, ts_code: str) -> tuple[DailyBasicRecord, int]:
    trade_day = parse_tushare_date(row.get("trade_date"))
    circ_mv, bad_mv = parse_optional_finite_float(row.get("circ_mv"), scale=TUSHARE_WAN_MULTIPLIER)
    float_share, bad_fs = parse_optional_finite_float(
        row.get("float_share"), scale=TUSHARE_WAN_MULTIPLIER
    )
    turnover_f, bad_tr = parse_optional_finite_float(
        row.get("turnover_rate_f"), scale=TUSHARE_PERCENT_TO_RATIO
    )
    pe_ttm, bad_pe = parse_optional_finite_float(row.get("pe_ttm"))
    pb, bad_pb = parse_optional_finite_float(row.get("pb"))
    malformed = int(bad_mv) + int(bad_fs) + int(bad_tr) + int(bad_pe) + int(bad_pb)
    return (
        DailyBasicRecord(
            ts_code=ts_code,
            trade_date=trade_day,
            float_market_cap_cny=circ_mv,
            float_shares=float_share,
            turnover_rate_f=turnover_f,
            pe_ttm=pe_ttm,
            pb=pb,
        ),
        malformed,
    )


def parse_daily_basic_rows(
    rows: list[dict[str, object]], *, expected_ts_code: str
) -> list[DailyBasicRecord]:
    """Parse ``daily_basic`` rows into ascending ``DailyBasicRecord``s with base-unit scaling."""
    by_day: dict[date, DailyBasicRecord] = {}
    malformed_cells = 0
    for row in rows:
        row_code = row.get("ts_code")
        if isinstance(row_code, str) and row_code.strip().upper() != expected_ts_code.upper():
            continue
        record, bad = _parse_daily_basic_row(row, ts_code=expected_ts_code)
        malformed_cells += bad
        by_day[record.trade_date] = record
    if malformed_cells:
        logger.warning(
            "tushare_daily_basic_malformed_cells_skipped",
            extra={"ts_code": expected_ts_code, "malformed_cells": malformed_cells},
        )
    return [by_day[day] for day in sorted(by_day)]


def parse_daily_basic_by_ts_code(
    rows: list[dict[str, object]], *, expected_trade_date: date
) -> dict[str, DailyBasicRecord]:
    """Parse a whole-market ``daily_basic`` ``trade_date`` snapshot keyed by upper ``ts_code``."""
    by_code: dict[str, DailyBasicRecord] = {}
    malformed_cells = 0
    for row in rows:
        raw_code = row.get("ts_code")
        if not isinstance(raw_code, str) or not raw_code.strip():
            continue
        ts_code = raw_code.strip().upper()
        record, bad = _parse_daily_basic_row(row, ts_code=ts_code)
        malformed_cells += bad
        if record.trade_date != expected_trade_date:
            continue
        by_code[ts_code] = record
    if malformed_cells:
        logger.warning(
            "tushare_daily_basic_malformed_cells_skipped",
            extra={
                "trade_date": expected_trade_date.isoformat(),
                "malformed_cells": malformed_cells,
            },
        )
    return by_code


def _parse_margin_detail_row(
    row: dict[str, object], *, ts_code: str
) -> tuple[MarginDetailRecord, int]:
    trade_day = parse_tushare_date(row.get("trade_date"))
    rzye, bad_rzye = parse_optional_finite_float(row.get("rzye"))
    rzmre, bad_rzmre = parse_optional_finite_float(row.get("rzmre"))
    rqye, bad_rqye = parse_optional_finite_float(row.get("rqye"))
    rqyl, bad_rqyl = parse_optional_finite_float(row.get("rqyl"))
    malformed = int(bad_rzye) + int(bad_rzmre) + int(bad_rqye) + int(bad_rqyl)
    return (
        MarginDetailRecord(
            ts_code=ts_code,
            trade_date=trade_day,
            margin_balance_cny=rzye,
            margin_buy_cny=rzmre,
            short_balance_cny=rqye,
            short_volume_shares=rqyl,
        ),
        malformed,
    )


def parse_margin_detail_rows(
    rows: list[dict[str, object]], *, expected_ts_code: str
) -> list[MarginDetailRecord]:
    """Parse ``margin_detail`` rows into ascending ``MarginDetailRecord``s (CNY / shares)."""
    by_day: dict[date, MarginDetailRecord] = {}
    malformed_cells = 0
    for row in rows:
        row_code = row.get("ts_code")
        if isinstance(row_code, str) and row_code.strip().upper() != expected_ts_code.upper():
            continue
        record, bad = _parse_margin_detail_row(row, ts_code=expected_ts_code)
        malformed_cells += bad
        by_day[record.trade_date] = record
    if malformed_cells:
        logger.warning(
            "tushare_margin_detail_malformed_cells_skipped",
            extra={"ts_code": expected_ts_code, "malformed_cells": malformed_cells},
        )
    return [by_day[day] for day in sorted(by_day)]


def parse_margin_detail_by_ts_code(
    rows: list[dict[str, object]], *, expected_trade_date: date
) -> dict[str, MarginDetailRecord]:
    """Parse a whole-market ``margin_detail`` ``trade_date`` snapshot keyed by upper ``ts_code``."""
    by_code: dict[str, MarginDetailRecord] = {}
    malformed_cells = 0
    for row in rows:
        raw_code = row.get("ts_code")
        if not isinstance(raw_code, str) or not raw_code.strip():
            continue
        ts_code = raw_code.strip().upper()
        record, bad = _parse_margin_detail_row(row, ts_code=ts_code)
        malformed_cells += bad
        if record.trade_date != expected_trade_date:
            continue
        by_code[ts_code] = record
    if malformed_cells:
        logger.warning(
            "tushare_margin_detail_malformed_cells_skipped",
            extra={
                "trade_date": expected_trade_date.isoformat(),
                "malformed_cells": malformed_cells,
            },
        )
    return by_code


def parse_stock_basic_rows(rows: list[dict[str, object]]) -> list[StockBasicRecord]:
    """Parse ``stock_basic`` rows into typed ``StockBasicRecord``s."""
    records: list[StockBasicRecord] = []
    for row in rows:
        raw_ts_code = row.get("ts_code")
        if not isinstance(raw_ts_code, str) or not raw_ts_code.strip():
            continue
        ts_code = raw_ts_code.strip().upper()
        raw_symbol = row.get("symbol")
        symbol = (
            raw_symbol.strip()
            if isinstance(raw_symbol, str) and raw_symbol.strip()
            else ts_code.split(".", 1)[0]
        )
        raw_name = row.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) else None
        raw_industry = row.get("industry")
        industry = raw_industry.strip() if isinstance(raw_industry, str) else None
        raw_market = row.get("market")
        market = raw_market.strip() if isinstance(raw_market, str) else None
        raw_status = row.get("list_status")
        list_status = raw_status.strip().upper() if isinstance(raw_status, str) else None
        list_date = parse_optional_tushare_date(row.get("list_date"))
        delist_date = parse_optional_tushare_date(row.get("delist_date"))
        records.append(
            StockBasicRecord(
                ts_code=ts_code,
                symbol=symbol,
                industry=industry or None,
                market=market or None,
                list_status=list_status or None,
                list_date=list_date,
                delist_date=delist_date,
                name=name or None,
            )
        )
    return records


def _parse_hk_hold_row(
    row: dict[str, object], *, ts_code: str, exchange: str
) -> tuple[HkHoldRecord, int]:
    trade_day = parse_tushare_date(row.get("trade_date"))
    hold_ratio, bad_ratio = parse_optional_finite_float(
        row.get("ratio"), scale=TUSHARE_PERCENT_TO_RATIO
    )
    hold_shares, bad_vol = parse_optional_finite_float(row.get("vol"))
    malformed = int(bad_ratio) + int(bad_vol)
    return (
        HkHoldRecord(
            ts_code=ts_code,
            trade_date=trade_day,
            hold_ratio=hold_ratio,
            hold_shares=hold_shares,
            exchange=exchange,
        ),
        malformed,
    )


def parse_hk_hold_rows(
    rows: list[dict[str, object]], *, expected_ts_code: str
) -> list[HkHoldRecord]:
    """Parse ``hk_hold`` rows into ascending northbound ``HkHoldRecord``s.

    Excludes southbound ``exchange='HK'`` rows; accepts only northbound ``SH``/``SZ`` rows.
    Deduplicates by ``trade_date`` only; PIT availability-timestamp collisions are collapsed
    downstream when projecting settlement dates onto XSHG availability timestamps.
    """
    by_day: dict[date, HkHoldRecord] = {}
    malformed_cells = 0
    for row in rows:
        raw_exchange = row.get("exchange")
        exchange = raw_exchange.strip().upper() if isinstance(raw_exchange, str) else ""
        if exchange not in HK_HOLD_NORTHBOUND_EXCHANGES:
            continue
        row_code = row.get("ts_code")
        if isinstance(row_code, str) and row_code.strip().upper() != expected_ts_code.upper():
            continue
        record, bad = _parse_hk_hold_row(row, ts_code=expected_ts_code, exchange=exchange)
        malformed_cells += bad
        by_day[record.trade_date] = record
    if malformed_cells:
        logger.warning(
            "tushare_hk_hold_malformed_cells_skipped",
            extra={"ts_code": expected_ts_code, "malformed_cells": malformed_cells},
        )
    return [by_day[day] for day in sorted(by_day)]


def parse_hk_hold_by_ts_code(
    rows: list[dict[str, object]], *, expected_trade_date: date
) -> dict[str, HkHoldRecord]:
    """Parse a whole-market northbound ``hk_hold`` ``trade_date`` snapshot by upper ``ts_code``."""
    by_code: dict[str, HkHoldRecord] = {}
    malformed_cells = 0
    for row in rows:
        raw_exchange = row.get("exchange")
        exchange = raw_exchange.strip().upper() if isinstance(raw_exchange, str) else ""
        if exchange not in HK_HOLD_NORTHBOUND_EXCHANGES:
            continue
        raw_code = row.get("ts_code")
        if not isinstance(raw_code, str) or not raw_code.strip():
            continue
        ts_code = raw_code.strip().upper()
        record, bad = _parse_hk_hold_row(row, ts_code=ts_code, exchange=exchange)
        malformed_cells += bad
        if record.trade_date != expected_trade_date:
            continue
        by_code[ts_code] = record
    if malformed_cells:
        logger.warning(
            "tushare_hk_hold_malformed_cells_skipped",
            extra={
                "trade_date": expected_trade_date.isoformat(),
                "malformed_cells": malformed_cells,
            },
        )
    return by_code


def shared_tushare_client(pool: SharedClientPool) -> HttpTushareClient:
    """Return the run's shared :class:`HttpTushareClient` from ``pool``."""
    return pool.get(ClientKey.TUSHARE, HttpTushareClient)
