"""Bounded, rate-limited public HTTP client for Kalshi Elections REST API v2 (zero auth)."""

from __future__ import annotations

import http.client
import json
import math
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from datetime import datetime, timezone

import requests
import urllib3.exceptions

from rivus.adapters.kalshi.market_data.constant import (
    KALSHI_BATCH_CANDLESTICKS_MAX_TICKERS,
    KALSHI_BATCH_CANDLESTICKS_MAX_TOTAL,
    KALSHI_CANDLESTICK_MAX_SPAN_SECONDS,
    KALSHI_CANDLESTICK_PERIOD_MINUTES,
    KALSHI_DEFAULT_RETRY_AFTER_SECONDS,
    KALSHI_FETCH_CHUNK_BYTES,
    KALSHI_FETCH_DEADLINE_SECONDS,
    KALSHI_HTTP_TIMEOUT_SECONDS,
    KALSHI_MARKETS_PAGE_LIMIT,
    KALSHI_MAX_BODY_BYTES,
    KALSHI_MAX_MARKET_PAGES,
    KALSHI_MAX_RATE_LIMIT_RETRIES,
    KALSHI_MAX_RETRY_AFTER_SECONDS,
    KALSHI_MIN_REQUEST_INTERVAL_SECONDS,
    KALSHI_PUBLIC_API_BASE_URL,
)
from rivus.adapters.kalshi.market_data.errors import (
    KalshiMarketDataFetchError,
    KalshiMarketDataParseError,
)
from rivus.adapters.kalshi.market_data.types import (
    KalshiCandlestick,
    KalshiCandlestickQuery,
    KalshiCutoff,
    KalshiMarketStatus,
    KalshiMarketSummary,
)
from rivus.adapters.local.http import create_stateless_http_session
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fetch.errors import VenueRateLimitError
from rivus.core.market_data.http_pool import BoundedClientLeasePool

_HTTP_OK = 200
_HTTP_TOO_MANY_REQUESTS = 429
_IDENTITY_ENCODINGS = frozenset({"", "identity"})
_VALID_TICKER_RE = re.compile(r"\A[A-Za-z0-9_-]{2,80}\Z")
_VALID_STATUS_RE = re.compile(r"\A[a-z]{2,20}\Z")
_NONNEGATIVE_FLOAT_RE = re.compile(r"\A\d+(?:\.\d+)?\Z")
_DEFAULT_REQUESTS_GET = requests.get
_KALSHI_SESSION_POOL_MAX_SIZE = 4

HttpGet = Callable[..., requests.Response]


def _validate_token(value: str, label: str) -> str:
    if not _VALID_TICKER_RE.fullmatch(value):
        raise KalshiMarketDataFetchError(f"Kalshi {label}: invalid format")
    return value


def parse_kalshi_utc_timestamp(raw: object, context: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string from Kalshi REST into tz-aware UTC ``datetime``."""
    if not isinstance(raw, str) or not raw.strip():
        raise KalshiMarketDataParseError(f"{context}: expected ISO-8601 string, got {raw!r}")
    text = raw.strip()
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise KalshiMarketDataParseError(f"{context}: invalid ISO-8601 timestamp {raw!r}") from exc
    if parsed.tzinfo is None:
        raise KalshiMarketDataParseError(f"{context}: naive timestamp {raw!r}")
    return parsed.astimezone(timezone.utc)


def _optional_utc_timestamp(raw: object, context: str) -> datetime | None:
    if raw is None or raw == "":
        return None
    return parse_kalshi_utc_timestamp(raw, context)


def _parse_optional_float(raw: object, context: str) -> float | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        raise KalshiMarketDataParseError(f"{context}: unexpected bool value")
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        try:
            val = float(raw.strip())
        except ValueError as exc:
            raise KalshiMarketDataParseError(f"{context}: non-numeric string {raw!r}") from exc
    else:
        raise KalshiMarketDataParseError(f"{context}: unexpected type {type(raw).__name__}")
    if not math.isfinite(val):
        return None
    return val


def _extract_quote_close(raw_side: object, context: str) -> float | None:
    """Extract close dollar price from ``yes_bid``/``yes_ask`` across both Kalshi schema variants.

    Live endpoints return ``close_dollars``; historical endpoints return ``close`` (dollar string).
    Missing or null values stay ``None`` (never substituted from ``price.close`` or ``previous``).
    """
    if raw_side is None:
        return None
    if not isinstance(raw_side, dict):
        raise KalshiMarketDataParseError(f"{context}: expected quote object")
    if "close_dollars" in raw_side:
        return _parse_optional_float(raw_side["close_dollars"], f"{context}.close_dollars")
    if "close" in raw_side:
        return _parse_optional_float(raw_side["close"], f"{context}.close")
    return None


def parse_kalshi_candlestick(raw: object, context: str) -> KalshiCandlestick:
    """Parse one raw candlestick JSON dict from either historical or live Kalshi endpoints."""
    if not isinstance(raw, dict):
        raise KalshiMarketDataParseError(f"{context}: candlestick entry is not an object")
    raw_ts = raw.get("end_period_ts")
    if isinstance(raw_ts, bool) or not isinstance(raw_ts, int) or raw_ts <= 0:
        raise KalshiMarketDataParseError(f"{context}: invalid end_period_ts {raw_ts!r}")
    end_period_ts = datetime.fromtimestamp(raw_ts, tz=timezone.utc)
    yes_bid_close = _extract_quote_close(raw.get("yes_bid"), f"{context}.yes_bid")
    yes_ask_close = _extract_quote_close(raw.get("yes_ask"), f"{context}.yes_ask")
    raw_volume = raw["volume_fp"] if "volume_fp" in raw else raw.get("volume")
    raw_oi = raw["open_interest_fp"] if "open_interest_fp" in raw else raw.get("open_interest")
    volume = _parse_optional_float(raw_volume, f"{context}.volume")
    open_interest = _parse_optional_float(raw_oi, f"{context}.open_interest")
    return KalshiCandlestick(
        end_period_ts=end_period_ts,
        yes_bid_close=yes_bid_close,
        yes_ask_close=yes_ask_close,
        volume=volume,
        open_interest=open_interest,
    )


def parse_kalshi_market_summary(
    raw: object,
    *,
    series_ticker: str,
    is_historical: bool,
) -> KalshiMarketSummary:
    """Parse one market entry from ``/markets`` or ``/historical/markets``."""
    if not isinstance(raw, dict):
        raise KalshiMarketDataParseError(f"Kalshi {series_ticker}: market entry is not an object")
    ticker = raw.get("ticker")
    event_ticker = raw.get("event_ticker")
    status = raw.get("status")
    if not isinstance(ticker, str) or not ticker:
        raise KalshiMarketDataParseError(f"Kalshi {series_ticker}: missing market ticker")
    if not isinstance(event_ticker, str) or not event_ticker:
        raise KalshiMarketDataParseError(f"Kalshi {ticker}: missing event_ticker")
    if not isinstance(status, str):
        raise KalshiMarketDataParseError(f"Kalshi {ticker}: missing status")
    raw_vol = raw["volume_fp"] if "volume_fp" in raw else raw.get("volume")
    parsed_vol = _parse_optional_float(raw_vol, f"{ticker}.volume")
    volume = parsed_vol if parsed_vol is not None and parsed_vol >= 0.0 else 0.0
    yes_sub = raw.get("yes_sub_title")
    title = raw.get("title")
    return KalshiMarketSummary(
        ticker=ticker,
        event_ticker=event_ticker,
        series_ticker=series_ticker,
        status=KalshiMarketStatus.from_raw(status),
        volume=volume,
        open_time=_optional_utc_timestamp(raw.get("open_time"), f"{ticker}.open_time"),
        close_time=_optional_utc_timestamp(raw.get("close_time"), f"{ticker}.close_time"),
        expected_expiration_time=_optional_utc_timestamp(
            raw.get("expected_expiration_time"), f"{ticker}.expected_expiration_time"
        ),
        settlement_ts=_optional_utc_timestamp(raw.get("settlement_ts"), f"{ticker}.settlement_ts"),
        yes_sub_title=yes_sub if isinstance(yes_sub, str) else "",
        title=title if isinstance(title, str) else "",
        is_historical=is_historical,
    )


def _parse_nonnegative_header_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not _NONNEGATIVE_FLOAT_RE.match(stripped):
        return None
    val = float(stripped)
    return val if math.isfinite(val) else None


def _retry_after_delay(headers: Mapping[str, str]) -> float:
    raw = headers.get("retry-after") or headers.get("x-ratelimit-reset")
    delay = _parse_nonnegative_header_float(raw)
    if delay is not None and delay > 0.0:
        return min(delay, KALSHI_MAX_RETRY_AFTER_SECONDS)
    return KALSHI_DEFAULT_RETRY_AFTER_SECONDS


def _ratelimit_pause(headers: Mapping[str, str]) -> float:
    remaining = _parse_nonnegative_header_float(headers.get("x-ratelimit-remaining"))
    reset = _parse_nonnegative_header_float(headers.get("x-ratelimit-reset"))
    if remaining is None or reset is None:
        return 0.0
    if remaining <= 50.0 and reset > 0.0:
        return min(reset, KALSHI_MAX_RETRY_AFTER_SECONDS)
    return 0.0


class KalshiPublicMarketDataClient:
    """Rate-limited, bounded public HTTP client for Kalshi Elections REST API v2."""

    def __init__(
        self,
        *,
        base_url: str = KALSHI_PUBLIC_API_BASE_URL,
        http_get: HttpGet | None = None,
        min_interval_seconds: float = KALSHI_MIN_REQUEST_INTERVAL_SECONDS,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._http_get = http_get
        self._session_pool: BoundedClientLeasePool[requests.Session] | None = (
            BoundedClientLeasePool(
                factory=create_stateless_http_session,
                close=lambda session: session.close(),
                max_size=_KALSHI_SESSION_POOL_MAX_SIZE,
                name="kalshi_public_market_data",
            )
            if http_get is None
            else None
        )
        self._min_interval_seconds = max(0.0, min_interval_seconds)
        self._monotonic = monotonic
        self._sleep = sleep
        self._pace_lock = threading.Lock()
        self._next_allowed_at = 0.0
        self._cutoff_cache: KalshiCutoff | None = None

    def drain(self) -> None:
        """Close all idle pooled HTTP sessions while leaving the client usable after reconnect."""
        if self._session_pool is not None:
            self._session_pool.drain()

    def close(self) -> None:
        """Close all pooled HTTP sessions owned by this client."""
        if self._session_pool is not None:
            self._session_pool.close()

    def __enter__(self) -> KalshiPublicMarketDataClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @contextmanager
    def _open_response(
        self,
        url: str,
        *,
        params: Mapping[str, str] | None,
    ) -> Iterator[requests.Response]:
        headers = {"Accept-Encoding": "identity"}
        if self._http_get is not None:
            with closing(
                self._http_get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=KALSHI_HTTP_TIMEOUT_SECONDS,
                    allow_redirects=False,
                    stream=True,
                )
            ) as response:
                yield response
            return
        if requests.get is not _DEFAULT_REQUESTS_GET:
            with closing(
                requests.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=KALSHI_HTTP_TIMEOUT_SECONDS,
                    allow_redirects=False,
                    stream=True,
                )
            ) as response:
                yield response
            return
        assert self._session_pool is not None
        with self._session_pool.borrow() as session:
            with closing(
                session.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=KALSHI_HTTP_TIMEOUT_SECONDS,
                    allow_redirects=False,
                    stream=True,
                )
            ) as response:
                yield response

    def _pace(self) -> None:
        if self._min_interval_seconds <= 0.0:
            return
        with self._pace_lock:
            now = self._monotonic()
            wait = self._next_allowed_at - now
            if wait > 0.0:
                self._sleep(wait)
                now = self._monotonic()
            self._next_allowed_at = now + self._min_interval_seconds

    def _extend_pace(self, extra_seconds: float) -> None:
        if extra_seconds <= 0.0:
            return
        with self._pace_lock:
            target = self._monotonic() + extra_seconds
            if target > self._next_allowed_at:
                self._next_allowed_at = target

    def _get_json(
        self,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        label: str,
    ) -> dict[str, JsonValue]:
        url = f"{self._base_url}{path}"
        attempts = KALSHI_MAX_RATE_LIMIT_RETRIES + 1
        for attempt in range(attempts):
            self._pace()
            try:
                payload, headers, status_code = self._fetch_once(url, params=params, label=label)
            except KalshiMarketDataFetchError:
                raise
            except (requests.RequestException, urllib3.exceptions.HTTPError, OSError) as exc:
                if attempt + 1 < attempts:
                    self._sleep(KALSHI_DEFAULT_RETRY_AFTER_SECONDS * (attempt + 1))
                    continue
                raise KalshiMarketDataFetchError(
                    f"Kalshi {label}: transport error {stored_class_name(exc)}"
                ) from None
            if status_code == _HTTP_TOO_MANY_REQUESTS:
                if attempt + 1 < attempts:
                    self._sleep(_retry_after_delay(headers))
                    continue
                # The typed rate limit: ingestion defers the source instead of failing it.
                raise VenueRateLimitError(
                    f"Kalshi {label}: HTTP 429 rate limited after {attempts} attempts",
                    http_status=_HTTP_TOO_MANY_REQUESTS,
                )
            pause = _ratelimit_pause(headers)
            if pause > 0.0:
                self._extend_pace(pause)
            return payload
        raise KalshiMarketDataFetchError(f"Kalshi {label}: request exhausted retries")

    def _fetch_once(
        self,
        url: str,
        *,
        params: Mapping[str, str] | None,
        label: str,
    ) -> tuple[dict[str, JsonValue], Mapping[str, str], int]:
        deadline = self._monotonic() + KALSHI_FETCH_DEADLINE_SECONDS
        with self._open_response(url, params=params) as response:
            headers = {k.lower(): v for k, v in response.headers.items()}
            if response.status_code == _HTTP_TOO_MANY_REQUESTS:
                return {}, headers, _HTTP_TOO_MANY_REQUESTS
            if response.status_code != _HTTP_OK:
                raise KalshiMarketDataFetchError(
                    f"Kalshi {label}: HTTP {response.status_code}",
                    status_code=response.status_code,
                )
            encoding = headers.get("content-encoding", "").strip().lower()
            if encoding not in _IDENTITY_ENCODINGS:
                raise KalshiMarketDataFetchError(
                    f"Kalshi {label}: Content-Encoding {encoding[:40]!r}, expected identity"
                )
            body = bytearray()
            try:
                stream = response.raw._fp
                while True:
                    chunk = stream.read1(KALSHI_FETCH_CHUNK_BYTES)
                    if not chunk:
                        break
                    body.extend(chunk)
                    if len(body) > KALSHI_MAX_BODY_BYTES:
                        raise KalshiMarketDataFetchError(
                            f"Kalshi {label}: body exceeds {KALSHI_MAX_BODY_BYTES} bytes"
                        )
                    if self._monotonic() > deadline:
                        raise KalshiMarketDataFetchError(
                            f"Kalshi {label}: body not complete within "
                            f"{KALSHI_FETCH_DEADLINE_SECONDS} s"
                        )
            except (http.client.HTTPException, urllib3.exceptions.HTTPError, AttributeError) as exc:
                raise KalshiMarketDataFetchError(
                    f"Kalshi {label}: body read failed {stored_class_name(exc)}"
                ) from None
        try:
            decoded: object = json.loads(bytes(body))
        except (ValueError, RecursionError) as exc:
            raise KalshiMarketDataFetchError(
                f"Kalshi {label}: undecodable JSON ({stored_class_name(exc)})"
            ) from None
        if not isinstance(decoded, dict):
            raise KalshiMarketDataFetchError(f"Kalshi {label}: JSON body is not an object")
        return decoded, headers, _HTTP_OK

    def get_historical_cutoff(self) -> KalshiCutoff:
        """Fetch and memoize ``GET /historical/cutoff``."""
        if self._cutoff_cache is not None:
            return self._cutoff_cache
        payload = self._get_json("/historical/cutoff", label="historical-cutoff")
        settled_ts = parse_kalshi_utc_timestamp(
            payload.get("market_settled_ts"), "historical/cutoff.market_settled_ts"
        )
        cutoff = KalshiCutoff(market_settled_ts=settled_ts)
        self._cutoff_cache = cutoff
        return cutoff

    def _list_markets_endpoint(
        self,
        path: str,
        series_ticker: str,
        *,
        is_historical: bool,
        status: str | None = None,
    ) -> list[KalshiMarketSummary]:
        out: list[KalshiMarketSummary] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        for page in range(KALSHI_MAX_MARKET_PAGES):
            params: dict[str, str] = {
                "series_ticker": series_ticker,
                "limit": str(KALSHI_MARKETS_PAGE_LIMIT),
            }
            if status is not None:
                params["status"] = status
            if cursor:
                params["cursor"] = cursor
            payload = self._get_json(
                path,
                params=params,
                label=f"{'historical-' if is_historical else ''}markets-{series_ticker}-p{page}",
            )
            raw_markets = payload.get("markets")
            if raw_markets is None:
                break
            if not isinstance(raw_markets, list):
                raise KalshiMarketDataParseError(
                    f"Kalshi {series_ticker}: markets payload is not a list"
                )
            for item in raw_markets:
                out.append(
                    parse_kalshi_market_summary(
                        item, series_ticker=series_ticker, is_historical=is_historical
                    )
                )
            raw_cursor = payload.get("cursor")
            if not isinstance(raw_cursor, str) or not raw_cursor:
                break
            if raw_cursor in seen_cursors:
                raise KalshiMarketDataParseError(
                    f"Kalshi {series_ticker}: repeated pagination cursor"
                )
            seen_cursors.add(raw_cursor)
            cursor = raw_cursor
        else:
            raise KalshiMarketDataParseError(
                f"Kalshi {series_ticker}: exceeded {KALSHI_MAX_MARKET_PAGES} market pages"
            )
        return out

    def list_series_markets(
        self,
        series_ticker: str,
        *,
        include_historical: bool = True,
        include_live: bool = True,
        status: str | None = None,
    ) -> tuple[KalshiMarketSummary, ...]:
        """List all markets for ``series_ticker`` across historical and/or live endpoints."""
        series = _validate_token(series_ticker, "series_ticker")
        validated_status: str | None = None
        if status is not None:
            if not _VALID_STATUS_RE.fullmatch(status):
                raise KalshiMarketDataFetchError("Kalshi status: invalid format")
            validated_status = status
        by_ticker: dict[str, KalshiMarketSummary] = {}
        if include_historical:
            for market in self._list_markets_endpoint(
                "/historical/markets", series, is_historical=True, status=validated_status
            ):
                by_ticker[market.ticker] = market
        if include_live:
            for market in self._list_markets_endpoint(
                "/markets", series, is_historical=False, status=validated_status
            ):
                by_ticker[market.ticker] = market
        return tuple(by_ticker[k] for k in sorted(by_ticker))

    def fetch_candlesticks_batch(
        self,
        tickers: Sequence[str],
        *,
        start_ts: int,
        end_ts: int,
        period_interval: int = KALSHI_CANDLESTICK_PERIOD_MINUTES,
    ) -> dict[str, tuple[KalshiCandlestick, ...]]:
        """Batch-fetch candlesticks via ``GET /markets/candlesticks`` (<=100 tickers per call)."""
        if end_ts < start_ts:
            raise ValueError(f"Kalshi candlesticks end_ts {end_ts} < start_ts {start_ts}")
        if isinstance(period_interval, bool) or period_interval <= 0:
            raise ValueError(
                f"Kalshi candlesticks period_interval must be positive, got {period_interval}"
            )
        unique_tickers = tuple(
            dict.fromkeys(_validate_token(ticker, "ticker") for ticker in tickers)
        )
        if not unique_tickers:
            return {}

        by_ticker_ts: dict[str, dict[datetime, KalshiCandlestick]] = {
            ticker: {} for ticker in unique_tickers
        }
        period_seconds = period_interval * 60
        for offset in range(0, len(unique_tickers), KALSHI_BATCH_CANDLESTICKS_MAX_TICKERS):
            chunk = unique_tickers[offset : offset + KALSHI_BATCH_CANDLESTICKS_MAX_TICKERS]
            max_periods_per_ticker = max(1, KALSHI_BATCH_CANDLESTICKS_MAX_TOTAL // len(chunk))
            # Inclusive [chunk_start, chunk_end] spans (span // period_seconds) + 1 periods on
            # aligned boundaries; subtract one period to stay <= KALSHI_BATCH_CANDLESTICKS_MAX_TOTAL
            # (10,000).
            inclusive_span = (
                (max_periods_per_ticker - 1) * period_seconds
                if max_periods_per_ticker >= 2
                else period_seconds - 1
            )
            max_span = min(KALSHI_CANDLESTICK_MAX_SPAN_SECONDS, inclusive_span)
            chunk_start = start_ts
            while chunk_start <= end_ts:
                chunk_end = min(end_ts, chunk_start + max_span)
                payload = self._get_json(
                    "/markets/candlesticks",
                    params={
                        "market_tickers": ",".join(chunk),
                        "start_ts": str(chunk_start),
                        "end_ts": str(chunk_end),
                        "period_interval": str(period_interval),
                    },
                    label=f"candlesticks-batch-{len(chunk)}",
                )
                raw_markets = payload.get("markets")
                if raw_markets is not None:
                    _merge_batch_candlesticks_payload(raw_markets, by_ticker_ts)
                chunk_start = chunk_end + 1
        return {
            ticker: tuple(by_ts[ts] for ts in sorted(by_ts))
            for ticker, by_ts in by_ticker_ts.items()
        }

    def fetch_candlesticks(
        self,
        query: KalshiCandlestickQuery,
    ) -> tuple[KalshiCandlestick, ...]:
        """Fetch candlesticks for ``query.ticker`` over ``[start_ts, end_ts]`` UTC seconds."""
        series = _validate_token(query.series_ticker, "series_ticker")
        market_ticker = _validate_token(query.ticker, "ticker")
        if query.end_ts < query.start_ts:
            raise ValueError(
                f"Kalshi candlesticks end_ts {query.end_ts} < start_ts {query.start_ts}"
            )
        if query.is_historical:
            path = f"/historical/markets/{market_ticker}/candlesticks"
        else:
            path = f"/series/{series}/markets/{market_ticker}/candlesticks"

        by_ts: dict[datetime, KalshiCandlestick] = {}
        chunk_start = query.start_ts
        while chunk_start <= query.end_ts:
            chunk_end = min(query.end_ts, chunk_start + KALSHI_CANDLESTICK_MAX_SPAN_SECONDS)
            payload = self._get_json(
                path,
                params={
                    "start_ts": str(chunk_start),
                    "end_ts": str(chunk_end),
                    "period_interval": str(query.period_interval),
                },
                label=f"candlesticks-{market_ticker}",
            )
            raw_candles = payload.get("candlesticks")
            if raw_candles is not None:
                if not isinstance(raw_candles, list):
                    raise KalshiMarketDataParseError(
                        f"Kalshi {market_ticker}: candlesticks field is not a list"
                    )
                for idx, entry in enumerate(raw_candles):
                    candle = parse_kalshi_candlestick(entry, f"{market_ticker}[{idx}]")
                    by_ts[candle.end_period_ts] = candle
            chunk_start = chunk_end + 1
        return tuple(by_ts[ts] for ts in sorted(by_ts))


def _merge_batch_candlesticks_payload(
    raw_markets: JsonValue,
    by_ticker_ts: dict[str, dict[datetime, KalshiCandlestick]],
) -> None:
    if not isinstance(raw_markets, list):
        raise KalshiMarketDataParseError("Kalshi batch candlesticks: markets field is not a list")
    for m_idx, market_entry in enumerate(raw_markets):
        if not isinstance(market_entry, dict):
            raise KalshiMarketDataParseError(
                f"Kalshi batch candlesticks: markets[{m_idx}] is not an object"
            )
        market_ticker = market_entry.get("market_ticker")
        if not isinstance(market_ticker, str) or not market_ticker:
            raise KalshiMarketDataParseError(
                f"Kalshi batch candlesticks: markets[{m_idx}] missing market_ticker"
            )
        target_map = by_ticker_ts.get(market_ticker)
        if target_map is None:
            continue
        raw_candles = market_entry.get("candlesticks")
        if raw_candles is None:
            continue
        if not isinstance(raw_candles, list):
            raise KalshiMarketDataParseError(
                f"Kalshi {market_ticker}: candlesticks field is not a list"
            )
        for c_idx, entry in enumerate(raw_candles):
            candle = parse_kalshi_candlestick(entry, f"{market_ticker}[{c_idx}]")
            target_map[candle.end_period_ts] = candle
