"""Public REST client for Lighter mainnet (orderBooks, candles, fundings)."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import StrEnum

import requests

from rivus.adapters.lighter.catalog_seed import lighter_known_market_id
from rivus.adapters.lighter.constant import (
    LIGHTER_API_BASE_URL,
    LIGHTER_CANDLE_CHUNK_BARS,
    LIGHTER_CANDLE_PAGE_LIMIT,
    LIGHTER_FUNDING_CHUNK_HOURS,
    LIGHTER_FUNDING_PAGE_LIMIT,
    LIGHTER_HTTP_TIMEOUT_SECONDS,
    LIGHTER_INTERVAL_DELTAS,
    LIGHTER_INTERVALS,
    LIGHTER_PERP_PREFIX,
    LIGHTER_PROVIDER_NAME,
    LIGHTER_RETRY_POLICY,
    LIGHTER_USER_AGENT,
)
from rivus.adapters.lighter.descriptor import LIGHTER_BUCKET, LIGHTER_FUNDING_BUCKET
from rivus.adapters.local.cold_bar_ingest import ColdBarRecord
from rivus.adapters.local.http import (
    BarRowTally,
    bar_from_values,
    filter_sort_bars,
    normalize_datetime,
    parse_epoch_milliseconds,
    require_http_success,
    require_json_array,
    require_json_object,
    send_without_url_secrets,
)
from rivus.core.market_data.bars.ensure.vendor_text import redact_vendor_text
from rivus.core.market_data.client import Bar
from rivus.core.market_data.clients.errors import VendorPayloadShapeError
from rivus.core.market_data.clients.types import OhlcvValues
from rivus.core.market_data.fetch.errors import (
    TransientVenueError,
    VenueHTTPError,
    VenueRateLimitError,
)
from rivus.core.market_data.fetch.governor import JobRequestGovernor
from rivus.core.market_data.fetch.request_bucket import RequestBucket
from rivus.core.market_data.fetch.retry import RetryHooks, retry_transient
from rivus.core.market_data.funding_types import FundingRate

logger = logging.getLogger(__name__)

_TRANSIENT_ERRORS = (TransientVenueError, VenueRateLimitError, requests.RequestException)
_PERCENT_DIVISOR = 100.0
_HTTP_REDIRECT_MIN = 300
_HTTP_REDIRECT_MAX = 400


class LighterMarketType(StrEnum):
    """Lighter order-book ``market_type`` values."""

    PERP = "perp"
    SPOT = "spot"


class LighterFundingDirection(StrEnum):
    """Lighter ``/api/v1/fundings`` payer side."""

    LONG = "long"
    SHORT = "short"


@dataclass(frozen=True)
class LighterMarketMetadata:
    """Subset of Lighter ``GET /api/v1/orderBooks`` metadata for one perpetual market."""

    symbol: str
    market_id: int
    market_type: LighterMarketType
    status: str
    price_decimals: int
    size_decimals: int


def parse_lighter_symbol(instrument_id: str) -> str:
    """Extract the Lighter market symbol from ``lighter_perp:<symbol>``."""
    prefix, separator, symbol = instrument_id.partition(":")
    if not separator or prefix != LIGHTER_PERP_PREFIX or not symbol.strip():
        raise ValueError(
            f"Lighter instrument_id must have prefix {LIGHTER_PERP_PREFIX + ':'!r} "
            f"and a non-empty market symbol, got {instrument_id!r}"
        )
    return symbol.strip()


def _candle_spans(
    start: datetime, end: datetime, bar_delta: timedelta
) -> list[tuple[datetime, datetime]]:
    max_span = bar_delta * LIGHTER_CANDLE_CHUNK_BARS
    spans: list[tuple[datetime, datetime]] = []
    cursor = start
    while end - cursor > max_span:
        spans.append((cursor, cursor + max_span))
        cursor = cursor + max_span
    spans.append((cursor, end))
    return spans


def _funding_spans(start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
    max_span = timedelta(hours=LIGHTER_FUNDING_CHUNK_HOURS)
    spans: list[tuple[datetime, datetime]] = []
    cursor = start
    while end - cursor > max_span:
        spans.append((cursor, cursor + max_span))
        cursor = cursor + max_span
    spans.append((cursor, end))
    return spans


def _parse_lighter_candle(instrument_id: str, row: object) -> tuple[Bar, float]:
    if not isinstance(row, Mapping):
        raise TypeError(f"candle row must be an object, got {type(row).__name__}")
    timestamp = parse_epoch_milliseconds(int(row["t"]))
    bar = bar_from_values(
        instrument_id,
        timestamp,
        OhlcvValues(
            open_value=row["o"],
            high_value=row["h"],
            low_value=row["l"],
            close_value=row["c"],
            volume_value=row["v"],
        ),
    )
    raw_quote_vol = row.get("V")
    quote_volume = float(raw_quote_vol) if raw_quote_vol is not None else bar.volume * bar.close
    return bar, quote_volume


def _funding_from_row(market_symbol: str, row: object) -> tuple[int, FundingRate]:
    """Parse one Lighter ``/api/v1/fundings`` row into a signed fractional 1h ``FundingRate``.

    Lighter reports ``rate`` as an unsigned percentage string (e.g. ``"0.0003"`` = 0.0003% =
    ``3e-6`` fractional) alongside ``direction`` (``"long"`` = longs pay shorts -> positive;
    ``"short"`` = shorts pay longs -> negative), matching ``PerpFundingLedger`` sign convention.
    """
    if not isinstance(row, Mapping):
        raise VendorPayloadShapeError(
            f"lighter funding row for {market_symbol!r} must be an object, got {type(row).__name__}"
        )
    raw_ts = row.get("timestamp")
    raw_rate = row.get("rate")
    raw_direction = row.get("direction")
    if raw_ts is None or raw_rate is None or raw_direction is None:
        raise VendorPayloadShapeError(
            f"lighter funding row for {market_symbol!r} missing required "
            "timestamp/rate/direction fields"
        )
    try:
        ts_sec = int(raw_ts)
        rate_pct = float(raw_rate)
    except (TypeError, ValueError) as exc:
        raise VendorPayloadShapeError(
            f"lighter funding row for {market_symbol!r} has unparseable fields: {exc}"
        ) from exc
    if not math.isfinite(rate_pct) or rate_pct < 0.0:
        raise VendorPayloadShapeError(
            f"lighter funding rate for {market_symbol!r} at {ts_sec} must be finite non-negative "
            f"percentage, got {rate_pct!r}"
        )
    raw_direction_str = str(raw_direction).strip().lower()
    if raw_direction_str == LighterFundingDirection.LONG:
        sign = 1.0
    elif raw_direction_str == LighterFundingDirection.SHORT:
        sign = -1.0
    else:
        raise VendorPayloadShapeError(
            f"lighter funding direction for {market_symbol!r} at {ts_sec} must be "
            f"'long' or 'short', got {raw_direction!r}"
        )
    rate_fraction = rate_pct / _PERCENT_DIVISOR
    signed_rate = 0.0 if rate_fraction == 0.0 else sign * rate_fraction
    return ts_sec, FundingRate(
        timestamp=datetime.fromtimestamp(ts_sec, tz=timezone.utc),
        rate=signed_rate,
    )


class LighterClient:
    """Credential-free public REST client for Lighter mainnet perpetual futures."""

    def __init__(
        self,
        *,
        session: requests.Session | None = None,
        base_url: str = LIGHTER_API_BASE_URL,
        timeout_seconds: float = LIGHTER_HTTP_TIMEOUT_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
        governor: JobRequestGovernor | None = None,
    ) -> None:
        self._session = session or requests.Session()
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._sleep = sleep
        self._governor = governor
        self._market_cache: dict[str, LighterMarketMetadata] = {}

    def _get_json(
        self,
        path: str,
        params: Mapping[str, str] | None = None,
        *,
        bucket: RequestBucket,
    ) -> Mapping[str, object]:
        url = f"{self._base_url}/{path.lstrip('/')}"
        headers = {
            "Accept": "application/json",
            "User-Agent": LIGHTER_USER_AGENT,
        }
        query = dict(params) if params is not None else {}

        def _once() -> Mapping[str, object]:
            if self._governor is not None:
                self._governor.charge(bucket)
            response = send_without_url_secrets(
                lambda: self._session.get(
                    url,
                    params=query,
                    headers=headers,
                    timeout=self._timeout_seconds,
                    allow_redirects=False,
                )
            )
            if _HTTP_REDIRECT_MIN <= response.status_code < _HTTP_REDIRECT_MAX:
                raise VenueHTTPError(
                    f"{LIGHTER_PROVIDER_NAME} {path} refused redirect HTTP "
                    f"{response.status_code}: {redact_vendor_text(response.text)[:200]}",
                    http_status=response.status_code,
                )
            require_http_success(LIGHTER_PROVIDER_NAME, response)
            try:
                payload = response.json()
            except ValueError as exc:
                raise VendorPayloadShapeError(
                    f"lighter {path} returned non-JSON body: "
                    f"{redact_vendor_text(response.text)[:200]}"
                ) from exc
            require_json_object(LIGHTER_PROVIDER_NAME, payload)
            assert isinstance(payload, Mapping)
            code = payload.get("code")
            if code is not None and code != 200:
                raise VendorPayloadShapeError(
                    f"lighter {path} returned non-200 API code {code!r}: "
                    f"{redact_vendor_text(response.text)[:200]}"
                )
            return payload

        return retry_transient(
            _once,
            policy=LIGHTER_RETRY_POLICY,
            transient_errors=_TRANSIENT_ERRORS,
            on_exhausted=lambda attempts, error: TransientVenueError(
                f"lighter {path} failed after {attempts} attempts: "
                f"{redact_vendor_text(str(error))[:200]}"
            ),
            hooks=RetryHooks(sleep=self._sleep),
        )

    def _refresh_market_cache(self) -> None:
        payload = self._get_json("orderBooks", bucket=LIGHTER_BUCKET)
        raw_books = payload.get("order_books")
        require_json_array(LIGHTER_PROVIDER_NAME, raw_books)
        assert isinstance(raw_books, list)
        parsed: dict[str, LighterMarketMetadata] = {}
        for item in raw_books:
            if not isinstance(item, Mapping):
                continue
            raw_kind = str(item.get("market_type", "")).strip().lower()
            if raw_kind != LighterMarketType.PERP:
                continue
            raw_sym = item.get("symbol")
            raw_id = item.get("market_id")
            if raw_sym is None or raw_id is None:
                raise VendorPayloadShapeError(
                    "lighter orderBooks perp entry missing required symbol/market_id fields"
                )
            try:
                market_id = int(raw_id)
                price_decimals = int(item.get("supported_price_decimals", 0))
                size_decimals = int(item.get("supported_size_decimals", 0))
            except (TypeError, ValueError) as exc:
                raise VendorPayloadShapeError(
                    f"lighter orderBooks perp entry for {raw_sym!r} has unparseable fields: {exc}"
                ) from exc
            symbol = str(raw_sym).strip().upper()
            if not symbol:
                continue
            parsed[symbol] = LighterMarketMetadata(
                symbol=symbol,
                market_id=market_id,
                market_type=LighterMarketType.PERP,
                status=str(item.get("status", "")).strip().lower(),
                price_decimals=price_decimals,
                size_decimals=size_decimals,
            )
        self._market_cache.update(parsed)

    def get_market_metadata(self, market_symbol: str) -> LighterMarketMetadata:
        """Fetch and cache perpetual market metadata from ``GET /api/v1/orderBooks``."""
        key = market_symbol.strip().upper()
        cached = self._market_cache.get(key)
        if cached is not None:
            return cached
        self._refresh_market_cache()
        meta = self._market_cache.get(key)
        if meta is None:
            raise VendorPayloadShapeError(
                f"lighter orderBooks has no perp market for symbol {market_symbol!r}"
            )
        return meta

    def resolve_market_id(self, market_symbol: str) -> int:
        """Resolve a Lighter symbol (e.g. ``OPENAI``) to its numeric ``market_id``."""
        seeded = lighter_known_market_id(market_symbol)
        if seeded is not None:
            return seeded
        return self.get_market_metadata(market_symbol).market_id

    def _fetch_candle_pairs(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> list[tuple[Bar, float]]:
        interval = LIGHTER_INTERVALS.get(frequency)
        if interval is None:
            raise ValueError(
                f"Unsupported Lighter bar frequency {frequency!r}; "
                f"supported: {sorted(LIGHTER_INTERVALS)}"
            )
        market_symbol = parse_lighter_symbol(instrument_id)
        start_utc = normalize_datetime(start)
        end_utc = normalize_datetime(end)
        if start_utc >= end_utc:
            return []

        market_id = self.resolve_market_id(market_symbol)
        bar_delta = LIGHTER_INTERVAL_DELTAS[frequency]
        by_open_ms: dict[int, object] = {}
        unkeyed: list[object] = []

        for chunk_start, chunk_end in _candle_spans(start_utc, end_utc, bar_delta):
            params = {
                "market_id": str(market_id),
                "resolution": interval,
                "start_timestamp": str(int(chunk_start.timestamp())),
                "end_timestamp": str(int(chunk_end.timestamp())),
                "count_back": str(LIGHTER_CANDLE_PAGE_LIMIT),
            }
            payload = self._get_json("candles", params, bucket=LIGHTER_BUCKET)
            raw_candles = payload.get("c")
            require_json_array(LIGHTER_PROVIDER_NAME, raw_candles)
            assert isinstance(raw_candles, list)
            for row in raw_candles:
                if isinstance(row, Mapping) and "t" in row:
                    try:
                        by_open_ms[int(row["t"])] = row
                    except (TypeError, ValueError):
                        unkeyed.append(row)
                else:
                    unkeyed.append(row)

        rows: list[object] = [by_open_ms[key] for key in sorted(by_open_ms)] + unkeyed
        if not rows:
            return []
        tally = BarRowTally(LIGHTER_PROVIDER_NAME, instrument_id, frequency)
        pairs: list[tuple[Bar, float]] = []
        for row in rows:
            parsed = tally.build(row, lambda item: _parse_lighter_candle(instrument_id, item))
            if parsed is not None:
                pairs.append(parsed)
        tally.finish([bar for bar, _ in pairs])
        return sorted(
            (
                (bar, quote_vol)
                for bar, quote_vol in pairs
                if start_utc <= normalize_datetime(bar.timestamp) < end_utc
            ),
            key=lambda pair: pair[0].timestamp,
        )

    def get_historical_bars(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> list[Bar]:
        """Fetch historical OHLCV bars over ``[start, end)`` in base-asset volume units."""
        pairs = self._fetch_candle_pairs(instrument_id, start, end, frequency)
        return filter_sort_bars([bar for bar, _ in pairs], start, end)

    def get_historical_candle_records(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> list[ColdBarRecord]:
        """Fetch bars projected to :class:`ColdBarRecord` preserving Lighter's quote volume."""
        pairs = self._fetch_candle_pairs(instrument_id, start, end, frequency)
        return [ColdBarRecord.from_bar(bar, quote_volume=quote_vol) for bar, quote_vol in pairs]

    def get_funding_history(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
    ) -> list[FundingRate]:
        """Fetch hourly perp funding settlements over ``[start, end]``, ascending."""
        market_symbol = parse_lighter_symbol(instrument_id)
        start_utc = normalize_datetime(start)
        end_utc = normalize_datetime(end)
        if start_utc > end_utc:
            return []

        market_id = self.resolve_market_id(market_symbol)
        start_s = int(start_utc.timestamp())
        end_s = int(end_utc.timestamp())
        by_ts_sec: dict[int, FundingRate] = {}

        for chunk_start, chunk_end in _funding_spans(start_utc, end_utc):
            params = {
                "market_id": str(market_id),
                "resolution": "1h",
                "start_timestamp": str(int(chunk_start.timestamp())),
                "end_timestamp": str(int(chunk_end.timestamp())),
                "count_back": str(LIGHTER_FUNDING_PAGE_LIMIT),
            }
            payload = self._get_json("fundings", params, bucket=LIGHTER_FUNDING_BUCKET)
            raw_rows = payload.get("fundings")
            require_json_array(LIGHTER_PROVIDER_NAME, raw_rows)
            assert isinstance(raw_rows, list)
            for row in raw_rows:
                ts_sec, record = _funding_from_row(market_symbol, row)
                by_ts_sec[ts_sec] = record

        return [by_ts_sec[ts] for ts in sorted(by_ts_sec) if start_s <= ts <= end_s]
