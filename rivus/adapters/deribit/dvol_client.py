"""Deribit public DVOL (30-day volatility index) historical client.

Calls ``GET https://www.deribit.com/api/v2/public/get_volatility_index_data``
(zero API key) at ``resolution=3600`` (1h bars). Deribit returns up to 1,000
ascending ``[open_timestamp_ms, open, high, low, close]`` candles per page,
walking backwards from ``end_timestamp`` via ``result.continuation`` (the
inclusive ``end_timestamp`` for the next older page, or ``None`` when exhausted).

Every JSON-RPC envelope carries ``usOut`` (Deribit's own completion instant in
microseconds since UTC epoch). Each candle covers ``[open_ms, open_ms + 3_600_000)``
and is stamped strictly at bar CLOSE (``open_ms + 3_600_000``). Any in-progress
bar whose close instant exceeds ``usOut`` is dropped so a mid-bar reading can
never be stamped at a future close timestamp.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Protocol, runtime_checkable

import requests

from rivus.adapters.deribit.constant import DERIBIT_DVOL_RESOLUTION_SECONDS
from rivus.adapters.local.rate_limit_retry_get import (
    JsonGetRequest,
    RateLimitRetryEndpoint,
    RateLimitRetryTransport,
    exponential_rate_limit_policy,
    get_retrying_rate_limit,
)
from rivus.core.market_data.fields.ingestion.vendor_decimal import parse_vendor_decimal

logger = logging.getLogger(__name__)

DERIBIT_DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"

_RESOLUTION_MS = DERIBIT_DVOL_RESOLUTION_SECONDS * 1000
_DEFAULT_MAX_ATTEMPTS = 5
_DEFAULT_BACKOFF_BASE_SECONDS = 1.0
_DEFAULT_MAX_PAGES = 500
_EXPECTED_CANDLE_LEN = 5


class DeribitDvolRateLimitError(RuntimeError):
    """Deribit DVOL endpoint kept returning HTTP 429 after the retry budget was exhausted."""

    def __init__(self, attempts: int) -> None:
        self.attempts = attempts
        super().__init__(
            f"Deribit DVOL request still rate-limited (HTTP 429) after {attempts} attempts; "
            "refusing to proceed. Retry later or lower the request rate."
        )


def _deribit_dvol_body_error(body: Mapping[str, object], subject: str) -> str | None:
    if "error" in body:
        return f"Deribit DVOL JSON-RPC error for {subject}: {body['error']}"
    return None


_DERIBIT_DVOL_RATE_LIMIT_ENDPOINT = RateLimitRetryEndpoint(
    vendor="Deribit DVOL",
    rate_limit_error=DeribitDvolRateLimitError,
    logger=logger,
    backoff_log_event="deribit_dvol_rate_limited_backing_off",
    body_error=_deribit_dvol_body_error,
)


def _require_utc(ts: datetime, label: str) -> None:
    if ts.tzinfo is None or ts.utcoffset() != timedelta(0):
        raise ValueError(f"{label} must be tz-aware UTC, got {ts!r}")


def _require_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer, got {value!r}")
    return value


@dataclass(frozen=True)
class DeribitDvolBar:
    """One sealed Deribit DVOL candle (OHLC in annualized percentage points)."""

    open_time: datetime
    close_time: datetime
    open_pct: Decimal
    high_pct: Decimal
    low_pct: Decimal
    close_pct: Decimal

    def __post_init__(self) -> None:
        _require_utc(self.open_time, "open_time")
        _require_utc(self.close_time, "close_time")
        if self.close_time <= self.open_time:
            raise ValueError(
                f"close_time ({self.close_time.isoformat()}) must be after "
                f"open_time ({self.open_time.isoformat()})"
            )
        for field_name, val in (
            ("open_pct", self.open_pct),
            ("high_pct", self.high_pct),
            ("low_pct", self.low_pct),
            ("close_pct", self.close_pct),
        ):
            if not val.is_finite() or val <= 0:
                raise ValueError(
                    f"Deribit DVOL {field_name} at {self.open_time.isoformat()} must be "
                    f"finite and strictly positive, got {val!r}"
                )


@runtime_checkable
class DeribitDvolClient(Protocol):
    """Fetches sealed hourly Deribit DVOL bars over an inclusive bar-open UTC range."""

    def fetch_bars(self, currency: str, start: datetime, end: datetime) -> list[DeribitDvolBar]:
        """Return sealed hourly DVOL bars for ``currency`` with ``start <= open_time <= end``."""
        ...


class HttpDeribitDvolClient:
    """Real Deribit public DVOL client. Zero API key; ``session`` and ``sleep`` injectable."""

    def __init__(
        self,
        session: requests.Session | None = None,
        *,
        max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
        backoff_base_seconds: float = _DEFAULT_BACKOFF_BASE_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
        max_pages: int = _DEFAULT_MAX_PAGES,
    ) -> None:
        if max_attempts <= 0:
            raise ValueError(f"max_attempts must be positive, got {max_attempts}")
        if max_pages <= 0:
            raise ValueError(f"max_pages must be positive, got {max_pages}")
        self._session = session or requests.Session()
        self._retry_policy = exponential_rate_limit_policy(max_attempts, backoff_base_seconds)
        self._sleep = sleep
        self._max_pages = max_pages

    def fetch_bars(self, currency: str, start: datetime, end: datetime) -> list[DeribitDvolBar]:
        """Paginate backwards via ``result.continuation`` and return sorted sealed bars."""
        _require_utc(start, "start")
        _require_utc(end, "end")
        if end < start:
            raise ValueError(
                f"end ({end.isoformat()}) must not precede start ({start.isoformat()})"
            )

        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        cursor_end_ms = end_ms
        bars_by_open_ms: dict[int, DeribitDvolBar] = {}
        pages = 0

        while cursor_end_ms >= start_ms:
            pages += 1
            if pages > self._max_pages:
                raise RuntimeError(
                    f"Deribit DVOL pagination for {currency} exceeded {self._max_pages} pages"
                )
            payload = self._get_page(currency, start_ms, cursor_end_ms)
            us_out = _parse_us_out(payload, currency)
            data, continuation = _parse_result(payload, currency)

            for raw_row in data:
                bar = _parse_candle(raw_row, currency=currency, us_out_us=us_out)
                if bar is None:
                    continue
                open_ms = int(bar.open_time.timestamp() * 1000)
                if open_ms < start_ms or open_ms > end_ms:
                    continue
                existing = bars_by_open_ms.get(open_ms)
                if existing is not None and existing != bar:
                    raise ValueError(
                        f"Conflicting duplicate Deribit DVOL bar for {currency} at "
                        f"{bar.open_time.isoformat()}: {existing.close_pct} vs {bar.close_pct}"
                    )
                bars_by_open_ms[open_ms] = bar

            if continuation is None:
                break
            if continuation >= cursor_end_ms:
                raise ValueError(
                    f"Deribit DVOL pagination for {currency} did not advance: "
                    f"continuation={continuation} >= cursor_end_ms={cursor_end_ms}"
                )
            cursor_end_ms = continuation

        ordered = [bars_by_open_ms[ms] for ms in sorted(bars_by_open_ms)]
        logger.info(
            "deribit_dvol_bars_fetched",
            extra={
                "currency": currency,
                "pages": pages,
                "bars": len(ordered),
                "start": start.isoformat(),
                "end": end.isoformat(),
            },
        )
        return ordered

    def _get_page(self, currency: str, start_ms: int, end_ms: int) -> Mapping[str, object]:
        response = get_retrying_rate_limit(
            _DERIBIT_DVOL_RATE_LIMIT_ENDPOINT,
            JsonGetRequest(
                url=DERIBIT_DVOL_URL,
                params={
                    "currency": currency,
                    "start_timestamp": str(start_ms),
                    "end_timestamp": str(end_ms),
                    "resolution": str(DERIBIT_DVOL_RESOLUTION_SECONDS),
                },
                subject=f"currency={currency} start={start_ms} end={end_ms}",
            ),
            RateLimitRetryTransport(
                session=self._session,
                policy=self._retry_policy,
                sleep=self._sleep,
                pacing=None,
            ),
        )
        payload = response.json()
        if not isinstance(payload, Mapping):
            raise TypeError(
                f"Deribit DVOL response for {currency} must be a JSON object, "
                f"got {type(payload).__name__}"
            )
        return payload


def _parse_us_out(payload: Mapping[str, object], currency: str) -> int:
    if "usOut" not in payload:
        raise ValueError(f"Deribit DVOL response for {currency} missing required 'usOut'")
    us_out = _require_int(payload["usOut"], f"Deribit DVOL usOut for {currency}")
    if us_out <= 0:
        raise ValueError(f"Deribit DVOL usOut for {currency} must be positive, got {us_out}")
    return us_out


def _parse_result(payload: Mapping[str, object], currency: str) -> tuple[list[object], int | None]:
    result = payload.get("result")
    if not isinstance(result, Mapping):
        raise TypeError(
            f"Deribit DVOL response for {currency} missing mapping 'result', "
            f"got {type(result).__name__}"
        )
    data = result.get("data")
    if not isinstance(data, list):
        raise TypeError(
            f"Deribit DVOL result.data for {currency} must be a list, got {type(data).__name__}"
        )
    raw_continuation = result.get("continuation")
    if raw_continuation is None:
        continuation: int | None = None
    else:
        continuation = _require_int(
            raw_continuation, f"Deribit DVOL result.continuation for {currency}"
        )
    return data, continuation


def _parse_candle(raw_row: object, *, currency: str, us_out_us: int) -> DeribitDvolBar | None:
    if not isinstance(raw_row, list) or len(raw_row) != _EXPECTED_CANDLE_LEN:
        raise ValueError(
            f"Deribit DVOL candle for {currency} must be a 5-element list "
            f"[ts_ms, open, high, low, close], got {raw_row!r}"
        )
    open_ms = _require_int(raw_row[0], f"Deribit DVOL candle timestamp for {currency}")
    if open_ms <= 0:
        raise ValueError(
            f"Deribit DVOL candle timestamp for {currency} must be positive ms, got {open_ms}"
        )
    close_ms = open_ms + _RESOLUTION_MS
    if close_ms * 1000 > us_out_us:
        # In-progress candle not yet sealed as of Deribit's own usOut instant:
        # omit it so a mid-bar reading is never stamped at a future close time.
        return None
    open_time = datetime.fromtimestamp(open_ms / 1000.0, tz=timezone.utc)
    close_time = datetime.fromtimestamp(close_ms / 1000.0, tz=timezone.utc)
    return DeribitDvolBar(
        open_time=open_time,
        close_time=close_time,
        open_pct=parse_vendor_decimal(raw_row[1], field="dvol_open"),
        high_pct=parse_vendor_decimal(raw_row[2], field="dvol_high"),
        low_pct=parse_vendor_decimal(raw_row[3], field="dvol_low"),
        close_pct=parse_vendor_decimal(raw_row[4], field="dvol_close"),
    )
