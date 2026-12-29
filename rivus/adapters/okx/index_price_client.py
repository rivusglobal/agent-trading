"""OKX public 24/7 1h index-price candlestick client for tokenized-equity and commodity SWAPs.

- Instrument discovery: ``GET /api/v5/public/instruments?instType=SWAP`` maps each catalog bare
  symbol (e.g. ``AAPL-OKX``, ``XAU``, ``CL-OKX``, ``H100``) to OKX's authoritative underlying index
  id ``uly`` (e.g. ``AAPL-USDT``, ``XAU-USDT``, ``CL-USDT``, ``H100-USDT``) for live USDT-margined
  equity (``instCategory="3"``) and commodity (``instCategory="4"``) SWAPs. Fetched once per client
  instance and cached thread-safely.
- Recent hours: ``GET /api/v5/market/index-candles?instId=<uly>&bar=1H``.
- Historical depth: ``GET /api/v5/market/history-index-candles?instId=<uly>&bar=1H``.

OKX stamps each index candle with its bar-OPEN instant ``ts`` (ms) and carries ``confirm="1"`` only
once the 1h candle has sealed. Any unclosed candle (``confirm != "1"`` or ``bar_open + 1h > now``)
and any row with missing/invalid/non-positive price is omitted so an unsealed or malformed reading
can never enter the FieldStore. Each returned :class:`OkxIndexCandle` records both ``bar_open`` and
its strict-PIT availability instant ``bar_close = bar_open + 1h``.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Final, Protocol, runtime_checkable

import requests

from rivus.adapters.local.rate_limit_retry_get import (
    JsonGetRequest,
    RateLimitRetryEndpoint,
    RateLimitRetryTransport,
    RequestPacing,
    exponential_rate_limit_policy,
    get_retrying_rate_limit,
)
from rivus.adapters.okx.catalog_seed import OKX_ALIAS_SUFFIX
from rivus.adapters.okx.constant import (
    OKX_HISTORY_INDEX_CANDLES_URL,
    OKX_INDEX_CANDLES_URL,
    OKX_INST_CATEGORY_COMMODITY,
    OKX_INST_CATEGORY_EQUITY,
    OKX_PUBLIC_INSTRUMENTS_URL,
)
from rivus.adapters.okx.derivatives_client import (
    OkxRateLimitError,
    check_okx_public_body_error,
)
from rivus.adapters.okx.volume_units import OKX_INST_TYPE_SWAP
from rivus.core.market_data.catalog.canonical import canonical_field_instrument_id
from rivus.core.market_data.catalog.seed_data import load_us_equity_seed
from rivus.core.market_data.fetch.pacer import RollingWindowRateLimiter
from rivus.core.market_data.fields.ingestion.vendor_decimal import parse_vendor_decimal

logger = logging.getLogger(__name__)

_OKX_BAR_1H: Final[str] = "1H"
_BAR_DURATION: Final[timedelta] = timedelta(hours=1)
_RECENT_ENDPOINT_WINDOW: Final[timedelta] = timedelta(days=7)
_PAGE_LIMIT: Final[int] = 100
_MIN_CANDLE_FIELDS: Final[int] = 6
_CONFIRMED_FLAG: Final[str] = "1"
_SETTLE_USDT: Final[str] = "USDT"
_STATE_LIVE: Final[str] = "live"

# OKX documents 20 req / 2s on history-index-candles; pace conservatively at half that ceiling.
_DEFAULT_MAX_REQUESTS_PER_WINDOW: Final[int] = 10
_DEFAULT_PACING_WINDOW_SECONDS: Final[float] = 2.0
_DEFAULT_MAX_ATTEMPTS: Final[int] = 5
_DEFAULT_BACKOFF_BASE_SECONDS: Final[float] = 1.0
_DEFAULT_MAX_PAGES: Final[int] = 500

_INDEX_INST_CATEGORIES: Final[frozenset[str]] = frozenset(
    {OKX_INST_CATEGORY_EQUITY, OKX_INST_CATEGORY_COMMODITY}
)
_PLAIN_DECIMAL: Final[re.Pattern[str]] = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")


def _require_utc(ts: datetime, label: str) -> None:
    if ts.tzinfo is None or ts.utcoffset() != timedelta(0):
        raise ValueError(f"{label} must be tz-aware UTC, got {ts!r}")


_OKX_INDEX_RATE_LIMIT_ENDPOINT = RateLimitRetryEndpoint(
    vendor="OKX",
    rate_limit_error=OkxRateLimitError,
    logger=logger,
    backoff_log_event="okx_index_price_rate_limited_backing_off",
    body_error=check_okx_public_body_error,
)


@dataclass(frozen=True)
class OkxIndexCandle:
    """One sealed OKX 1h index-price candlestick."""

    bar_open: datetime
    bar_close: datetime
    close: Decimal

    def __post_init__(self) -> None:
        _require_utc(self.bar_open, "bar_open")
        _require_utc(self.bar_close, "bar_close")
        if self.bar_close != self.bar_open + _BAR_DURATION:
            raise ValueError(
                f"bar_close ({self.bar_close.isoformat()}) must equal bar_open + 1h "
                f"({(self.bar_open + _BAR_DURATION).isoformat()})"
            )
        if not self.close.is_finite() or self.close <= 0:
            raise ValueError(
                f"OKX index_price close at {self.bar_open.isoformat()} must be finite and "
                f"strictly positive, got {self.close!r}"
            )


@runtime_checkable
class OkxIndexPriceClient(Protocol):
    """Resolves catalog symbols to OKX SWAP ``uly`` ids and fetches sealed 1h index candles."""

    def resolve_uly(self, instrument_id: str) -> str | None:
        """Return the OKX ``uly`` (e.g. ``AAPL-USDT``, ``XAU-USDT``) for a supported SWAP, or
        ``None`` when ``instrument_id`` is not a live OKX tokenized-equity or commodity SWAP."""
        ...

    def fetch_index_candles(self, uly: str, start: datetime, end: datetime) -> list[OkxIndexCandle]:
        """Return sealed 1h index candles for ``uly`` with ``start <= bar_open <= end``,
        oldest-first."""
        ...


def build_swap_uly_map(
    instrument_rows: Sequence[Mapping[str, object]],
    *,
    us_equity_symbols: frozenset[str] | None = None,
) -> dict[str, str]:
    """Build canonical catalog symbol -> OKX ``uly`` map from ``/public/instruments?instType=SWAP``.

    Covers live USDT-margined SWAPs in OKX's equity (``instCategory="3"``) and commodity
    (``instCategory="4"``) categories. A bare symbol that collides with a US equity ticker maps
    only under its ``<SYM>-OKX`` catalog alias so a US equity symbol is never routed to OKX.
    """
    equity_tickers = (
        us_equity_symbols
        if us_equity_symbols is not None
        else frozenset(entry.symbol for entry in load_us_equity_seed())
    )
    mapping: dict[str, str] = {}
    for row in instrument_rows:
        if (
            row.get("state") != _STATE_LIVE
            or row.get("settleCcy") != _SETTLE_USDT
            or row.get("instCategory") not in _INDEX_INST_CATEGORIES
        ):
            continue
        raw_inst_id = row.get("instId")
        raw_uly = row.get("uly")
        if not isinstance(raw_inst_id, str) or not isinstance(raw_uly, str):
            continue
        inst_id = raw_inst_id.strip()
        uly = raw_uly.strip()
        if not inst_id or not uly:
            continue
        base = inst_id.split("-", 1)[0]
        if not base:
            continue
        mapping[f"{base}{OKX_ALIAS_SUFFIX}"] = uly
        if base not in equity_tickers:
            mapping[base] = uly
    return mapping


def parse_index_candle_row(
    raw_row: object,
    *,
    uly: str,
    now: datetime,
) -> tuple[int, OkxIndexCandle | None]:
    """Parse one OKX index candle ``[ts, o, h, l, c, confirm]``.

    Returns ``(bar_open_ms, candle)`` where ``candle`` is ``None`` when the bar is unclosed
    (``confirm != "1"`` or ``bar_open + 1h > now``) or has an invalid/missing/non-positive close.
    Returns ``(0, None)`` when ``raw_row`` itself is structurally malformed or lacks a valid ms
    timestamp (logged and omitted).
    """
    if (
        not isinstance(raw_row, Sequence)
        or isinstance(raw_row, (str, bytes))
        or len(raw_row) < _MIN_CANDLE_FIELDS
    ):
        logger.warning(
            "okx_index_price_malformed_row_omitted",
            extra={"uly": uly},
        )
        return 0, None

    raw_ts = str(raw_row[0]).strip()
    if not raw_ts.isdigit():
        logger.warning(
            "okx_index_price_invalid_timestamp_omitted",
            extra={"uly": uly},
        )
        return 0, None
    ts_ms = int(raw_ts)
    if ts_ms <= 0:
        logger.warning(
            "okx_index_price_nonpositive_timestamp_omitted",
            extra={"uly": uly},
        )
        return 0, None

    confirm = str(raw_row[5]).strip()
    if confirm != _CONFIRMED_FLAG:
        return ts_ms, None

    bar_open = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    bar_close = bar_open + _BAR_DURATION
    if bar_close > now:
        return ts_ms, None

    raw_close = raw_row[4]
    close_text = "" if raw_close is None else str(raw_close).strip()
    if not close_text or _PLAIN_DECIMAL.fullmatch(close_text) is None:
        logger.warning(
            "okx_index_price_invalid_close_omitted",
            extra={"uly": uly, "bar_open": bar_open.isoformat()},
        )
        return ts_ms, None
    close = parse_vendor_decimal(close_text, field="index_price_close")
    if not close.is_finite() or close <= 0:
        logger.warning(
            "okx_index_price_nonpositive_close_omitted",
            extra={"uly": uly, "bar_open": bar_open.isoformat()},
        )
        return ts_ms, None
    return ts_ms, OkxIndexCandle(bar_open=bar_open, bar_close=bar_close, close=close)


@dataclass(frozen=True)
class OkxIndexClientConfig:
    """Retry, pagination, and pacing parameters for :class:`HttpOkxIndexPriceClient`."""

    max_attempts: int = _DEFAULT_MAX_ATTEMPTS
    backoff_base_seconds: float = _DEFAULT_BACKOFF_BASE_SECONDS
    max_pages: int = _DEFAULT_MAX_PAGES
    max_requests_per_window: int = _DEFAULT_MAX_REQUESTS_PER_WINDOW
    pacing_window_seconds: float = _DEFAULT_PACING_WINDOW_SECONDS
    us_equity_symbols: frozenset[str] | None = None

    def __post_init__(self) -> None:
        if self.max_attempts <= 0:
            raise ValueError(f"max_attempts must be positive, got {self.max_attempts}")
        if self.max_pages <= 0:
            raise ValueError(f"max_pages must be positive, got {self.max_pages}")


@dataclass(frozen=True)
class _CandleWindow:
    uly: str
    start_ms: int
    end_ms: int
    now: datetime


_DEFAULT_CLIENT_CONFIG = OkxIndexClientConfig()


class HttpOkxIndexPriceClient:
    """Zero-spend public OKX 1h index-price REST client. No credentials; ``session`` injectable."""

    def __init__(
        self,
        session: requests.Session | None = None,
        *,
        now: datetime | None = None,
        sleep: Callable[[float], None] = time.sleep,
        config: OkxIndexClientConfig = _DEFAULT_CLIENT_CONFIG,
    ) -> None:
        self._session = session or requests.Session()
        self._retry_policy = exponential_rate_limit_policy(
            config.max_attempts, config.backoff_base_seconds
        )
        self._sleep = sleep
        self._max_pages = config.max_pages
        self._now = now
        self._us_equity_symbols = config.us_equity_symbols
        self._limiter = RollingWindowRateLimiter(
            max_requests=config.max_requests_per_window,
            window_seconds=config.pacing_window_seconds,
        )
        self._pacing = RequestPacing(
            before_request=self._limiter.wait,
            after_response=_noop,
        )
        self._uly_lock = threading.Lock()
        self._uly_by_symbol: dict[str, str] | None = None

    def _current_now(self) -> datetime:
        return self._now if self._now is not None else datetime.now(timezone.utc)

    def resolve_uly(self, instrument_id: str) -> str | None:
        canonical = canonical_field_instrument_id(instrument_id)
        mapping = self._load_uly_map()
        return mapping.get(canonical)

    def _load_uly_map(self) -> dict[str, str]:
        with self._uly_lock:
            if self._uly_by_symbol is not None:
                return self._uly_by_symbol
            payload = self._get_json(
                OKX_PUBLIC_INSTRUMENTS_URL,
                {"instType": OKX_INST_TYPE_SWAP},
                subject="public/instruments?instType=SWAP",
            )
            data = payload.get("data")
            if not isinstance(data, list):
                raise TypeError(
                    f"OKX public/instruments data must be a list, got {type(data).__name__}"
                )
            rows: list[Mapping[str, object]] = [row for row in data if isinstance(row, Mapping)]
            self._uly_by_symbol = build_swap_uly_map(
                rows, us_equity_symbols=self._us_equity_symbols
            )
            logger.info(
                "okx_index_price_uly_map_loaded",
                extra={"mapped_symbols": len(self._uly_by_symbol)},
            )
            return self._uly_by_symbol

    def fetch_index_candles(self, uly: str, start: datetime, end: datetime) -> list[OkxIndexCandle]:
        """Fetch sealed 1h index candles for ``uly`` with ``start <= bar_open <= end``."""
        _require_utc(start, "start")
        _require_utc(end, "end")
        if end < start:
            raise ValueError(
                f"end ({end.isoformat()}) must not precede start ({start.isoformat()})"
            )

        now = self._current_now()
        window = _CandleWindow(
            uly=uly,
            start_ms=int(start.timestamp() * 1000),
            end_ms=int(end.timestamp() * 1000),
            now=now,
        )
        by_open_ms: dict[int, OkxIndexCandle] = {}
        pages = 0

        cursor_ms = window.end_ms + 1
        if end >= now - _RECENT_ENDPOINT_WINDOW:
            recent_rows = self._get_candle_page(OKX_INDEX_CANDLES_URL, uly, cursor_ms)
            pages += 1
            oldest_recent = _collect_rows(recent_rows, window, by_open_ms)
            if oldest_recent is not None:
                if oldest_recent >= cursor_ms:
                    raise RuntimeError(
                        f"OKX index-candles cursor did not advance for uly={uly}: "
                        f"oldest_ms={oldest_recent} >= cursor_ms={cursor_ms}"
                    )
                cursor_ms = oldest_recent

        while cursor_ms > window.start_ms:
            pages += 1
            if pages > self._max_pages:
                raise RuntimeError(
                    f"OKX history-index-candles pagination for uly={uly} exceeded "
                    f"{self._max_pages} pages"
                )
            page_rows = self._get_candle_page(OKX_HISTORY_INDEX_CANDLES_URL, uly, cursor_ms)
            if not page_rows:
                break
            oldest_ms = _collect_rows(page_rows, window, by_open_ms)
            if oldest_ms is None:
                break
            if oldest_ms >= cursor_ms:
                raise RuntimeError(
                    f"OKX history-index-candles cursor did not advance for uly={uly}: "
                    f"oldest_ms={oldest_ms} >= cursor_ms={cursor_ms}"
                )
            cursor_ms = oldest_ms

        ordered = [by_open_ms[ms] for ms in sorted(by_open_ms)]
        logger.info(
            "okx_index_price_candles_fetched",
            extra={
                "uly": uly,
                "pages": pages,
                "candles": len(ordered),
                "start": start.isoformat(),
                "end": end.isoformat(),
            },
        )
        return ordered

    def _get_candle_page(self, url: str, uly: str, after_ms: int) -> list[object]:
        payload = self._get_json(
            url,
            {
                "instId": uly,
                "bar": _OKX_BAR_1H,
                "after": str(after_ms),
                "limit": str(_PAGE_LIMIT),
            },
            subject=f"{url} uly={uly} after={after_ms}",
        )
        data = payload.get("data")
        if data is None:
            return []
        if not isinstance(data, list):
            raise TypeError(
                f"OKX index candles data for uly={uly} must be a list, got {type(data).__name__}"
            )
        return data

    def _get_json(self, url: str, params: dict[str, str], *, subject: str) -> Mapping[str, object]:
        response = get_retrying_rate_limit(
            _OKX_INDEX_RATE_LIMIT_ENDPOINT,
            JsonGetRequest(url=url, params=params, subject=subject),
            RateLimitRetryTransport(
                session=self._session,
                policy=self._retry_policy,
                sleep=self._sleep,
                pacing=self._pacing,
            ),
        )
        payload = response.json()
        if not isinstance(payload, Mapping):
            raise TypeError(
                f"OKX response for {subject} must be a JSON object, got {type(payload).__name__}"
            )
        return payload


def _collect_rows(
    rows: Sequence[object],
    window: _CandleWindow,
    by_open_ms: dict[int, OkxIndexCandle],
) -> int | None:
    oldest_ms: int | None = None
    for raw_row in rows:
        ts_ms, candle = parse_index_candle_row(raw_row, uly=window.uly, now=window.now)
        if ts_ms > 0 and (oldest_ms is None or ts_ms < oldest_ms):
            oldest_ms = ts_ms
        if candle is None or ts_ms < window.start_ms or ts_ms > window.end_ms:
            continue
        existing = by_open_ms.get(ts_ms)
        if existing is not None and existing.close != candle.close:
            raise ValueError(
                f"Conflicting duplicate OKX index_price candle for uly={window.uly} at "
                f"{candle.bar_open.isoformat()}: {existing.close} vs {candle.close}"
            )
        by_open_ms[ts_ms] = candle
    return oldest_ms


def _noop() -> None:
    return None
