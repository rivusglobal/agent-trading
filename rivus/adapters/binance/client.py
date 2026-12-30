"""Binance market data client (WebSocket and REST).

REST klines are index-based arrays with uppercase symbols; WebSocket symbols are
lowercase and the stream disconnects every 24 hours. REST budget: 1200 weight/min.
Live streaming is spot-only; historical REST also covers USD-M futures.
"""

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from queue import Empty, Full, Queue
from typing import Dict, Iterator, List, Optional
from urllib.parse import urlparse

import requests
import websocket

from rivus.adapters.binance.constant import (
    BINANCE_FUTURES_REST_BASE_URL,
    BINANCE_REST_BASE_URL,
    BINANCE_WEBSOCKET_URL,
)
from rivus.adapters.binance.descriptor import BINANCE_SPOT_PREFIX, BINANCE_USD_M_FUTURES_PREFIXES
from rivus.adapters.binance.instrument_id_parsing import (
    parse_binance_instrument_id as parse_instrument_id,
)
from rivus.adapters.binance.normalizer import BinanceNormalizer
from rivus.adapters.local.http import create_stateless_http_session
from rivus.core.contracts.market_event import MarketEvent
from rivus.core.infra.failures.closed import fail_closed
from rivus.core.infra.failures.types import FailClosedFailure
from rivus.core.market_data.client import Bar, MarketDataClient
from rivus.core.market_data.fetch.pacer import TokenBucketRateLimiter
from rivus.core.market_data.fetch.retry import (
    RETRY_AFTER_HEADER,
    parse_retry_after_seconds,
    raise_for_venue_status,
)
from rivus.core.market_data.http_pool import BoundedClientLeasePool

logger = logging.getLogger(__name__)
_DEFAULT_REQUESTS_GET = requests.get
_BINANCE_REST_SESSION_POOL_MAX_SIZE = 4


@dataclass(frozen=True)
class BinanceConnectionConfig:
    """Reconnect, REST weight budget and stream-channel settings for ``BinanceClient``.

    ``reconnect_delay`` is in seconds.
    """

    reconnect_delay: float = 5.0
    max_reconnects: int = 10
    weight_per_minute: float = 1200.0
    channels: tuple[str, ...] = ("trade", "depth5@100ms", "kline_1m")


DEFAULT_BINANCE_CONNECTION = BinanceConnectionConfig()


class BinanceClient(MarketDataClient):
    """Binance market data client with WebSocket and REST API support."""

    # The combined stream: it names each payload's stream, which a partial-depth book needs
    # because the payload itself carries no symbol.
    DEFAULT_WEBSOCKET_URL = BINANCE_WEBSOCKET_URL
    DEFAULT_REST_BASE_URL = BINANCE_REST_BASE_URL
    DEFAULT_FUTURES_REST_BASE_URL = BINANCE_FUTURES_REST_BASE_URL
    DEFAULT_CHANNELS = list(BinanceConnectionConfig.channels)
    SPOT_PREFIX = BINANCE_SPOT_PREFIX
    USD_M_FUTURES_PREFIXES = BINANCE_USD_M_FUTURES_PREFIXES

    # Map frequency strings to Binance kline interval values.
    # Binance supports 15 intervals.
    # Reference:
    # https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints
    FREQUENCY_MAP: Dict[str, str] = {
        "1m": "1m",
        "3m": "3m",
        "5m": "5m",
        "15m": "15m",
        "30m": "30m",
        "1h": "1h",
        "2h": "2h",
        "4h": "4h",
        "6h": "6h",
        "8h": "8h",
        "12h": "12h",
        "1d": "1d",
        "3d": "3d",
        "1w": "1w",
        "1M": "1M",
    }

    # Frequency to seconds for pagination calculations.
    # Month value is approximate (30-day).
    FREQUENCY_SECONDS: Dict[str, int] = {
        "1m": 60,
        "3m": 180,
        "5m": 300,
        "15m": 900,
        "30m": 1800,
        "1h": 3600,
        "2h": 7200,
        "4h": 14400,
        "6h": 21600,
        "8h": 28800,
        "12h": 43200,
        "1d": 86400,
        "3d": 259200,
        "1w": 604800,
        "1M": 2592000,
    }

    # Use 1000 for both spot and USD-M futures. Futures supports up to 1500,
    # but 1000 keeps request weight conservative and pagination uniform.
    MAX_CANDLES_PER_REQUEST = 1000
    SPOT_KLINES_REQUEST_WEIGHT = 2
    FUTURES_KLINES_REQUEST_WEIGHT = 5

    def __init__(
        self,
        websocket_url: Optional[str] = None,
        rest_base_url: Optional[str] = None,
        futures_rest_base_url: Optional[str] = None,
        connection: BinanceConnectionConfig = DEFAULT_BINANCE_CONNECTION,
    ):
        """Initialize Binance client."""
        self._websocket_url = websocket_url or self.DEFAULT_WEBSOCKET_URL
        self._rest_base_url = rest_base_url or self.DEFAULT_REST_BASE_URL
        self._futures_rest_base_url = futures_rest_base_url or self.DEFAULT_FUTURES_REST_BASE_URL
        self._reconnect_delay = connection.reconnect_delay
        self._max_reconnects = connection.max_reconnects
        self._channels = list(connection.channels)

        # Connection state
        self._ws: Optional[websocket.WebSocketApp] = None
        self._connected = False
        self._instruments: List[str] = []
        self._symbols: List[str] = []  # Uppercase symbols (e.g., "BTCUSDT")
        self._event_queue: Queue = Queue(maxsize=10000)
        self._normalizer = BinanceNormalizer()
        self._ws_thread: Optional[threading.Thread] = None
        self._should_reconnect = True
        self._reconnect_count = 0

        # REST API weight-based rate limiter
        # Binance denominates its budget in request WEIGHT per minute rather than
        # requests per second, but that is a unit, not a third primitive: it is the
        # same bucket with rate = weight/second and each call costing its endpoint's
        # weight in tokens. Rate and burst are computed exactly as the deleted
        # weight-specific class did, so pacing is unchanged.
        self._rate_limiter = TokenBucketRateLimiter(
            rate=connection.weight_per_minute / 60.0,
            burst=int(connection.weight_per_minute / 60.0),
        )
        self._rest_session_pool: BoundedClientLeasePool[requests.Session] = BoundedClientLeasePool(
            factory=create_stateless_http_session,
            close=lambda session: session.close(),
            max_size=_BINANCE_REST_SESSION_POOL_MAX_SIZE,
            name="binance_rest",
        )

    @property
    def is_connected(self) -> bool:
        """Check if WebSocket is connected."""
        return self._connected

    def connect(self, instruments: List[str], **kwargs) -> None:
        """Connect to Binance WebSocket and subscribe to instruments.

        Raises:
            ValueError: If instrument format is invalid or not spot
            ConnectionError: If connection fails or times out
        """
        # Parse and validate instrument IDs
        symbols = []
        for inst_id in instruments:
            prefix, symbol = self._parse_instrument_id(inst_id)
            if prefix != self.SPOT_PREFIX:
                raise ValueError(
                    f"Binance WebSocket streaming only supports spot instruments: {inst_id}. "
                    "Use 'binance_spot:SYMBOL' (e.g., 'binance_spot:BTCUSDT')."
                )
            symbols.append(symbol)

        self._instruments = instruments
        self._symbols = symbols

        logger.info(f"Connecting to Binance WebSocket for {symbols}")

        # Create WebSocket connection
        self._ws = websocket.WebSocketApp(
            self._websocket_url,
            on_open=self._on_open,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )

        # Start WebSocket in background thread
        self._ws_thread = threading.Thread(
            target=self._run_websocket,
            daemon=True,
        )
        self._ws_thread.start()

        # Wait for connection with timeout
        timeout = 10.0
        start = time.time()
        while not self._connected:
            if time.time() - start > timeout:
                raise ConnectionError(
                    f"Binance WebSocket connection timeout after {timeout} seconds"
                )
            time.sleep(0.1)

        logger.info("Connected to Binance WebSocket")

    def disconnect(self) -> None:
        """
        Close WebSocket connection and stop background threads.

        After disconnect, the client instance should not be reused.
        """
        logger.info("Disconnecting from Binance WebSocket")
        self._should_reconnect = False
        self._connected = False

        if self._ws:
            self._ws.close()

        if self._ws_thread and self._ws_thread.is_alive():
            self._ws_thread.join(timeout=5.0)

        self._rest_session_pool.drain()

        logger.info("Disconnected from Binance WebSocket")

    def stream_events(self) -> Iterator[MarketEvent]:
        """Stream market events from WebSocket.

        Raises:
            ConnectionError: If not connected or connection is lost
        """
        if not self._connected:
            raise ConnectionError("Not connected to Binance WebSocket")

        while True:
            try:
                event = self._event_queue.get(timeout=1.0)
                yield event
            except Empty as exc:
                if not self._connected:
                    raise ConnectionError("Binance WebSocket connection lost") from exc
                continue

    def get_historical_bars(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> List[Bar]:
        """Fetch historical OHLCV bars from Binance REST API.

        Raises:
            ValueError: If parameters are invalid
            ConnectionError: If API call fails
        ``start`` is inclusive, ``end`` exclusive.
        """
        # Reject an unparseable instrument id before any request is made.
        self._parse_instrument_id(instrument_id)

        # Validate frequency
        if frequency not in self.FREQUENCY_MAP:
            raise ValueError(
                f"Invalid frequency: {frequency}. Valid options: {list(self.FREQUENCY_MAP.keys())}"
            )

        # Ensure timestamps are UTC
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)

        # Validate time range
        if start >= end:
            raise ValueError(f"Start time ({start}) must be before end time ({end})")

        binance_interval = self.FREQUENCY_MAP[frequency]
        freq_seconds = self.FREQUENCY_SECONDS[frequency]

        # Convert to millisecond timestamps
        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)

        # Calculate time range per request to stay within 1000-candle limit
        max_ms_per_request = self.MAX_CANDLES_PER_REQUEST * freq_seconds * 1000

        all_bars: List[Bar] = []

        # Paginate forward through the time range using startTime/endTime
        current_start_ms = start_ms
        while current_start_ms < end_ms:
            current_end_ms = min(current_start_ms + max_ms_per_request, end_ms)

            bars = self._fetch_candles(
                instrument_id=instrument_id,
                interval=binance_interval,
                start_ms=current_start_ms,
                end_ms=current_end_ms,
                limit=self.MAX_CANDLES_PER_REQUEST,
            )

            # Binance candles are keyed by open time and passed through
            # unchanged (TIMESTAMP_CONVENTION = "interval_start"). The fetch
            # window is half-open on the bar's END/actionable instant.
            for bar in bars:
                bar_end_ms = int(
                    (bar.timestamp + timedelta(seconds=freq_seconds)).timestamp() * 1000
                )
                if start_ms <= bar_end_ms < end_ms:
                    all_bars.append(bar)

            current_start_ms = current_end_ms

        # Sort by timestamp ascending
        all_bars.sort(key=lambda b: b.timestamp)

        logger.info(
            f"Fetched {len(all_bars)} bars for {instrument_id} from {start} to {end} ({frequency})"
        )

        return all_bars

    def _fetch_candles(
        self,
        instrument_id: str,
        interval: str,
        start_ms: int,
        end_ms: int,
        limit: int,
    ) -> List[Bar]:
        """Fetch one page of candles; the ``instrument_id`` prefix selects the REST surface."""
        prefix, symbol = self._parse_instrument_id(instrument_id)
        if prefix == self.SPOT_PREFIX:
            url = f"{self._rest_base_url}/api/v3/klines"
            request_weight = self.SPOT_KLINES_REQUEST_WEIGHT
        elif prefix in self.USD_M_FUTURES_PREFIXES:
            url = f"{self._futures_rest_base_url}/fapi/v1/klines"
            request_weight = self.FUTURES_KLINES_REQUEST_WEIGHT
        else:
            raise ValueError(
                f"Unsupported Binance instrument prefix {prefix!r} for historical klines"
            )
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": str(start_ms),
            "endTime": str(end_ms),
            "limit": str(limit),
        }

        self._rate_limiter.wait(tokens=request_weight)

        response = self._rest_get(url, params=params, timeout=30.0)

        if response.status_code != 200:
            # Classify through the shared mapping rather than raising a bare builtin
            # ``ConnectionError``: the builtin is an ``OSError`` SIBLING of
            # ``requests.exceptions.ConnectionError``, not a subclass, so
            # ``bar_provider._TRANSIENT_BACKFILL_ERRORS`` never caught it — a Binance
            # 429 aborted a prepare-stage job on the first throttle with zero retries
            # while an identical OKX 429 got five attempts over ~220s.
            raise_for_venue_status(
                f"Binance API HTTP error {response.status_code}: {response.text}",
                response.status_code,
                retry_after_seconds=parse_retry_after_seconds(
                    response.headers.get(RETRY_AFTER_HEADER)
                ),
            )

        candles = response.json()

        # Binance returns errors as JSON objects with "code" and "msg"
        if isinstance(candles, dict) and "code" in candles:
            raise ConnectionError(
                f"Binance API error code={candles.get('code')}: "
                f"{candles.get('msg', 'unknown error')}"
            )

        if not candles:
            return []

        bars = []
        for candle in candles:
            # Binance kline format (array of arrays):
            # [0]=openTime, [1]=open, [2]=high, [3]=low, [4]=close, [5]=volume
            ts_ms = int(candle[0])
            bar_obj = Bar(
                instrument_id=instrument_id,
                timestamp=datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc),
                open=float(candle[1]),
                high=float(candle[2]),
                low=float(candle[3]),
                close=float(candle[4]),
                volume=float(candle[5]),
            )
            bars.append(bar_obj)

        return bars

    def _rest_get(self, url: str, *, params: dict[str, str], timeout: float) -> requests.Response:
        if requests.get is not _DEFAULT_REQUESTS_GET:
            return requests.get(url, params=params, timeout=timeout)
        with self._rest_session_pool.borrow() as session:
            return session.get(url, params=params, timeout=timeout)

    def _parse_instrument_id(self, instrument_id: str) -> tuple[str, str]:
        return parse_instrument_id(instrument_id)

    def _on_open(self, ws):
        """Called when WebSocket connection opens."""
        logger.info("Binance WebSocket connection opened")
        self._connected = True
        self._reconnect_count = 0

        # Subscribe to channels
        self._subscribe()

    def _on_message(self, ws, message: str):
        fail_closed(
            "binance.on_message",
            lambda: self._process_message(ws, message),
            otherwise=lambda _f: None,
        )

    def _process_message(self, ws, message: str):
        """Called when a message is received from WebSocket."""
        try:
            raw_message = json.loads(message)

            # Normalize to MarketEvents via BinanceNormalizer (single
            # entrypoint returns a list — enqueue every event).
            events = self._normalizer.normalize_batch(raw_message)

            self._enqueue(events)

        except json.JSONDecodeError as e:
            logger.exception(f"Failed to decode Binance message: {e}")

    def _enqueue(self, events: List[MarketEvent]) -> None:
        for event in events:
            try:
                self._event_queue.put_nowait(event)
            except Full:
                logger.warning(f"Event queue full, dropping event for {event.instrument_id}")

    def _on_error(self, ws, error):
        """Called on WebSocket error."""
        logger.error(f"Binance WebSocket error: {error}")

    def _on_close(self, ws, close_status_code, close_msg):
        """Called when WebSocket connection closes."""
        logger.warning(f"Binance WebSocket closed: code={close_status_code}, msg={close_msg}")
        # Queued behind this connection's books, so none of them outlives it.
        self._enqueue(self._normalizer.withdraw_books())
        self._connected = False

        # Attempt reconnection if enabled
        if self._should_reconnect and self._reconnect_count < self._max_reconnects:
            self._reconnect_count += 1
            logger.info(
                f"Binance reconnecting... (attempt {self._reconnect_count}/{self._max_reconnects})"
            )
            time.sleep(self._reconnect_delay)
            self.connect(self._instruments)

    def _run_websocket(self):
        """Run WebSocket connection in background thread (blocks).

        A malformed ``HTTPS_PROXY`` (missing host or port) raises rather than
        silently connecting unproxied — a silent fallback here would bypass the
        egress allowlist entirely with no observable signal.
        """
        proxy_host: str | None = None
        proxy_port: int | None = None
        proxy_type: str | None = None
        proxy_url = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
        if proxy_url:
            parsed = urlparse(proxy_url)
            if not (parsed.hostname and parsed.port):
                raise ValueError(
                    f"HTTPS_PROXY={proxy_url!r} is set but does not parse to a "
                    "host and port — refusing to connect the Binance WebSocket "
                    "unproxied, which would silently bypass the "
                    "egress-allowlist sandbox."
                )
            proxy_host = parsed.hostname
            proxy_port = parsed.port
            proxy_type = "http"
        ws = self._ws
        if ws is None:
            raise RuntimeError("Binance WebSocket thread started without a socket")

        def mark_down(_failure: FailClosedFailure) -> None:
            self._connected = False

        fail_closed(
            "binance.websocket_thread",
            lambda: ws.run_forever(
                ping_interval=0,
                http_proxy_host=proxy_host,
                http_proxy_port=proxy_port,
                proxy_type=proxy_type,
            ),
            otherwise=mark_down,
        )

    def _subscribe(self):
        """Subscribe to configured channels for all instruments."""
        if not self._ws:
            return

        params = []
        for symbol in self._symbols:
            lower_symbol = symbol.lower()
            for channel in self._channels:
                params.append(f"{lower_symbol}@{channel}")

        subscribe_message = {
            "method": "SUBSCRIBE",
            "params": params,
            "id": 1,
        }

        logger.info(f"Subscribing to Binance streams: {params}")
        self._ws.send(json.dumps(subscribe_message))
