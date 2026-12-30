"""Coinbase Advanced Trade Client (WebSocket + REST API)

Reference:
- Coinbase WebSocket: https://docs.cloud.coinbase.com/advanced-trade-api/docs/ws-overview
- Coinbase REST API: https://docs.cloud.coinbase.com/advanced-trade-api/docs/rest-api-overview
"""

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from queue import Empty, Full, Queue
from typing import Dict, Iterator, List, Optional

import requests
import websocket

from rivus.adapters.coinbase.constant import (
    COINBASE_REST_API_URL,
    COINBASE_WEBSOCKET_URL,
)
from rivus.adapters.coinbase.descriptor import COINBASE_INSTRUMENT_PREFIXES
from rivus.adapters.coinbase.instrument_id_parsing import (
    parse_coinbase_instrument_id as parse_instrument_id,
)
from rivus.adapters.coinbase.jwt_auth import coinbase_rest_jwt
from rivus.adapters.coinbase.normalizer import CoinbaseNormalizer
from rivus.adapters.local.http import create_stateless_http_session
from rivus.core.contracts.market_event import MarketEvent
from rivus.core.infra.failures.closed import fail_closed
from rivus.core.infra.failures.types import FailClosedFailure
from rivus.core.market_data.client import Bar, MarketDataClient
from rivus.core.market_data.fetch.errors import TransientVenueError, VenueRateLimitError
from rivus.core.market_data.fetch.pacer import TokenBucketRateLimiter
from rivus.core.market_data.fetch.retry import (
    RETRY_AFTER_HEADER,
    RetryHooks,
    VenueRetryPolicy,
    parse_retry_after_seconds,
    raise_for_venue_status,
    retry_transient,
)
from rivus.core.market_data.http_pool import BoundedClientLeasePool
from rivus.core.market_data.types import ReconnectPolicy

logger = logging.getLogger(__name__)
_DEFAULT_REQUESTS_GET = requests.get
_COINBASE_REST_SESSION_POOL_MAX_SIZE = 4

COINBASE_SPOT_PREFIX = "coinbase_spot"
if COINBASE_INSTRUMENT_PREFIXES != frozenset({COINBASE_SPOT_PREFIX}):
    raise RuntimeError("Coinbase instrument prefix set must stay a single definition")


# Ceiling on a venue-supplied ``Retry-After``, mirroring request_governor's
# per-venue table: Coinbase's hint is honored as a lower bound on the scheduled
# delay, but a broken or hostile header can never stall a fetch past this.
_RETRY_AFTER_CAP_SECONDS = 300.0


def _rest_retry_policy(max_retries: int) -> VenueRetryPolicy:
    """``2**attempt`` backoff for both 429 and 5xx, as a shared :func:`retry_transient` policy."""
    schedule = tuple(float(2**i) for i in range(max_retries - 1))
    return VenueRetryPolicy(
        max_attempts=max_retries,
        rate_limit_backoff_seconds=schedule,
        transient_backoff_seconds=schedule,
        retry_after_cap_seconds=_RETRY_AFTER_CAP_SECONDS,
    )


DEFAULT_COINBASE_RECONNECT = ReconnectPolicy(delay_seconds=5.0, max_reconnects=10)


class CoinbaseClient(MarketDataClient):
    """Coinbase Advanced Trade client: WebSocket L2/market_trades streaming with reconnection, and
    REST OHLCV history.
    """

    WEBSOCKET_URL = COINBASE_WEBSOCKET_URL
    REST_API_URL = COINBASE_REST_API_URL

    # Map frequency strings to Coinbase granularity
    FREQUENCY_MAP = {
        "1m": "ONE_MINUTE",
        "5m": "FIVE_MINUTE",
        "15m": "FIFTEEN_MINUTE",
        "30m": "THIRTY_MINUTE",
        "1h": "ONE_HOUR",
        "2h": "TWO_HOUR",
        "6h": "SIX_HOUR",
        "1d": "ONE_DAY",
    }

    # Granularity to seconds for pagination calculations
    GRANULARITY_SECONDS = {
        "ONE_MINUTE": 60,
        "FIVE_MINUTE": 300,
        "FIFTEEN_MINUTE": 900,
        "THIRTY_MINUTE": 1800,
        "ONE_HOUR": 3600,
        "TWO_HOUR": 7200,
        "SIX_HOUR": 21600,
        "ONE_DAY": 86400,
    }

    # Maximum candles per request (Coinbase limit is 300)
    MAX_CANDLES_PER_REQUEST = 300

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        reconnect: ReconnectPolicy = DEFAULT_COINBASE_RECONNECT,
        rate_limit: float = 10.0,
        base_url: Optional[str] = None,
    ):
        """Initialize the Coinbase client; ``api_key`` / ``api_secret`` of None are read from env.

        ``reconnect`` is both the seconds between reconnect attempts and the maximum attempts.
        ``rate_limit`` is REST requests per second.
        """
        self.api_key = api_key or os.getenv("COINBASE_API_KEY")
        self.api_secret = (
            api_secret or os.getenv("COINBASE_API_SECRET") or os.getenv("COINBASE_SECRET_KEY")
        )
        self.base_url = base_url or os.getenv("COINBASE_URL") or self.REST_API_URL

        if not self.api_key or not self.api_secret:
            logger.warning("Coinbase credentials not provided. Some functionality may be limited.")

        self.reconnect_delay = reconnect.delay_seconds
        self.max_reconnects = reconnect.max_reconnects

        # State
        self._ws: Optional[websocket.WebSocketApp] = None
        self._connected = False
        self._instruments: List[str] = []
        self._event_queue: Queue = Queue(maxsize=10000)
        self._normalizer = CoinbaseNormalizer(on_resync=self._resubscribe_level2)
        self._ws_thread: Optional[threading.Thread] = None
        self._should_reconnect = True
        self._reconnect_count = 0

        # REST API rate limiter
        self._rate_limiter = TokenBucketRateLimiter(rate=rate_limit, burst=int(rate_limit))
        self._rest_session_pool: BoundedClientLeasePool[requests.Session] = BoundedClientLeasePool(
            factory=create_stateless_http_session,
            close=lambda session: session.close(),
            max_size=_COINBASE_REST_SESSION_POOL_MAX_SIZE,
            name="coinbase_rest",
        )

    @property
    def is_connected(self) -> bool:
        """Check if WebSocket is connected."""
        return self._connected

    def connect(self, instruments: List[str]) -> None:
        """Connect to Coinbase WebSocket and subscribe to instruments.

        Raises:
            ValueError: If instrument format is invalid
            ConnectionError: If connection fails
        """
        # Parse instrument IDs to Coinbase product IDs
        product_ids = []
        for inst_id in instruments:
            _prefix, product_id = parse_instrument_id(inst_id)
            product_ids.append(product_id)

        self._instruments = instruments
        self._product_ids = product_ids

        logger.info(f"Connecting to Coinbase WebSocket for {product_ids}")

        # Create WebSocket connection
        self._ws = websocket.WebSocketApp(
            self.WEBSOCKET_URL,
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

        # Wait for connection (with timeout)
        timeout = 10.0
        start = time.time()
        while not self._connected:
            if time.time() - start > timeout:
                raise ConnectionError("Connection timeout")
            time.sleep(0.1)

        logger.info("Connected to Coinbase WebSocket")

    def disconnect(self) -> None:
        """Disconnect from WebSocket."""
        logger.info("Disconnecting from Coinbase WebSocket")
        self._should_reconnect = False
        self._connected = False

        if self._ws:
            self._ws.close()

        if self._ws_thread and self._ws_thread.is_alive():
            self._ws_thread.join(timeout=5.0)

        self._rest_session_pool.drain()

        logger.info("Disconnected from Coinbase WebSocket")

    def stream_events(self) -> Iterator[MarketEvent]:
        """Stream market events from WebSocket."""
        if not self._connected:
            raise ConnectionError("Not connected to Coinbase WebSocket")

        while True:
            try:
                # Block until event available (with timeout for checking connection)
                event = self._event_queue.get(timeout=1.0)
                yield event
            except Empty as exc:
                # No event available, check if still connected
                if not self._connected:
                    raise ConnectionError("Connection lost") from exc
                continue

    def get_historical_bars(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> List[Bar]:
        """Fetch historical bars from Coinbase REST API.

        Args:
            instrument_id: Instrument to fetch (e.g., "coinbase_spot:BTC-USD")
            start: Start timestamp (timezone-aware UTC)
            end: End timestamp (timezone-aware UTC)
            frequency: Bar frequency (e.g., "1m", "5m", "1h", "1d")

        Raises:
            ValueError: If parameters are invalid
            ConnectionError: If API call fails
        """
        # Validate instrument format
        _prefix, product_id = parse_instrument_id(instrument_id)

        # Validate frequency
        if frequency not in self.FREQUENCY_MAP:
            raise ValueError(
                f"Invalid frequency: {frequency}. Valid options: {list(self.FREQUENCY_MAP.keys())}"
            )

        granularity = self.FREQUENCY_MAP[frequency]
        granularity_seconds = self.GRANULARITY_SECONDS[granularity]

        # Ensure timestamps are UTC
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)

        # Validate time range
        if start >= end:
            raise ValueError(f"Start time ({start}) must be before end time ({end})")

        # Convert to Unix timestamps
        start_ts = int(start.timestamp())
        end_ts = int(end.timestamp())

        # Calculate time range per request to stay within 300 candle limit
        max_seconds_per_request = self.MAX_CANDLES_PER_REQUEST * granularity_seconds

        all_bars: List[Bar] = []

        # Paginate through the time range
        current_start = start_ts
        while current_start < end_ts:
            current_end = min(current_start + max_seconds_per_request, end_ts)

            # Fetch this chunk
            bars = self._fetch_candles(
                product_id=product_id,
                instrument_id=instrument_id,
                start_ts=current_start,
                end_ts=current_end,
                granularity=granularity,
            )

            all_bars.extend(bars)

            # Move to next chunk
            current_start = current_end

        # Sort by timestamp ascending (Coinbase returns descending)
        all_bars.sort(key=lambda b: b.timestamp)

        logger.info(
            f"Fetched {len(all_bars)} bars for {instrument_id} from {start} to {end} ({frequency})"
        )

        return all_bars

    def _fetch_candles(
        self,
        product_id: str,
        instrument_id: str,
        start_ts: int,
        end_ts: int,
        granularity: str,
    ) -> List[Bar]:
        """Fetch one page of Coinbase candles (``start_ts`` / ``end_ts`` in Unix seconds)."""
        path = f"/api/v3/brokerage/products/{product_id}/candles"
        params = {
            "start": str(start_ts),
            "end": str(end_ts),
            "granularity": granularity,
        }

        # Rate limit
        self._rate_limiter.wait()

        # Make authenticated request
        response = self._rest_request(path, params)

        # Parse response
        data = response.json()

        if "candles" not in data:
            logger.warning(f"No candles in response: {data}")
            return []

        candles = data["candles"]

        # Convert to Bar objects
        bars = []
        for candle in candles:
            try:
                # Coinbase candle format: {start, low, high, open, close, volume}
                bar = Bar(
                    instrument_id=instrument_id,
                    timestamp=datetime.fromtimestamp(int(candle["start"]), tz=timezone.utc),
                    open=float(candle["open"]),
                    high=float(candle["high"]),
                    low=float(candle["low"]),
                    close=float(candle["close"]),
                    volume=float(candle["volume"]),
                )
                bars.append(bar)
            except (KeyError, ValueError) as e:
                logger.warning(f"Failed to parse candle {candle}: {e}")
                continue

        return bars

    def _rest_request(
        self,
        path: str,
        params: Optional[Dict[str, str]] = None,
        timeout: float = 30.0,
        max_retries: int = 3,
    ) -> requests.Response:
        """Make authenticated REST API request.

        Args:
            path: API path (e.g., "/api/v3/brokerage/products/BTC-USD/candles")
            params: Query parameters
            timeout: Request timeout in seconds
            max_retries: Maximum retry attempts

        Raises:
            VenueRateLimitError: Retries exhausted while the venue kept returning
                429. Carries ``retry_after_seconds`` when the venue sent a
                parseable hint. Subclasses TransientVenueError.
            TransientVenueError: Retries exhausted against 5xx, or exhausted on
                transport faults with no HTTP response ever received.
            ConnectionError: A permanent non-2xx (any 4xx other than 401/429) --
                raised on the first response, never retried.
            ValueError: Authentication is not configured (HTTP 401).

        Note that TransientVenueError and VenueRateLimitError are RuntimeError
        subclasses, NOT ConnectionError subclasses: a caller that wants to catch
        exhaustion must not narrow to ConnectionError.
        """
        # Build full path with query parameters
        if params:
            query_string = "&".join([f"{k}={v}" for k, v in params.items()])
            full_path = f"{path}?{query_string}"
        else:
            full_path = path

        # Generate JWT token (use base path only -- Coinbase rejects
        # tokens signed with query parameters in the URI)
        jwt_token = self._generate_jwt(path)

        headers = {
            "Authorization": f"Bearer {jwt_token}",
            "Content-Type": "application/json",
        }

        url = self.base_url + full_path

        def _attempt() -> requests.Response:
            response = self._rest_get(url, headers=headers, timeout=timeout)

            if response.status_code == 200:
                return response

            if response.status_code == 401:
                raise ValueError(
                    f"Authentication failed: {response.text}. "
                    "Check COINBASE_API_KEY and COINBASE_SECRET_KEY."
                )

            # 429 -> VenueRateLimitError carrying the venue's own hint (parsed by
            # the ONE shared parser), 5xx -> TransientVenueError, every other
            # non-200 -> permanent ConnectionError that is never retried.
            raise_for_venue_status(
                f"Coinbase API error {response.status_code}: {response.text}",
                response.status_code,
                retry_after_seconds=parse_retry_after_seconds(
                    response.headers.get(RETRY_AFTER_HEADER)
                ),
            )

        def _log_retry(attempt: int, error: BaseException, delay: float) -> None:
            logger.warning(
                "coinbase_request_retry",
                extra={"attempt": attempt, "delay_seconds": delay, "error": str(error)},
            )

        def _exhausted(attempts: int, last_error: BaseException) -> BaseException:
            # Exhaustion is a TRANSIENT outcome, not a permanent one, and the last
            # fault's own class decides the type: a persistently throttled Coinbase
            # must not surface as permanent. A transport fault keeps its ORIGINAL
            # requests exception -- re-wrapping it in a builtin ``ConnectionError``
            # would strip its retryability, since the builtin is an ``OSError``
            # sibling of ``requests.exceptions.ConnectionError``, not a subclass.
            message = f"Coinbase API request failed after {attempts} attempt(s): {last_error}"
            if isinstance(last_error, VenueRateLimitError):
                return VenueRateLimitError(
                    message, retry_after_seconds=last_error.retry_after_seconds
                )
            if isinstance(last_error, TransientVenueError):
                return TransientVenueError(message)
            return last_error

        return retry_transient(
            _attempt,
            policy=_rest_retry_policy(max_retries),
            transient_errors=(
                TransientVenueError,
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
            ),
            on_exhausted=_exhausted,
            hooks=RetryHooks(on_retry=_log_retry, sleep=time.sleep),
        )

    def _rest_get(self, url: str, *, headers: dict[str, str], timeout: float) -> requests.Response:
        if requests.get is not _DEFAULT_REQUESTS_GET:
            return requests.get(url, headers=headers, timeout=timeout)
        with self._rest_session_pool.borrow() as session:
            return session.get(url, headers=headers, timeout=timeout)

    def _generate_jwt(self, path: str) -> str:
        """Generate JWT token for Coinbase API authentication.

        Raises:
            ValueError: If credentials not configured
        """
        if not self.api_key or not self.api_secret:
            raise ValueError(
                "Coinbase credentials not configured. "
                "Set COINBASE_API_KEY and COINBASE_SECRET_KEY environment variables."
            )

        return coinbase_rest_jwt("GET", path, self.api_key, self.api_secret)

    # WebSocket callbacks

    def _on_open(self, ws):
        """Called when WebSocket connection opens."""
        logger.info("WebSocket connection opened")
        self._connected = True
        self._reconnect_count = 0
        self._normalizer.reset()
        self._normalizer.expect_books(self._product_ids)

        # Subscribe to channels
        self._subscribe()

    def _on_message(self, ws, message: str):
        fail_closed(
            "coinbase.on_message",
            lambda: self._process_message(ws, message),
            otherwise=lambda _f: None,
        )

    def _process_message(self, ws, message: str):
        """Called when message received from WebSocket."""
        try:
            raw_message = json.loads(message)

            # Normalize to MarketEvents (batched messages can carry multiple
            # events — enqueue every one).
            events = self._normalizer.normalize_batch(raw_message)

            self._enqueue(events)

        except json.JSONDecodeError as e:
            logger.exception(f"Failed to decode message: {e}")

    def _enqueue(self, events: List[MarketEvent]) -> None:
        for event in events:
            try:
                self._event_queue.put_nowait(event)
            except Full:
                logger.warning("Event queue full, dropping event")

    def _on_error(self, ws, error):
        """Called on WebSocket error."""
        logger.error(f"WebSocket error: {error}")

    def _on_close(self, ws, close_status_code, close_msg):
        """Called when WebSocket connection closes."""
        logger.warning(f"WebSocket closed: code={close_status_code}, msg={close_msg}")
        # Queued behind this connection's books, so none of them outlives it.
        self._enqueue(self._normalizer.withdraw_books())
        self._connected = False

        # Attempt reconnection if enabled
        if self._should_reconnect and self._reconnect_count < self.max_reconnects:
            self._reconnect_count += 1
            logger.info(f"Reconnecting... (attempt {self._reconnect_count}/{self.max_reconnects})")
            time.sleep(self.reconnect_delay)
            self.connect(self._instruments)

    def _run_websocket(self):
        """Run WebSocket connection (blocks until closed)."""
        ws = self._ws
        if ws is None:
            raise RuntimeError("CoinbaseClient thread started without a socket")

        def mark_down(_failure: FailClosedFailure) -> None:
            self._connected = False

        fail_closed("coinbase.websocket_thread", ws.run_forever, otherwise=mark_down)

    def _subscribe(self):
        """Subscribe to market data channels."""
        # L2 order book. Subscribed as "level2"; its messages arrive as channel "l2_data"
        # (subscribing "l2_data" is answered with an error and no book).
        logger.info(f"Subscribing to L2 data: {self._product_ids}")
        self._send_level2("subscribe", self._product_ids)

        # One message a second on a quiet connection, so a sequence hole is noticed.
        ws = self._ws
        if ws is None:
            raise RuntimeError("CoinbaseClient has no socket to subscribe on")
        ws.send(json.dumps({"type": "subscribe", "channel": "heartbeats"}))

        # Subscribe to market_trades (carries per-trade size, price, side, time, and trade_id).
        trades_message = {
            "type": "subscribe",
            "product_ids": self._product_ids,
            "channel": "market_trades",
        }

        logger.info(f"Subscribing to market_trades: {self._product_ids}")
        ws.send(json.dumps(trades_message))

    def _send_level2(self, message_type: str, product_ids: List[str]) -> None:
        if self._ws is None:
            raise RuntimeError("CoinbaseClient has no socket to subscribe on")
        message = {"type": message_type, "product_ids": product_ids, "channel": "level2"}
        self._ws.send(json.dumps(message))

    def _resubscribe_level2(self, product_ids: List[str]) -> None:
        """Ask for new snapshots; the normalizer asks again while one is still missing."""
        try:
            self._send_level2("unsubscribe", product_ids)
            self._send_level2("subscribe", product_ids)
        except (websocket.WebSocketException, OSError) as exc:
            # Raising here would lose the message batch being normalized.
            logger.warning(
                "coinbase_resubscribe_send_failed",
                extra={"products": product_ids, "error": str(exc)},
            )
