"""OKX Market Data Client (WebSocket + REST API)

Reference:
- OKX WebSocket API: https://www.okx.com/docs-v5/en/#websocket-api
- OKX REST API: https://www.okx.com/docs-v5/en/#rest-api-market-data
"""

import json
import logging
import os
import random
import threading
import time
from datetime import datetime, timezone
from decimal import Decimal
from functools import partial
from queue import Empty, Full, Queue
from typing import TYPE_CHECKING, Callable, Dict, Final, Iterator, List, Optional, Sequence, cast
from urllib.parse import urlparse

import requests
import websocket

from rivus.adapters.local.http import create_stateless_http_session
from rivus.adapters.okx.constant import (
    OKX_CODE_RATE_LIMIT,
    OKX_CODE_SUCCESS,
    OKX_HISTORY_PAGE_RETRY_POLICY,
    OKX_REST_BASE_URL,
    OKX_SUBSCRIBE_ARGS_PER_MESSAGE,
    OKX_TRANSIENT_BODY_ERROR_CODES,
    OKX_WEBSOCKET_URL,
)
from rivus.adapters.okx.errors import OkxErrorEventError
from rivus.adapters.okx.instrument_id_parsing import parse_okx_instrument_id as parse_instrument_id
from rivus.adapters.okx.normalizer import OKXNormalizer
from rivus.adapters.okx.types import OkxConnectionSettings
from rivus.adapters.okx.volume_units import (
    INST_TYPE_SPOT,
    INSTRUMENT_PREFIX_MAP,
    OKX_CONTRACT_SIZE_BY_SYMBOL,
    OkxVolumeUnitError,
    okx_candle_base_volume,
    okx_candle_base_volume_or_none,
    okx_candle_quote_volume,
    okx_swap_contract_size_from_instrument,
    okx_trade_base_size,
)
from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.contracts.types import DataSyncState
from rivus.core.infra.failures.closed import fail_closed
from rivus.core.infra.failures.types import FailClosedFailure
from rivus.core.market_data.bars.bar_builder import (
    FREQUENCY_DELTAS,
    Frequency,
    bar_interval,
    bucket_start_for_timestamp,
)
from rivus.core.market_data.bars.instrument_integrity import BarInstrumentMismatchError
from rivus.core.market_data.client import Bar, MarketDataClient
from rivus.core.market_data.fetch.errors import (
    TransientVenueError,
    VenueRateLimitError,
    is_rate_limit_fault,
)
from rivus.core.market_data.fetch.pacer import RollingWindowRateLimiter, TokenBucketRateLimiter
from rivus.core.market_data.fetch.retry import (
    RetryHooks,
    raise_for_venue_status,
    retry_transient,
)
from rivus.core.market_data.fetch.retry import (
    parse_retry_after_seconds as _parse_retry_after_seconds,
)
from rivus.core.market_data.http_pool import BoundedClientLeasePool
from rivus.core.market_data.ticks.records import TradeTick
from rivus.core.market_data.types import GapRecoveryPolicy
from rivus.core.trading.live.venue_connection import installed_extension


def _raise_okx_http_error(status_code: int, body: str, retry_after_seconds: float | None) -> None:
    """Raise for a non-200 OKX REST response, classifying transient throttling.

    OKX's *in-band* throttle signal — body code ``50011`` inside an HTTP 200 — is
    deliberately NOT routed here; it has no HTTP status to classify and stays in
    :func:`_raise_okx_body_error`.
    """
    raise_for_venue_status(
        f"OKX API HTTP error {status_code}: {body}",
        status_code,
        retry_after_seconds=retry_after_seconds,
    )


def _page_retries_exhausted(attempts: int, last_error: BaseException) -> BaseException:
    """The same fault class as the last page error, so the caller's own schedule still applies."""
    if is_rate_limit_fault(last_error):
        return VenueRateLimitError(
            f"{last_error} (page still throttled after {attempts} attempts)",
            retry_after_seconds=last_error.retry_after_seconds,
            http_status=last_error.http_status,
        )
    error = cast(TransientVenueError, last_error)
    return TransientVenueError(
        f"{error} (page still failing after {attempts} attempts)",
        http_status=error.http_status,
    )


def _raise_okx_body_error(code: str | None, msg: str) -> None:
    """Raise for a non-success OKX JSON body ``code`` (HTTP 200 with an error code).

    - ``"50011"`` (:data:`OKX_CODE_RATE_LIMIT`): in-band throttling -> raises
      :class:`VenueRateLimitError` (``retry_after_seconds=None``).
    - :data:`OKX_TRANSIENT_BODY_ERROR_CODES` (``50001 / 50004 / 50013 / 50026 / 51054``):
      transient server/timeout fault -> raises :class:`TransientVenueError`.
    - Any other non-zero code: permanent error -> raises ``ConnectionError``.
    """
    message = f"OKX API error code={code}: {msg}"
    if code == OKX_CODE_RATE_LIMIT:
        raise VenueRateLimitError(message, retry_after_seconds=None)
    if code in OKX_TRANSIENT_BODY_ERROR_CODES:
        raise TransientVenueError(message)
    raise ConnectionError(message)


if TYPE_CHECKING:
    from rivus.core.market_data.ticks.records import TradeTick

logger = logging.getLogger(__name__)


# INST_TYPE_* and INSTRUMENT_PREFIX_MAP are defined once in ``bar_normalizer``
# (alongside the OKX volume-unit rule that reads them) and re-exported here for
# the existing importers of this module.


def _ends_within(start: datetime, frequency: str, window_start_ms: int, window_end_ms: int) -> bool:
    """Whether the bar starting at ``start`` ends in ``[window_start_ms, window_end_ms)``.

    The window applies to the bar's END instant (``bar_interval``), start-inclusive and
    end-exclusive: a bar ending exactly at ``window_start_ms`` is kept, one ending exactly at
    ``window_end_ms`` is dropped (it is actionable only from the next window). A frequency
    outside ``Frequency`` has no bar interval and raises ``ValueError``.
    """
    end_ms = int(bar_interval(start, Frequency(frequency))[1].timestamp() * 1000)
    return window_start_ms <= end_ms < window_end_ms


_FREQUENCY_BY_VALUE: Final[dict[str, Frequency]] = {member.value: member for member in Frequency}


def _require_bar_interval(frequency: str) -> None:
    """Fail before any REST call when ``frequency`` has no ``bar_interval`` (the window filter
    needs it): OKX serves it, but ``Frequency`` does not, so the bar end instant is undefined."""
    if frequency not in {member.value for member in Frequency}:
        raise ValueError(
            f"OKXClient cannot fetch historical bars at frequency {frequency!r}: "
            "no bar interval is defined for it (rivus.core.market_data.bars.bar_builder.Frequency)"
        )


# Reverse map: OKX instType -> our prefix (e.g. "SWAP" -> "okx_perp")
_INST_TYPE_TO_PREFIX = {v: k for k, v in INSTRUMENT_PREFIX_MAP.items()}


DEFAULT_OKX_CONNECTION_SETTINGS = OkxConnectionSettings()
_DEFAULT_REQUESTS_GET = requests.get
_OKX_REST_SESSION_POOL_MAX_SIZE = 4


class OKXClient(MarketDataClient):
    """OKX market data client: WebSocket streaming and REST bar history, with literal "ping"/"pong"
    heartbeats, bounded reconnection and a bounded event queue.

    Reference: https://www.okx.com/docs-v5/en/
    """

    DEFAULT_WEBSOCKET_URL = OKX_WEBSOCKET_URL
    DEFAULT_REST_BASE_URL = OKX_REST_BASE_URL
    # Note: Removed candle1m - OKX WebSocket candles use different format
    # Trades and books are sufficient for paper trading
    DEFAULT_CHANNELS = ["trades", "books5"]

    # Map frequency strings to OKX bar parameter values.
    # OKX supports sub-minute, minute, hour, day, week, and month bars.
    # Reference: https://www.okx.com/docs-v5/en/#rest-api-market-data-get-candlesticks
    FREQUENCY_MAP: Dict[str, str] = {
        "1s": "1s",
        "2s": "2s",
        "5s": "5s",
        "30s": "30s",
        "1m": "1m",
        "3m": "3m",
        "5m": "5m",
        "15m": "15m",
        "30m": "30m",
        "1h": "1H",
        "2h": "2H",
        "4h": "4H",
        "6h": "6H",
        "12h": "12H",
        "1d": "1Dutc",
        "2d": "2Dutc",
        "3d": "3Dutc",
        "1w": "1W",
        "1M": "1M",
        "3M": "3M",
    }

    # Frequency to seconds for REST page sizing ONLY. A bar's end instant never comes from
    # here: it is ``bar_interval`` (``rivus.core.market_data.bars.bar_builder``). Month values
    # are approximate.
    FREQUENCY_SECONDS: Dict[str, int] = {
        "1s": 1,
        "2s": 2,
        "5s": 5,
        "30s": 30,
        "1m": 60,
        "3m": 180,
        "5m": 300,
        "15m": 900,
        "30m": 1800,
        "1h": 3600,
        "2h": 7200,
        "4h": 14400,
        "6h": 21600,
        "12h": 43200,
        "1d": 86400,
        "2d": 172800,
        "3d": 259200,
        "1w": 604800,
        "1M": 2592000,
        "3M": 7776000,
    }

    # OKX caps /api/v5/market/history-candles pages at 100 candles
    MAX_HISTORY_CANDLES_PER_REQUEST: Final[int] = 100

    # OKX documented per-endpoint ceiling for /api/v5/market/history-candles:
    # 20 requests / 2 seconds — stricter than /market/candles (40 req / 2 s).
    # A token bucket cannot enforce this as a hard rolling-window cap while
    # still allowing any burst (see RollingWindowRateLimiter's docstring for
    # the burst-math derivation), so history-candles paces through its own
    # dedicated sliding-window limiter, separate from self._rate_limiter.
    HISTORY_CANDLES_MAX_REQUESTS_PER_WINDOW: Final[int] = 20
    HISTORY_CANDLES_WINDOW_SECONDS: Final[float] = 2.0

    def __init__(
        self,
        settings: OkxConnectionSettings = DEFAULT_OKX_CONNECTION_SETTINGS,
        rate_limit: float = 10.0,
        channels: Optional[List[str]] = None,
        on_reconnect: Optional[Callable[[], None]] = None,
        on_gap: Optional[Callable[[], None]] = None,
    ):
        """Initialize the OKX client. OKX requires a heartbeat ping interval under 30s.

        ``rate_limit`` (REST requests/second) is the authoritative pacer for every paged call. Keep
        10.0: ``/market/history-candles`` allows 20 req / 2 s, stricter than ``/market/candles``,
        and a higher rate drove 429s. ``on_reconnect`` runs in the WebSocket thread, after a
        reconnect only.
        """
        self._websocket_url = settings.websocket_url or self.DEFAULT_WEBSOCKET_URL
        self._rest_base_url = settings.rest_base_url or self.DEFAULT_REST_BASE_URL
        self._base_reconnect_delay = settings.reconnect.delay_seconds
        self._max_reconnects = settings.reconnect.max_reconnects
        self._ping_interval = settings.ping_interval
        self._channels = channels or list(self.DEFAULT_CHANNELS)
        self._on_reconnect: Optional[Callable[[], None] | Callable[[datetime], None]] = on_reconnect
        self._reconnect_callback_accepts_cutoff = False
        self._on_gap = on_gap
        self._on_frame: Optional[Callable[[datetime], None]] = None
        self._on_closed: Optional[Callable[[], None]] = None
        self._fail_closed = True

        # Connection state
        self._ws: Optional[websocket.WebSocketApp] = None
        self._connected = False
        self._disconnect_requested = False
        self._instruments: List[str] = []
        self._inst_ids: List[str] = []
        self._instruments_by_type: Dict[str, List[str]] = {}
        self._subscription_lock = threading.Lock()
        # True once the current socket's own subscribe frames went out; guarded by the lock so an
        # add_subscriptions call either lands in those frames or sends its own, never both.
        self._subscriptions_sent = False
        self._event_queue: Queue = Queue(maxsize=10000)
        self._normalizer = OKXNormalizer()
        self._runtime_contract_sizes: Dict[str, Decimal] = {}
        self._ws_thread: Optional[threading.Thread] = None
        self._ping_thread: Optional[threading.Thread] = None
        self._should_reconnect = True
        self._reconnect_count = 0
        self._first_connection_completed = False  # Track if first WebSocket connect finished

        # REST API rate limiter
        self._rate_limiter = TokenBucketRateLimiter(rate=rate_limit, burst=int(rate_limit))
        # Dedicated sliding-window pacer for /market/history-candles — a token
        # bucket cannot enforce OKX's hard 20-req/2s ceiling on this specific
        # endpoint while still allowing any burst (see class constants above
        # and RollingWindowRateLimiter's docstring).
        # _fetch_history_trades keeps using self._rate_limiter.
        self._history_candles_limiter = RollingWindowRateLimiter(
            max_requests=self.HISTORY_CANDLES_MAX_REQUESTS_PER_WINDOW,
            window_seconds=self.HISTORY_CANDLES_WINDOW_SECONDS,
        )
        self._rest_session_pool: BoundedClientLeasePool[requests.Session] = BoundedClientLeasePool(
            factory=create_stateless_http_session,
            close=lambda session: session.close(),
            max_size=_OKX_REST_SESSION_POOL_MAX_SIZE,
            name="okx_rest",
        )

        # Data synchronization state machine (pause-and-sync strategy)
        self._data_sync_state = DataSyncState.NORMAL
        self._pending_bar_seals: set = set()  # Set of (instrument, frequency) tuples
        self._sync_lock = threading.Lock()
        self._sync_error: Optional[Exception] = None
        self._recovery_gate = threading.Event()
        self._recovery_gate.set()
        self._recovery_cutoff: Optional[datetime] = None
        self._books_since = datetime.min.replace(tzinfo=timezone.utc)
        self._bar_frequencies: List[str] = []  # Frequencies for startup mid-bar check

    @property
    def is_connected(self) -> bool:
        """Check if WebSocket is connected."""
        return self._connected

    @property
    def gap_recovery_policy(self):
        """OKX requires authoritative reconciliation at every configured cadence."""

        return GapRecoveryPolicy()

    def configure_gap_recovery(
        self,
        *,
        on_gap: Callable[[], None],
        on_transport_restored: Callable[[datetime], None],
    ) -> None:
        self._on_gap = on_gap
        self._on_reconnect = on_transport_restored
        self._reconnect_callback_accepts_cutoff = True

    def configure_connection_hooks(
        self,
        *,
        on_frame: Callable[[datetime], None],
        on_closed: Callable[[], None],
        fail_closed: bool,
    ) -> None:
        """Observe the socket: ``on_frame`` gets the local UTC receive time of EVERY frame read
        (the literal "pong" included) before it is parsed, ``on_closed`` runs each time the socket
        closes, requested or not, before any reconnect attempt. Both run in the WebSocket thread.
        A producer's feed health is built on them. ``fail_closed`` defaults to ``True`` on
        ``OKXClient`` so a dead feed ends instead of idling: an ``error`` event from OKX (a
        rejected subscribe is one) makes ``next_event`` raise ``ConnectionError`` chained from
        ``OkxErrorEventError``, and running out of ``max_reconnects`` makes it raise
        ``ConnectionError``. Passing ``fail_closed=False`` opts out so error events are only logged
        and a feed out of reconnect attempts stays quiet. Call before ``connect``."""
        self._on_frame = on_frame
        self._on_closed = on_closed
        self._fail_closed = fail_closed

    def complete_gap_recovery(self, cutoff: datetime) -> None:
        with self._sync_lock:
            self._pending_bar_seals.clear()
            self._sync_error = None
            self._data_sync_state = DataSyncState.NORMAL
            self._recovery_cutoff = cutoff
            self._recovery_gate.set()

    @property
    def data_sync_state(self) -> DataSyncState:
        """Get current data synchronization state."""
        with self._sync_lock:
            return self._data_sync_state

    def is_paused(self) -> bool:
        """Check if signal generation is paused (data sync in progress)."""
        with self._sync_lock:
            return self._data_sync_state != DataSyncState.NORMAL

    def transition_to_syncing(self, instruments: List[str], frequencies: List[str]) -> None:
        """Transition from PAUSED to SYNCING after bars have been fetched via REST."""
        with self._sync_lock:
            if self._data_sync_state == DataSyncState.PAUSED:
                # Initialize pending bar seals: all (instrument, frequency) pairs
                self._pending_bar_seals = {
                    (inst, freq) for inst in instruments for freq in frequencies
                }
                self._data_sync_state = DataSyncState.SYNCING
                logger.info(
                    f"Data sync state: PAUSED → SYNCING "
                    f"(waiting for {len(self._pending_bar_seals)} bars to seal)"
                )

    def mark_bar_sealed(self, instrument: str, frequency: str) -> bool:
        """Mark a bar as sealed during sync. Transitions to CLEAN when all bars seal."""
        with self._sync_lock:
            if self._data_sync_state != DataSyncState.SYNCING:
                return False

            self._pending_bar_seals.discard((instrument, frequency))

            if not self._pending_bar_seals:
                self._data_sync_state = DataSyncState.CLEAN
                logger.info("Data sync state: SYNCING → CLEAN (all bars sealed, ready to resume)")
                return True

            return False

    def resume_normal(self) -> None:
        """Resume normal operation (CLEAN → NORMAL)."""
        with self._sync_lock:
            if self._data_sync_state == DataSyncState.CLEAN:
                self._data_sync_state = DataSyncState.NORMAL
                logger.info("Data sync state: CLEAN → NORMAL (resuming signal generation)")

    def connect(self, instruments: List[str], frequencies: Optional[List[str]] = None) -> None:
        """Connect to OKX WebSocket and subscribe to instruments.

        Raises:
            ValueError: If instrument format is invalid
            ConnectionError: If connection fails or times out
        """
        # Parse and validate instrument IDs, grouping by type
        inst_ids = []
        parsed_pairs: List[tuple[str, str]] = []
        instruments_by_type: Dict[str, List[str]] = {}

        for inst_id in instruments:
            try:
                provider, inst_type, okx_inst_id = parse_instrument_id(inst_id)
            except ValueError as exc:
                # Re-raise with more context
                raise ValueError(
                    f"Invalid instrument format: {inst_id}. "
                    "Must be 'okx_spot:INST-ID', 'okx_perp:INST-ID-SWAP', "
                    "or 'okx_futures:INST-ID-DATE'"
                ) from exc

            inst_ids.append(okx_inst_id)
            parsed_pairs.append((inst_type, okx_inst_id))
            instruments_by_type.setdefault(inst_type, []).append(okx_inst_id)

        resolved_sizes = self._resolve_missing_contract_sizes(parsed_pairs)

        with self._subscription_lock:
            self._instruments = list(instruments)
            self._inst_ids = inst_ids
            self._instruments_by_type = instruments_by_type
            self._bar_frequencies = frequencies or []  # Frequencies for startup mid-bar check

            # Build instId -> prefix map and register with normalizer so events
            # get the correct "okx_perp:", "okx_spot:", etc. prefix.
            inst_prefix_map = {}
            for inst_type, ids in instruments_by_type.items():
                prefix = _INST_TYPE_TO_PREFIX.get(inst_type, "okx_spot")
                for okx_id in ids:
                    inst_prefix_map[okx_id] = prefix
            self._normalizer.update_prefix_map(inst_prefix_map)
            if resolved_sizes:
                self._runtime_contract_sizes.update(resolved_sizes)
                self._normalizer.update_contract_sizes(resolved_sizes)

        self._open_connection()

    def _open_connection(self) -> None:
        """Open the socket for the instruments already recorded in the client's state."""
        self._disconnect_requested = False

        logger.info(
            f"Connecting to OKX WebSocket for {self._inst_ids} "
            f"(types: {list(self._instruments_by_type.keys())})"
        )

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
        timeout = 30.0
        start = time.time()
        while not self._connected:
            if time.time() - start > timeout:
                raise ConnectionError(f"OKX WebSocket connection timeout after {timeout} seconds")
            time.sleep(0.1)

        logger.info("Connected to OKX WebSocket")

    def disconnect(self) -> None:
        """
        Close WebSocket connection and stop background threads.

        After disconnect, the client instance should not be reused.
        """
        logger.info("Disconnecting from OKX WebSocket")
        self._disconnect_requested = True
        self._should_reconnect = False
        self._connected = False
        self._subscriptions_sent = False
        # Wake any stream consumer blocked behind continuity recovery so it can
        # observe the intentional disconnect and terminate.
        self._recovery_gate.set()

        if self._ws:
            self._ws.close()

        if self._ws_thread and self._ws_thread.is_alive():
            self._ws_thread.join(timeout=5.0)

        if self._ping_thread and self._ping_thread.is_alive():
            self._ping_thread.join(timeout=5.0)

        self._rest_session_pool.drain()

        logger.info("Disconnected from OKX WebSocket")

    def stream_events(self) -> Iterator[MarketEvent]:
        """Stream market events from WebSocket.

        Raises:
            ConnectionError: If not connected or connection is lost
        """
        if not self._connected:
            raise ConnectionError("Not connected to OKX WebSocket")

        while True:
            event = self.next_event(1.0)
            if event is not None:
                yield event

    def next_event(self, timeout_seconds: float) -> Optional[MarketEvent]:
        """One event, or ``None`` when none is deliverable within ``timeout_seconds``.

        Raises:
            ConnectionError: reconciliation failed closed, or the connection is lost for good.
        While continuity recovery holds the gate nothing is taken off the queue; a trade at or
        before the recovery cutoff, or a book received before the current socket opened, is dropped.
        """
        self._raise_if_reconciliation_failed()
        if not self._connected and not self._should_reconnect:
            raise ConnectionError("OKX WebSocket connection lost")
        if not self._recovery_gate.wait(timeout_seconds):
            return None
        try:
            event = self._event_queue.get(timeout=timeout_seconds)
        except Empty:
            return None
        with self._sync_lock:
            cutoff = self._recovery_cutoff
        self._raise_if_reconciliation_failed()
        # A book is current as of its subscription, not its venue time: a quiet market's
        # first book after a reconnect predates the cutoff.
        if event.event_type == EventType.BOOK_L2:
            return None if event.arrival_timestamp < self._books_since else event
        if cutoff is not None and event.timestamp <= cutoff:
            return None
        return event

    def _raise_if_reconciliation_failed(self) -> None:
        with self._sync_lock:
            sync_error = self._sync_error
        if sync_error is not None:
            raise ConnectionError("OKX data reconciliation failed closed") from sync_error

    def add_subscriptions(self, instruments: Sequence[str]) -> None:
        """Subscribe more instruments on the live connection, without a reconnect.

        A reconnect per addition would be an outage per addition for the producer's streams.
        The client's own bookkeeping (subscribed ids, type groups, the normalizer's prefix map) is
        updated BEFORE the subscribe frames are sent: OKX may push for a new instrument at once,
        and an id not yet known would fail closed as an identity mismatch. While the socket is
        down nothing is sent; the reconnect subscribes every instrument, the added ones included.
        Raises ``ValueError`` before changing anything for an invalid or already subscribed id.
        """
        parsed = [(inst, *parse_instrument_id(inst)[1:]) for inst in instruments]
        requested = [okx_id for _, _, okx_id in parsed]
        with self._subscription_lock:
            known = set(self._inst_ids)
            repeated = sorted(
                {okx_id for okx_id in requested if okx_id in known or requested.count(okx_id) > 1}
            )
            if repeated:
                raise ValueError(f"already subscribed or repeated OKX instruments: {repeated}")

        resolved_sizes = self._resolve_missing_contract_sizes(
            [(inst_type, okx_id) for _, inst_type, okx_id in parsed]
        )

        with self._subscription_lock:
            known = set(self._inst_ids)
            repeated = sorted(
                {okx_id for okx_id in requested if okx_id in known or requested.count(okx_id) > 1}
            )
            if repeated:
                raise ValueError(f"already subscribed or repeated OKX instruments: {repeated}")
            self._instruments = [*self._instruments, *instruments]
            self._inst_ids = [*self._inst_ids, *requested]
            prefixes: Dict[str, str] = {}
            for _, inst_type, okx_id in parsed:
                self._instruments_by_type.setdefault(inst_type, []).append(okx_id)
                prefixes[okx_id] = _INST_TYPE_TO_PREFIX.get(inst_type, "okx_spot")
            self._normalizer.update_prefix_map(prefixes)
            if resolved_sizes:
                self._runtime_contract_sizes.update(resolved_sizes)
                self._normalizer.update_contract_sizes(resolved_sizes)
            if not (self._subscriptions_sent and self._ws):
                return
            for channel in self._channels:
                for start in range(0, len(requested), OKX_SUBSCRIBE_ARGS_PER_MESSAGE):
                    chunk = requested[start : start + OKX_SUBSCRIBE_ARGS_PER_MESSAGE]
                    args = [{"channel": channel, "instId": inst_id} for inst_id in chunk]
                    try:
                        self._ws.send(json.dumps({"op": "subscribe", "args": args}))
                    except websocket.WebSocketException:
                        logger.warning(
                            "okx_add_subscriptions_send_failed", extra={"count": len(chunk)}
                        )
                        return

    def get_historical_bars(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        use_history_endpoint: bool = True,
    ) -> List[Bar]:
        """:meth:`get_deep_historical_bars`, the one bar download.

        ``use_history_endpoint`` changes nothing: ``/market/candles`` pages overlap and stop at
        about 1440 bars. ``FetchOptions`` still passes it.
        """
        return self.get_deep_historical_bars(
            instrument_id=instrument_id, start=start, end=end, frequency=frequency
        )

    def get_deep_historical_bars(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> List[Bar]:
        """Fetch deep historical bars using OKX history-candles endpoint.

        Raises:
            ValueError: If parameters are invalid
            ConnectionError: If API call fails
        Bars are labelled by interval START, and ``[start, end)`` applies to the bar's END instant
        (system-wide convention), sorted ascending. A venue series that begins after ``start`` (a
        new listing) returns what exists and logs ``okx_history_starts_late``.
        """
        # Validate and parse instrument format
        try:
            provider, inst_type, okx_inst_id = parse_instrument_id(instrument_id)
        except ValueError as exc:
            raise ValueError(
                f"Invalid instrument format: {instrument_id}. "
                "Must be 'okx_spot:INST-ID', 'okx_perp:INST-ID-SWAP', "
                "or 'okx_futures:INST-ID-DATE'"
            ) from exc

        # Validate frequency
        if frequency not in self.FREQUENCY_MAP:
            raise ValueError(
                f"Invalid frequency: {frequency}. Valid options: {list(self.FREQUENCY_MAP.keys())}"
            )
        _require_bar_interval(frequency)

        # Ensure timestamps are UTC
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)

        # Validate time range
        if start >= end:
            raise ValueError(f"Start time ({start}) must be before end time ({end})")

        okx_bar = self.FREQUENCY_MAP[frequency]
        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)

        all_bars: List[Bar] = []

        # Paginate backwards from end.
        # OKX "after" = "return data before this timestamp".
        # Each response contains up to 100 candles, newest first.
        # We set after=end_ms initially, then after=oldest_ts from
        # the response to walk backwards through history.
        current_after_ms = end_ms

        while True:
            bars = retry_transient(
                partial(
                    self._fetch_history_candles,
                    inst_id=okx_inst_id,
                    instrument_id=instrument_id,
                    bar=okx_bar,
                    after_ms=current_after_ms,
                    limit=self.MAX_HISTORY_CANDLES_PER_REQUEST,
                ),
                policy=OKX_HISTORY_PAGE_RETRY_POLICY,
                transient_errors=(TransientVenueError,),
                on_exhausted=_page_retries_exhausted,
                hooks=RetryHooks(sleep=time.sleep),
            )

            if not bars:
                break

            # Find the oldest timestamp in this batch to use for
            # next pagination request
            oldest_bar_ms = min(int(b.timestamp.timestamp() * 1000) for b in bars)

            # The pagination cursor must strictly decrease each request, or a
            # venue response echoing back the same oldest candle spins forever.
            if oldest_bar_ms >= current_after_ms:
                raise RuntimeError(
                    f"OKX pagination cursor did not advance for {instrument_id}: "
                    f"oldest_bar_ms={oldest_bar_ms} >= current_after_ms={current_after_ms} "
                    f"after {len(all_bars)} bars collected"
                )

            logger.info(
                "okx_deep_history_page",
                extra={
                    "instrument_id": instrument_id,
                    "page_bars": len(bars),
                    "total_bars": len(all_bars) + len(bars),
                    "oldest_bar_ms": oldest_bar_ms,
                },
            )

            # Collect bars whose END/actionable instant is within
            # [start_ms, end_ms) (start-aligned timestamps).
            all_bars.extend(
                bar for bar in bars if _ends_within(bar.timestamp, frequency, start_ms, end_ms)
            )

            # A bar opening at ``start`` is not the oldest wanted: the one before it ends there.
            if oldest_bar_ms < start_ms:
                break

            # Set after to oldest timestamp so OKX returns data
            # before that point on the next request
            current_after_ms = oldest_bar_ms

        # Sort ascending by timestamp
        all_bars.sort(key=lambda b: b.timestamp)

        freq_ms = self.FREQUENCY_SECONDS[frequency] * 1000
        if not all_bars or int(all_bars[0].timestamp.timestamp() * 1000) >= start_ms:
            logger.warning(
                "okx_history_starts_late",
                extra={
                    "instrument_id": instrument_id,
                    "frequency": frequency,
                    "start": start_ms,
                    "expected": (end_ms - start_ms) // freq_ms,
                    "received": len(all_bars),
                },
            )

        # OKX timestamps are already start-aligned (TIMESTAMP_CONVENTION =
        # "interval_start") — passed through unchanged.

        logger.info(
            f"Fetched {len(all_bars)} deep history bars for "
            f"{instrument_id} from {start} to {end} ({frequency})"
        )

        return all_bars

    def get_historical_trades(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
    ) -> List["TradeTick"]:
        """Fetch public historical trade prints from OKX (tick-archive backfill).

        Uses the public ``/api/v5/market/history-trades`` endpoint, which OKX
        caps at roughly a 3-month lookback. Fetches the first page by timestamp
        (``type=2``, ``after`` = ms) and pages backwards by tradeId (``type=1``,
        ``after`` = oldest tradeId) until a page reaches ``start`` or the
        exchange returns no data. Returns real exchange prints only — never
        synthesizes. If OKX has no data for the range, returns an empty list; the
        caller decides whether an empty range is a loud failure.

        Raises:
            ValueError: If parameters are invalid.
            ConnectionError: If an API call fails permanently (non-throttle 4xx
                or body error code), or if tradeId paging cannot advance (a page
                with no unseen trade ids) — never a silently truncated list.
            TransientVenueError: If the venue throttles or returns a transient
                fault (HTTP 429/5xx, body code 50011, or OKX transient body
                error codes) — retryable by a bounded-retry layer.
        ``start`` inclusive, ``end`` exclusive; ascending by (timestamp, trade_id).
        """

        try:
            _provider, _inst_type, okx_inst_id = parse_instrument_id(instrument_id)
        except ValueError as exc:
            raise ValueError(
                f"Invalid instrument format: {instrument_id}. "
                "Must be 'okx_spot:INST-ID', 'okx_perp:INST-ID-SWAP', "
                "or 'okx_futures:INST-ID-DATE'"
            ) from exc

        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)
        if start >= end:
            raise ValueError(f"Start time ({start}) must be before end time ({end})")

        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)

        ticks: List[TradeTick] = []
        seen_trade_ids: set[str] = set()
        # The first page is addressed by timestamp (``type=2``, prints strictly
        # before ``end_ms``). Every later page is addressed by tradeId
        # (``type=1``, prints strictly before the oldest id seen): a millisecond
        # cursor cannot cross a ms holding more than one page of prints, a tradeId
        # cursor always can.
        page = self._fetch_history_trades(
            inst_id=okx_inst_id,
            instrument_id=instrument_id,
            after_ms=end_ms,
        )

        while page:
            new_ids = {p.trade_id for p in page} - seen_trade_ids
            if not new_ids and seen_trade_ids:
                raise ConnectionError(
                    f"OKX history-trades paging for {instrument_id} cannot advance: "
                    f"page of {len(page)} prints contained only already-seen trade ids "
                    f"(oldest {page[-1].trade_id})"
                )
            for tick in page:
                tick_ms = int(tick.timestamp.timestamp() * 1000)
                if start_ms <= tick_ms < end_ms and tick.trade_id not in seen_trade_ids:
                    ticks.append(tick)
            seen_trade_ids.update(new_ids)

            if min(int(p.timestamp.timestamp() * 1000) for p in page) < start_ms:
                break

            page = self._fetch_history_trades_before_id(
                inst_id=okx_inst_id,
                instrument_id=instrument_id,
                trade_id=page[-1].trade_id,
            )

        # Within one ms order ids numerically: a longer digit string is a larger id.
        ticks.sort(key=lambda t: (t.timestamp, len(t.trade_id), t.trade_id))
        logger.info(
            "Fetched %d historical trades for %s from %s to %s",
            len(ticks),
            instrument_id,
            start.isoformat(),
            end.isoformat(),
        )
        return ticks

    def _fetch_history_trades(
        self,
        inst_id: str,
        instrument_id: str,
        after_ms: int,
    ) -> List["TradeTick"]:
        """Fetch the first page of historical trades: prints strictly before ``after_ms``."""
        return self._get_history_trades_page(
            instrument_id,
            {"instId": inst_id, "type": "2", "after": str(after_ms), "limit": "100"},
        )

    def _fetch_history_trades_before_id(
        self,
        inst_id: str,
        instrument_id: str,
        trade_id: str,
    ) -> List["TradeTick"]:
        """Fetch the next page of historical trades: prints strictly before ``trade_id``."""
        return self._get_history_trades_page(
            instrument_id,
            {"instId": inst_id, "type": "1", "after": trade_id, "limit": "100"},
        )

    def _rest_get(self, url: str, *, params: dict[str, str], timeout: float) -> requests.Response:
        if requests.get is not _DEFAULT_REQUESTS_GET:
            return requests.get(url, params=params, timeout=timeout)
        with self._rest_session_pool.borrow() as session:
            return session.get(url, params=params, timeout=timeout)

    def _fetch_derivative_contract_size(self, inst_type: str, okx_inst_id: str) -> Decimal:
        """Fetch linear USDT contract size (``ctVal * ctMult``) from OKX public instruments."""
        url = f"{self._rest_base_url}/api/v5/public/instruments"
        self._rate_limiter.wait()
        response = self._rest_get(
            url,
            params={"instType": inst_type, "instId": okx_inst_id},
            timeout=30.0,
        )
        if response.status_code != 200:
            _raise_okx_http_error(
                response.status_code,
                response.text,
                _parse_retry_after_seconds(response.headers.get("Retry-After")),
            )
        data = response.json()
        if not isinstance(data, dict):
            raise OkxVolumeUnitError(
                f"OKX public instruments returned non-object JSON for {okx_inst_id!r}"
            )
        if data.get("code") != OKX_CODE_SUCCESS:
            _raise_okx_body_error(data.get("code"), data.get("msg", "unknown error"))
        rows = data.get("data")
        if not isinstance(rows, list):
            raise OkxVolumeUnitError(
                f"OKX public instruments returned non-list data for {okx_inst_id!r}"
            )
        matching = [
            row for row in rows if isinstance(row, dict) and row.get("instId") == okx_inst_id
        ]
        if not matching:
            raise OkxVolumeUnitError(
                f"OKX public instruments returned no metadata for {okx_inst_id!r} "
                f"(instType={inst_type!r}); cannot determine contract size"
            )
        return okx_swap_contract_size_from_instrument(matching[0])

    def _resolve_missing_contract_sizes(
        self, parsed: Sequence[tuple[str, str]]
    ) -> Dict[str, Decimal]:
        """Resolve runtime ``ctVal * ctMult`` for USDT derivatives absent from the static table."""
        resolved: Dict[str, Decimal] = {}
        for inst_type, okx_inst_id in parsed:
            if inst_type == INST_TYPE_SPOT:
                continue
            coin, _, rest = okx_inst_id.partition("-")
            if rest.split("-", 1)[0] != "USDT" or coin in OKX_CONTRACT_SIZE_BY_SYMBOL:
                continue
            with self._subscription_lock:
                cached = okx_inst_id in self._runtime_contract_sizes
            if cached or okx_inst_id in resolved:
                continue
            resolved[okx_inst_id] = self._fetch_derivative_contract_size(inst_type, okx_inst_id)
        return resolved

    def _get_history_trades_page(
        self,
        instrument_id: str,
        params: dict[str, str],
    ) -> List["TradeTick"]:
        """GET one page of ``/api/v5/market/history-trades``, newest first."""
        _, inst_type, okx_inst_id = parse_instrument_id(instrument_id)
        resolved_sizes = self._resolve_missing_contract_sizes([(inst_type, okx_inst_id)])
        if resolved_sizes:
            with self._subscription_lock:
                self._runtime_contract_sizes.update(resolved_sizes)
                self._normalizer.update_contract_sizes(resolved_sizes)
        with self._subscription_lock:
            contract_size = self._runtime_contract_sizes.get(okx_inst_id)

        url = f"{self._rest_base_url}/api/v5/market/history-trades"

        self._rate_limiter.wait()
        response = self._rest_get(url, params=params, timeout=30.0)
        if response.status_code != 200:
            _raise_okx_http_error(
                response.status_code,
                response.text,
                _parse_retry_after_seconds(response.headers.get("Retry-After")),
            )

        data = response.json()
        if data.get("code") != OKX_CODE_SUCCESS:
            _raise_okx_body_error(data.get("code"), data.get("msg", "unknown error"))

        rows = data.get("data", [])
        ticks: List[TradeTick] = []
        for row in rows:
            trade_id = str(row["tradeId"])
            side = str(row["side"])
            size = okx_trade_base_size(
                instrument_id, Decimal(str(row["sz"])), contract_size=contract_size
            )
            price = Decimal(str(row["px"]))
            ts_ms = int(row["ts"])
            ts = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
            ticks.append(
                TradeTick(
                    instrument_id=instrument_id,
                    timestamp=ts,
                    sequence=ts_ms,
                    price=price,
                    size=size,
                    side=side,
                    trade_id=trade_id,
                )
            )
        return ticks

    def _fetch_history_candles(
        self,
        inst_id: str,
        instrument_id: str,
        bar: str,
        after_ms: int,
        limit: int,
    ) -> List[Bar]:
        """Fetch a single page of candles from OKX history-candles endpoint."""
        url = f"{self._rest_base_url}/api/v5/market/history-candles"
        params = {
            "instId": inst_id,
            "bar": bar,
            "after": str(after_ms),
            "limit": str(limit),
        }

        # Rate limit — dedicated history-candles bucket, not self._rate_limiter.
        self._history_candles_limiter.wait()

        response = self._rest_get(url, params=params, timeout=30.0)

        if response.status_code != 200:
            _raise_okx_http_error(
                response.status_code,
                response.text,
                _parse_retry_after_seconds(response.headers.get("Retry-After")),
            )

        data = response.json()

        # OKX uses code "0" for success
        if data.get("code") != OKX_CODE_SUCCESS:
            _raise_okx_body_error(data.get("code"), data.get("msg", "unknown error"))

        candles = data.get("data", [])
        if not candles:
            return []

        bars = []
        for candle in candles:
            # OKX candle format:
            # positional fields: ts, open, high, low, close, vol, volCcy, volCcyQuote, confirm
            if len(candle) > 8 and str(candle[8]) != "1":
                continue
            ts_ms = int(candle[0])
            bar_obj = Bar(
                instrument_id=instrument_id,
                timestamp=datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc),
                open=float(candle[1]),
                high=float(candle[2]),
                low=float(candle[3]),
                close=float(candle[4]),
                volume=okx_candle_base_volume(instrument_id, candle),
                quote_volume=okx_candle_quote_volume(candle),
                base_volume=okx_candle_base_volume_or_none(instrument_id, candle),
            )
            bars.append(bar_obj)

        return bars

    def _has_gap_recovery_callbacks(self) -> bool:
        return self._on_reconnect is not None or self._on_gap is not None

    def _handle_reconnect_open(self) -> None:
        if self._on_reconnect is not None:
            logger.info("Invoking on_reconnect callback in background thread after reconnect")
            t = threading.Thread(
                target=self._run_reconnect_callback,
                args=(datetime.now(timezone.utc),),
                daemon=True,
                name="okx-reconnect-reconcile",
            )
            t.start()
            return
        if self._on_gap is None:
            with self._sync_lock:
                self._data_sync_state = DataSyncState.NORMAL
                self._recovery_gate.set()
            logger.warning(
                "OKX WebSocket reconnected with no gap-recovery callback attached; "
                "missed events are not backfilled and live delivery will continue"
            )

    def _handle_mid_hour_startup(self) -> None:
        now_utc = datetime.now(timezone.utc)
        unknown_frequencies = [
            freq for freq in self._bar_frequencies if freq not in _FREQUENCY_BY_VALUE
        ]
        if unknown_frequencies:
            logger.warning(
                "Skipping unknown bar frequencies in mid-bar startup check: %s",
                unknown_frequencies,
            )

        bucket_starts = [
            bucket_start_for_timestamp(now_utc, FREQUENCY_DELTAS[_FREQUENCY_BY_VALUE[freq]])
            for freq in self._bar_frequencies
            if freq in _FREQUENCY_BY_VALUE
        ]
        if not bucket_starts:
            return

        earliest_bucket_start = min(bucket_starts)

        logger.info(
            "First connection at %s (earliest bar bucket started at %s for frequencies=%s). "
            "Checking for mid-bar startup...",
            now_utc.isoformat(),
            earliest_bucket_start.isoformat(),
            self._bar_frequencies,
        )

        if all(bucket_start == now_utc for bucket_start in bucket_starts):
            logger.info("Process started at bar boundary, no sync needed")
            return

        if not self._has_gap_recovery_callbacks():
            with self._sync_lock:
                self._data_sync_state = DataSyncState.NORMAL
                self._recovery_gate.set()
            logger.warning(
                "OKX WebSocket started mid-bar at %s with no gap-recovery callback "
                "attached; earlier bars since %s are not backfilled and live delivery will "
                "continue",
                now_utc.isoformat(),
                earliest_bucket_start.isoformat(),
            )
            return

        logger.warning(
            "Process started mid-bar at %s. "
            "Triggering pause-and-sync to fetch complete bars from %s",
            now_utc.isoformat(),
            earliest_bucket_start.isoformat(),
        )

        # Transition to PAUSED to fetch missing bars
        with self._sync_lock:
            self._data_sync_state = DataSyncState.PAUSED
            self._recovery_gate.clear()

        if self._on_gap is not None:
            self._on_gap()

        if self._on_reconnect is not None:
            logger.info("Invoking on_reconnect callback for mid-bar startup recovery")
            t = threading.Thread(
                target=self._run_reconnect_callback,
                args=(now_utc,),
                daemon=True,
                name="okx-startup-sync",
            )
            t.start()

    def _on_open(self, ws):
        """Called when WebSocket connection opens."""
        is_reconnect = self._reconnect_count > 0
        logger.info(
            "OKX WebSocket connection opened (reconnect=%s, attempt=%d)",
            is_reconnect,
            self._reconnect_count,
        )
        self._books_since = datetime.now(timezone.utc)
        self._connected = True

        # Capture first-connection flag before resetting reconnect_count
        needs_mid_hour_check = (
            not self._first_connection_completed and not is_reconnect and self._bar_frequencies
        )
        self._first_connection_completed = True

        # Fire reconnect callback in a daemon thread so _on_open returns
        # immediately and the WS thread can proceed to _subscribe() and
        # heartbeat without blocking on potentially slow REST reconciliation
        # (tens of seconds for 17 instruments).
        if is_reconnect:
            self._handle_reconnect_open()

        self._reconnect_count = 0

        # Subscribe to channels FIRST so incoming bars are captured
        with self._subscription_lock:
            self._subscribe()
            self._subscriptions_sent = True

        # Start heartbeat ping thread
        self._ping_thread = threading.Thread(
            target=self._ping_loop,
            daemon=True,
        )
        self._ping_thread.start()

        # Mid-bar startup check runs AFTER _subscribe() and _reconnect_count reset
        # so the sync thread's REST fetch does not race against missing subscriptions.
        if needs_mid_hour_check:
            self._handle_mid_hour_startup()

    def _run_reconnect_callback(self, cutoff: Optional[datetime] = None) -> None:
        """Run reconciliation in the worker thread and surface failure to the stream."""
        if self._on_reconnect is None:
            return
        cutoff = cutoff or datetime.now(timezone.utc)
        on_reconnect = self._on_reconnect

        def reconcile() -> None:
            if self._reconnect_callback_accepts_cutoff:
                cast(Callable[[datetime], None], on_reconnect)(cutoff)
            else:
                cast(Callable[[], None], on_reconnect)()

        def pause(failure: FailClosedFailure) -> None:
            with self._sync_lock:
                self._sync_error = ConnectionError(
                    f"OKX reconciliation callback raised {failure.error_type}"
                )
                self._data_sync_state = DataSyncState.PAUSED
                self._recovery_gate.set()

        fail_closed("okx.reconciliation_callback", reconcile, otherwise=pause)

    def _on_message(self, ws, message: str):
        fail_closed(
            "okx.on_message", lambda: self._process_message(ws, message), otherwise=lambda _f: None
        )

    def _process_message(self, ws, message: str):
        """
        Called when a message is received from WebSocket.

        OKX sends literal "pong" in response to our "ping" heartbeat.
        This is NOT JSON and must be handled before attempting JSON parse.
        """
        if self._on_frame is not None:
            self._on_frame(datetime.now(timezone.utc))

        # Handle OKX literal "pong" response (not JSON)
        if message == "pong":
            logger.debug("Received OKX pong heartbeat")
            return

        try:
            raw_message = json.loads(message)
            if (
                self._fail_closed
                and isinstance(raw_message, dict)
                and raw_message.get("event") == "error"
            ):
                error = OkxErrorEventError(
                    str(raw_message.get("code", "unknown")), str(raw_message.get("msg", "unknown"))
                )
                with self._sync_lock:
                    self._sync_error = error
                    self._recovery_gate.set()
                logger.error("okx_error_event_failing_closed", extra={"code": error.code})
                return

            # OKX attests the instId a push belongs to via arg.instId (unlike
            # the REST candle endpoints, whose row format carries no instId at
            # all — see okx_client.py:_fetch_history_candles).
            # A push for an instId this client never subscribed to is a real,
            # OKX-attested identity mismatch: fail closed rather than
            # normalizing/enqueuing a bar/event for the wrong instrument.
            self._assert_subscribed_inst_id(raw_message)

            # Normalize to MarketEvents via OKXNormalizer (batched messages
            # can carry multiple items — enqueue every one).
            events = self._normalizer.normalize_batch(raw_message)

            for event in events:
                try:
                    self._event_queue.put_nowait(event)
                except Full:
                    logger.warning(f"Event queue full, dropping event for {event.instrument_id}")

        except json.JSONDecodeError as e:
            logger.exception(f"Failed to decode OKX message: {e}")
        except (BarInstrumentMismatchError, OkxVolumeUnitError) as e:
            with self._sync_lock:
                self._sync_error = e
                self._data_sync_state = DataSyncState.PAUSED
                self._recovery_gate.set()
            logger.exception(f"OKX WS identity or size-unit error, failing closed: {e}")

    def _assert_subscribed_inst_id(self, raw_message: Dict[str, object]) -> None:
        """Raise if ``raw_message['arg']['instId']`` is not a subscribed instrument.

        OKX echoes ``arg.instId`` on every push for a subscribed channel — the
        one place in the OKX fetch layer where the exchange itself attests
        which instrument a message belongs to (the REST candle endpoints carry
        no such field). A stray/unexpected instId here means either an OKX
        protocol defect or a local subscription-bookkeeping bug; either way the
        message must not be silently normalized and enqueued as if it were
        data for an instrument this client asked for.
        """
        arg = raw_message.get("arg")
        if not isinstance(arg, dict):
            return
        inst_id = arg.get("instId")
        if inst_id is None or inst_id in self._inst_ids:
            return
        raise BarInstrumentMismatchError(
            f"OKX WS message carries arg.instId={inst_id!r}, which is not among "
            f"this client's subscribed instruments {sorted(self._inst_ids)!r} — "
            "refusing to normalize/enqueue data OKX attests belongs to an "
            "instrument that was never subscribed."
        )

    def _on_error(self, ws, error):
        """Called on WebSocket error. Transitions to PAUSED state when gap recovery is attached."""
        logger.error(f"OKX WebSocket error: {error}")
        with self._sync_lock:
            # Books still queued from the lost socket are void, however the gate reopens.
            self._books_since = datetime.now(timezone.utc)
            if self._has_gap_recovery_callbacks():
                self._recovery_gate.clear()
                if self._data_sync_state == DataSyncState.NORMAL:
                    self._data_sync_state = DataSyncState.PAUSED
                    logger.info("Data sync state: NORMAL → PAUSED (WebSocket error detected)")
        if self._on_gap is not None:
            self._on_gap()

    def _on_close(self, ws, close_status_code, close_msg):
        """Called when WebSocket connection closes. Transitions to PAUSED state if not requested."""
        if self._on_closed is not None:
            self._on_closed()
        if self._disconnect_requested:
            logger.info(
                "OKX WebSocket closed (disconnect requested): code=%s, msg=%s",
                close_status_code,
                close_msg,
            )
        else:
            logger.warning("OKX WebSocket closed: code=%s, msg=%s", close_status_code, close_msg)
            # Unexpected close: transition to PAUSED state when gap recovery is attached
            with self._sync_lock:
                self._books_since = datetime.now(timezone.utc)
                if self._has_gap_recovery_callbacks():
                    self._recovery_gate.clear()
                    if self._data_sync_state == DataSyncState.NORMAL:
                        self._data_sync_state = DataSyncState.PAUSED
                        logger.info("Data sync state: NORMAL → PAUSED (unexpected WebSocket close)")
            if self._on_gap is not None:
                self._on_gap()

        self._connected = False
        self._subscriptions_sent = False

        # Attempt reconnection if enabled
        if self._should_reconnect and self._reconnect_count < self._max_reconnects:
            self._reconnect_count += 1
            # Exponential backoff: base * 2^min(attempt-1, 6), capped at 300s
            raw_delay = self._base_reconnect_delay * (2 ** min(self._reconnect_count - 1, 6))
            capped_delay = min(raw_delay, 300.0)
            # +/-25% jitter to prevent thundering herd
            jitter = capped_delay * 0.25 * (2 * random.random() - 1)
            delay = max(0.1, capped_delay + jitter)
            logger.info(
                "OKX reconnecting... (attempt %d/%d, delay=%.1fs)",
                self._reconnect_count,
                self._max_reconnects,
                delay,
            )
            time.sleep(delay)
            self._open_connection()
        elif self._should_reconnect and self._fail_closed:
            # Out of attempts: ``next_event`` raises instead of leaving a dead feed that looks idle.
            self._should_reconnect = False
            logger.error("okx_reconnects_exhausted", extra={"max_reconnects": self._max_reconnects})

    def _run_websocket(self):
        """Run WebSocket connection in background thread (blocks).

        A malformed ``HTTPS_PROXY`` (missing host or port) raises rather than
        silently connecting unproxied — a silent fallback here would bypass the
        egress allowlist entirely with no observable signal.
        """
        egress_host = urlparse(self._websocket_url).hostname
        if egress_host is None:
            raise ValueError(
                f"OKX websocket URL {self._websocket_url!r} has no hostname — refusing "
                "to connect a feed whose egress path cannot be determined."
            )
        extension = installed_extension()
        if extension is None:
            logger.info("okx_ws_connecting", extra={"host": egress_host})
        else:
            extension.note_feed_host(egress_host, os.environ)
        proxy_host: str | None = None
        proxy_port: int | None = None
        proxy_type: str | None = None
        proxy_url = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
        if proxy_url:
            parsed = urlparse(proxy_url)
            if not (parsed.hostname and parsed.port):
                raise ValueError(
                    f"HTTPS_PROXY={proxy_url!r} is set but does not parse to a "
                    "host and port — refusing to connect the OKX WebSocket "
                    "unproxied, which would silently bypass the "
                    "egress-allowlist sandbox."
                )
            proxy_host = parsed.hostname
            proxy_port = parsed.port
            proxy_type = "http"
        ws = self._ws
        if ws is None:
            raise RuntimeError("OKX WebSocket thread started without a socket")

        def mark_down(_failure: FailClosedFailure) -> None:
            self._connected = False
            self._subscriptions_sent = False

        fail_closed(
            "okx.websocket_thread",
            lambda: ws.run_forever(
                http_proxy_host=proxy_host, http_proxy_port=proxy_port, proxy_type=proxy_type
            ),
            otherwise=mark_down,
        )

    def _subscribe(self):
        """Subscribe to configured channels for all instruments."""
        if not self._ws:
            return
        if not self._inst_ids:
            # No acknowledgement will come: ping now so the open socket shows a frame at once.
            self._ws.send("ping")
            return

        for channel in self._channels:
            args = [{"channel": channel, "instId": inst_id} for inst_id in self._inst_ids]
            subscribe_message = {
                "op": "subscribe",
                "args": args,
            }
            logger.info(f"Subscribing to OKX {channel} for {self._inst_ids}")
            self._ws.send(json.dumps(subscribe_message))

    def _ping_loop(self):
        """
        Send periodic "ping" heartbeat to keep OKX WebSocket alive.

        OKX requires a literal "ping" string (not a WebSocket ping frame)
        every 30 seconds or less. We send every ping_interval seconds.
        """
        while self._connected and self._should_reconnect:
            time.sleep(self._ping_interval)
            if self._connected and self._ws:
                try:
                    self._ws.send("ping")
                    logger.debug("Sent OKX ping heartbeat")
                except (websocket.WebSocketException, OSError) as e:
                    logger.warning(f"Failed to send OKX ping: {e}")
                    break
