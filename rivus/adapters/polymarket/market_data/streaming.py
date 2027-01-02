"""Fail-closed public Polymarket market-channel client."""

from __future__ import annotations

import functools
import json
import logging
import socket
import ssl
import threading
import time
from datetime import datetime, timezone
from queue import Empty, Full, Queue
from typing import (
    Any,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    runtime_checkable,
)

import requests
import websocket

from rivus.adapters.polymarket.market_data.constant import POLYMARKET_MARKET_WS_URL
from rivus.adapters.polymarket.market_data.streaming_normalizer import (
    PolymarketStreamingNormalizer,
)
from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.infra.failures.capture import failure_of, log_failure
from rivus.core.infra.failures.lens import no_emit
from rivus.core.market_data.client import Bar, MarketDataClient
from rivus.core.market_data.fetch.errors import TransientVenueError, VenueHTTPError
from rivus.core.market_data.types import GapRecoveryPolicy
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.data.errors import DataApiRetriesExhaustedError

_CONNECT_TIMEOUT_SEC = 30.0
_THREAD_JOIN_TIMEOUT_SEC = 5.0
_PING_INTERVAL_SEC = 10.0
_RECONNECT_DELAY_SEC = 5.0
_RECONNECT_DELAY_CAP_SEC = 30.0
_MAX_RECONNECTS = 60
_QUEUE_SIZE = 10_000
_MAX_CONSECUTIVE_HEARTBEAT_MISSES = 3
_TRANSIENT_HTTP_STATUSES = frozenset({408, 429})
_TRANSIENT_TRANSPORT_MODULES = ("httpx", "httpcore", "urllib3")
_TRANSIENT_TRANSPORT_ERROR_NAMES = frozenset(
    {
        "TimeoutException",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "NetworkError",
        "ConnectError",
        "ReadError",
        "WriteError",
        "CloseError",
        "RemoteProtocolError",
        "ProxyError",
        "TransportError",
        "Timeout",
        "ConnectionError",
        "ConnectTimeoutError",
        "ReadTimeoutError",
    }
)
_NON_TRANSIENT_RECONNECT_ERROR_TYPES: tuple[type[BaseException], ...] = (
    VenueHTTPError,
    ssl.SSLCertVerificationError,
    requests.exceptions.SSLError,
)
_TRANSIENT_RECONNECT_ERROR_TYPES: tuple[type[BaseException], ...] = (
    TransientVenueError,
    DataApiRetriesExhaustedError,
    ConnectionError,
    TimeoutError,
    socket.gaierror,
    ssl.SSLError,
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
    requests.exceptions.ChunkedEncodingError,
    websocket.WebSocketConnectionClosedException,
    websocket.WebSocketTimeoutException,
)

logger = logging.getLogger(__name__)


@runtime_checkable
class _HasStatusCodeAttr(Protocol):
    status_code: object


@runtime_checkable
class _HasHttpStatusAttr(Protocol):
    http_status: object


@runtime_checkable
class _HasStatusAttr(Protocol):
    status: object


@runtime_checkable
class _HasResponseAttr(Protocol):
    response: object


def _parse_structured_status(value: object) -> tuple[bool, int | None]:
    if value is None:
        return (False, None)
    if isinstance(value, bool) or not isinstance(value, int):
        return (True, None)
    return (True, value)


def _extract_structured_http_statuses(exc: BaseException) -> list[int | None]:
    statuses: list[int | None] = []
    if isinstance(exc, _HasStatusCodeAttr):
        found, code = _parse_structured_status(exc.status_code)
        if found:
            statuses.append(code)
    if isinstance(exc, _HasHttpStatusAttr):
        found, code = _parse_structured_status(exc.http_status)
        if found:
            statuses.append(code)
    if isinstance(exc, _HasStatusAttr):
        found, code = _parse_structured_status(exc.status)
        if found:
            statuses.append(code)
    if isinstance(exc, _HasResponseAttr) and exc.response is not None:
        response = exc.response
        if isinstance(response, _HasStatusCodeAttr):
            found, code = _parse_structured_status(response.status_code)
            if found:
                statuses.append(code)
        if isinstance(response, _HasStatusAttr):
            found, code = _parse_structured_status(response.status)
            if found:
                statuses.append(code)
    return statuses


def _is_single_exception_transient(exc: BaseException) -> bool:
    if not isinstance(exc, Exception):
        return False
    if isinstance(exc, _NON_TRANSIENT_RECONNECT_ERROR_TYPES):
        return False
    # Check every structured HTTP status before ConnectionError/OSError subclasses
    # so permanent or conflicting statuses (e.g. 503 paired with 401) stay fatal.
    statuses = _extract_structured_http_statuses(exc)
    if statuses:
        return all(
            code is not None and (code in _TRANSIENT_HTTP_STATUSES or 500 <= code <= 599)
            for code in statuses
        )
    if isinstance(exc, _TRANSIENT_RECONNECT_ERROR_TYPES):
        return True
    root_module = type(exc).__module__.split(".", 1)[0]
    return (
        root_module in _TRANSIENT_TRANSPORT_MODULES
        and type(exc).__name__ in _TRANSIENT_TRANSPORT_ERROR_NAMES
    )


def _is_transient_reconnect_error(exc: BaseException) -> bool:
    """Return True only when the exception and its entire chain are transient."""
    visited: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        current_id = id(current)
        if current_id in visited:
            continue
        visited.add(current_id)
        if not _is_single_exception_transient(current):
            return False
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        if current.__context__ is not None and not current.__suppress_context__:
            stack.append(current.__context__)
    return True


class PolymarketContinuityGapError(ConnectionError):
    """An active Polymarket stream lost unrecoverable sub-minute continuity."""


class PolymarketStreamingClient(MarketDataClient):
    """Subscribe by YES token while exposing canonical contract IDs only."""

    def __init__(
        self,
        contract_specs: (
            Mapping[str, PredictionContractSpec] | Sequence[PredictionContractSpec] | None
        ) = None,
        *,
        websocket_url: str = POLYMARKET_MARKET_WS_URL,
        reconnect_delay: float = _RECONNECT_DELAY_SEC,
        ping_interval: float = _PING_INTERVAL_SEC,
    ) -> None:
        if reconnect_delay < 0:
            raise ValueError("reconnect_delay must be non-negative")
        self._websocket_url = websocket_url
        self._reconnect_delay = reconnect_delay
        # 60 attempts with the delay doubling from 5s up to a 30s cap rides out
        # ~29 min of sustained venue outage best-case before going fatal
        # (worst-case ~1h: each attempt may additionally block up to
        # _CONNECT_TIMEOUT_SEC waiting for a connect outcome). While
        # disconnected the engine is paused fail-closed (no signals, no
        # fills), so a long budget is safe; a few attempts do not survive even
        # ~30s of transient SSL turbulence.
        # The budget is deliberately uniform for paper AND live: exhaustion
        # durably fails the engine job (no watchdog restart) with positions
        # left unmanaged, so a shorter live budget would abandon positions
        # sooner, not protect them. Do not add a live-mode override at construction sites.
        self._max_reconnects = _MAX_RECONNECTS
        # Backoff never shrinks below the base delay: cap at 30s or the base delay
        # itself, whichever is larger.
        self._reconnect_delay_cap = max(reconnect_delay, _RECONNECT_DELAY_CAP_SEC)
        # Set only by ``configure_gap_recovery``.
        self._on_reconnect: Callable[[datetime], None] | None = None
        self._on_gap: Callable[[], None] | None = None
        self._ping_interval = ping_interval
        self._init_runtime_state(_QUEUE_SIZE)
        if contract_specs is not None:
            self._register_specs(contract_specs)
        self._normalizer = PolymarketStreamingNormalizer(
            self._token_to_instrument,
            ignored_token_ids=self._ignored_tokens,
        )

    def _init_runtime_state(self, queue_size: int) -> None:
        self._queue: Queue[MarketEvent] = Queue(maxsize=queue_size)
        self._state_lock = threading.Lock()
        self._inbound_condition = threading.Condition(self._state_lock)
        self._inbound_generation = 0
        self._consecutive_heartbeat_misses = 0
        # Second, independent liveness clock. ``_inbound_generation``
        # above answers "is the control channel alive" and is advanced by a
        # bare PONG or any accepted frame, including one that normalizes to
        # zero events. This one answers "is real market data arriving" and
        # advances ONLY on a non-empty normalize_ws_frames result, so a
        # silently-accepted subscription that produces nothing is no longer
        # indistinguishable from a healthy feed.
        self._last_market_frame_at: datetime | None = None
        # Per-instrument refinement of the clock above: a live socket carrying
        # other tokens' frames must not mask one subscribed token gone silent.
        self._last_market_frame_at_by_instrument: dict[str, datetime] = {}
        # Trade-only liveness clock: distinguishes live order-book traffic with
        # zero venue trades (WS_LIVE_ZERO_TRADES) from trades arriving without
        # sealing a bar (LOCAL_PIPELINE).
        self._last_trade_frame_at: datetime | None = None
        self._last_trade_frame_at_by_instrument: dict[str, datetime] = {}
        self._first_frame_epoch: int | None = None
        self._first_frame_instruments: set[str] = set()
        self._control_lock = threading.Lock()
        self._heartbeat_stop = threading.Event()
        self._connected = False
        self._ever_active = False
        self._disconnect_requested = False
        self._fatal_error: BaseException | None = None
        self._instruments: list[str] = []
        self._subscribed_tokens: set[str] = set()
        self._subscription_state_initialized = False
        self._awaiting_first_market = False
        self._retiring_tokens: set[str] = set()
        self._ws: websocket.WebSocketApp | None = None
        self._ws_thread: threading.Thread | None = None
        self._ping_thread: threading.Thread | None = None
        self._reconnect_thread: threading.Thread | None = None
        self._reconnect_worker_active = False
        self._continuity_gap_reported = False
        self._recovery_gate = threading.Event()
        self._recovery_gate.set()
        self._recovery_cutoff: datetime | None = None
        self._books_since = datetime.min.replace(tzinfo=timezone.utc)
        self._failed_connection_epoch: int | None = None
        self._last_transport_error: BaseException | None = None
        self._connection_sequence = 0
        self._specs_by_instrument: dict[str, PredictionContractSpec] = {}
        self._token_to_instrument: dict[str, str] = {}
        self._instrument_to_token: dict[str, str] = {}
        self._ignored_tokens: set[str] = set()

    @classmethod
    def from_contract_specs(
        cls,
        contract_specs: Mapping[str, PredictionContractSpec] | Sequence[PredictionContractSpec],
    ) -> "PolymarketStreamingClient":
        return cls(contract_specs)

    def connect(self, instruments: list[str], **kwargs: object) -> None:
        del kwargs
        if self._disconnect_requested:
            raise ConnectionError("PolymarketStreamingClient cannot reconnect after disconnect()")
        if not self._instrument_to_token:
            self._register_legacy_instruments(instruments)
            self._normalizer = PolymarketStreamingNormalizer(
                self._token_to_instrument,
                ignored_token_ids=self._ignored_tokens,
            )
        missing = [
            instrument for instrument in instruments if instrument not in self._instrument_to_token
        ]
        if missing:
            raise ValueError(
                f"Missing Polymarket contract specs for canonical instruments {missing}"
            )
        if not instruments and not self._subscribed_tokens:
            # No market yet (a wallet-follow engine before its first snapshot): the venue's
            # market channel needs a non-empty initial subscription, so no socket is opened
            # until the first ``subscribe_contracts`` (which opens it with those tokens).
            with self._state_lock:
                self._awaiting_first_market = True
                self._subscription_state_initialized = True
                self._connected = True
                self._ever_active = True
            return
        self._instruments = list(dict.fromkeys(instruments))
        with self._state_lock:
            self._subscribed_tokens = {
                self._instrument_to_token[instrument] for instrument in self._instruments
            }
            self._subscription_state_initialized = True
        self._start_ws()
        deadline = time.monotonic() + _CONNECT_TIMEOUT_SEC
        while not self._connected and self._fatal_error is None and time.monotonic() < deadline:
            time.sleep(0.01)
        if self._fatal_error is not None:
            raise ConnectionError(str(self._fatal_error)) from self._fatal_error
        if not self._connected:
            self._set_fatal(ConnectionError("Polymarket WebSocket connection timed out"))
            raise ConnectionError("Polymarket WebSocket connection timed out")

    def stream_events(self) -> Iterator[MarketEvent]:
        if not self._connected and not self._ever_active:
            raise ConnectionError("PolymarketStreamingClient stream_events() before connect()")
        while True:
            if self._fatal_error is not None:
                raise ConnectionError(str(self._fatal_error)) from self._fatal_error
            if self._disconnect_requested and self._queue.empty():
                return
            try:
                event = self._queue.get(timeout=0.25)
                self._recovery_gate.wait()
                with self._state_lock:
                    cutoff = self._recovery_cutoff
                    fatal_error = self._fatal_error
                if fatal_error is not None:
                    raise ConnectionError(str(fatal_error)) from fatal_error
                # A book is current as of its subscription, not its venue time: the
                # snapshot a quiet market sends after a reconnect predates the cutoff.
                if event.event_type == EventType.BOOK_L2:
                    if event.arrival_timestamp < self._books_since:
                        continue
                elif cutoff is not None and event.timestamp <= cutoff:
                    continue
                yield event
            except Empty:
                # A guarded reconnect worker owns active-session transport gaps.
                # Keep the consumer alive until recovery succeeds, retry
                # exhaustion becomes fatal, or disconnect is requested.
                continue

    def disconnect(self) -> None:
        with self._inbound_condition:
            if self._disconnect_requested:
                return
            self._disconnect_requested = True
            self._connected = False
            self._heartbeat_stop.set()
            self._inbound_condition.notify_all()
        if self._ws is not None:
            self._ws.close()
        current = threading.current_thread()
        for thread in (self._ws_thread, self._ping_thread, self._reconnect_thread):
            if thread and thread is not current and thread.is_alive():
                thread.join(timeout=_THREAD_JOIN_TIMEOUT_SEC)
        self._recovery_gate.set()

    def get_historical_bars(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        **kwargs: object,
    ) -> list[Bar]:
        del instrument_id, start, end, frequency, kwargs
        raise NotImplementedError(
            "Polymarket does not provide historical OHLCV ticks; use the routed historical fetcher"
        )

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def last_market_frame_at(self) -> datetime | None:
        """Wall-clock moment the last *real* market frame was normalized.

        ``None`` until the first book/price_change/last_trade_price frame of
        the session arrives. Never advanced by a bare ``PONG`` and never by a
        frame that normalizes to zero events (``subscribed``, ``pong``,
        ``tick_size_change``, an ignored-token price change, or an empty
        batch) — those keep the heartbeat counter alive but say nothing about
        the data pipe.
        """
        with self._state_lock:
            return self._last_market_frame_at

    def last_market_frame_at_for(self, instrument_id: str) -> datetime | None:
        """Wall-clock moment ``instrument_id`` last normalized to a market event, else ``None``.

        Same semantics as :attr:`last_market_frame_at`, per instrument.
        """
        with self._state_lock:
            return self._last_market_frame_at_by_instrument.get(instrument_id)

    @property
    def last_trade_frame_at(self) -> datetime | None:
        """Wall-clock moment the last trade print (``EventType.TRADE``) was normalized."""
        with self._state_lock:
            return self._last_trade_frame_at

    def last_trade_frame_at_for(self, instrument_id: str) -> datetime | None:
        """Wall-clock moment ``instrument_id`` last normalized a trade print, else ``None``."""
        with self._state_lock:
            return self._last_trade_frame_at_by_instrument.get(instrument_id)

    def report_data_silence(self, error: BaseException) -> None:
        """Route an externally-detected data silence into the reconnect path.

        The caller (``PrimaryFeedSilenceMonitor``) owns the verdict "the venue
        is quoting but our frames stopped"; this method only forwards it into
        the EXISTING bounded ``_handle_transport_gap`` -> ``_reconnect_loop``
        path (``_max_reconnects`` attempts with capped exponential backoff).
        No second reconnect budget exists.

        The monitor polls on its own cadence and re-reports silence on every
        tick until frames resume, with no per-episode edge-trigger of its
        own — so this call is a no-op whenever a reconnect attempt for this
        outage is already in flight (``skip_if_reconnect_active=True``):
        the "current" socket/epoch during an active reconnect is the NEW,
        still-connecting attempt, and re-arming its failure state on stale
        news would abort it before it gets its own timeout.
        """
        with self._state_lock:
            ws = self._ws
            connection_epoch = self._connection_sequence
        if ws is None:
            raise RuntimeError(
                "PolymarketStreamingClient.report_data_silence() before any socket existed"
            )
        self._handle_transport_gap(ws, connection_epoch, error, skip_if_reconnect_active=True)

    @property
    def gap_recovery_policy(self):
        """Permit audited empty bars only for unsupported sub-minute cadences."""

        return GapRecoveryPolicy(empty_fill_frequencies=frozenset({"250ms", "1s", "5s", "15s"}))

    def configure_gap_recovery(
        self,
        *,
        on_gap: Callable[[], None],
        on_transport_restored: Callable[[datetime], None],
    ) -> None:
        self._on_gap = on_gap
        self._on_reconnect = on_transport_restored

    def complete_gap_recovery(self, cutoff: datetime) -> None:
        with self._state_lock:
            self._recovery_cutoff = cutoff
            self._recovery_gate.set()

    @property
    def disconnect_requested(self) -> bool:
        with self._state_lock:
            return self._disconnect_requested

    @property
    def contract_specs(self) -> Mapping[str, PredictionContractSpec]:
        with self._state_lock:
            return dict(self._specs_by_instrument)

    def subscribe_contracts(self, specs: Iterable[PredictionContractSpec]) -> None:
        new_specs = list(specs)
        additions = self._validated_spec_maps(new_specs)
        with self._state_lock:
            conflicts = set(additions[0]).intersection(self._specs_by_instrument)
            if conflicts:
                raise ValueError(f"Duplicate canonical Polymarket instruments {sorted(conflicts)}")
            token_conflicts = set(additions[1]).intersection(self._token_to_instrument)
            if token_conflicts:
                raise ValueError(f"Duplicate Polymarket YES tokens {sorted(token_conflicts)}")
            role_conflicts = set(additions[1]).intersection(self._ignored_tokens) | set(
                additions[3]
            ).intersection(self._token_to_instrument)
            if role_conflicts:
                raise ValueError(
                    f"Polymarket tokens cannot be both YES and NO: {sorted(role_conflicts)}"
                )
            ignored_conflicts = set(additions[3]).intersection(self._ignored_tokens)
            if ignored_conflicts:
                raise ValueError(f"Duplicate Polymarket NO tokens {sorted(ignored_conflicts)}")
            self._normalizer.register_tokens(
                additions[1],
                ignored_token_ids=additions[3],
            )
            self._normalizer.expect_books(additions[1])
            self._token_to_instrument.update(additions[1])
            self._instrument_to_token.update(additions[2])
            self._ignored_tokens.update(additions[3])
            self._specs_by_instrument.update(additions[0])
            self._subscribed_tokens.update(additions[1])
            opens_first_socket = self._awaiting_first_market
            self._awaiting_first_market = False
            send_delta = self._connected and not opens_first_socket
        tokens = list(additions[1])
        if opens_first_socket:
            self._start_ws()
        elif send_delta:
            self._send_control(tokens, "subscribe")

    def unsubscribe_contracts(self, instrument_ids: Iterable[str]) -> None:
        ids = list(instrument_ids)
        with self._state_lock:
            missing = [item for item in ids if item not in self._instrument_to_token]
            if missing:
                raise ValueError(f"Cannot retire unknown Polymarket instruments {missing}")
            tokens = [self._instrument_to_token[item] for item in ids]
            self._retiring_tokens.update(tokens)
            self._subscribed_tokens.difference_update(tokens)
            self._normalizer.forget_books(tokens)
            send_delta = self._connected
        if send_delta:
            self._send_control(tokens, "unsubscribe")
        with self._state_lock:
            self._retiring_tokens.difference_update(tokens)
            for instrument_id in ids:
                self._last_market_frame_at_by_instrument.pop(instrument_id, None)
                self._last_trade_frame_at_by_instrument.pop(instrument_id, None)
            # Mapping is intentionally retained so already-buffered frames stay canonical.

    def fail_session(self, error: BaseException) -> None:
        self._set_fatal(error)

    def _register_specs(
        self,
        contract_specs: Mapping[str, PredictionContractSpec] | Sequence[PredictionContractSpec],
    ) -> None:
        specs = (
            list(contract_specs.values())
            if isinstance(contract_specs, Mapping)
            else list(contract_specs)
        )
        by_instrument, by_token, by_instrument_token, ignored_tokens = self._validated_spec_maps(
            specs
        )
        self._specs_by_instrument = by_instrument
        self._token_to_instrument = by_token
        self._instrument_to_token = by_instrument_token
        self._ignored_tokens = ignored_tokens

    @staticmethod
    def _validated_spec_maps(
        specs: Sequence[PredictionContractSpec],
    ) -> tuple[
        dict[str, PredictionContractSpec],
        dict[str, str],
        dict[str, str],
        set[str],
    ]:
        if not specs:
            raise ValueError("Polymarket streaming requires at least one contract spec")
        by_instrument: dict[str, PredictionContractSpec] = {}
        by_token: dict[str, str] = {}
        by_instrument_token: dict[str, str] = {}
        ignored_tokens: set[str] = set()
        for spec in specs:
            instrument = spec.instrument_id.strip()
            token = spec.yes_token_id.strip()
            ignored_token = spec.no_token_id.strip()
            if not instrument:
                raise ValueError("Polymarket contract spec has an empty canonical instrument_id")
            if not token:
                raise ValueError(f"Polymarket contract {instrument!r} has an empty yes_token_id")
            if not ignored_token:
                raise ValueError(f"Polymarket contract {instrument!r} has an empty no_token_id")
            if instrument in by_instrument:
                raise ValueError(f"Duplicate canonical Polymarket instrument {instrument!r}")
            role_conflicts = {token}.intersection(ignored_tokens) | {ignored_token}.intersection(
                by_token
            )
            if token == ignored_token or role_conflicts:
                raise ValueError(
                    "Polymarket tokens cannot be both YES and NO: "
                    f"{sorted(role_conflicts | ({token} if token == ignored_token else set()))}"
                )
            if token in by_token:
                raise ValueError(
                    f"Duplicate Polymarket YES token {token!r} for {by_token[token]!r} and "
                    f"{instrument!r}"
                )
            if ignored_token in ignored_tokens:
                raise ValueError(f"Duplicate Polymarket NO token {ignored_token!r}")
            by_instrument[instrument] = spec
            by_token[token] = instrument
            by_instrument_token[instrument] = token
            ignored_tokens.add(ignored_token)
        return by_instrument, by_token, by_instrument_token, ignored_tokens

    def _register_legacy_instruments(self, instruments: list[str]) -> None:
        for instrument in instruments:
            parts = instrument.split(":", 1)
            if len(parts) != 2 or parts[0] != "polymarket" or not parts[1]:
                raise ValueError(
                    f"instrument_id must be 'polymarket:<token_id>', got {instrument!r}"
                )
            if instrument in self._instrument_to_token or parts[1] in self._token_to_instrument:
                raise ValueError(f"Duplicate Polymarket instrument or token {instrument!r}")
            self._instrument_to_token[instrument] = parts[1]
            self._token_to_instrument[parts[1]] = instrument

    @staticmethod
    def _parse_instrument(instrument_id: str) -> str:
        parts = instrument_id.split(":", 1)
        if len(parts) != 2 or parts[0] != "polymarket" or not parts[1]:
            raise ValueError(
                f"instrument_id must be 'polymarket:<token_id>', got {instrument_id!r}"
            )
        return parts[1]

    def _start_ws(self) -> tuple[websocket.WebSocketApp, int]:
        with self._inbound_condition:
            self._connection_sequence += 1
            connection_epoch = self._connection_sequence
            heartbeat_stop = threading.Event()
            self._heartbeat_stop = heartbeat_stop
        ws_app = websocket.WebSocketApp(
            self._websocket_url,
            on_open=lambda ws: self._on_open(ws, connection_epoch),
            on_message=lambda ws, message: self._on_message(ws, message, connection_epoch),
            on_close=lambda ws, code, message: self._on_close(ws, code, message, connection_epoch),
            on_error=lambda ws, error: self._on_error(ws, error, connection_epoch),
        )
        ws_thread = threading.Thread(
            target=ws_app.run_forever,
            kwargs={"ping_interval": 0},
            daemon=True,
            name=f"polymarket-ws-{connection_epoch}",
        )
        with self._inbound_condition:
            if self._disconnect_requested or self._fatal_error is not None:
                return ws_app, connection_epoch
            self._ws = ws_app
            self._ws_thread = ws_thread
        ws_thread.start()
        return ws_app, connection_epoch

    def _on_open(self, ws: websocket.WebSocketApp, connection_epoch: int | None = None) -> None:
        with self._inbound_condition:
            if not self._is_current_socket_locked(ws, connection_epoch):
                return
            if not self._instrument_to_token:
                self._register_legacy_instruments(self._instruments)
                self._normalizer = PolymarketStreamingNormalizer(
                    self._token_to_instrument,
                    ignored_token_ids=self._ignored_tokens,
                )
            if not self._subscription_state_initialized:
                self._subscribed_tokens.update(
                    self._instrument_to_token[item] for item in self._instruments
                )
                self._subscription_state_initialized = True
            tokens = sorted(self._subscribed_tokens)
            # A new subscription: every book must be anchored by a snapshot of its own.
            self._normalizer.reset_books(tokens)
            self._books_since = datetime.now(timezone.utc)
            subscribe_payload = {
                "assets_ids": tokens,
                "type": "market",
                # Off: it only adds best_bid_ask/new_market/market_resolved frames,
                # which the normalizer discards, and they cost prod NAT bytes.
                "custom_feature_enabled": False,
            }
            # Diagnostic only: the exact bytes we send, so the open "does this
            # subscription need an ``auth`` field?" question can be settled by
            # reading logs from a real connection instead of guessing.
            logger.info(
                "polymarket_ws_subscribe_sent",
                extra={
                    "connection_epoch": connection_epoch,
                    "subscribe_payload": json.dumps(subscribe_payload),
                    "token_count": len(tokens),
                },
            )
            with self._control_lock:
                ws.send(json.dumps(subscribe_payload))
            self._connected = True
            self._ever_active = True
            self._failed_connection_epoch = None
            heartbeat_stop = self._heartbeat_stop
            self._inbound_condition.notify_all()
        self._ping_thread = threading.Thread(
            target=self._ping_loop,
            args=(ws, connection_epoch, heartbeat_stop),
            daemon=True,
            name=f"polymarket-heartbeat-{connection_epoch}",
        )
        self._ping_thread.start()

    def _on_message(
        self,
        ws: websocket.WebSocketApp | None,
        raw_message: str,
        connection_epoch: int | None = None,
    ) -> None:
        # Gate once before parsing and again before touching the stateful
        # normalizer. A reconnect may cross the boundary while JSON decoding
        # is in progress, and an old socket must not consume dedupe state or
        # enqueue an event attributed to the replacement epoch.
        with self._inbound_condition:
            if not self._frame_gate_open_locked(ws, connection_epoch):
                return
            if raw_message == "PONG":
                self._record_inbound_liveness_locked()
        if raw_message == "PONG":
            self._resubscribe_missing_books()
            return
        decoded = self._decode_frame(ws, connection_epoch, raw_message)
        if decoded is None:
            return

        close_fatal_socket = False
        overflow_gap_socket: websocket.WebSocketApp | None = None
        overflow_gap_epoch: int | None = None
        first_frames: list[tuple[str, int]] = []
        with self._inbound_condition:
            if not self._frame_gate_open_locked(ws, connection_epoch):
                return
            frame_epoch = (
                connection_epoch if connection_epoch is not None else self._connection_sequence
            )
            try:
                first_frames = self._ingest_frames_locked(decoded, frame_epoch)
            except (
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
                ConnectionError,
            ) as exc:
                close_fatal_socket = self._transition_to_fatal_locked(exc)
            except Full:
                # A full live buffer means events were lost (e.g. the consumer
                # was held back by a long recovery reconciliation). Lost events
                # are a continuity gap, not a terminal failure: the reconnect +
                # authoritative-backfill path recovers the hole while signal
                # generation stays paused fail-closed. _handle_transport_gap
                # re-acquires this lock, so the call happens after release.
                overflow_gap_socket = ws if ws is not None else self._ws
                overflow_gap_epoch = frame_epoch
                if overflow_gap_socket is None:
                    # No live transport to gap — unexpected; stay loud-fatal.
                    close_fatal_socket = self._transition_to_fatal_locked(
                        ConnectionError("Polymarket event queue overflow")
                    )
        self._log_first_frames(first_frames)
        if close_fatal_socket and self._ws is not None:
            self._ws.close()
        if overflow_gap_socket is not None:
            self._handle_transport_gap(
                overflow_gap_socket,
                overflow_gap_epoch,
                ConnectionError("Polymarket event queue overflow"),
            )
        self._resubscribe_missing_books()

    def _resubscribe_missing_books(self) -> None:
        """Unsubscribe and subscribe the tokens whose book is missing or out of step."""
        tokens = self._normalizer.due_resubscriptions()
        if not tokens:
            return
        logger.warning("polymarket_ws_book_resubscribe", extra={"tokens": tokens})
        # Never a bare subscribe: the venue answers a duplicate with plain text and no book.
        self._send_control(tokens, "unsubscribe", "subscribe", only_subscribed=True)

    def _ingest_frames_locked(
        self, decoded: dict[str, Any] | list[Any], frame_epoch: int
    ) -> list[tuple[str, int]]:
        events = self._normalizer.normalize_ws_frames(decoded, connection_sequence=frame_epoch)
        for event in events:
            self._queue.put_nowait(event)
        first_frames: list[tuple[str, int]] = []
        if events:
            frame_at = datetime.now(timezone.utc)
            self._last_market_frame_at = frame_at
            for event in events:
                self._last_market_frame_at_by_instrument[event.instrument_id] = frame_at
                if event.event_type == EventType.TRADE:
                    self._last_trade_frame_at = frame_at
                    self._last_trade_frame_at_by_instrument[event.instrument_id] = frame_at
            first_frames = [
                (instrument_id, frame_epoch)
                for instrument_id in self._record_first_frames_locked(frame_epoch, events)
            ]
        self._record_inbound_liveness_locked()
        return first_frames

    @staticmethod
    def _log_first_frames(first_frames: list[tuple[str, int]]) -> None:
        for instrument_id, logged_epoch in first_frames:
            logger.info(
                "polymarket_ws_first_market_frame",
                extra={"instrument_id": instrument_id, "connection_epoch": logged_epoch},
            )

    def _decode_frame(
        self,
        ws: websocket.WebSocketApp | None,
        connection_epoch: int | None,
        raw_message: str,
    ) -> dict[str, Any] | list[Any] | None:
        try:
            decoded = json.loads(raw_message)
            if not isinstance(decoded, (dict, list)):
                raise TypeError("Polymarket WebSocket payload must be an object or list")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, ConnectionError) as exc:
            self._set_fatal_if_current(ws, connection_epoch, exc)
            return None
        return decoded

    def _reconnect_settled_locked(self, ws: websocket.WebSocketApp, connection_epoch: int) -> bool:
        return (
            self._disconnect_requested
            or self._fatal_error is not None
            or (self._connected and self._is_current_socket_locked(ws, connection_epoch))
            or self._failed_connection_epoch == connection_epoch
        )

    def _heartbeat_answered_locked(
        self, generation: int, ws: websocket.WebSocketApp, connection_epoch: int | None
    ) -> bool:
        return (
            self._inbound_generation > generation
            or not self._connected
            or self._disconnect_requested
            or self._fatal_error is not None
            or (
                connection_epoch is not None
                and not self._is_current_socket_locked(ws, connection_epoch)
            )
        )

    def _frame_gate_open_locked(
        self,
        ws: websocket.WebSocketApp | None,
        connection_epoch: int | None,
    ) -> bool:
        if ws is None:
            return True
        return self._is_current_socket_locked(ws, connection_epoch) and self._connected

    def _set_fatal_if_current(
        self,
        ws: websocket.WebSocketApp | None,
        connection_epoch: int | None,
        error: BaseException,
    ) -> None:
        with self._inbound_condition:
            if not self._frame_gate_open_locked(ws, connection_epoch):
                return
            transitioned = self._transition_to_fatal_locked(error)
        if transitioned and self._ws is not None:
            self._ws.close()

    def _on_close(
        self,
        ws: websocket.WebSocketApp,
        close_status_code: Optional[int],
        close_message: Optional[str],
        connection_epoch: int | None = None,
    ) -> None:
        self._handle_transport_gap(
            ws,
            connection_epoch,
            ConnectionError(
                "Polymarket WebSocket closed after activation "
                f"(code={close_status_code!r}, message={close_message!r})"
            ),
        )

    def _on_error(
        self,
        ws: websocket.WebSocketApp,
        error: BaseException,
        connection_epoch: int | None = None,
    ) -> None:
        self._handle_transport_gap(
            ws,
            connection_epoch,
            ConnectionError(f"Polymarket WebSocket error: {error}"),
        )

    def _is_current_socket_locked(
        self,
        ws: websocket.WebSocketApp,
        connection_epoch: int | None,
    ) -> bool:
        return ws is self._ws and (
            connection_epoch is None or connection_epoch == self._connection_sequence
        )

    def _handle_transport_gap(
        self,
        ws: websocket.WebSocketApp,
        connection_epoch: int | None,
        error: BaseException,
        *,
        skip_if_reconnect_active: bool = False,
    ) -> None:
        callback: Callable[[], None] | None = None
        reconnect_thread: threading.Thread | None = None
        initial_failure = False
        with self._inbound_condition:
            if not self._is_current_socket_locked(ws, connection_epoch):
                return
            if self._disconnect_requested or self._fatal_error is not None:
                return
            if skip_if_reconnect_active and self._reconnect_worker_active:
                # A reconnect for this outage is already in flight. Only
                # report_data_silence() sets this flag: it reads "the
                # current socket/epoch" at call time, which during an
                # active reconnect IS the new, still-connecting attempt —
                # not the one that was actually silent. Re-arming
                # _failed_connection_epoch here would mark that in-flight
                # attempt failed before its own _CONNECT_TIMEOUT_SEC
                # elapses, aborting a connection that might have succeeded.
                # The existing loop is already working the problem; a
                # repeated "still silent" poll tick must not perturb it.
                return
            self._connected = False
            self._recovery_gate.clear()
            # Books still queued from the lost socket are void, however the gate reopens.
            self._books_since = datetime.now(timezone.utc)
            self._heartbeat_stop.set()
            self._failed_connection_epoch = self._connection_sequence
            self._last_transport_error = error
            self._inbound_condition.notify_all()
            if not self._ever_active:
                initial_failure = True
            else:
                if not self._continuity_gap_reported:
                    self._continuity_gap_reported = True
                    callback = self._on_gap
                if not self._reconnect_worker_active:
                    self._reconnect_worker_active = True
                    reconnect_thread = threading.Thread(
                        target=self._reconnect_loop,
                        daemon=True,
                        name="polymarket-reconnect",
                    )
                    self._reconnect_thread = reconnect_thread
        if initial_failure:
            self._set_fatal(error)
            return
        if callback is not None and not self._run_gap_callback(callback):
            return
        if reconnect_thread is None:
            return
        self._close_superseded_socket(ws)
        logger.warning(
            "polymarket_transport_gap_reconnecting",
            extra={
                "max_reconnects": self._max_reconnects,
                "reconnect_delay_s": self._reconnect_delay,
                "reconnect_delay_cap_s": self._reconnect_delay_cap,
            },
        )
        reconnect_thread.start()

    @staticmethod
    def _close_superseded_socket(ws: websocket.WebSocketApp) -> None:
        log_failure("polymarket_streaming.close_superseded_socket", ws.close, no_emit)

    def _run_gap_callback(self, callback: Callable[[], None]) -> bool:
        failure = log_failure("polymarket_streaming.gap_callback", callback, no_emit)
        if failure is None:
            return True
        self._set_fatal(
            PolymarketContinuityGapError(
                f"Polymarket continuity-gap callback failed: {failure.summary}"
            )
        )
        return False

    def _run_reconnect_callback(
        self,
        *,
        attempt: int = 1,
        max_attempts: int = 1,
        retry_delay_s: float = 0.0,
        connection_epoch: int | None = None,
    ) -> bool:
        on_reconnect = self._on_reconnect
        if on_reconnect is None:
            return True

        def _invoke() -> None:
            on_reconnect(datetime.now(timezone.utc))

        failure = failure_of(
            "polymarket_streaming.reconnect_callback",
            _invoke,
            project=_is_transient_reconnect_error,
        )
        if failure is None:
            return True
        if failure.detail:
            logger.warning(
                "polymarket_reconnect_callback_transient_failure",
                extra={
                    "attempt": attempt,
                    "max_attempts": max_attempts,
                    "retry_delay_s": retry_delay_s,
                    "error_type": failure.error_type,
                    "error": failure.summary,
                },
            )
            return False
        with self._inbound_condition:
            if connection_epoch is not None and self._recovery_superseded_locked(connection_epoch):
                return False
            transitioned = self._transition_to_fatal_locked(
                PolymarketContinuityGapError(
                    f"Polymarket continuity recovery failed: {failure.summary}"
                )
            )
        if transitioned and self._ws is not None:
            self._ws.close()
        return False

    def _recovery_superseded_locked(self, connection_epoch: int) -> bool:
        return (
            self._disconnect_requested
            or self._fatal_error is not None
            or not self._connected
            or self._connection_sequence != connection_epoch
        )

    def _recover_after_reconnect(self, connection_epoch: int) -> None:
        if self._on_reconnect is None:
            return
        for attempt in range(1, self._max_reconnects + 1):
            with self._inbound_condition:
                if self._recovery_superseded_locked(connection_epoch):
                    return
            is_last_attempt = attempt == self._max_reconnects
            retry_delay = (
                0.0
                if is_last_attempt
                else min(
                    self._reconnect_delay * (2 ** (attempt - 1)),
                    self._reconnect_delay_cap,
                )
            )
            if self._run_reconnect_callback(
                attempt=attempt,
                max_attempts=self._max_reconnects,
                retry_delay_s=retry_delay,
                connection_epoch=connection_epoch,
            ):
                return
            with self._inbound_condition:
                if self._recovery_superseded_locked(connection_epoch):
                    return
                if is_last_attempt:
                    break
                superseded = self._inbound_condition.wait_for(
                    functools.partial(self._recovery_superseded_locked, connection_epoch),
                    timeout=retry_delay,
                )
                if superseded:
                    return
        self._set_fatal(
            PolymarketContinuityGapError(
                "Polymarket continuity recovery retries exhausted "
                f"after {self._max_reconnects} attempts"
            )
        )

    def _reconnect_loop(self) -> None:
        worker_thread = threading.current_thread()
        completed_reconnect = False
        try:
            for attempt in range(1, self._max_reconnects + 1):
                # Exponential backoff: base delay doubling per attempt, capped,
                # so a venue outage is probed patiently instead of burning the
                # whole budget in seconds.
                attempt_delay = min(
                    self._reconnect_delay * (2 ** (attempt - 1)),
                    self._reconnect_delay_cap,
                )
                with self._inbound_condition:
                    stopped = self._inbound_condition.wait_for(
                        lambda: self._disconnect_requested or self._fatal_error is not None,
                        timeout=attempt_delay,
                    )
                    if stopped:
                        return
                ws, connection_epoch = self._start_ws()
                transport_restored = False
                with self._inbound_condition:
                    self._inbound_condition.wait_for(
                        functools.partial(self._reconnect_settled_locked, ws, connection_epoch),
                        timeout=_CONNECT_TIMEOUT_SEC,
                    )
                    if self._disconnect_requested or self._fatal_error is not None:
                        return
                    if self._connected and self._is_current_socket_locked(ws, connection_epoch):
                        # Hand transport ownership back before releasing the
                        # state lock. A close immediately after this point can
                        # then start the next recovery worker instead of being
                        # swallowed by this worker's teardown window.
                        self._reconnect_worker_active = False
                        # This outage is over: losing the new socket, even while the
                        # callback below still reconciles, is a new gap to report.
                        self._continuity_gap_reported = False
                        completed_reconnect = True
                        self._inbound_condition.notify_all()
                        logger.info(
                            "polymarket_transport_reconnected_recovery_pending",
                            extra={"attempt": attempt, "connection_epoch": connection_epoch},
                        )
                        transport_restored = True
                if transport_restored:
                    self._recover_after_reconnect(connection_epoch)
                    return
                ws.close()
            error = self._last_transport_error
            detail = f": {error}" if error is not None else ""
            self._set_fatal(
                ConnectionError(
                    "Polymarket WebSocket reconnect retries exhausted "
                    f"after {self._max_reconnects} attempts{detail}"
                )
            )
        finally:
            with self._inbound_condition:
                if not completed_reconnect and self._reconnect_thread is worker_thread:
                    self._reconnect_worker_active = False
                self._inbound_condition.notify_all()

    def _ping_loop(
        self,
        ws: websocket.WebSocketApp,
        connection_epoch: int | None = None,
        heartbeat_stop: threading.Event | None = None,
    ) -> None:
        stop_event = heartbeat_stop or self._heartbeat_stop
        next_ping_at = time.monotonic() + self._ping_interval
        while True:
            wait_to_ping = max(0.0, next_ping_at - time.monotonic())
            if stop_event.wait(timeout=wait_to_ping):
                return
            with self._inbound_condition:
                if (
                    not self._connected
                    or self._disconnect_requested
                    or self._fatal_error is not None
                    or (
                        connection_epoch is not None
                        and not self._is_current_socket_locked(ws, connection_epoch)
                    )
                ):
                    return
                generation_before_ping = self._inbound_generation
            ping_sent_at = time.monotonic()
            try:
                with self._control_lock:
                    ws.send("PING")
            except (websocket.WebSocketConnectionClosedException, OSError) as exc:
                self._handle_transport_gap(
                    ws,
                    connection_epoch,
                    ConnectionError(f"Polymarket heartbeat send failed: {exc}"),
                )
                return
            response_deadline = ping_sent_at + self._ping_interval
            with self._inbound_condition:
                self._inbound_condition.wait_for(
                    functools.partial(
                        self._heartbeat_answered_locked,
                        generation_before_ping,
                        ws,
                        connection_epoch,
                    ),
                    timeout=max(0.0, response_deadline - time.monotonic()),
                )
                if (
                    not self._connected
                    or self._disconnect_requested
                    or self._fatal_error is not None
                    or (
                        connection_epoch is not None
                        and not self._is_current_socket_locked(ws, connection_epoch)
                    )
                ):
                    return
                if self._inbound_generation > generation_before_ping:
                    next_ping_at = response_deadline
                    continue
                self._consecutive_heartbeat_misses += 1
                heartbeat_timed_out = (
                    self._consecutive_heartbeat_misses >= _MAX_CONSECUTIVE_HEARTBEAT_MISSES
                )
            if heartbeat_timed_out:
                self._handle_transport_gap(
                    ws,
                    connection_epoch,
                    ConnectionError(
                        "Polymarket WebSocket heartbeat timed out after "
                        f"{_MAX_CONSECUTIVE_HEARTBEAT_MISSES} consecutive misses"
                    ),
                )
                return
            # The just-completed response deadline is the next cadence point.
            # If scheduling ran late, the next loop sends one PING immediately
            # and establishes a fresh deadline; it never catches up by counting
            # multiple missed intervals at once.
            next_ping_at = response_deadline

    def _record_inbound_liveness(self) -> None:
        """Advance heartbeat liveness only after an inbound payload was accepted."""
        with self._inbound_condition:
            self._record_inbound_liveness_locked()

    def _record_first_frames_locked(self, frame_epoch: int, events: list[MarketEvent]) -> list[str]:
        """Return instruments seeing their first market frame of ``frame_epoch``."""
        if self._first_frame_epoch != frame_epoch:
            self._first_frame_epoch = frame_epoch
            self._first_frame_instruments = set()
        first_seen: list[str] = []
        for event in events:
            if event.instrument_id not in self._first_frame_instruments:
                self._first_frame_instruments.add(event.instrument_id)
                first_seen.append(event.instrument_id)
        return first_seen

    def _record_inbound_liveness_locked(self) -> None:
        if self._fatal_error is not None or self._disconnect_requested:
            return
        self._inbound_generation += 1
        self._consecutive_heartbeat_misses = 0
        self._inbound_condition.notify_all()

    def _send_control(
        self, tokens: list[str], *operations: str, only_subscribed: bool = False
    ) -> None:
        for operation in operations:
            if operation not in {"subscribe", "unsubscribe"}:
                raise ValueError(f"Unsupported Polymarket subscription operation {operation!r}")
        with self._state_lock:
            ws = self._ws
            connection_epoch = self._connection_sequence
            connected = self._connected
        if not connected or ws is None:
            return
        try:
            with self._control_lock:
                if only_subscribed:
                    # unsubscribe_contracts drops a token from the set before it takes this
                    # lock to send, so one still here gets its unsubscribe after these.
                    tokens = [token for token in tokens if token in self._subscribed_tokens]
                    if not tokens:
                        return
                for operation in operations:
                    ws.send(json.dumps({"assets_ids": tokens, "operation": operation}))
        except (websocket.WebSocketConnectionClosedException, OSError) as exc:
            self._handle_transport_gap(
                ws,
                connection_epoch,
                ConnectionError(f"Polymarket subscription write failed: {exc}"),
            )

    def _set_fatal(self, error: BaseException) -> None:
        with self._inbound_condition:
            transitioned = self._transition_to_fatal_locked(error)
        if transitioned and self._ws is not None:
            self._ws.close()

    def _transition_to_fatal_locked(self, error: BaseException) -> bool:
        """Set fatal state while the inbound condition lock is held."""
        if self._fatal_error is not None or self._disconnect_requested:
            return False
        self._fatal_error = error
        self._connected = False
        self._recovery_gate.set()
        self._heartbeat_stop.set()
        self._inbound_condition.notify_all()
        return True
