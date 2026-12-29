"""Polymarket US private WebSocket client, CORROBORATION ONLY.

It books nothing and never touches the REST client or adapter; it only yields typed events to
cross-check REST state. Single-threaded use only (not thread-safe).

No replay or cursor: on a drop it waits ``base * factor**(failures - 1)`` s, reconnects,
re-sends every subscription frame byte-for-byte and yields ``PolymarketUsWsResyncRequired``
before further data. Failures count CONSECUTIVELY across reconnects, reset only by a data
frame; at ``VENUE_US_WS_RECONNECT_MAX_ATTEMPTS`` it raises
``PolymarketUsWsDisconnectedError``. A rejected handshake raises ``PolymarketUsWsAuthError``,
never retried. A silent ``recv`` pings and keeps waiting. The secret is never rendered.

Before wiring a consumer:

- No floor on connect frequency: one data frame then close resets the count (about one
  signed handshake per second).
- Pongs are not awaited: a black-holed connection looks like a quiet account.
- ``subscribe()`` records the frame before sending, so a failed send is still replayed.
UNVERIFIED against a real account: the handshake auth (REST ``X-PM-*`` headers on the upgrade), that
the venue answers pings, and payload key vs ``subscriptionType`` consistency (not enforced).
Negative balances are accepted as reported.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import count

from rivus.adapters.polymarket_us.stream.errors import PolymarketUsWsProtocolError
from rivus.adapters.polymarket_us.stream.frame import PolymarketUsWsDataEvent, parse_frame
from rivus.adapters.polymarket_us.stream.socket import PolymarketUsWsSocket
from rivus.adapters.polymarket_us.stream.types import PolymarketUsWsSubscriptionType
from rivus.adapters.polymarket_us.trading.constant import (
    VENUE_US_PRIVATE_WS_PATH,
    VENUE_US_PRIVATE_WS_URL,
    VENUE_US_WS_IDLE_PING_SECONDS,
    VENUE_US_WS_MAX_SLUGS_PER_SUBSCRIPTION,
    VENUE_US_WS_RECONNECT_BASE_SECONDS,
    VENUE_US_WS_RECONNECT_FACTOR,
    VENUE_US_WS_RECONNECT_MAX_ATTEMPTS,
)
from rivus.adapters.polymarket_us.trading.request_signer import sign_request
from rivus.adapters.polymarket_us.trading.wire import checked_slug
from rivus.core.market_data.errors.code import stored_class_name


class PolymarketUsWsDisconnectedError(RuntimeError):
    """State was lost and could not be restored; the consumer must reconcile through REST."""


@dataclass(frozen=True)
class PolymarketUsWsResyncRequired:
    """Events may have been missed while disconnected; reconcile through REST."""


logger = logging.getLogger(__name__)


PolymarketUsWsEvent = PolymarketUsWsDataEvent | PolymarketUsWsResyncRequired


class PolymarketUsPrivateWsClient:
    def __init__(
        self,
        connect: Callable[[str, dict[str, str], float], PolymarketUsWsSocket],
        clock_ms: Callable[[], int],
        key_id: str,
        secret_b64: str,
        url: str = VENUE_US_PRIVATE_WS_URL,
    ) -> None:
        self._connect = connect
        self._clock_ms = clock_ms
        self._key_id = key_id
        self._secret_b64 = secret_b64
        self._url = url
        self._sleep: Callable[[float], None] = time.sleep
        self._socket: PolymarketUsWsSocket | None = None
        self._frames: list[str] = []
        self._request_ids = count(1)
        self._failures = 0

    def __repr__(self) -> str:
        return f"PolymarketUsPrivateWsClient(url={self._url!r})"

    def subscribe(
        self,
        subscription_type: PolymarketUsWsSubscriptionType,
        market_slugs: Sequence[str] = (),
    ) -> str:
        """Record (and, when connected, send) one subscription; returns its requestId.

        Empty ``market_slugs`` means every market; RFQ subscriptions are unsupported.
        """
        if isinstance(market_slugs, str):
            raise TypeError("market_slugs must be a sequence of slugs, not a str")
        if len(set(market_slugs)) != len(market_slugs):
            raise ValueError("duplicate slugs in subscription")
        kind = PolymarketUsWsSubscriptionType(subscription_type)
        if len(market_slugs) > VENUE_US_WS_MAX_SLUGS_PER_SUBSCRIPTION:
            raise ValueError(
                f"at most {VENUE_US_WS_MAX_SLUGS_PER_SUBSCRIPTION} slugs per subscription, "
                f"got {len(market_slugs)}; split the subscription"
            )
        for slug in market_slugs:
            checked_slug(slug)
        request_id = f"pmus-sub-{next(self._request_ids)}"
        frame = json.dumps(
            {
                "subscribe": {
                    "requestId": request_id,
                    "subscriptionType": kind.value,
                    "marketSlugs": list(market_slugs),
                }
            }
        )
        self._frames.append(frame)
        if self._socket is not None:
            self._socket.send(frame)
        return request_id

    def events(self) -> Iterator[PolymarketUsWsEvent]:
        if not self._frames:
            raise ValueError("subscribe to at least one stream before events()")
        self._failures = 0
        try:
            socket = self._establish()
            while True:
                text = self._read(socket)
                if not text:
                    self._close()
                    self._record_failure()
                    socket = self._establish()
                    yield PolymarketUsWsResyncRequired()
                    continue
                if not isinstance(text, str):
                    raise PolymarketUsWsProtocolError(
                        f"frame must be text, got {type(text).__name__}"
                    )
                event = parse_frame(text)
                self._failures = 0
                yield event
        finally:
            self._close()

    def _read(self, socket: PolymarketUsWsSocket) -> str:
        """One frame; "" means dropped. A silent recv is answered with a ping, not a reconnect."""
        while True:
            try:
                return socket.recv()
            except TimeoutError:  # indeterministic network read: idle, not dead
                try:
                    socket.ping()
                except OSError as exc:  # indeterministic network write
                    logger.warning(
                        "polymarket_us_ws_ping_failed", extra={"reason": stored_class_name(exc)}
                    )
                    return ""
            except OSError as exc:  # indeterministic network read
                logger.warning("polymarket_us_ws_dropped", extra={"reason": stored_class_name(exc)})
                return ""

    def _record_failure(self) -> None:
        self._failures += 1
        if self._failures >= VENUE_US_WS_RECONNECT_MAX_ATTEMPTS:
            raise PolymarketUsWsDisconnectedError(
                f"Polymarket US private WebSocket failed {self._failures} consecutive times; "
                "reconcile through REST"
            )

    def _establish(self) -> PolymarketUsWsSocket:
        """Connect and re-send every subscription, backing off before every retry."""
        while True:
            if self._failures:
                self._sleep(
                    VENUE_US_WS_RECONNECT_BASE_SECONDS
                    * VENUE_US_WS_RECONNECT_FACTOR ** (self._failures - 1)
                )
            headers = sign_request(
                self._key_id,
                self._secret_b64,
                self._clock_ms(),
                "GET",
                VENUE_US_PRIVATE_WS_PATH,
            )
            try:
                socket = self._connect(self._url, headers, VENUE_US_WS_IDLE_PING_SECONDS)
                self._socket = socket
                for frame in self._frames:
                    socket.send(frame)
                return socket
            except OSError as exc:  # indeterministic network I/O; PolymarketUsWsAuthError is not
                logger.warning(
                    "polymarket_us_ws_connect_failed",
                    extra={"failures": self._failures + 1, "reason": stored_class_name(exc)},
                )
                self._close()
                self._record_failure()

    def _close(self) -> None:
        socket, self._socket = self._socket, None
        if socket is None:
            return
        try:
            socket.close()
        except OSError as exc:  # closing an already-dead connection
            logger.debug("polymarket_us_ws_close_failed", extra={"reason": stored_class_name(exc)})
