"""Thin ``websocket-client`` adapter for the injected ``connect`` of the private WS client.

``connect(url, headers, timeout)`` returns an object with ``send(str)``, ``recv() -> str``,
``ping()`` and ``close()``. A rejected handshake (HTTP 401/403) is a ``PolymarketUsWsAuthError``;
every other
websocket failure is a ``ConnectionError`` (an ``OSError``) so the client treats it as a dropped
connection. ``timeout`` bounds the handshake and every later ``recv``.
"""

from __future__ import annotations

import logging

import websocket

from rivus.adapters.polymarket_us.trading.constant import (
    VENUE_US_WS_HTTP_FORBIDDEN,
    VENUE_US_WS_HTTP_UNAUTHORIZED,
)
from rivus.core.market_data.errors.code import stored_class_name


class PolymarketUsWsAuthError(RuntimeError):
    """Carries only the HTTP status; the signing scheme for the handshake is UNVERIFIED."""

    def __init__(self, status: int) -> None:
        super().__init__(f"Polymarket US private WebSocket handshake rejected: HTTP {status}")
        self.status = status


logger = logging.getLogger(__name__)


class _Socket:
    def __init__(self, ws: websocket.WebSocket) -> None:
        self._ws = ws

    def send(self, data: str) -> None:
        try:
            self._ws.send(data)
        except websocket.WebSocketException as exc:
            raise ConnectionError(stored_class_name(exc)) from None

    def recv(self) -> str:
        try:
            frame = self._ws.recv()
        except websocket.WebSocketTimeoutException:
            raise TimeoutError("recv timed out") from None
        except websocket.WebSocketException as exc:
            raise ConnectionError(stored_class_name(exc)) from None
        if not isinstance(frame, str):
            raise ConnectionError("non-text frame")
        return frame

    def ping(self) -> None:
        try:
            self._ws.ping()
        except websocket.WebSocketException as exc:
            raise ConnectionError(stored_class_name(exc)) from None

    def close(self) -> None:
        self._ws.close()


def connect_websocket_client(url: str, headers: dict[str, str], timeout: float) -> _Socket:
    header_list = [f"{name}: {value}" for name, value in headers.items()]
    try:
        ws = websocket.create_connection(url, header=header_list, timeout=timeout)
    except websocket.WebSocketBadStatusException as exc:
        if exc.status_code in (VENUE_US_WS_HTTP_UNAUTHORIZED, VENUE_US_WS_HTTP_FORBIDDEN):
            raise PolymarketUsWsAuthError(exc.status_code) from None
        raise ConnectionError(f"handshake HTTP {exc.status_code}") from None
    except websocket.WebSocketException as exc:
        raise ConnectionError(stored_class_name(exc)) from None
    return _Socket(ws)
