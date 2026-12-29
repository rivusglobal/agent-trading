"""OKXTickEventSource — WebSocket event source for tick capture.

Public channels only: no API keys.
"""

from __future__ import annotations

from typing import Iterator, Protocol

from rivus.core.contracts.market_event import MarketEvent

# A stream item is either a MarketEvent or a gap sentinel tuple. Kept local to
# avoid a circular import with tick_capture, which defines the same alias.
StreamItem = object


class OKXClientLike(Protocol):
    """Minimal OKXClient surface the capture source depends on."""

    @property
    def is_connected(self) -> bool: ...

    def connect(self, instruments: list[str]) -> None: ...

    def stream_events(self) -> Iterator[MarketEvent]: ...


class OKXTickEventSource:
    """Production event source: wraps an OKXClient WebSocket stream."""

    def __init__(self, client: OKXClientLike, instruments: list[str]) -> None:
        self._client = client
        self._instruments = instruments
        self.is_connected = False

    def events(self) -> Iterator[StreamItem]:
        self._client.connect(self._instruments)
        self.is_connected = self._client.is_connected
        was_connected = self.is_connected
        for event in self._client.stream_events():
            now_connected = self._client.is_connected
            if was_connected and not now_connected:
                self.is_connected = False
                yield ("gap_open", "websocket_disconnect")
            elif not was_connected and now_connected:
                self.is_connected = True
                yield ("gap_close", None)
            was_connected = now_connected
            yield event
