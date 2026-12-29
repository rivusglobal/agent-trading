"""OKX error classes that are not tied to one client module."""

from __future__ import annotations


class OkxErrorEventError(ConnectionError):
    """OKX answered a request on the socket with an ``error`` event.

    A rejected subscribe leaves its streams alive but silent and the frame names no instrument, so a
    fail-closed client ends its feed.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"OKX error event: code={code}, msg={message}")
        self.code = code
