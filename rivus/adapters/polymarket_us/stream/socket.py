"""The minimal socket surface the private WS client needs (tests pass a stub)."""

from __future__ import annotations

from typing import Protocol


class PolymarketUsWsSocket(Protocol):
    def send(self, data: str) -> None: ...

    def recv(self) -> str: ...

    def ping(self) -> None: ...

    def close(self) -> None: ...
