"""Errors of ``rivus.adapters.polymarket_us.orders``."""

from __future__ import annotations


class PolymarketUsOrderRejectedError(RuntimeError):
    """The request did not land. Carries the status and the venue's parsed message only."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"Polymarket US rejected request: HTTP {status}: {message}")
        self.status = status
        self.message = message
