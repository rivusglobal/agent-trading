"""Errors of ``rivus.adapters.polymarket_us.trading``."""

from __future__ import annotations


class PolymarketUsAmbiguousPostError(RuntimeError):
    """The order may or may not have landed; never retried, never treated as declined.

    Carries only the HTTP status or the exception class name, never headers or body text.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(f"Polymarket US POST outcome unknown: {reason}")
        self.reason = reason


class PolymarketUsLiveOrdersDisabledError(RuntimeError):
    """No ``PolymarketUsLiveOrderPermit`` was supplied; zero requests were sent."""


class PolymarketUsPaginationError(RuntimeError):
    """More pages than ``VENUE_US_MAX_POSITION_PAGES`` or a missing continuation cursor."""
