"""Errors of ``rivus.adapters.polymarket_us.stream``."""

from __future__ import annotations


class PolymarketUsWsProtocolError(RuntimeError):
    """Structural description only; never the raw frame text (it could echo credentials)."""
