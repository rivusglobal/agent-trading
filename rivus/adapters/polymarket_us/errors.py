"""Errors of ``rivus.adapters.polymarket_us``."""

from __future__ import annotations


class PolymarketUsRateLimitError(RuntimeError):
    """Every attempt for one request was rate limited (HTTP 429)."""
