"""Errors of ``rivus.core.market_data.bar_stream.shared``."""

from __future__ import annotations


class SharedBarError(RuntimeError):
    """A shared-bar store invariant was violated."""
