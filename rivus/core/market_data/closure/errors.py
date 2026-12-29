"""Errors of ``rivus.core.market_data.closure``."""

from __future__ import annotations


class UniverseTooPartialError(RuntimeError):
    """No instrument remains usable (or, for positions and events, more than
    ``SKIP_FRACTION_LIMIT`` was skipped or fewer than ``MIN_REMAINING_UNITS`` remain). The message
    lists the skipped units with their reasons."""
