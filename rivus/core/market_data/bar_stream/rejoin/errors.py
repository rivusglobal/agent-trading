"""Errors of ``rivus.core.market_data.bar_stream.rejoin``."""

from __future__ import annotations

from rivus.core.market_data.bar_stream.shared.errors import SharedBarError


class RejoinReplayError(SharedBarError):
    """The replayed bar at the held cursor is missing (a gap) or differs from the held bar."""
