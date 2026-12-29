"""Errors of ``rivus.core.market_data.bar_stream.stream``."""

from __future__ import annotations

from rivus.core.market_data.bar_stream.shared.errors import SharedBarError


class StreamExcludedError(SharedBarError):
    """Raised at once, never after a wait: the recorded reason is in the message (parent log
    only)."""


class StreamNotProducedError(SharedBarError):
    """No producer declares this stream; the engine must not start without it."""


class StreamTooOldError(SharedBarError):
    """Seeded history ends before the stream's retention; joining would leave a gap."""
