"""Errors of ``rivus.core.market_data.bar_stream.bar``."""

from __future__ import annotations

from rivus.core.market_data.bar_stream.shared.errors import SharedBarError


class BarSeedError(SharedBarError):
    """The vendor failed after the bounded retries, or returned nothing or unusable candles."""


class BarStreamDecodeError(SharedBarError, ValueError):
    """Wrong type, missing or unknown key, out-of-range value or oversized payload."""


class BarStreamWireError(SharedBarError):
    """Truncated, oversized, unknown or malformed frame, a stalled frame, or the peer's EOF."""
