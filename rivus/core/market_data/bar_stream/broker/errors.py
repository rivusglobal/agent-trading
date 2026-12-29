"""Errors of ``rivus.core.market_data.bar_stream.broker``."""

from __future__ import annotations

from rivus.core.market_data.bar_stream.shared.errors import SharedBarError


class NatsConnectError(SharedBarError):
    """Connecting to the NATS servers failed or timed out."""
