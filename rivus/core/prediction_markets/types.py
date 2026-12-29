"""Small value types and enums of ``rivus.core.prediction_markets``."""

from __future__ import annotations

from enum import StrEnum


class MarketOrderTtlRule(StrEnum):
    """``LIVE_FILL_TIMEOUT``: ``ttl_bars = max(1, ceil(fill_timeout_seconds / bar seconds))``
    with matching event-time ``expires_at`` (``created_at + ttl_bars * bar seconds``), mirroring
    the live adapter's fill-poll horizon on both dense and sparse tapes. ``GTC``: TTL 0 and no
    fill-timeout ``expires_at``, retried every own bar until filled or cancelled."""

    LIVE_FILL_TIMEOUT = "live_fill_timeout"
    GTC = "gtc"


class TradabilitySource(StrEnum):
    """``NONE`` means no source today: orders stay GTC on that family."""

    CONTRACT_EXPIRY = "contract_expiry"
    GAME_RESOLUTION = "game_resolution"
    NONE = "none"
