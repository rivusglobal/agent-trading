"""Side — the trade direction enum for a :class:`TradingIntent`."""

from __future__ import annotations

from enum import StrEnum


class Side(StrEnum):
    """Direction of a target position."""

    LONG = "long"
    SHORT = "short"
    FLAT = "flat"
