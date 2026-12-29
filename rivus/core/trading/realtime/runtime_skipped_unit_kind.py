"""Kinds of unit the realtime runner skips at runtime (SO-13)."""

from __future__ import annotations

from enum import StrEnum


class RuntimeSkippedUnitKind(StrEnum):
    """Status ``kind`` of a runtime-skipped unit."""

    FOLLOWED_MARKET = "followed_market"
    UNIVERSE_FILTER = "universe_filter"
