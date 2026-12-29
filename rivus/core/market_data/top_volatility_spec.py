"""How many names a top-volatility universe keeps and over how many sessions it ranks them."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TopVolatilitySpec:
    top_n: int
    lookback_sessions: int
