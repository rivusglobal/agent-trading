"""Small value types and enums of ``rivus.adapters.polymarket.game_markets``."""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.market_data.closure.types import ClosureObjectKind


@dataclass(frozen=True)
class SportsObjectSpec:
    client: str
    kind: ClosureObjectKind
    source: str
    empty_version: int
