"""Small value types and enums of ``rivus.adapters.polymarket.game_markets``."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GammaGame:
    """``slug`` and the full names of the event's teams (``teams[].name`` of the Gamma event)."""

    slug: str
    team_names: frozenset[str]
