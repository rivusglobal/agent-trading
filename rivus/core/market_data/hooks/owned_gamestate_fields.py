"""The declared names the engine serves from staged game state, never from the field catalog.

Closure materialization and the data fingerprint both exclude them through
:func:`catalog_declared_fields`, so the two cannot disagree.
"""

from __future__ import annotations

from typing import Iterable

from rivus.core.prediction_markets.game_market.gamestate_fields import SPORTS_GAMESTATE_FIELD_NAMES
from rivus.core.prediction_markets.game_market.nba_gamestate_fields import GAMESTATE_FIELD_NAMES

ENGINE_OWNED_GAMESTATE_FIELD_NAMES: frozenset[str] = frozenset(GAMESTATE_FIELD_NAMES) | frozenset(
    SPORTS_GAMESTATE_FIELD_NAMES
)


def catalog_declared_fields(required_fields: Iterable[str]) -> list[str]:
    """The declared names that must resolve through the field catalog, in declaration order."""
    return [name for name in required_fields if name not in ENGINE_OWNED_GAMESTATE_FIELD_NAMES]
