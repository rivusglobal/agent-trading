"""Constants of ``rivus.adapters.polymarket``."""

from __future__ import annotations

POLYMARKET_PREFIX = "polymarket:"
NBA_PREFIX = "polymarket_nba:"
NBA_INSTRUMENT_PREFIX = NBA_PREFIX
# Storage key prefix of the per-game NBA bar files.
NBA_BAR_KEY_PREFIX = "bar/polymarket_nba_"
SPORTS_PREFIX = "polymarket_sports:"
US_PREFIX = "polymarket_us:"
EVENT_PREFIX = "polymarket:event:"


def instrument_id_for_game(game_id: str) -> str:
    return f"{NBA_INSTRUMENT_PREFIX}{game_id}"
