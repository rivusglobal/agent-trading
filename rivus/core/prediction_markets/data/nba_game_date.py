"""The Eastern date of an NBA game is the one in its slug, which ``produce_bars`` passes
to the data-quality validator; the UTC date of the first price can differ.
"""

from __future__ import annotations

from datetime import date

from rivus.core.prediction_markets.game_market.nba_slug import parse_game_slug

# NBA game ids are "00" + season-type digit + 2-digit season start year + sequence,
# e.g. "0022500710" = regular season 2025-26 game 710. Kept for callers that still
# name a season from a legacy id. It is not a game's calendar date.
_GAME_ID_LENGTH = 10
_SEASON_YEAR_SLICE = slice(3, 5)


def season_for_game_id(game_id: str) -> str:
    """Return the nba_api season string ("2025-26") encoded in a 10-digit ``game_id``."""
    if len(game_id) != _GAME_ID_LENGTH or not game_id.isdigit():
        raise ValueError(f"malformed NBA game_id {game_id!r}; expected 10 digits")
    start_yy = int(game_id[_SEASON_YEAR_SLICE])
    return f"{2000 + start_yy}-{(start_yy + 1) % 100:02d}"


def et_game_date(game_id: str) -> str:
    """The Eastern date in ``nba-{away}-{home}-YYYY-MM-DD``.

    Raises:
        ValueError: ``game_id`` is not that slug, or the date is not a real calendar day.
    """
    et_date = parse_game_slug(game_id)[2]
    try:
        date.fromisoformat(et_date)
    except ValueError as exc:
        raise ValueError(f"not an NBA game slug: {game_id!r}") from exc
    return et_date
