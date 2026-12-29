"""The leagues a paper/live engine's ``game_market`` filters declare."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rivus.core.prediction_markets.game_market.constant import GAME_MARKET_ASSET_CLASS
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.league_table import (
    VENUE_ONLY_LEAGUE_BY_CODE,
    league_spec,
    venue_only_league_spec,
)
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec


def _declared_codes(prediction_universes: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """Each declared league code once, in declaration order.

    A live feed reads only the league: the backtest's ``start_date``/``end_date`` bound a run that
    resolves its games up front and mean nothing to a feed that tracks games as they come. A filter
    without a string ``league`` raises ``ValueError``.
    """
    codes: dict[str, None] = {}
    for filt in prediction_universes:
        if str(filt.get("asset_class") or "").strip().lower() != GAME_MARKET_ASSET_CLASS:
            continue
        code = filt.get("league")
        if not isinstance(code, str) or not code:
            raise ValueError(f"game_market filter needs a string 'league', got {code!r}")
        codes.setdefault(code, None)
    return tuple(codes)


def game_market_leagues(
    prediction_universes: Sequence[Mapping[str, object]],
) -> tuple[LeagueSpec, ...]:
    """The declared leagues joined to the sports scoreboard; an unlisted league raises
    ``UnknownLeagueError``."""
    return tuple(
        league_spec(code)
        for code in _declared_codes(prediction_universes)
        if code not in VENUE_ONLY_LEAGUE_BY_CODE
    )


def game_market_venue_only_leagues(
    prediction_universes: Sequence[Mapping[str, object]],
) -> tuple[VenueOnlyLeagueSpec, ...]:
    """The declared leagues tracked from the prediction venue alone (tennis)."""
    return tuple(
        venue_only_league_spec(code)
        for code in _declared_codes(prediction_universes)
        if code in VENUE_ONLY_LEAGUE_BY_CODE
    )
