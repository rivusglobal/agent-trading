"""Polymarket's series and tag ids for a league, read from the live ``/sports`` listing."""

from __future__ import annotations

from typing import Any

from rivus.core.prediction_markets.game_market.constant import GAMMA_BASE_URL
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec


def gamma_tag_id(league: LeagueSpec, get_json: JsonGet) -> str:
    """The Gamma tag id of ``league`` (``primaryTagId``), which spans every season's series.

    ``/sports`` lists only the current season's series, so a past-season window must be read by
    tag. Raises ``GameMarketFetchError`` like ``gamma_series_id``.
    """
    tag = _sports_row(league, get_json).get("primaryTagId")
    if not isinstance(tag, int) or isinstance(tag, bool) or tag <= 0:
        raise GameMarketFetchError(f"gamma /sports row for {league.code!r} has no tag id")
    return str(tag)


def gamma_series_id(league: LeagueSpec | VenueOnlyLeagueSpec, get_json: JsonGet) -> str:
    """The Gamma ``series`` id of ``league`` (its ``sport`` code); not copied into the table.

    Raises ``GameMarketFetchError`` when the listing is not an array or has no row for the league
    (or one without a series id): a league in our table that Polymarket does not list is an error.
    """
    series = _sports_row(league, get_json).get("series")
    if not isinstance(series, str) or not series.isascii() or not series.isdigit():
        raise GameMarketFetchError(f"gamma /sports row for {league.code!r} has no series id")
    return series


def _sports_row(league: LeagueSpec | VenueOnlyLeagueSpec, get_json: JsonGet) -> dict[str, Any]:
    listing = get_json(f"{GAMMA_BASE_URL}/sports", {})
    if not isinstance(listing, list):
        raise GameMarketFetchError("gamma /sports is not an array")
    rows: list[dict[str, Any]] = [
        row for row in listing if isinstance(row, dict) and row.get("sport") == league.code
    ]
    if len(rows) != 1:
        raise GameMarketFetchError(f"gamma /sports has {len(rows)} rows for {league.code!r}")
    return rows[0]
