"""A league's Polymarket games in a slug-date window, joined to ESPN."""

from __future__ import annotations

from datetime import date, timedelta

from rivus.adapters.espn.market_data.scoreboard_games import espn_scoreboard_games
from rivus.adapters.espn.market_data.types import EspnDayFailure
from rivus.adapters.espn.market_data.window_outcome import report_espn_window
from rivus.adapters.polymarket.game_markets.events_games import fetch_league_gamma_events
from rivus.adapters.polymarket.game_markets.game_join_types import ExcludedGame, MatchedGame
from rivus.adapters.polymarket.game_markets.join import join_games
from rivus.core.prediction_markets.game_market.constant import VENUE_WINDOW_PAD_DAYS
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec

_SLUG_DATE_CHARS = len("YYYY-MM-DD")


def join_game_window(
    league: LeagueSpec, first_day: date, last_day: date, get_json: JsonGet
) -> tuple[tuple[MatchedGame, ...], tuple[ExcludedGame, ...]]:
    """Fetch Gamma and ESPN (sequentially), join them, keep games dated in ``[first_day,
    last_day]``.

    The Gamma fetchers raise ``GameMarketFetchError`` rather than return a partial window. SO-13:
    a Gamma event with no slug or a repeated one is excluded and counted (``GAMMA_EVENT_NO_SLUG`` /
    ``GAMMA_DUPLICATE_SLUG``), failing only past the universe skip limit. One failing ESPN day does
    not abort the resolve: the games within a day of an unavailable day are ``ESPN_DAY_UNAVAILABLE``
    (or ``ESPN_CONFIG_ERROR``), and five consecutive unavailable days trip the breaker. A matched
    slug always ends in a validated ``-YYYY-MM-DD`` (the join's slug rule).
    Matched games are sorted by slug. It makes no claim about stored bars.
    """
    pad = timedelta(days=VENUE_WINDOW_PAD_DAYS)
    gamma = fetch_league_gamma_events(league, first_day, last_day, get_json)
    unavailable_days: list[EspnDayFailure] = []
    espn = espn_scoreboard_games(
        league, first_day - pad, last_day + pad, get_json, unavailable_days
    )
    joined = join_games(league, gamma.games, espn, unavailable_days)
    report_espn_window(league, first_day, last_day, unavailable_days, joined)
    in_range = tuple(
        sorted(
            (match for match in joined.matched if first_day <= _slug_day(match.slug) <= last_day),
            key=lambda match: match.slug,
        )
    )
    excluded = tuple(sorted((*joined.excluded, *gamma.excluded), key=lambda e: e.slug))
    return in_range, excluded


def _slug_day(slug: str) -> date:
    return date.fromisoformat(slug[-_SLUG_DATE_CHARS:])
