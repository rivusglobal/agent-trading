"""Join one league's Polymarket games to ESPN for a date window, with each ESPN home team name."""

from __future__ import annotations

from datetime import date, timedelta

from rivus.adapters.espn.market_data.scoreboard_games import espn_scoreboard_games
from rivus.adapters.espn.market_data.types import EspnDayFailure
from rivus.adapters.espn.market_data.window_outcome import (
    report_espn_window,
    require_usable_espn_window,
)
from rivus.adapters.polymarket.game_markets.events_games import fetch_league_gamma_events
from rivus.adapters.polymarket.game_markets.game_join_types import GameMarketJoinResult
from rivus.adapters.polymarket.game_markets.join import join_games
from rivus.core.prediction_markets.game_market.constant import VENUE_WINDOW_PAD_DAYS
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec


def join_league_window(
    league: LeagueSpec, first_day: date, last_day: date, get_json: JsonGet
) -> tuple[GameMarketJoinResult, dict[str, str]]:
    """The join of the window's Gamma games to ESPN, and ``{matched slug: ESPN home team name}``.

    The one home-team join: bar ingest and settlement-spec materialization both call it, so the
    YES token (the home team's) is chosen from the same names. Raises ``GameMarketFetchError``
    when Gamma cannot be read whole. SO-13: a failing ESPN day, including a 4xx/config error, does
    not abort the join. Games within a day of an unavailable day are ``ESPN_DAY_UNAVAILABLE``;
    games within a day of a config error are ``ESPN_CONFIG_ERROR``. Five consecutive unavailable
    days mark the rest of the window the same way with no further request. The join raises only
    when no game matched and the scoreboard is the cause: Gamma games left unmatched or
    unchecked, or every day a config error (``require_usable_espn_window``). The message is the
    ``scoreboard days failed:`` summary, and that summary never carries a vendor URL, credential
    or token.
    """
    pad = timedelta(days=VENUE_WINDOW_PAD_DAYS)
    gamma = fetch_league_gamma_events(league, first_day, last_day, get_json)
    unavailable_days: list[EspnDayFailure] = []
    espn = espn_scoreboard_games(
        league, first_day - pad, last_day + pad, get_json, unavailable_days
    )
    joined = join_games(league, gamma.games, espn, unavailable_days)
    report_espn_window(league, first_day, last_day, unavailable_days, joined)
    require_usable_espn_window(league, first_day, last_day, unavailable_days, joined)
    joined = GameMarketJoinResult(
        joined.matched,
        tuple(sorted((*joined.excluded, *gamma.excluded), key=lambda e: e.slug)),
    )
    home_by_event = {game.event_id: game.home_name for game in espn}
    return joined, {m.slug: home_by_event[m.espn_event_id] for m in joined.matched}
