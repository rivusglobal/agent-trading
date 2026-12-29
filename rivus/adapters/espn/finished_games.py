"""How many games of a league ESPN reports finished, per scoreboard day."""

from __future__ import annotations

import datetime as dt

import requests

from rivus.adapters.espn.market_data.constant import ESPN_REQUEST_TIMEOUT_SECONDS, ESPN_USER_AGENT
from rivus.core.prediction_markets.game_market.league_table import LeagueSpec

_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/{sport}/{league}/scoreboard"
_PRESEASON = 1


def finished_game_counts(spec: LeagueSpec, start: dt.date, end: dt.date) -> dict[dt.date, int]:
    """Completed non-preseason games per day of ``[start, end]``; days with none are omitted."""
    url = _SCOREBOARD_URL.format(sport=spec.scoreboard_sport, league=spec.scoreboard_league)
    counts: dict[dt.date, int] = {}
    for offset in range((end - start).days + 1):
        day = start + dt.timedelta(days=offset)
        response = requests.get(
            url,
            params={**dict(spec.scoreboard_query_params), "dates": day.strftime("%Y%m%d")},
            headers={"User-Agent": ESPN_USER_AGENT},
            timeout=ESPN_REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        finished = sum(
            1
            for event in response.json()["events"]
            if event["status"]["type"]["completed"] and event["season"]["type"] != _PRESEASON
        )
        if finished:
            counts[day] = finished
    return counts
