"""A league's ESPN scoreboard days as ``EspnGame`` rows."""

from __future__ import annotations

import logging
from datetime import date, timedelta

from rivus.adapters.espn.market_data.types import EspnDayFailure, EspnGame
from rivus.adapters.polymarket.game_markets.constant import (
    VENUE_SPORTS_BASE_URL,
    VENUE_UNAVAILABLE_DAY_BREAKER,
)
from rivus.adapters.polymarket.game_markets.fetch_failure import (
    classify_fetch_failure,
    describe_fetch_failure,
)
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.types import FetchFailureKind, ScoreboardTeamNameKey

logger = logging.getLogger(__name__)


def espn_scoreboard_games(
    league: LeagueSpec,
    first_day: date,
    last_day: date,
    get_json: JsonGet,
    unavailable: list[EspnDayFailure] | None = None,
) -> tuple[EspnGame, ...]:
    """The scoreboard of every day in ``[first_day, last_day]``, one request per day.

    Window contract with ``gamma_events_games``: the join's tier 2 reads the day BEFORE a slug
    date, so for Gamma slug dates in ``[a, b]`` the caller passes ``a - 1 day`` .. ``b + 1 day``
    here (S2b-2 owns that padding in one place). An empty ``events`` array is accepted as a
    quiet day; a wrong-empty day surfaces only as counted ``NO_ESPN_EVENT`` exclusions.

    A missing or failing day raises (a missing earlier-game event would let a later game's event
    be bound to the wrong slug, which no join rule can detect); so does a payload without an
    ``events`` array or an event without an id and two named competitors.

    SO-13: a caller that passes ``unavailable`` opts in to skipping a failing or garbled day
    instead: an ``OSError`` (a ``GameMarketFetchError``, a timeout, a reset, a ``requests``
    transport error), a payload without an events array or a malformed event appends an
    ``EspnDayFailure`` (typed kind and description) to that list, and the caller must drop every
    game it could have bound to the day (``join_games(unavailable_days=...)``). A 4xx other than
    408/425/429, and a refused URL, are a config-error day: they are skipped the same way, logged
    at ERROR, and never re-raised from this loop. The description is the typed kind, class and
    status, never the exception text (a URL, a credential or a token). After
    ``VENUE_UNAVAILABLE_DAY_BREAKER`` consecutive unavailable days the rest of the window is marked
    unavailable with no further request, and one warning carries that count. A day that is read,
    or an invalid payload, resets that streak. A config-error day does not: a 4xx is not evidence
    that ESPN is up. A caller that does not pass ``unavailable`` still raises on the first failing
    day.
    """
    url = f"{VENUE_SPORTS_BASE_URL}/{league.scoreboard_sport}/{league.scoreboard_league}/scoreboard"
    games: list[EspnGame] = []
    day = first_day
    consecutive_unavailable = 0
    while day <= last_day:
        if unavailable is not None and consecutive_unavailable >= VENUE_UNAVAILABLE_DAY_BREAKER:
            rest = 0
            while day <= last_day:
                unavailable.append(
                    EspnDayFailure(day, FetchFailureKind.UNAVAILABLE, "unavailable: breaker")
                )
                rest += 1
                day += timedelta(days=1)
            if rest:
                logger.warning(
                    "espn_unavailable_day_breaker",
                    extra={"remaining_days": rest},
                )
            break
        try:
            params = {"dates": day.strftime("%Y%m%d"), **dict(league.scoreboard_query_params)}
            payload = get_json(url, params)
            events = payload.get("events") if isinstance(payload, dict) else None
            if not isinstance(events, list):
                raise GameMarketFetchError(f"espn scoreboard {day} has no events array")
            day_games = [_game(event, day, league.team_name_key) for event in events]
        except OSError as exc:  # indeterministic I/O: a failing day is skipped only when opted in
            kind = classify_fetch_failure(exc)
            if unavailable is None:
                raise
            # Config errors (4xx other than 408/425/429, a refused URL) are a skipped day too.
            # The typed description never carries the exception text.
            unavailable.append(EspnDayFailure(day, kind, describe_fetch_failure(exc)))
            if kind is FetchFailureKind.UNAVAILABLE:
                consecutive_unavailable += 1
            elif kind is not FetchFailureKind.CONFIG_ERROR:
                # A config error is not evidence that ESPN is up, so the streak stays.
                consecutive_unavailable = 0
        else:
            games.extend(day_games)
            consecutive_unavailable = 0
        day += timedelta(days=1)
    return tuple(games)


def _game(event: object, day: date, key: ScoreboardTeamNameKey) -> EspnGame:
    if not isinstance(event, dict) or not isinstance(event.get("id"), str):
        raise GameMarketFetchError(f"espn scoreboard {day} event has no string id")
    competitions = event.get("competitions")
    competitors = (
        competitions[0].get("competitors")
        if isinstance(competitions, list) and competitions and isinstance(competitions[0], dict)
        else None
    )
    # One validated list, so the name set and the home team cannot disagree on a malformed entry.
    named = [
        c
        for c in (competitors if isinstance(competitors, list) else [])
        if isinstance(c, dict)
        and isinstance(c.get("team"), dict)
        and isinstance(c["team"].get(key), str)
    ]
    names = frozenset(c["team"][key] for c in named)
    if len(names) < 2:
        raise GameMarketFetchError(f"espn scoreboard {day} event {event['id']} lacks two teams")
    if len(names) > 2:
        raise GameMarketFetchError(
            f"espn scoreboard {day} event {event['id']} has {len(names)} teams, not 2"
        )
    homes = [c["team"][key] for c in named if c.get("homeAway") == "home"]
    if len(homes) != 1:
        raise GameMarketFetchError(
            f"espn scoreboard {day} event {event['id']} has {len(homes)} home teams, not 1"
        )
    return EspnGame(event["id"], day, names, homes[0])
