"""A Polymarket-only league's game read from its Gamma event alone.

Tennis has no ESPN join: the two players, the kickoff and the YES token all come from the Gamma
event. YES is the player Gamma lists with ``ordering == "home"`` (the first moneyline outcome in
every live atp/wta event checked); an event without exactly one home and one other player raises
rather than guessing. The slug is the identity (a rematch has its own slug), and the kickoff is the
moneyline's ``gameStartTime`` (the slug date can be a day before the real start).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date

from rivus.adapters.polymarket.game_markets.events_games import gamma_series_events_games
from rivus.adapters.polymarket.game_markets.fetch_gamma_event import fetch_gamma_event
from rivus.adapters.polymarket.game_markets.game_join_types import ExcludedGame, ExclusionReason
from rivus.adapters.polymarket.game_markets.moneyline_fields import (
    moneyline_flag,
    moneyline_tick,
    moneyline_utc,
)
from rivus.adapters.polymarket.game_markets.read_moneyline_tokens import (
    moneyline_market,
    tokens_for_labels,
)
from rivus.adapters.polymarket.game_markets.series_id import gamma_series_id
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.prediction_markets.game_market.constant import (
    GAME_MARKET_INSTRUMENT_PREFIX,
    GAMMA_BASE_URL,
    GAMMA_EVENTS_MAX_PAGES,
    GAMMA_EVENTS_PAGE_SIZE,
)
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.game_slug_league import (
    is_line_market_slug,
    slug_date,
)
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.types import LiveGame, MoneylineTokens
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec

_HOME_ORDERING = "home"


def open_polymarket_only_events(
    league: VenueOnlyLeagueSpec, get_json: JsonGet
) -> tuple[dict[str, JsonValue], ...]:
    """Every not-yet-closed Gamma event of the league's series, paged by id.

    The listing is not windowed by date: a tennis event's ``endDate`` is a week after its start
    and its slug date can trail the real start, so a date window would drop or add games. Raises
    ``GameMarketFetchError`` for a non-array page, a repeated slug or a listing past the page cap.
    """
    series_id = gamma_series_id(league, get_json)
    events: dict[str, dict[str, JsonValue]] = {}
    for page in range(GAMMA_EVENTS_MAX_PAGES):
        rows = get_json(
            f"{GAMMA_BASE_URL}/events",
            {
                "series_id": series_id,
                "closed": "false",
                "order": "id",
                "ascending": "true",
                "limit": str(GAMMA_EVENTS_PAGE_SIZE),
                "offset": str(page * GAMMA_EVENTS_PAGE_SIZE),
            },
        )
        if not isinstance(rows, list) or len(rows) > GAMMA_EVENTS_PAGE_SIZE:
            raise GameMarketFetchError(
                f"gamma /events open page of {league.code!r} is not an array of at most "
                f"{GAMMA_EVENTS_PAGE_SIZE} rows",
                check="page_shape",
            )
        for row in rows:
            slug = row.get("slug") if isinstance(row, dict) else None
            if not isinstance(row, dict) or not isinstance(slug, str) or slug in events:
                raise GameMarketFetchError(
                    f"gamma /events open page of {league.code!r} has a row with no slug or a "
                    "repeated slug",
                    check="slug",
                )
            events[slug] = row
        if len(rows) < GAMMA_EVENTS_PAGE_SIZE:
            return tuple(events.values())
    raise GameMarketFetchError(
        f"gamma /events open listing of {league.code!r} needs more than {GAMMA_EVENTS_MAX_PAGES} "
        "pages",
        check="too_many_pages",
    )


def read_polymarket_only_game(
    event: Mapping[str, JsonValue], league: VenueOnlyLeagueSpec
) -> LiveGame:
    """The game of one Gamma event: tokens (home player YES), kickoff, tick, ``closed``.

    Raises ``GameMarketFetchError`` for a slug that is not ``<code>-<a>-<b>-YYYY-MM-DD`` of this
    league or any missing, repeated or malformed field.
    """
    slug = event.get("slug")
    if not isinstance(slug, str) or not re.fullmatch(
        rf"{re.escape(league.code)}-[a-z0-9]+-[a-z0-9]+-20[0-9]{{2}}-[0-9]{{2}}-[0-9]{{2}}", slug
    ):
        raise GameMarketFetchError(
            f"{slug!r} is not a {league.code} game slug", check="not_game_slug"
        )
    market = moneyline_market(event, slug)
    return LiveGame(
        slug=slug,
        instrument_id=f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}",
        tokens=read_polymarket_only_tokens(event, slug),
        kickoff=moneyline_utc(market, "gameStartTime", slug),
        tick_size=moneyline_tick(market, slug),
        neg_risk=moneyline_flag(market, "negRisk", slug),
        gamma_market_row=market,
        closed=moneyline_flag(market, "closed", slug),
    )


def fetch_polymarket_only_game(
    slug: str, league: VenueOnlyLeagueSpec, get_json: JsonGet
) -> LiveGame:
    """The current state of one tracked game, re-read by slug."""
    return read_polymarket_only_game(fetch_gamma_event(slug, get_json), league)


def venue_only_game_window(
    league: VenueOnlyLeagueSpec, first_day: date, last_day: date, get_json: JsonGet
) -> tuple[tuple[str, ...], tuple[ExcludedGame, ...]]:
    """Every conforming game slug of ``league`` dated inside ``[first_day, last_day]``, from Gamma
    alone (no ESPN call).

    Non-game slugs (props, futures, older ``-vs-`` formats) are counted as ``NOT_GAME_SLUG``;
    no-slug and duplicate-slug Gamma rows stay counted from :func:`gamma_series_events_games`.
    """
    series_id = gamma_series_id(league, get_json)
    gamma = gamma_series_events_games(series_id, first_day, last_day, get_json)
    prefix = f"{league.code}-"
    in_range: list[str] = []
    non_game: list[ExcludedGame] = []
    for game in gamma.games:
        day = (
            slug_date(game.slug)
            if game.slug.startswith(prefix) and not is_line_market_slug(game.slug)
            else None
        )
        if day is None:
            non_game.append(ExcludedGame(game.slug, ExclusionReason.NOT_GAME_SLUG))
        elif first_day <= day <= last_day:
            in_range.append(game.slug)
    excluded = tuple(sorted((*gamma.excluded, *non_game), key=lambda e: e.slug))
    return tuple(sorted(in_range)), excluded


def read_polymarket_only_tokens(event: Mapping[str, JsonValue], slug: str) -> MoneylineTokens:
    """YES token for the player Gamma marks ``ordering == 'home'`` and NO for the other player."""
    teams = event.get("teams")
    names = [
        str(team["name"])
        for team in (teams if isinstance(teams, list) else [])
        if isinstance(team, dict) and isinstance(team.get("name"), str)
    ]
    homes = [
        str(team["name"])
        for team in (teams if isinstance(teams, list) else [])
        if isinstance(team, dict)
        and isinstance(team.get("name"), str)
        and team.get("ordering") == _HOME_ORDERING
    ]
    if len(names) != 2 or len(homes) != 1 or names[0] == names[1]:
        raise GameMarketFetchError(
            f"{slug!r}: need two distinct named players and exactly one with ordering "
            f"{_HOME_ORDERING!r}, got {len(names)} and {len(homes)}",
            check="teams_home",
        )
    away = next(name for name in names if name != homes[0])
    return tokens_for_labels(event, homes[0], away, slug)
