"""THE owner of "find the Polymarket NBA event of this game".

Polymarket's slug date is not a function of the schedule (ET date or UTC tip-off date), so
it is never guessed: events of the ET day (``eventDate``, the instrument id's date) are
listed and matched on the two tricodes in the slug. A candidate needs a moneyline market
whose outcomes map to exactly the two teams. Exactly one resolves the game; none or several
raise ``NbaEventResolutionError`` (never a pick).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable

from rivus.adapters.polymarket.game_markets.nba_day_listings import ACTIVE_DAY_LISTINGS, GammaGet
from rivus.adapters.polymarket.game_markets.nba_errors import (
    NbaEventResolutionError,
    NbaListingMalformedError,
)
from rivus.adapters.polymarket.game_markets.nba_outcomes import parse_gamma_outcomes
from rivus.adapters.polymarket.game_markets.nba_teams import match_tricode
from rivus.core.market_data.constant import (
    GAMMA_DAY_WINDOW_END_HOUR_UTC,
    GAMMA_EVENTS_PAGE_LIMIT,
    GAMMA_NBA_TAG_SLUG,
)
from rivus.core.prediction_markets.data.constant import GameMarketSkipReason
from rivus.core.prediction_markets.game_market.nba_slug import is_game_slug, parse_game_slug


@dataclass(frozen=True)
class NbaGameEvent:
    slug: str
    event: dict
    moneyline_market: dict


def fetch_day_events(et_date: str, gamma_get: GammaGet) -> tuple[dict, ...]:
    """Every Gamma NBA event alive on the ET day ``et_date`` (open and closed).

    A playoff event's ``endDate`` is a series-style date days after the game, so the window is not
    bounded by end date.
    """
    next_day = date.fromisoformat(et_date) + timedelta(days=1)
    events: list[dict] = []
    offset = 0
    while True:
        page = gamma_get(
            "/events",
            {
                "tag_slug": GAMMA_NBA_TAG_SLUG,
                "end_date_min": f"{et_date}T00:00:00Z",
                "start_date_max": f"{next_day}T{GAMMA_DAY_WINDOW_END_HOUR_UTC:02d}:00:00Z",
                "limit": GAMMA_EVENTS_PAGE_LIMIT,
                "offset": offset,
            },
        )
        if not isinstance(page, list) or not all(isinstance(e, dict) for e in page):
            raise NbaListingMalformedError(et_date, "not a list of events")
        if not all(isinstance(e.get("slug"), str) for e in page):
            raise NbaListingMalformedError(et_date, "an event has no string slug")
        events.extend(page)
        if len(page) < GAMMA_EVENTS_PAGE_LIMIT:
            return tuple(events)
        offset += GAMMA_EVENTS_PAGE_LIMIT


def _moneyline_markets(event: dict, slug: str, away: str, home: str) -> list[dict]:
    """Markets titled like the event whose two outcomes are exactly this game's teams."""
    title, markets = event.get("title"), event.get("markets")
    if not isinstance(title, str) or not isinstance(markets, list):
        return []
    found = []
    for market in markets:
        if not isinstance(market, dict) or market.get("question") != title:
            continue
        outcomes = parse_gamma_outcomes(market.get("outcomes"), slug)
        teams = {match_tricode(outcome).team_id for outcome in outcomes}
        if len(outcomes) == 2 and teams == {away, home}:
            found.append(market)
    return found


def select_game_event(events: Iterable[dict], away: str, home: str, et_date: str) -> NbaGameEvent:
    """The one event of ``away`` @ ``home`` on ET ``et_date`` among ``events`` (see module doc)."""
    away, home = away.upper(), home.upper()
    seen: list[str] = []
    qualified: dict[object, NbaGameEvent] = {}
    for event in events:
        slug = event.get("slug") if isinstance(event, dict) else None
        if not isinstance(slug, str) or not is_game_slug(slug):
            continue
        if parse_game_slug(slug)[:2] != (away, home) or event.get("eventDate") != et_date:
            continue
        seen.append(slug)
        for market in _moneyline_markets(event, slug, away, home):
            qualified[(slug, market.get("conditionId"))] = NbaGameEvent(slug, event, market)
    if len(qualified) == 1:
        return next(iter(qualified.values()))
    reason = (
        GameMarketSkipReason.AMBIGUOUS_EVENT
        if qualified
        else GameMarketSkipReason.NO_MONEYLINE_EVENT
    )
    slugs = (
        tuple(sorted({g.slug for g in qualified.values()})) if qualified else tuple(sorted(seen))
    )
    raise NbaEventResolutionError(reason, away, home, et_date, slugs)


def resolve_game_event(away: str, home: str, et_date: str, gamma_get: GammaGet) -> NbaGameEvent:
    """List the ET day's Gamma events (once per day inside a job's listings) and select the
    game's."""
    listings = ACTIVE_DAY_LISTINGS.get()
    if listings is None:
        events = fetch_day_events(et_date, gamma_get)
    else:
        events = listings.events(et_date, gamma_get)
    return select_game_event(events, away, home, et_date)
