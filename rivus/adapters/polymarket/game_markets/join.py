"""Join Polymarket game events to ESPN events.

A Polymarket event is a game only when its slug fullmatches ``<code>-<a>-<b>-YYYY-MM-DD`` (the
series also holds ``-first-td-scorer`` / ``-player-props`` sub-events). It joins the ESPN event with
the same full team-name set (abbreviations differ between the sources) listed on the scoreboard
day equal to the slug date (tier 1) or, only for games tier 1 left unmatched, the day before
(tier 2): the slug date is the Eastern day for some leagues and the UTC kickoff date for others.
Assignment is one-to-one: an ESPN event wanted by two games, or a game with several candidate
events, is AMBIGUOUS, and a tier-1 claim is never available to tier 2 (otherwise a cancelled game
binds to the previous day's game between the same teams). A game with a same-team event on BOTH
candidate days is AMBIGUOUS too and claims both events: back-to-back games of the same two teams
cannot be told apart by the slug date alone, and guessing would bind the earlier slug to the later
game. Nothing is guessed. Unmatched ESPN events are not reported.
"""

from __future__ import annotations

import calendar
import re
from collections import defaultdict
from collections.abc import Sequence
from datetime import date, timedelta

from rivus.adapters.espn.market_data.types import EspnDayFailure, EspnGame
from rivus.adapters.polymarket.game_markets.cbb_teams import canonical_cbb_team_name
from rivus.adapters.polymarket.game_markets.game_join_types import (
    ExcludedGame,
    ExclusionReason,
    GameMarketJoinResult,
    MatchedGame,
)
from rivus.adapters.polymarket.game_markets.types import GammaGame
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.types import FetchFailureKind

# Tier 1 looks on the slug date, tier 2 on the day before.
_DAY_OFFSETS = (0, 1)


def _canonical_team_names(league: LeagueSpec, names: frozenset[str]) -> frozenset[str]:
    if league.code != "cbb":
        return names
    canonical = frozenset(canon for name in names if (canon := canonical_cbb_team_name(name)))
    return canonical if len(canonical) == len(names) else frozenset()


def _slug_date(shape: re.Match[str] | None) -> date | None:
    """The slug's calendar date, or None for a non-game slug or an impossible date (never raises).

    The slug is untrusted external data: one malformed event is excluded, it must not abort the
    whole resolve. Years are 2000-2099 so ``date - 1 day`` cannot overflow.
    """
    if shape is None:
        return None
    year, month, day = (int(part) for part in shape.groups())
    if not 1 <= month <= 12 or not 1 <= day <= calendar.monthrange(year, month)[1]:
        return None
    return date(year, month, day)


def _screen_slugs(
    league: LeagueSpec, gamma: Sequence[GammaGame], unavailable_days: Sequence[EspnDayFailure]
) -> tuple[list[ExcludedGame], dict[str, tuple[GammaGame, date]]]:
    """Split ``gamma`` into excluded games (non-game slug, unavailable day) and pending games."""
    slug_shape = re.compile(
        rf"{re.escape(league.code)}-[a-z0-9]+-[a-z0-9]+-(20[0-9]{{2}})-([0-9]{{2}})-([0-9]{{2}})"
    )
    excluded: list[ExcludedGame] = []
    pending: dict[str, tuple[GammaGame, date]] = {}
    for game in gamma:
        slug_date = _slug_date(slug_shape.fullmatch(game.slug))
        if slug_date is None:
            excluded.append(ExcludedGame(game.slug, ExclusionReason.NOT_GAME_SLUG))
        elif near := [
            failure
            for failure in unavailable_days
            if abs((slug_date - failure.day).days) < len(_DAY_OFFSETS)
        ]:
            config_error = any(f.kind is FetchFailureKind.CONFIG_ERROR for f in near)
            excluded.append(
                ExcludedGame(
                    game.slug,
                    ExclusionReason.ESPN_CONFIG_ERROR
                    if config_error
                    else ExclusionReason.ESPN_DAY_UNAVAILABLE,
                )
            )
        else:
            pending[game.slug] = (
                GammaGame(game.slug, _canonical_team_names(league, game.team_names)),
                slug_date,
            )
    return excluded, pending


def _events_on(
    index: dict[tuple[date, frozenset[str]], set[str]],
    game: GammaGame,
    slug_date: date,
    offset: int,
) -> set[str]:
    return index.get((slug_date - timedelta(days=offset), game.team_names), set())


def _exclude_both_day_games(
    pending: dict[str, tuple[GammaGame, date]],
    index: dict[tuple[date, frozenset[str]], set[str]],
    excluded: list[ExcludedGame],
) -> set[str]:
    """Move games with a same-team event on both candidate days to ``excluded`` as AMBIGUOUS.

    Mutates ``pending`` and ``excluded``; returns the ESPN events those games claim.
    """
    claimed_events: set[str] = set()
    for slug, (game, slug_date) in list(pending.items()):
        on_both_days = [_events_on(index, game, slug_date, offset) for offset in _DAY_OFFSETS]
        if all(on_both_days) and len(set().union(*on_both_days)) > 1:
            excluded.append(ExcludedGame(slug, ExclusionReason.AMBIGUOUS))
            claimed_events.update(*on_both_days)
            del pending[slug]
    return claimed_events


def join_games(
    league: LeagueSpec,
    gamma: Sequence[GammaGame],
    espn: Sequence[EspnGame],
    unavailable_days: Sequence[EspnDayFailure] = (),
) -> GameMarketJoinResult:
    """Join ``gamma`` games of ``league`` to ``espn`` events; every Polymarket event is accounted
    for.

    ``unavailable_days`` are scoreboard days that could not be fetched (SO-13). A game whose slug
    date is within a day of one could bind (or fail to bind) through it, so it is excluded instead
    of being matched or mislabelled ``NO_ESPN_EVENT``: as ``ESPN_CONFIG_ERROR`` when a failed day
    near it was a config error (the louder reason wins), else ``ESPN_DAY_UNAVAILABLE``.
    """
    slugs = [game.slug for game in gamma]
    if len(set(slugs)) != len(slugs):
        raise ValueError("duplicate slug in the Polymarket events to join")
    excluded, pending = _screen_slugs(league, gamma, unavailable_days)

    # An event with no team names (and so a game with none) can never match.
    index: dict[tuple[date, frozenset[str]], set[str]] = defaultdict(set)
    home_by_event: dict[str, str] = {}
    for event in espn:
        canon_names = _canonical_team_names(league, event.team_names)
        if canon_names:
            index[(event.scoreboard_day, canon_names)].add(event.event_id)
            home_by_event[event.event_id] = event.home_name

    claimed_events = _exclude_both_day_games(pending, index, excluded)
    matched: list[MatchedGame] = []
    for offset in _DAY_OFFSETS:
        candidates = {
            slug: sorted(_events_on(index, game, slug_date, offset) - claimed_events)
            for slug, (game, slug_date) in pending.items()
        }
        wanted_by: dict[str, list[str]] = defaultdict(list)
        for slug, event_ids in candidates.items():
            for event_id in event_ids:
                wanted_by[event_id].append(slug)
        for slug, event_ids in candidates.items():
            if not event_ids:
                continue
            if len(event_ids) == 1 and len(wanted_by[event_ids[0]]) == 1:
                matched.append(MatchedGame(slug, event_ids[0], home_by_event[event_ids[0]]))
            else:
                excluded.append(ExcludedGame(slug, ExclusionReason.AMBIGUOUS))
            del pending[slug]
        claimed_events |= set(wanted_by)

    excluded.extend(ExcludedGame(slug, ExclusionReason.NO_ESPN_EVENT) for slug in pending)
    return GameMarketJoinResult(
        matched=tuple(sorted(matched, key=lambda m: m.slug)),
        excluded=tuple(sorted(excluded, key=lambda e: e.slug)),
    )
