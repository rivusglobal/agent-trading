"""ESPN tennis scoreboard: singles match game/set state and the join to Polymarket tennis slugs.

ESPN carries status, per-player per-set game counts (with tiebreak points) and, only while a
match is live, a ``possession`` flag naming the server. It carries no point score and no event
timestamps, so a state is stamped at the time this client observed it.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from enum import IntEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from rivus.adapters.espn.constant import (
    ESPN_TENNIS_GAMES_P1,
    ESPN_TENNIS_GAMES_P2,
    ESPN_TENNIS_IN_TIEBREAK,
    ESPN_TENNIS_JOIN_DAY_TOLERANCE,
    ESPN_TENNIS_SERVER,
    ESPN_TENNIS_SET_NO,
    ESPN_TENNIS_SETS_WON_P1,
    ESPN_TENNIS_SETS_WON_P2,
    ESPN_TENNIS_SINGLES_GROUPING_SLUGS,
    ESPN_TENNIS_STATUS,
    ESPN_TENNIS_TIEBREAK_GAMES,
    ESPN_TENNIS_TIEBREAK_P1,
    ESPN_TENNIS_TIEBREAK_P2,
)
from rivus.adapters.kalshi.market_data.sports_matcher import normalize_tennis_player_tokens
from rivus.adapters.kalshi.market_data.types import ParsedTennisSlug
from rivus.adapters.polymarket.game_markets.constant import VENUE_SPORTS_BASE_URL
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.prediction_markets.game_market.json_get import JsonGet

logger = logging.getLogger(__name__)


class EspnTennisParseError(ValueError):
    """A singles competition on the ESPN tennis scoreboard that is malformed."""


class TennisStatus(IntEnum):
    PRE = 0
    IN = 1
    POST = 2


_STATUS_BY_STATE: dict[str, TennisStatus] = {
    "pre": TennisStatus.PRE,
    "in": TennisStatus.IN,
    "post": TennisStatus.POST,
}


class _Wire(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True)


class _Linescore(_Wire):
    value: float
    tiebreak: int | None = None
    winner: bool | None = None


class _Athlete(_Wire):
    display_name: str = Field(alias="displayName")


class _CuratedRank(_Wire):
    current: int | None = None


class _Round(_Wire):
    display_name: str = Field(alias="displayName")


class _Competitor(_Wire):
    home_away: str = Field(alias="homeAway")
    curated_rank: _CuratedRank | None = Field(default=None, alias="curatedRank")
    possession: bool | None = None
    linescores: tuple[_Linescore, ...] = ()
    athlete: _Athlete | None = None


class _StatusType(_Wire):
    state: Literal["pre", "in", "post"]


class _Status(_Wire):
    type: _StatusType


class _Competition(_Wire):
    id: str
    start: datetime | None = Field(default=None, alias="date")
    status: _Status
    round: _Round | None = None
    competitors: tuple[_Competitor, ...] = ()


class _GroupingKind(_Wire):
    slug: str


class _Grouping(_Wire):
    grouping: _GroupingKind
    competitions: tuple[dict[str, object], ...]


class _Event(_Wire):
    groupings: tuple[_Grouping, ...] = ()


class _Scoreboard(_Wire):
    events: tuple[_Event, ...]


@dataclass(frozen=True)
class TennisPlayerState:
    name: str
    games_by_set: tuple[int, ...]
    tiebreak_by_set: tuple[int | None, ...]
    sets_won: int
    serving: bool | None
    seed: int | None = None


@dataclass(frozen=True)
class TennisMatchState:
    tour: str
    competition_id: str
    start_utc: datetime
    status: TennisStatus
    players: tuple[TennisPlayerState, TennisPlayerState]
    round_label: str | None = None


def _player(competitor: _Competitor, name: str) -> TennisPlayerState:
    sets = competitor.linescores
    return TennisPlayerState(
        name=name,
        games_by_set=tuple(int(s.value) for s in sets),
        tiebreak_by_set=tuple(s.tiebreak for s in sets),
        sets_won=sum(1 for s in sets if s.winner),
        serving=competitor.possession,
        seed=None if competitor.curated_rank is None else competitor.curated_rank.current,
    )


def parse_tennis_scoreboard(
    payload: dict[str, JsonValue], tour: str
) -> tuple[TennisMatchState, ...]:
    """Every singles match of one ESPN tennis scoreboard payload; doubles are skipped."""
    board = _Scoreboard.model_validate(payload)
    matches: list[TennisMatchState] = []
    for event in board.events:
        for grouping in event.groupings:
            if grouping.grouping.slug not in ESPN_TENNIS_SINGLES_GROUPING_SLUGS:
                continue
            for raw in grouping.competitions:
                comp = _Competition.model_validate(raw)
                named = [_player(c, c.athlete.display_name) for c in comp.competitors if c.athlete]
                if comp.start is None or len(comp.competitors) != 2 or len(named) != 2:
                    logger.info("espn_tennis_competition_not_playable", extra={"id": comp.id})
                    continue
                first, second = named
                if len(first.games_by_set) != len(second.games_by_set):
                    logger.warning("espn_tennis_unequal_set_counts", extra={"id": comp.id})
                    continue
                matches.append(
                    TennisMatchState(
                        tour=tour,
                        competition_id=comp.id,
                        start_utc=comp.start,
                        status=_STATUS_BY_STATE[comp.status.type.state],
                        players=(first, second),
                        round_label=None if comp.round is None else comp.round.display_name,
                    )
                )
    return tuple(matches)


def fetch_tennis_scoreboard(
    tour: str, day: date | None, get_json: JsonGet
) -> tuple[TennisMatchState, ...]:
    """One tour's scoreboard for ``day`` (ESPN's current day when ``None``)."""
    params = {} if day is None else {"dates": day.strftime("%Y%m%d")}
    payload = get_json(f"{VENUE_SPORTS_BASE_URL}/tennis/{tour}/scoreboard", params)
    if not isinstance(payload, dict):
        raise EspnTennisParseError(f"espn tennis {tour} scoreboard is not an object")
    return parse_tennis_scoreboard(payload, tour)


def _surname_starts(player: TennisPlayerState) -> tuple[str, ...]:
    tokens = normalize_tennis_player_tokens(player.name)
    return tuple("".join(tokens[i:]) for i in range(1, len(tokens)))


def _is_slug_token_of(token: str, player: TennisPlayerState) -> bool:
    return any(start.startswith(token) for start in _surname_starts(player))


def join_slug(
    parsed: ParsedTennisSlug, matches: Sequence[TennisMatchState]
) -> TennisMatchState | None:
    """The one ESPN match whose players carry both slug surname tokens, first token = player 1.

    The returned match has its players reordered so ``players[0]`` is the first slug token.
    No match, or more than one (a rematch inside the day tolerance), is ``None``.
    """
    tolerance = timedelta(days=ESPN_TENNIS_JOIN_DAY_TOLERANCE)
    found: list[TennisMatchState] = []
    for match in matches:
        if match.tour != parsed.tour_code:
            continue
        if abs(match.start_utc.date() - parsed.match_date) > tolerance:
            continue
        a, b = match.players
        for p1, p2 in ((a, b), (b, a)):
            if _is_slug_token_of(parsed.first_slug_token, p1) and _is_slug_token_of(
                parsed.second_slug_token, p2
            ):
                found.append(replace(match, players=(p1, p2)))
    return found[0] if len(found) == 1 else None


def state_values(match: TennisMatchState) -> dict[str, float]:
    """The ten state fields of one joined match (``nan`` where ESPN gives no value)."""
    p1, p2 = match.players
    set_no = len(p1.games_by_set)
    live = match.status is TennisStatus.IN
    games = (p1.games_by_set[-1], p2.games_by_set[-1]) if set_no else (0, 0)
    tiebreaks = (p1.tiebreak_by_set[-1], p2.tiebreak_by_set[-1]) if set_no else (None, None)
    in_tiebreak = live and (
        any(t is not None for t in tiebreaks)
        or (games[0] == games[1] and games[0] >= ESPN_TENNIS_TIEBREAK_GAMES)
    )
    server = math.nan
    if live and bool(p1.serving) != bool(p2.serving):
        server = 1.0 if p1.serving else 2.0
    return {
        ESPN_TENNIS_STATUS: float(match.status),
        ESPN_TENNIS_SET_NO: float(set_no),
        ESPN_TENNIS_GAMES_P1: float(games[0]),
        ESPN_TENNIS_GAMES_P2: float(games[1]),
        ESPN_TENNIS_SETS_WON_P1: float(p1.sets_won),
        ESPN_TENNIS_SETS_WON_P2: float(p2.sets_won),
        ESPN_TENNIS_IN_TIEBREAK: float(in_tiebreak),
        ESPN_TENNIS_TIEBREAK_P1: math.nan if tiebreaks[0] is None else float(tiebreaks[0]),
        ESPN_TENNIS_TIEBREAK_P2: math.nan if tiebreaks[1] is None else float(tiebreaks[1]),
        ESPN_TENNIS_SERVER: server,
    }
