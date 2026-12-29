"""Pre-tipoff rolling plus-minus of the previous game's starters, from completed box scores.

Every input is a game of the same season that tipped off before ``tipoff - 3h``; the target
game's own box score is never read.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from rivus.adapters.espn.constant import (
    ESPN_NBA_PLUS_MINUS_MIN_GAMES,
    ESPN_NBA_PLUS_MINUS_WINDOW_GAMES,
    ESPN_NBA_STARTERS_PER_TEAM,
)
from rivus.adapters.espn.errors import EspnNbaPlusMinusError
from rivus.adapters.espn.market_data.constant import ESPN_TO_NBA_TRICODE

_PLUS_MINUS_KEY = "plusMinus"


@dataclass(frozen=True)
class NbaBoxLine:
    """One athlete who played one game."""

    team_tricode: str
    athlete_id: str
    starter: bool
    plus_minus: int


@dataclass(frozen=True)
class NbaPlayedGame:
    """One completed game's box score lines."""

    tipoff_utc: datetime
    lines: tuple[NbaBoxLine, ...]


def parse_box_lines(summary: Mapping[str, object], label: str) -> tuple[NbaBoxLine, ...]:
    """Lines of every athlete who played, from ``boxscore.players[]``."""
    boxscore = summary.get("boxscore")
    teams = boxscore.get("players") if isinstance(boxscore, Mapping) else None
    if not isinstance(teams, list) or len(teams) != 2:
        raise EspnNbaPlusMinusError(f"ESPN summary {label}: boxscore.players is not two teams")
    lines: list[NbaBoxLine] = []
    for block in teams:
        abbr = str(block["team"]["abbreviation"]).upper()
        tricode = ESPN_TO_NBA_TRICODE.get(abbr, abbr)
        for group in block["statistics"]:
            if _PLUS_MINUS_KEY not in group["keys"]:
                raise EspnNbaPlusMinusError(f"ESPN summary {label}: boxscore has no plusMinus")
            column = group["keys"].index(_PLUS_MINUS_KEY)
            for entry in group["athletes"]:
                stats = entry.get("stats")
                if not stats:
                    continue
                lines.append(
                    NbaBoxLine(
                        team_tricode=tricode,
                        athlete_id=str(entry["athlete"]["id"]),
                        starter=entry.get("starter") is True,
                        plus_minus=int(stats[column]),
                    )
                )
    return tuple(lines)


def previous_starter_plus_minus(
    team_tricode: str,
    *,
    previous_game: NbaPlayedGame,
    season_games: Sequence[NbaPlayedGame],
) -> float:
    """Mean over ``previous_game``'s starters of each one's mean in their last 10 games.

    NaN unless all five starters have at least 5 completed games in ``season_games``.
    """
    starters = [
        line.athlete_id
        for line in previous_game.lines
        if line.starter and line.team_tricode == team_tricode
    ]
    if len(starters) != ESPN_NBA_STARTERS_PER_TEAM:
        return math.nan
    history: dict[str, list[int]] = {athlete_id: [] for athlete_id in starters}
    for game in sorted(season_games, key=lambda g: g.tipoff_utc):
        for line in game.lines:
            if line.athlete_id in history:
                history[line.athlete_id].append(line.plus_minus)
    if any(len(values) < ESPN_NBA_PLUS_MINUS_MIN_GAMES for values in history.values()):
        return math.nan
    means = [
        sum(values[-ESPN_NBA_PLUS_MINUS_WINDOW_GAMES:])
        / len(values[-ESPN_NBA_PLUS_MINUS_WINDOW_GAMES:])
        for values in history.values()
    ]
    return sum(means) / len(means)
