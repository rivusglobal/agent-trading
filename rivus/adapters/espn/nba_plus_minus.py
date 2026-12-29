"""Pre-tipoff rolling plus-minus of the previous game's starters, from completed box scores.

Every input is a game of the same season that tipped off before ``tipoff - 3h``; the target
game's own box score is never read.
"""

from __future__ import annotations

import logging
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

logger = logging.getLogger(__name__)

_MINUTES_KEY = "minutes"
_PLUS_MINUS_KEY = "plusMinus"
_BLANK_STAT_VALUES: frozenset[str] = frozenset({"", "--"})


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


def _stat_text(stats: Sequence[object], column: int, column_name: str, label: str) -> str:
    if len(stats) <= column:
        raise EspnNbaPlusMinusError(f"ESPN summary {label}: athlete stats missing {column_name}")
    raw = stats[column]
    if not isinstance(raw, str):
        raise EspnNbaPlusMinusError(f"ESPN summary {label}: non-string {column_name} value {raw!r}")
    return raw.strip()


def _parse_athlete_line(
    entry: object,
    *,
    tricode: str,
    plus_minus_column: int,
    minutes_column: int | None,
    label: str,
) -> NbaBoxLine | None:
    if not isinstance(entry, Mapping):
        raise EspnNbaPlusMinusError(
            f"ESPN summary {label}: boxscore athlete entry is not a mapping"
        )
    if entry.get("didNotPlay") is True:
        return None
    stats = entry.get("stats")
    if stats is None or stats == []:
        return None
    if not isinstance(stats, list):
        raise EspnNbaPlusMinusError(f"ESPN summary {label}: athlete stats is not a list")
    if (
        minutes_column is not None
        and _stat_text(stats, minutes_column, _MINUTES_KEY, label) in _BLANK_STAT_VALUES
    ):
        return None
    raw_pm = _stat_text(stats, plus_minus_column, _PLUS_MINUS_KEY, label)
    if raw_pm in _BLANK_STAT_VALUES:
        return None
    try:
        plus_minus = int(raw_pm)
    except ValueError as exc:
        raise EspnNbaPlusMinusError(f"ESPN summary {label}: invalid plusMinus {raw_pm!r}") from exc
    athlete = entry.get("athlete")
    raw_id = athlete.get("id") if isinstance(athlete, Mapping) else None
    athlete_id = (
        str(raw_id).strip()
        if isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool)
        else ""
    )
    if not athlete_id:
        logger.warning(
            "espn_nba_boxscore_missing_athlete_id",
            extra={
                "label": label,
                "team_tricode": tricode,
                "starter": entry.get("starter") is True,
            },
        )
        return None
    return NbaBoxLine(
        team_tricode=tricode,
        athlete_id=athlete_id,
        starter=entry.get("starter") is True,
        plus_minus=plus_minus,
    )


def _parse_team_lines(block: object, label: str) -> list[NbaBoxLine]:
    if not isinstance(block, Mapping):
        raise EspnNbaPlusMinusError(f"ESPN summary {label}: boxscore team block is not a mapping")
    team = block.get("team")
    raw_abbr = team.get("abbreviation") if isinstance(team, Mapping) else None
    abbr = raw_abbr.strip().upper() if isinstance(raw_abbr, str) else ""
    if not abbr:
        raise EspnNbaPlusMinusError(f"ESPN summary {label}: boxscore team missing abbreviation")
    tricode = ESPN_TO_NBA_TRICODE.get(abbr, abbr)
    statistics = block.get("statistics")
    if not isinstance(statistics, list):
        raise EspnNbaPlusMinusError(f"ESPN summary {label}: boxscore team missing statistics")
    lines: list[NbaBoxLine] = []
    for group in statistics:
        if not isinstance(group, Mapping):
            raise EspnNbaPlusMinusError(
                f"ESPN summary {label}: boxscore stat group is not a mapping"
            )
        keys = group.get("keys")
        if not isinstance(keys, list) or _PLUS_MINUS_KEY not in keys:
            raise EspnNbaPlusMinusError(f"ESPN summary {label}: boxscore has no plusMinus")
        athletes = group.get("athletes")
        if not isinstance(athletes, list):
            raise EspnNbaPlusMinusError(f"ESPN summary {label}: boxscore group missing athletes")
        pm_col = keys.index(_PLUS_MINUS_KEY)
        min_col = keys.index(_MINUTES_KEY) if _MINUTES_KEY in keys else None
        for entry in athletes:
            line = _parse_athlete_line(
                entry,
                tricode=tricode,
                plus_minus_column=pm_col,
                minutes_column=min_col,
                label=label,
            )
            if line is not None:
                lines.append(line)
    return lines


def parse_box_lines(summary: Mapping[str, object], label: str) -> tuple[NbaBoxLine, ...]:
    """Lines of every identifiable athlete who played, from ``boxscore.players[]``."""
    boxscore = summary.get("boxscore")
    teams = boxscore.get("players") if isinstance(boxscore, Mapping) else None
    if not isinstance(teams, list) or len(teams) != 2:
        raise EspnNbaPlusMinusError(f"ESPN summary {label}: boxscore.players is not two teams")
    lines: list[NbaBoxLine] = []
    for block in teams:
        lines.extend(_parse_team_lines(block, label))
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
