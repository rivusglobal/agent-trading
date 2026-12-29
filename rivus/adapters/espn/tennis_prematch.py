"""Pre-match tennis fields from ESPN scoreboards: round, tournament seed and prior workload.

Everything here is known before the match starts. ``curatedRank.current`` is the tournament seed
(1-32, absent for unseeded players), never the world rank. A prior match counts only once it is
over by the stamp: it started at least ``ESPN_TENNIS_MAX_MATCH_DURATION`` before it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from rivus.adapters.espn.constant import (
    ESPN_TENNIS_MAX_MATCH_DURATION,
    ESPN_TENNIS_P1_LAST_MATCH_GAMES,
    ESPN_TENNIS_P1_LAST_MATCH_SETS,
    ESPN_TENNIS_P1_PRIOR_GAMES_7D,
    ESPN_TENNIS_P1_PRIOR_MATCHES_7D,
    ESPN_TENNIS_P1_SEED,
    ESPN_TENNIS_P2_LAST_MATCH_GAMES,
    ESPN_TENNIS_P2_LAST_MATCH_SETS,
    ESPN_TENNIS_P2_PRIOR_GAMES_7D,
    ESPN_TENNIS_P2_PRIOR_MATCHES_7D,
    ESPN_TENNIS_P2_SEED,
    ESPN_TENNIS_ROUND_TO_FINAL,
    ESPN_TENNIS_ROUNDS_TO_FINAL,
    ESPN_TENNIS_WORKLOAD_LOOKBACK_DAYS,
)
from rivus.adapters.espn.tennis_scoreboard import (
    TennisMatchState,
    TennisPlayerState,
    TennisStatus,
)


@dataclass(frozen=True)
class PlayerWorkload:
    """Completed singles matches in the lookback; ``last_*`` are NaN when there is none."""

    matches: int
    games: int
    last_match_games: float
    last_match_sets: float


def round_to_final(label: str | None) -> float:
    """Rounds before the final (Final = 0); NaN for a label that is not a knockout round."""
    if label is None or label not in ESPN_TENNIS_ROUNDS_TO_FINAL:
        return math.nan
    return float(ESPN_TENNIS_ROUNDS_TO_FINAL[label])


def _played(match: TennisMatchState) -> int:
    return sum(sum(p.games_by_set) for p in match.players)


def player_workload(
    player: TennisPlayerState,
    target: TennisMatchState,
    stamp: datetime,
    board: Sequence[TennisMatchState],
) -> PlayerWorkload:
    """The player's completed matches of ``board`` over by ``stamp`` within the lookback."""
    oldest = target.start_utc - timedelta(days=ESPN_TENNIS_WORKLOAD_LOOKBACK_DAYS)
    prior = sorted(
        (
            m
            for m in board
            if m.competition_id != target.competition_id
            and m.tour == target.tour
            and m.status is TennisStatus.POST
            and oldest <= m.start_utc
            and m.start_utc + ESPN_TENNIS_MAX_MATCH_DURATION <= stamp
            and any(p.name == player.name for p in m.players)
            and _played(m) > 0
        ),
        key=lambda m: m.start_utc,
    )
    if not prior:
        return PlayerWorkload(0, 0, math.nan, math.nan)
    last = prior[-1]
    return PlayerWorkload(
        len(prior),
        sum(_played(m) for m in prior),
        float(_played(last)),
        float(len(last.players[0].games_by_set)),
    )


def espn_prematch_values(
    match: TennisMatchState, stamp: datetime, board: Sequence[TennisMatchState]
) -> dict[str, float]:
    """The eleven ESPN pre-match fields of a joined match; NaN is null (no observation)."""
    p1, p2 = match.players
    w1 = player_workload(p1, match, stamp, board)
    w2 = player_workload(p2, match, stamp, board)
    return {
        ESPN_TENNIS_ROUND_TO_FINAL: round_to_final(match.round_label),
        ESPN_TENNIS_P1_SEED: math.nan if p1.seed is None else float(p1.seed),
        ESPN_TENNIS_P2_SEED: math.nan if p2.seed is None else float(p2.seed),
        ESPN_TENNIS_P1_PRIOR_MATCHES_7D: float(w1.matches),
        ESPN_TENNIS_P2_PRIOR_MATCHES_7D: float(w2.matches),
        ESPN_TENNIS_P1_PRIOR_GAMES_7D: float(w1.games),
        ESPN_TENNIS_P2_PRIOR_GAMES_7D: float(w2.games),
        ESPN_TENNIS_P1_LAST_MATCH_GAMES: w1.last_match_games,
        ESPN_TENNIS_P2_LAST_MATCH_GAMES: w2.last_match_games,
        ESPN_TENNIS_P1_LAST_MATCH_SETS: w1.last_match_sets,
        ESPN_TENNIS_P2_LAST_MATCH_SETS: w2.last_match_sets,
    }
