"""Does the points sum of an ESPN-only frame's scoring plays equal its final running score?

The PBP class-vs-score check (``nba_pbp_class_consistency``) does not run on ``espn_only`` frames:
ESPN repeats its running score on every play and lists late-edited scoring plays out of order, so a
per-play comparison false-flags real games. A whole-game reconciliation does not depend on the order
of rows: the made field goals (3 with the ``3PT`` token, else 2) and made free throws (1) credited
to
each side must add up to the score ESPN ends on. It catches the mapping faults the skipped check
would have: a made shot's ``scoringPlay`` flag off, a wrong ``scoreValue``, a dropped scoring play.
Limit: ESPN is the only source on both sides, so an error ESPN makes consistently passes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd

from rivus.core.market_data.constant import NbaPlayClass
from rivus.core.prediction_markets.data.pbp_gamestate_parser import classify_play

_POINTS = {NbaPlayClass.FG_MADE_2: 2, NbaPlayClass.FG_MADE_3: 3, NbaPlayClass.FT_MADE: 1}


@dataclass(frozen=True)
class EspnOnlyScoreReconciliation:
    """``scored`` = points the flagged scoring plays credit (home, away); ``final`` = the score the
    frame ends on."""

    scored: Tuple[int, int]
    final: Tuple[int, int]

    @property
    def mismatch_points(self) -> int:
        return abs(self.scored[0] - self.final[0]) + abs(self.scored[1] - self.final[1])


def reconcile_espn_only_final_score(pbp: pd.DataFrame) -> EspnOnlyScoreReconciliation:
    """Sum the scoring plays per side and read the frame's final running score."""
    scored = {"home": 0, "away": 0}
    for row in pbp.to_dict("records"):
        points = _POINTS.get(
            classify_play(int(row["event_type"] or 0), str(row["event_description"] or "")), 0
        )
        side = str(row["team"])
        if points and side in scored:  # a scoring play with no side credits nobody: a mismatch
            scored[side] += points
    last = pbp.iloc[-1]
    return EspnOnlyScoreReconciliation(
        scored=(scored["home"], scored["away"]),
        final=(int(last["home_score"]), int(last["away_score"])),
    )
