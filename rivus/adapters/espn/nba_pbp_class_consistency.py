"""Does the parser's text-derived scoring class agree with the score the same PBP row
reports?

``classify_play`` reads a made free throw from the absence of MISS; the row's running
score changes exactly on a made shot. A row where the two disagree is counted.
Holds only for the cached feed (score on scoring plays only, in event order), not
live ESPN rows, which repeat the score and reorder late edits, so the validator does
not call this on them. Non-scoring event types are not judged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from rivus.adapters.espn.market_data.constant import RealTimeSource
from rivus.core.market_data.constant import NBA_LIVE_PLAY_EVENT_TYPES, NBA_SCORING_PLAY_CLASSES
from rivus.core.prediction_markets.data.pbp_gamestate_parser import classify_play, is_live_play


@dataclass(frozen=True)
class PbpClassConsistency:
    """Result of one game's classification-vs-score comparison."""

    contradicting_rows: int
    first_contradiction: Optional[str]


def pbp_class_check_applies(pbp: pd.DataFrame) -> bool:
    """False for a frame built from ESPN's play list alone (``real_time_source ==
    espn_only``).

    There the made/missed class is ESPN's own ``scoringPlay`` flag, not text, and ESPN's
    repeated, reordered running score would read as contradictions. A frame mixing
    ``espn_only`` rows with another source is refused.
    """
    if "real_time_source" not in pbp.columns:
        raise ValueError(
            "PBP frame has no real_time_source column: its feed (NBA rows or ESPN-only) is unknown"
        )
    sources = set(pbp["real_time_source"])
    if RealTimeSource.ESPN_ONLY.value not in sources:
        return True
    if sources != {RealTimeSource.ESPN_ONLY.value}:
        raise ValueError(f"PBP frame mixes espn_only rows with other sources: {sorted(sources)}")
    return False


def check_pbp_class_consistency(pbp: pd.DataFrame) -> PbpClassConsistency:
    """Compare the parser's class of every live-play row with that row's reported score."""
    contradicting = 0
    first: Optional[str] = None
    carried = (0, 0)
    for row in pbp.to_dict("records"):
        event_type = int(row["event_type"] or 0)
        description = str(row["event_description"] or "")
        if event_type not in NBA_LIVE_PLAY_EVENT_TYPES or not is_live_play(event_type, description):
            continue
        reported = (int(row["home_score"] or 0), int(row["away_score"] or 0))
        play_class = classify_play(event_type, description)
        score_changed = reported != (0, 0) and reported != carried
        if (play_class in NBA_SCORING_PLAY_CLASSES) != score_changed:
            contradicting += 1
            first = first or (
                f"event {row['event_num']} period {row['period']} clock {row['game_clock']} "
                f"classed {play_class.name} but reported score {reported} vs previous {carried}: "
                f"{description!r}"
            )
        if reported != (0, 0):
            carried = reported
    return PbpClassConsistency(contradicting_rows=contradicting, first_contradiction=first)
