"""The cached-schema NBA play-by-play frame built from ESPN's own play list alone.

Forward games have no NBA stats rows (``nba_api`` is not a dependency and stats.nba.com is not
reachable from prod), so the rows are ESPN's plays in ESPN's list order, mapped the way the live
ESPN adapter (``nba_espn_helpers._fetch_pbp_from_espn``) maps them for the live strategy:

* ``real_time`` is the play's own ESPN wallclock and every row is ``EXACT`` (no join, no bound);
  ``real_time_source`` is ``espn_only``.
* ``event_type`` is the NBA EVENTMSGTYPE of the play's class (``ESPN_ONLY_EVENT_TYPES``).
* ``home_score``/``away_score`` are ESPN's running score on every row (the parser's documented
  ESPN-live convention; the NBA source reports it only on scoring plays).
* ``team`` is the side of the play's ESPN team id. ESPN names the team id, not the side; the side is
  learned from the log itself: a scoring play whose running score rose by exactly its
  ``score_value``
  on one side is evidence for that side, and plays that move the score any other way are no
  evidence.
  Evidence for both sides, a team without evidence or both teams on one side REFUSES the game
  (``export_refusal``). A play with no team id has ``team == ""``. Limit: a whole game whose two
  running scores are consistently swapped is indistinguishable from the log and exports with the
  sides swapped; the status record's home/away names are trusted, not verified.
* ``event_description`` is ESPN's text plus the tokens the parser and the join read: `` MISS`` on a
  missed free throw, `` 3PT`` on a made three, and the NBA's ``(<id> <running N> AST)`` token on a
  made field goal that ESPN credits an assister (its second participant).
* ``player1_id`` is the first participant, ``player2_id`` is ``""`` (as in every cached row).

Not reproducible from ESPN: the NBA's own "Start of Nth Period (8:27 PM EST)" rows (so the
period-boundary cross-check of the quality validator has nothing to read and does not run), the
NBA's BLOCK/STEAL rows and "Instant Replay" rows.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

import pandas as pd

from rivus.adapters.espn.market_data.constant import (
    ESPN_END_GAME_TYPE_TEXT,
    ESPN_ONLY_EVENT_TYPES,
    RealTimeSource,
)
from rivus.adapters.espn.market_data.summary_parser import espn_clock_seconds, espn_event_class
from rivus.adapters.polymarket.game_markets.nba_pbp_cache import CACHED_PBP_COLUMNS
from rivus.adapters.polymarket.game_markets.pbp_first_seen_row import PbpFirstSeenRow
from rivus.core.prediction_markets.data.constant import ExportRefusal, RealTimeQuality
from rivus.core.prediction_markets.data.pbp_event_class import PbpEventClass

_HOME = "home"
_AWAY = "away"
_THREE_POINTS = 3
_EASTERN = ZoneInfo("America/New_York")


def wallclock_et_date(wallclock: str) -> str:
    """The ET (America/New_York) ISO date of an ESPN play wallclock."""
    return (
        datetime.fromisoformat(wallclock.replace("Z", "+00:00"))
        .astimezone(_EASTERN)
        .date()
        .isoformat()
    )


def _side_witnesses(rows: Sequence[PbpFirstSeenRow]) -> Dict[str, Counter[str]]:
    """Per ESPN team id, how often a scoring play of that team raised the home / away score.

    Evidence is a scoring play whose running score rose by exactly its ``score_value`` on one
    side and not at all on the other. ESPN's running score is noisy around a few plays (it can
    repeat, drop for a row, or swap the two scores), so any other play is no evidence either way.
    """
    witnessed: Dict[str, Counter[str]] = {}
    home, away = 0, 0
    for row in rows:
        gained = (row.home_score - home, row.away_score - away)
        home, away = row.home_score, row.away_score
        if not (row.scoring_play and row.team_id):
            continue
        if gained == (row.score_value, 0):
            witnessed.setdefault(row.team_id, Counter())[_HOME] += 1
        elif gained == (0, row.score_value):
            witnessed.setdefault(row.team_id, Counter())[_AWAY] += 1
    return witnessed


def team_sides(rows: Sequence[PbpFirstSeenRow]) -> Optional[Dict[str, str]]:
    """Map each ESPN team id to "home"/"away", or None when the scoring plays cannot say
    (a team without evidence, evidence for both sides, or both teams on one side)."""
    witnessed = _side_witnesses(rows)
    team_ids = {row.team_id for row in rows if row.team_id}
    sides = {team: next(iter(votes)) for team, votes in witnessed.items() if len(votes) == 1}
    if set(sides) != team_ids or sorted(sides.values()) != [_AWAY, _HOME]:
        return None
    return sides


def needs_text(row: PbpFirstSeenRow) -> bool:
    """A made field goal or missed free throw: its description carries the ``3PT``/``AST``/``MISS``
    tokens appended to ESPN's text."""
    return espn_event_class(row.join_play()) in (PbpEventClass.FT_MISSED, PbpEventClass.FG_MADE)


def export_refusal(rows: Sequence[PbpFirstSeenRow]) -> Optional[ExportRefusal]:
    """Why a game's ``latest_rows()`` cannot be exported, or None when they can."""
    if not rows or rows[-1].type_text != ESPN_END_GAME_TYPE_TEXT:
        return ExportRefusal.NOT_FINISHED
    if len({row.event_id for row in rows}) != len(rows):
        return ExportRefusal.DUPLICATE_PLAY_ID
    if any(not row.espn_wallclock for row in rows):
        return ExportRefusal.PLAY_WITHOUT_WALLCLOCK
    if any(row.text is None and needs_text(row) for row in rows):
        return ExportRefusal.PLAY_WITHOUT_TEXT
    if team_sides(rows) is None:
        return ExportRefusal.TEAM_SIDES_UNLEARNABLE
    return None


def _clock(display_value: str) -> str:
    seconds = espn_clock_seconds(display_value)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def espn_only_pbp_frame(rows: Sequence[PbpFirstSeenRow]) -> pd.DataFrame:
    """The cached-schema frame (``CACHED_PBP_COLUMNS``) of a game's ``latest_rows()``.

    Raises:
        ValueError: ``export_refusal(rows)`` is not None (callers check it first).
    """
    refusal = export_refusal(rows)
    sides = team_sides(rows)
    if refusal is not None or sides is None:
        raise ValueError(f"game cannot be exported as ESPN-only PBP: {refusal}")
    assists: Dict[str, int] = {}
    records: List[Dict[str, object]] = []
    for row in rows:
        event_class = espn_event_class(row.join_play())
        description = row.text
        if description is not None:
            if event_class is PbpEventClass.FT_MISSED:
                description += " MISS"
            if event_class is PbpEventClass.FG_MADE:
                if row.score_value == _THREE_POINTS:
                    description += " 3PT"
                if len(row.participant_ids) > 1:
                    assister = row.participant_ids[1]
                    assists[assister] = assists.get(assister, 0) + 1
                    description += f" ({assister} {assists[assister]} AST)"
        records.append(
            {
                "event_num": str(row.event_num),
                "period": row.period,
                "real_time": row.espn_wallclock,
                "real_time_source": RealTimeSource.ESPN_ONLY.value,
                "real_time_quality": RealTimeQuality.EXACT.value,
                "game_clock": _clock(row.clock),
                "home_score": row.home_score,
                "away_score": row.away_score,
                "event_type": ESPN_ONLY_EVENT_TYPES[event_class],
                "team": sides[row.team_id] if row.team_id else "",
                "event_description": description,
                "player1_id": row.participant_ids[0] if row.participant_ids else "",
                "player2_id": "",
            }
        )
    frame = pd.DataFrame(records, columns=list(CACHED_PBP_COLUMNS))
    frame["real_time"] = pd.to_datetime(frame["real_time"], utc=True)
    return frame
