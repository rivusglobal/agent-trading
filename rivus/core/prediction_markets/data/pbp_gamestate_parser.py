"""Stateless NBA play-by-play -> game-state parser (deliberately not importing the stateful
``HistoricalGameReplay``; same EVENTMSGTYPE classification, team-level FG/FT/AST tallies).

Time: a snapshot's ``timestamp`` is the event's REAL time (``real_time``, one second), never
derived from the game clock, which stops and would make "state at T" include later plays. An
event is never visible before one preceding it in PBP order (running maximum, delay only).

Input rows are the cached ``nba_pbp_cache`` schema: ``real_time`` required (UTC),
``game_clock`` "MM:SS" remaining, ``home_score``/``away_score`` cumulative but REPORTED ONLY
ON SCORING PLAYS (0 elsewhere), ``event_type`` = EVENTMSGTYPE, ``team`` "home"/"away"/"",
``player1_id``/``player2_id`` not read (``player2_id`` is always empty in cached data).

Assists (the ONE owner of ``home_ast``/``away_ast``): a made FG (type 1) whose description
ends in ``(<Name> <N> AST)`` credits the row's ``team``. The description is the sole source;
live scoreboard rows write the same token.

Score carry-forward: a (0, 0) row after a reported score is unreported (scores never return
to 0-0) and carries the last reported score of the same game, earlier rows only; before any
score it stays 0-0. A nonzero score on a PLAY is taken as is, even if lower (the source has
no correction marker; rare feed noise costing one row). Scores on NON-PLAY rows
(``NBA_NON_LIVE_PLAY_EVENT_TYPES``, ``NBA_INSTANT_REPLAY_DESCRIPTION_PREFIX``, owned here) are
stale and ignored. Tallies are accumulated from events and monotone.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

from rivus.core.market_data.constant import (
    NBA_INSTANT_REPLAY_DESCRIPTION_PREFIX,
    NBA_NON_LIVE_PLAY_EVENT_TYPES,
    NbaPlayClass,
)
from rivus.core.prediction_markets.data.word_match import contains_any_word

logger = logging.getLogger(__name__)

# NBA API EVENTMSGTYPE codes (subset used here).
_NBA_EVENTMSGTYPE_MADE_FG = 1
_NBA_EVENTMSGTYPE_MISSED_FG = 2
_NBA_EVENTMSGTYPE_FREE_THROW = 3

#: Trailing running per-player assist token of a made-FG description: "(Dort 1 AST)". The
#: name may hold spaces, apostrophes, periods, hyphens and suffixes ("O'Neale", "Jones Jr.").
ASSIST_TOKEN = re.compile(r"\(([^()]+) (\d+) AST\)$")


@dataclass(frozen=True)
class GameStateSnapshot:
    """Immutable cumulative game state at one PBP event."""

    timestamp: datetime
    period: int
    game_clock_seconds: int
    home_score: int
    away_score: int
    home_fgm: int
    home_fga: int
    home_ftm: int
    home_fta: int
    home_ast: int
    away_fgm: int
    away_fga: int
    away_ftm: int
    away_fta: int
    away_ast: int


def _parse_clock(clock_str: str) -> int:
    """Parse "MM:SS" into seconds. ``""`` is 0 (the NBA API emits it on period-boundary
    rows); "None"/"null"/malformed raise.
    """
    if clock_str == "":
        return 0
    if clock_str in ("None", "null"):
        raise ValueError(
            f"_parse_clock: missing/null clock string ({clock_str!r}); "
            "game_clock must be present on every PBP row"
        )
    parts = clock_str.split(":")
    if len(parts) != 2:
        raise ValueError(
            f"_parse_clock: malformed clock string {clock_str!r}; expected 'MM:SS' format"
        )
    return int(parts[0]) * 60 + int(parts[1])


def is_live_play(event_type: int, description: str) -> bool:
    """False for the non-play rows (substitution, period start/end, "Instant Replay") whose
    reported score is stale and ignored; the one owner of that classification."""
    return event_type not in NBA_NON_LIVE_PLAY_EVENT_TYPES and not description.startswith(
        NBA_INSTANT_REPLAY_DESCRIPTION_PREFIX
    )


def classify_play(event_type: int, description: str) -> NbaPlayClass:
    """Return a play category from EVENTMSGTYPE + description.

    Whole words only: a name such as "Missi" is not "MISS".
    """
    desc = (description or "").upper()
    if event_type == _NBA_EVENTMSGTYPE_MADE_FG:
        return NbaPlayClass.FG_MADE_3 if contains_any_word(desc, "3PT") else NbaPlayClass.FG_MADE_2
    if event_type == _NBA_EVENTMSGTYPE_MISSED_FG:
        return NbaPlayClass.FG_MISSED
    if event_type == _NBA_EVENTMSGTYPE_FREE_THROW:
        return NbaPlayClass.FT_MISSED if contains_any_word(desc, "MISS") else NbaPlayClass.FT_MADE
    return NbaPlayClass.OTHER


def parse_pbp_to_gamestate(pbp_rows: List[Dict]) -> List[GameStateSnapshot]:
    """Reconstruct cumulative game state from cached PBP rows.

    Args:
        pbp_rows: rows in the cached PBP schema (see module docstring), in
            chronological PBP order, each with a timezone-aware ``real_time``.

    Returns:
        One ``GameStateSnapshot`` per input row, same order; ``timestamp`` is the instant the
        event became visible (its real time, never earlier than a preceding event's).
    """
    home = {"fgm": 0, "fga": 0, "ftm": 0, "fta": 0, "ast": 0}
    away = {"fgm": 0, "fga": 0, "ftm": 0, "fta": 0, "ast": 0}

    snapshots: List[GameStateSnapshot] = []
    carried_home = 0
    carried_away = 0
    last_valid_ts: Optional[datetime] = None

    for row in pbp_rows:
        period = int(row["period"])
        clock_seconds = _parse_clock(str(row["game_clock"]))
        event_type = int(row["event_type"] or 0)
        team = str(row.get("team", "") or "")
        description = str(row.get("event_description", "") or "")
        home_score = int(row["home_score"] or 0)
        away_score = int(row["away_score"] or 0)
        if is_live_play(event_type, description) and (home_score or away_score):
            carried_home, carried_away = home_score, away_score
        else:
            home_score, away_score = carried_home, carried_away

        ts = row["real_time"]
        if ts.tzinfo is None:
            raise ValueError(
                f"event {row['event_num']!r} (period {period}) has no real_time; a PBP row "
                "without a real event time is refused, never stamped from the game clock"
            )
        # An event is never visible before an event that precedes it in PBP order (the scoreboard
        # lists a
        # few substitutions/free throws a few seconds out of order): the running maximum keeps
        # the cumulative tallies below honest, and can only delay an event, never advance it.
        if last_valid_ts is not None and ts < last_valid_ts:
            ts = last_valid_ts
        else:
            last_valid_ts = ts

        category = classify_play(event_type, description)
        bucket = home if team == "home" else away if team == "away" else None
        if bucket is not None:
            if category in (NbaPlayClass.FG_MADE_2, NbaPlayClass.FG_MADE_3):
                bucket["fgm"] += 1
                bucket["fga"] += 1
                if ASSIST_TOKEN.search(description.rstrip()):
                    bucket["ast"] += 1
            elif category is NbaPlayClass.FG_MISSED:
                bucket["fga"] += 1
            elif category is NbaPlayClass.FT_MADE:
                bucket["ftm"] += 1
                bucket["fta"] += 1
            elif category is NbaPlayClass.FT_MISSED:
                bucket["fta"] += 1

        snapshots.append(
            GameStateSnapshot(
                timestamp=ts,
                period=period,
                game_clock_seconds=clock_seconds,
                home_score=home_score,
                away_score=away_score,
                home_fgm=home["fgm"],
                home_fga=home["fga"],
                home_ftm=home["ftm"],
                home_fta=home["fta"],
                home_ast=home["ast"],
                away_fgm=away["fgm"],
                away_fga=away["fga"],
                away_ftm=away["ftm"],
                away_fta=away["fta"],
                away_ast=away["ast"],
            )
        )

    return snapshots
