"""The ONE owner of attaching real event times to a game's cached NBA play-by-play rows.

Pairing is on (period, game-clock seconds, event class), never text. A key's rows are EXACT
only when cache and ESPN list the SAME number of events; otherwise each takes the latest ESPN
time of that key.

A non-EXACT row is ``BOUNDED_BY_NEXT``: the maximum of its key's latest ESPN time, the next
``NBA_REAL_TIME_BOUND_LOOKAHEAD_ROWS`` EXACT rows in PBP order, and every earlier row. This is
a heuristic, NOT an upper bound: with random loss of ESPN plays about 0.05-0.25% of rows read
early (observed up to ~250 s non-shot, ~170 s shot rows); whole-period shifts under ~60 s are
undetectable. The parser also clamps visibility to the running maximum. Rows after the last
EXACT row are bounded by ESPN's End Game play.

Refused: a list not ENDING in End Game (truncated, tail unbounded) and a game whose shot
rows match too weakly (wrong game). Repairs are typed (``RepairKind``), recorded on
``RealTimeJoin.repair`` and logged at WARNING. The final score is deliberately NOT a gate
(ESPN's list can be short); ``RealTimeJoin.score_agreement`` reports it.
"""

from __future__ import annotations

import bisect
import logging
from dataclasses import replace
from datetime import datetime, time, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from rivus.adapters.espn.market_data.constant import NbaRealTimeUnavailableReason
from rivus.adapters.espn.market_data.summary_parser import espn_clock_seconds
from rivus.adapters.espn.market_data.types import EspnPbpPlay
from rivus.adapters.polymarket.game_markets.forward_types import RealTimeJoin, RealTimeRepair
from rivus.adapters.polymarket.game_markets.nba_pbp_errors import NbaRealTimeUnavailableError
from rivus.core.prediction_markets.data.constant import (
    NBA_DAY_LATE_MAX_INVERSION_SECONDS,
    NBA_DAY_LATE_MAX_SPAN_SECONDS,
    NBA_DAY_LATE_MIN_GAP_SECONDS,
    NBA_DAY_LATE_SEAM_MAX_SECONDS,
    NBA_DAY_LATE_SEAM_MIN_SECONDS,
    NBA_DAY_LATE_SHIFT_SECONDS,
    NBA_REAL_TIME_BOUND_LOOKAHEAD_ROWS,
    NBA_REAL_TIME_BOUND_LOOKAHEAD_SECONDS,
    NBA_REAL_TIME_JOIN_MIN_SHOT_MATCH_SHARE,
    DayLateTailRefusal,
    RealTimeQuality,
    RepairKind,
)
from rivus.core.prediction_markets.data.pbp_event_class import SHOT_CLASSES, PbpEventClass
from rivus.core.prediction_markets.data.word_match import contains_any_word

# NBA EVENTMSGTYPE -> class (3, free throws, is split by the description's whole word MISS).
_EVENT_TYPE_CLASS: Dict[int, PbpEventClass] = {
    0: PbpEventClass.OTHER,  # timeouts, instant replay, stoppages, ejections (all cached games)
    1: PbpEventClass.FG_MADE,
    2: PbpEventClass.FG_MISSED,
    4: PbpEventClass.REBOUND,
    5: PbpEventClass.TURNOVER,
    6: PbpEventClass.FOUL,
    7: PbpEventClass.VIOLATION,
    8: PbpEventClass.SUBSTITUTION,
    10: PbpEventClass.JUMP_BALL,
    12: PbpEventClass.PERIOD_START,
    13: PbpEventClass.PERIOD_END,
}
_EVENT_TYPE_FREE_THROW = 3

_Key = Tuple[int, int, PbpEventClass]

logger = logging.getLogger(__name__)


def cached_row_class(event_type: int, description: str) -> PbpEventClass:
    """The class of one cached NBA row (EVENTMSGTYPE plus, for free throws, the MISS word)."""
    if event_type == _EVENT_TYPE_FREE_THROW:
        missed = contains_any_word(description.upper(), "MISS")
        return PbpEventClass.FT_MISSED if missed else PbpEventClass.FT_MADE
    if event_type not in _EVENT_TYPE_CLASS:
        raise ValueError(f"unknown NBA EVENTMSGTYPE {event_type}: add it to _EVENT_TYPE_CLASS")
    return _EVENT_TYPE_CLASS[event_type]


def cached_clock_seconds(game_clock: str) -> int:
    """Whole seconds of a cached "MM:SS" game clock ("" on period-boundary rows is 0)."""
    return 0 if game_clock == "" else espn_clock_seconds(game_clock)


def _refuse_day_late(game_id: str, refusal: DayLateTailRefusal, detail: str) -> None:
    logger.warning(
        "espn day-late candidate NOT repaired (stays refused by R1)",
        extra={"game_id": game_id, "refusal": refusal.value, "detail": detail},
    )


def repair_day_late_tail(
    game_id: str, plays: Sequence[EspnPbpPlay]
) -> Tuple[Sequence[EspnPbpPlay], Optional[int]]:
    """ESPN's plays with a day-late tail moved back by ``NBA_DAY_LATE_SHIFT_SECONDS``, and the
    index of the first moved play (``None``: the list is returned as given).

    The defect: from the first play after 00:00:00 UTC on, ESPN's wallclock is one day too late,
    so the list has ONE forward jump of ~24 h between two plays seconds apart in real life. The
    tail is moved only when ALL hold: (1) exactly one forward jump of at least
    ``NBA_DAY_LATE_MIN_GAP_SECONDS``; (2) after subtracting exactly 24 h from that play and
    every play after it the seam is within [``NBA_DAY_LATE_SEAM_MIN_SECONDS``,
    ``NBA_DAY_LATE_SEAM_MAX_SECONDS``]; (3) the seam straddles a UTC midnight (the play before
    it is on the day before the moved play's day, the mechanism of the defect); (4) the repaired
    list never steps back more than ``NBA_DAY_LATE_MAX_INVERSION_SECONDS`` below its running
    maximum and (5) spans at most ``NBA_DAY_LATE_MAX_SPAN_SECONDS``. A candidate that fails a
    condition is logged at WARNING with its typed ``DayLateTailRefusal`` and left untouched.
    """
    gaps = [
        i
        for i in range(1, len(plays))
        if (plays[i].real_time - plays[i - 1].real_time).total_seconds()
        >= NBA_DAY_LATE_MIN_GAP_SECONDS
    ]
    if not gaps:
        return plays, None
    if len(gaps) > 1:
        _refuse_day_late(game_id, DayLateTailRefusal.SEVERAL_JUMPS, f"jumps before plays {gaps}")
        return plays, None
    seam = gaps[0]
    shift = timedelta(seconds=NBA_DAY_LATE_SHIFT_SECONDS)
    moved = plays[seam].real_time - shift
    seam_gap = (moved - plays[seam - 1].real_time).total_seconds()
    if not NBA_DAY_LATE_SEAM_MIN_SECONDS <= seam_gap <= NBA_DAY_LATE_SEAM_MAX_SECONDS:
        _refuse_day_late(
            game_id, DayLateTailRefusal.SEAM_NOT_ONE_DAY, f"seam after the shift {seam_gap:.0f} s"
        )
        return plays, None
    midnight = datetime.combine(moved.date(), time.min, tzinfo=moved.tzinfo)
    if not plays[seam - 1].real_time < midnight <= moved:
        _refuse_day_late(
            game_id,
            DayLateTailRefusal.NO_UTC_MIDNIGHT_AT_SEAM,
            f"plays {seam - 1}/{seam} at {plays[seam - 1].real_time.isoformat()} / "
            f"{moved.isoformat()} do not straddle {midnight.isoformat()}",
        )
        return plays, None
    repaired = [
        p if i < seam else replace(p, real_time=p.real_time - shift) for i, p in enumerate(plays)
    ]
    times = [p.real_time for p in repaired]
    running = times[0]
    inversion = 0.0
    for t in times:
        running = max(running, t)
        inversion = max(inversion, (running - t).total_seconds())
    if inversion > NBA_DAY_LATE_MAX_INVERSION_SECONDS:
        _refuse_day_late(
            game_id,
            DayLateTailRefusal.REPAIRED_LIST_OUT_OF_ORDER,
            f"repaired list steps back {inversion:.0f} s",
        )
        return plays, None
    span = (max(times) - min(times)).total_seconds()
    if span > NBA_DAY_LATE_MAX_SPAN_SECONDS:
        _refuse_day_late(
            game_id, DayLateTailRefusal.REPAIRED_SPAN_TOO_LONG, f"repaired span {span:.0f} s"
        )
        return plays, None
    return repaired, seam


def _pair_rows_with_plays(
    keys: List[_Key], plays: Sequence[EspnPbpPlay]
) -> Tuple[Dict[int, int], Dict[int, datetime]]:
    """Pair cached rows with ESPN plays per ``(period, clock, class)`` key.

    Returns ``(paired, key_latest)``: row index to play index, and unpaired shot row index to its
    key's latest play time.
    """
    rows_by_key: Dict[_Key, List[int]] = {}
    for i, key in enumerate(keys):
        rows_by_key.setdefault(key, []).append(i)
    plays_by_key: Dict[_Key, List[int]] = {}
    for j, play in enumerate(plays):
        plays_by_key.setdefault((play.period, play.clock_seconds, play.event_class), []).append(j)

    # Per key (period, clock, class): the rows and the plays are paired in order when both sides
    # list the SAME number of events (EXACT). A different number means which twin is which is
    # unknown, so none of that key's rows is exact: each is bounded (below).
    paired: Dict[int, int] = {}
    key_latest: Dict[int, datetime] = {}
    for key, row_idx in rows_by_key.items():
        play_idx = plays_by_key.get(key, [])
        if len(play_idx) == len(row_idx):
            paired.update(zip(row_idx, play_idx, strict=False))
        elif play_idx and key[2] in SHOT_CLASSES:
            # Shots carry the score and the tallies, so which twin is which matters. Other
            # classes (substitutions, fouls, rebounds, timeouts...) share one game-clock reading
            # across a whole dead ball that can last minutes; their twins differ only in WHEN the
            # same clock reading shows, so they take the lookahead bound below, not the latest.
            latest = max(plays[j].real_time for j in play_idx)
            key_latest.update({i: latest for i in row_idx})
    return paired, key_latest


def _require_usable_join(
    game_id: str, shot_rows: List[int], shot_matched: List[int], plays: Sequence[EspnPbpPlay]
) -> None:
    """Refuse a join whose shot match share is too weak or whose ESPN list is truncated."""
    share = len(shot_matched) / len(shot_rows) if shot_rows else 0.0
    if share < NBA_REAL_TIME_JOIN_MIN_SHOT_MATCH_SHARE:
        raise NbaRealTimeUnavailableError(
            game_id,
            NbaRealTimeUnavailableReason.JOIN_TOO_WEAK,
            f"{len(shot_matched)} of {len(shot_rows)} shot rows matched an ESPN play "
            f"(share {share:.3f} < {NBA_REAL_TIME_JOIN_MIN_SHOT_MATCH_SHARE})",
        )
    if plays[-1].event_class is not PbpEventClass.GAME_END:
        raise NbaRealTimeUnavailableError(
            game_id,
            NbaRealTimeUnavailableReason.ESPN_LIST_ENDS_EARLY,
            f"ESPN's list ends with a {plays[-1].event_class.value} play, not its End Game "
            "play: the list is truncated and the tail rows would have no time bound",
        )


def _next_exact_times(
    classes: List[PbpEventClass],
    keys: List[_Key],
    paired: Dict[int, int],
    plays: Sequence[EspnPbpPlay],
    game_end: datetime,
) -> List[datetime]:
    """For every row, the time bound given by the next exact rows of its own period."""
    # ESPN's own listing order can disagree with PBP order by seconds (a substitution timed after
    # the free throws it precedes), so a bound looks at the next few exact rows, not only the first.
    exact_idx = sorted(paired)
    exact_time = [plays[paired[i]].real_time for i in exact_idx] + [game_end]
    next_exact: List[datetime] = []
    for i in range(len(classes)):
        first = bisect.bisect_right(exact_idx, i)
        # Never look across a period break (the next period's plays happen after the break) nor
        # past a long stoppage (a row between two plays seconds apart is not delayed by the play
        # after a 16-minute delay): the window is the next exact rows of this row's own period
        # within NBA_REAL_TIME_BOUND_LOOKAHEAD_SECONDS of the first of them.
        # A period-start row precedes every play of its period: only the first of them bounds it.
        rows_ahead = (
            1 if classes[i] is PbpEventClass.PERIOD_START else NBA_REAL_TIME_BOUND_LOOKAHEAD_ROWS
        )
        window = [
            (k, exact_time[n])
            for n, k in enumerate(exact_idx[first : first + rows_ahead], first)
            if keys[k][0] == keys[i][0]
        ]
        if not window:
            next_exact.append(exact_time[first])
            continue
        horizon = window[0][1] + timedelta(seconds=NBA_REAL_TIME_BOUND_LOOKAHEAD_SECONDS)
        next_exact.append(max(t for _, t in window if t <= horizon))
    return next_exact


def _assign_real_times(
    row_count: int,
    paired: Dict[int, int],
    plays: Sequence[EspnPbpPlay],
    next_exact: List[datetime],
    key_latest: Dict[int, datetime],
) -> Tuple[List[datetime], List[RealTimeQuality]]:
    """Exact time for a paired row, a monotone bound for every other row."""
    real_times: List[datetime] = []
    qualities: List[RealTimeQuality] = []
    running: datetime | None = None
    for i in range(row_count):
        if i in paired:
            at = plays[paired[i]].real_time
            qualities.append(RealTimeQuality.EXACT)
        else:
            at = max(next_exact[i], key_latest.get(i, next_exact[i]))
            if running is not None:
                at = max(at, running)
            qualities.append(RealTimeQuality.BOUNDED_BY_NEXT)
        running = at if running is None else max(running, at)
        real_times.append(at)
    return real_times, qualities


def _day_late_repair(
    game_id: str,
    repaired_from: Optional[int],
    paired: Dict[int, int],
    plays: Sequence[EspnPbpPlay],
    row_count: int,
) -> Optional[RealTimeRepair]:
    """The record of a repaired day-late ESPN tail (logged), or None when none was repaired."""
    if repaired_from is None:
        return None
    tail_rows = [i for i, j in paired.items() if j >= repaired_from]
    if not tail_rows:
        raise NbaRealTimeUnavailableError(
            game_id,
            NbaRealTimeUnavailableReason.JOIN_TOO_WEAK,
            f"day-late tail from ESPN play {repaired_from} was moved back but no cached row "
            "pairs with a moved play: the repair cannot be recorded, the game is refused",
        )
    first_row = min(tail_rows)
    repair = RealTimeRepair(
        kind=RepairKind.DAY_LATE_TAIL,
        shift_seconds=NBA_DAY_LATE_SHIFT_SECONDS,
        first_shifted_play=repaired_from,
        plays_shifted=len(plays) - repaired_from,
        seam_gap_seconds=int(
            (plays[repaired_from].real_time - plays[repaired_from - 1].real_time).total_seconds()
        ),
        first_shifted_row=first_row,
        rows_shifted=row_count - first_row,
    )
    logger.warning(
        "espn day-late tail REPAIRED",
        extra={
            "game_id": game_id,
            "kind": repair.kind.value,
            "shift_seconds": repair.shift_seconds,
            "first_shifted_play": repair.first_shifted_play,
            "plays_shifted": repair.plays_shifted,
            "seam_gap_seconds": repair.seam_gap_seconds,
            "first_shifted_row": repair.first_shifted_row,
            "rows_shifted": repair.rows_shifted,
        },
    )
    return repair


def join_real_times(
    game_id: str, cached: pd.DataFrame, plays: Sequence[EspnPbpPlay]
) -> RealTimeJoin:
    """Attach ESPN real times to the cached rows (``cached`` carries the NBA row columns:
    period, game_clock, event_type, event_description, home_score, away_score).
    Raises ``NbaRealTimeUnavailableError`` (``JOIN_TOO_WEAK`` or ``ESPN_LIST_ENDS_EARLY``).
    """
    plays, repaired_from = repair_day_late_tail(game_id, plays)
    rows = cached.reset_index(drop=True)
    classes = [
        cached_row_class(int(event_type), str(description or ""))
        for event_type, description in zip(
            rows["event_type"], rows["event_description"], strict=False
        )
    ]
    keys: List[_Key] = [
        (int(period), cached_clock_seconds(str(clock)), event_class)
        for period, clock, event_class in zip(
            rows["period"], rows["game_clock"], classes, strict=False
        )
    ]
    paired, key_latest = _pair_rows_with_plays(keys, plays)

    shot_rows = [i for i, c in enumerate(classes) if c in SHOT_CLASSES]
    shot_matched = [i for i in shot_rows if i in paired]
    _require_usable_join(game_id, shot_rows, shot_matched, plays)
    game_end = plays[-1].real_time

    made = [i for i, c in enumerate(classes) if c in (PbpEventClass.FG_MADE, PbpEventClass.FT_MADE)]
    made_matched = [i for i in made if i in paired]
    agree = sum(
        1
        for i in made_matched
        if (int(rows["home_score"].iloc[i]), int(rows["away_score"].iloc[i]))
        == (plays[paired[i]].home_score, plays[paired[i]].away_score)
    )

    next_exact = _next_exact_times(classes, keys, paired, plays, game_end)
    real_times, qualities = _assign_real_times(len(rows), paired, plays, next_exact, key_latest)
    repair = _day_late_repair(game_id, repaired_from, paired, plays, len(rows))
    return RealTimeJoin(
        real_times=tuple(real_times),
        qualities=tuple(qualities),
        rows=len(rows),
        rows_matched=len(paired),
        shot_rows=len(shot_rows),
        shot_rows_matched=len(shot_matched),
        score_agreement=agree / len(made_matched),
        repair=repair,
    )
