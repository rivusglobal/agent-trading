"""The ONE owner of NBA per-game bar/gamestate data-quality validation.

``produce_bars`` calls it on the records it is about to write, so every writer path is
covered; a game that never reaches ``produce_bars`` is not. Nothing is repaired: a failing
game is refused. Per-game thresholds are in ``constant.py``.

Invariants: the score never regresses to 0-0; ``yes_price`` is not inverted; a period's real
span exceeds its game clock, real times follow PBP order inside the game's real span, and
period boundaries match the NBA's minute-resolution descriptions; no price/tape hole or
late start / early end (``find_series_coverage_violations``), junk ticks after the final play
or day-late event tail (``find_real_time_violations``); R7: the home YES price after the last
play must not decisively name the other winner than the PBP final score (home/away swap).

``nba_pbp_class_consistency`` (text-derived made/missed class agrees with each row's score)
runs only on the cached NBA-rows feed under RAISE (``check_pbp_class``), not on
``espn_only`` frames or live ESPN rows, which repeat the running score and list edited plays
out of order (false contradictions).

Assist exactness is partly circular (shares the ``ASSIST_TOKEN`` / made-FG rule): it proves
the counters are wired, not that the rule is right (real-fixture parser tests do that).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from rivus.adapters.espn.constant import NBA_MAX_ESPN_ONLY_FINAL_SCORE_MISMATCH_POINTS
from rivus.adapters.espn.market_data.only_score_reconciliation import (
    reconcile_espn_only_final_score,
)
from rivus.adapters.espn.nba_pbp_class_consistency import check_pbp_class_consistency
from rivus.adapters.polymarket.game_markets.nba_types import (
    NbaQualityInvariant,
    NbaQualityViolation,
)
from rivus.core.market_data.constant import (
    NBA_FINAL_END_ROW_MAX_LATE_SECONDS,
    NBA_FINAL_END_ROW_MIN_GAP_AFTER_LAST_PLAY_SECONDS,
    NBA_FINAL_LAST_PLAY_OFFSET_SECONDS_MIN,
    NBA_FIRST_OVERTIME_PERIOD,
    NBA_HALFTIME_BREAK_SECONDS_MAX,
    NBA_HALFTIME_BREAK_SECONDS_MIN,
    NBA_INSTANT_REPLAY_DESCRIPTION_PREFIX,
    NBA_LIVE_PLAY_EVENT_TYPES,
    NBA_LIVE_SPAN_MAX_SECONDS,
    NBA_MAX_PBP_CLASS_SCORE_CONTRADICTIONS_PER_GAME,
    NBA_MAX_REAL_TIME_INVERSION_SECONDS,
    NBA_MAX_UNRECOVERED_SCORE_DECREASES_PER_GAME,
    NBA_MID_PRICE_HIGH,
    NBA_MID_PRICE_LOW,
    NBA_MIN_PERIOD_REAL_TO_GAME_CLOCK_RATIO,
    NBA_MIN_WINNER_SIDE_SETTLEMENT_PRICE,
    NBA_NON_LIVE_PLAY_EVENT_TYPES,
    NBA_ORIENTATION_DECISIVE_LOSER_SIDE_PRICE,
    NBA_OVERTIME_PERIOD_SECONDS,
    NBA_PBP_TAIL_MAX_SECONDS,
    NBA_PERIOD_BOUNDARY_EVENT_TYPES,
    NBA_PERIOD_END_EVENT_TYPE,
    NBA_PERIOD_END_OFFSET_SECONDS_MAX,
    NBA_PERIOD_END_OFFSET_SECONDS_MIN,
    NBA_PERIOD_MIN_ELAPSED_SHARE,
    NBA_PERIOD_START_OFFSET_SECONDS_MAX,
    NBA_PERIOD_START_OFFSET_SECONDS_MIN,
    NBA_POST_GAME_JUNK_DROP,
    NBA_POST_GAME_JUNK_MIN_TICKS,
    NBA_POST_GAME_PLATEAU_CENTER,
    NBA_POST_GAME_PLATEAU_HALF_WIDTH,
    NBA_POST_GAME_PLATEAU_MIN_REFERENCE,
    NBA_POST_GAME_REFERENCE_LEAD_SECONDS,
    NBA_POST_GAME_SETTLE_SECONDS,
    NBA_Q3_PERIOD,
    NBA_Q3_PRICE_GAP_JUMP_TRIGGER_SECONDS,
    NBA_Q3_PRICE_GAP_MAX_SECONDS,
    NBA_Q3_PRICE_GAP_MIN_MOVE,
    NBA_Q3_TAPE_GAP_MAX_SECONDS,
    NBA_Q3_TAPE_GAP_MIN_EXPECTED_TRADES,
    NBA_QUARTER_BREAK_SECONDS_MAX,
    NBA_QUARTER_BREAK_SECONDS_MIN,
    NBA_REAL_TIME_PRICE_SPAN_SLACK_SECONDS,
    NBA_REGULATION_PERIOD_SECONDS,
)

logger = logging.getLogger(__name__)

_EASTERN = ZoneInfo("America/New_York")
_NOON_HOUR = 12
# NBA EVENTMSGTYPE of the period start / end rows, whose description carries the NBA's own
# minute-resolution wall clock: "Start of 3rd Period (8:27 PM EST)".
_BOUNDARY_MINUTE = r"\((\d+):(\d+)\s*(AM|PM)"
_HALFTIME_AFTER_PERIOD = 2
_EPOCH = pd.Timestamp(0, tz="UTC")

_NON_NEGATIVE_COLUMNS = (
    "home_score",
    "away_score",
    "home_ast",
    "away_ast",
    "game_clock_seconds",
)


def count_unrecovered_score_decreases(home: pd.Series, away: pd.Series) -> int:
    """Rows where a score fell below the previous row's AND the next row stays below it."""
    decreased = (home < home.shift()) | (away < away.shift())
    recovered = (home.shift(-1) >= home.shift()) & (away.shift(-1) >= away.shift())
    return int((decreased & ~recovered).sum())


def nba_minute_instant(anchor: date, hour: int, minute: int) -> datetime:
    """The UTC instant of the NBA's ET minute ``hour:minute``
    (24 h) of a game played on ``anchor``.
    Hours before noon belong to the next ET day. Advance the DATE before localizing: adding 24 h to
    a localized instant is an hour off on DST transition days.
    An ambiguous repeated hour (fall-back 1:xx) resolves to its first occurrence.
    """
    day = anchor + timedelta(days=1 if hour < _NOON_HOUR else 0)
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=_EASTERN).astimezone(
        timezone.utc
    )


def _epoch_seconds(times: pd.Series) -> np.ndarray:
    """UTC epoch seconds of a tz-aware timestamp Series (unit-independent)."""
    return (times - _EPOCH).dt.total_seconds().to_numpy()


def _live_play_seconds(pbp: pd.DataFrame, period: Optional[int] = None) -> np.ndarray:
    """Real times (epoch s) of the live plays (shots, free throws, rebounds, turnovers, fouls,
    violations, jump balls; never an instant replay), of one period or of the whole game."""
    is_play = pbp["event_type"].isin(NBA_LIVE_PLAY_EVENT_TYPES) & ~pbp["event_description"].fillna(
        ""
    ).str.startswith(NBA_INSTANT_REPLAY_DESCRIPTION_PREFIX)
    if period is not None:
        is_play &= pbp["period"] == period
    return _epoch_seconds(pbp.loc[is_play, "real_time"])


def _gaps_inside(times: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Intervals (s) between consecutive observations inside [lo, hi], clipped to it, with the
    leading ``[lo, first]`` and trailing ``[last, hi]`` stretches (no observation = one gap)."""
    inside = times[(times > lo) & (times < hi)]
    return np.diff(np.concatenate([[lo], inside, [hi]]))


def _as_of(times: np.ndarray, values: np.ndarray, at: float) -> float:
    """The last value observed at or before ``at``; NaN before the first observation."""
    index = int(np.searchsorted(times, at, side="right")) - 1
    return float(values[index]) if index >= 0 else float("nan")


def _home_won(pbp: pd.DataFrame) -> Optional[bool]:
    """Whether the home team won by the final (maximum) reported score; ``None`` on a tie."""
    home, away = pbp["home_score"].max(), pbp["away_score"].max()
    return None if home == away else bool(home > away)


def _iso(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()


def _start_violations(times: np.ndarray, tip: float) -> List[NbaQualityViolation]:
    """R2b: the price series must start no later than tip-off."""
    if times[0] <= tip:
        return []
    return [
        NbaQualityViolation(
            NbaQualityInvariant.PRICE_SERIES_STARTS_AFTER_TIP_OFF,
            f"first price {_iso(times[0])} is {(times[0] - tip) / 60:.1f} min after tip-off "
            f"{_iso(tip)}",
        )
    ]


def _q3_violations(
    times: np.ndarray,
    prices: np.ndarray,
    tape: np.ndarray,
    q3: np.ndarray,
    live_span: Tuple[float, float],
) -> List[NbaQualityViolation]:
    """R2 (coverage of Q3), R3a (price gap), R3b (tape gap), R3c (gap hiding a move)."""
    q3_start, q3_end = q3.min(), q3.max()
    found: List[NbaQualityViolation] = []
    if times[0] > q3_start or times[-1] < q3_end:
        found.append(
            NbaQualityViolation(
                NbaQualityInvariant.PRICE_SERIES_MISSES_Q3,
                f"prices span {_iso(times[0])} .. {_iso(times[-1])} but Q3 spans "
                f"{_iso(q3_start)} .. {_iso(q3_end)}",
            )
        )
    start_price = _as_of(times, prices, q3_start)
    is_mid = NBA_MID_PRICE_LOW < start_price < NBA_MID_PRICE_HIGH
    price_gap = _gaps_inside(times, q3_start, q3_end).max()
    if is_mid and price_gap > NBA_Q3_PRICE_GAP_MAX_SECONDS:
        found.append(
            NbaQualityViolation(
                NbaQualityInvariant.PRICE_GAP_IN_Q3,
                f"{price_gap / 60:.1f} min without a price inside Q3 at price {start_price:.3f} "
                f"(limit {NBA_Q3_PRICE_GAP_MAX_SECONDS}s)",
            )
        )
    tape_gap = _gaps_inside(tape, q3_start, q3_end).max()
    if is_mid and tape_gap > NBA_Q3_TAPE_GAP_MAX_SECONDS:
        # An outage is a gap the game's OWN trade rate says should have held trades; a thin
        # market is quiet all game. (Short-circuit above: a gap this long means end > tip.)
        tip, end = live_span
        rate_per_minute = int(((tape > tip) & (tape < end)).sum()) / ((end - tip) / 60)
        expected = tape_gap / 60 * rate_per_minute
        if expected >= NBA_Q3_TAPE_GAP_MIN_EXPECTED_TRADES:
            found.append(
                NbaQualityViolation(
                    NbaQualityInvariant.TRADE_TAPE_GAP_IN_Q3,
                    f"{tape_gap / 60:.1f} min without a trade inside Q3 at price "
                    f"{start_price:.3f} (limit {NBA_Q3_TAPE_GAP_MAX_SECONDS}s; the game's own "
                    f"rate expects {expected:.0f} trades in it)",
                )
            )
    gap_at = np.flatnonzero(
        (np.diff(times) > NBA_Q3_PRICE_GAP_JUMP_TRIGGER_SECONDS)
        & (times[1:] > q3_start)
        & (times[:-1] < q3_end)
    )
    # The move across a gap counts the tick after it: a gap often ends in a 1-tick catch-up.
    move = np.maximum(
        np.abs(prices[gap_at + 1] - prices[gap_at]),
        np.abs(prices[np.minimum(gap_at + 2, len(prices) - 1)] - prices[gap_at]),
    )
    trades = np.searchsorted(tape, times[gap_at + 1], side="right") - np.searchsorted(
        tape, times[gap_at], side="left"
    )
    hides = (move >= NBA_Q3_PRICE_GAP_MIN_MOVE) | (trades == 0)
    if is_mid and hides.any():
        worst = int(np.argmax(hides))
        found.append(
            NbaQualityViolation(
                NbaQualityInvariant.PRICE_GAP_HIDES_MOVE_IN_Q3,
                f"{len(gap_at)} price gaps over {NBA_Q3_PRICE_GAP_JUMP_TRIGGER_SECONDS}s in Q3; "
                f"the one from {_iso(times[gap_at[worst]])} moved {move[worst]:.3f} with "
                f"{int(trades[worst])} trades inside",
            )
        )
    return found


def _post_game_violations(
    times: np.ndarray, prices: np.ndarray, end: float, home_won: Optional[bool]
) -> List[NbaQualityViolation]:
    """R4: junk ticks after the last live play, against the winner-side reference price."""
    if home_won is None:
        return []
    winner_side = prices if home_won else 1 - prices
    reference_window = (times >= end - NBA_POST_GAME_REFERENCE_LEAD_SECONDS) & (
        times <= end + NBA_POST_GAME_SETTLE_SECONDS
    )
    reference = (
        float(np.median(winner_side[reference_window]))
        if reference_window.any()
        else _as_of(times, winner_side, end)
    )
    post = times > end + NBA_POST_GAME_SETTLE_SECONDS
    on_plateau = (
        np.abs(prices[post] - NBA_POST_GAME_PLATEAU_CENTER) < NBA_POST_GAME_PLATEAU_HALF_WIDTH
    )
    junk = int(
        (
            (winner_side[post] < reference - NBA_POST_GAME_JUNK_DROP)
            | (on_plateau & (reference > NBA_POST_GAME_PLATEAU_MIN_REFERENCE))
        ).sum()
    )
    if junk < NBA_POST_GAME_JUNK_MIN_TICKS:
        return []
    return [
        NbaQualityViolation(
            NbaQualityInvariant.POST_GAME_PRICE_JUNK,
            f"{junk} post-game ticks off the winner-side reference {reference:.3f} "
            f"(limit {NBA_POST_GAME_JUNK_MIN_TICKS - 1})",
        )
    ]


def _orientation_violations(
    times: np.ndarray, prices: np.ndarray, end: float, pbp: pd.DataFrame, home_won: Optional[bool]
) -> List[NbaQualityViolation]:
    """R7: the YES (= home) price just after the last play must not name the other winner."""
    if home_won is None:
        return []
    at = end + NBA_POST_GAME_SETTLE_SECONDS
    price = _as_of(times, prices, at)  # NaN before the first tick: neither comparison holds
    says_home = price >= 1 - NBA_ORIENTATION_DECISIVE_LOSER_SIDE_PRICE
    says_away = price <= NBA_ORIENTATION_DECISIVE_LOSER_SIDE_PRICE
    if not ((says_away and home_won) or (says_home and not home_won)):
        return []
    home, away = int(pbp["home_score"].max()), int(pbp["away_score"].max())
    return [
        NbaQualityViolation(
            NbaQualityInvariant.ORIENTATION_CONTRADICTS_PBP,
            f"PBP final score home {home} - away {away} says the {'home' if home_won else 'away'} "
            f"team won, but the YES (home) price is {price:.3f} at {_iso(at)}, which says the "
            f"{'home' if says_home else 'away'} team won: home/away is likely swapped",
        )
    ]


def find_series_coverage_violations(
    pbp: pd.DataFrame,
    price_ticks: Sequence[Tuple[datetime, Decimal]],
    trade_times: Sequence[datetime],
) -> List[NbaQualityViolation]:
    """Rules R2, R2b, R3a-c, R4 and R7 (home/away orientation) of the per-game audit: the price
    series and the trade tape
    read against the PBP's real-time spans (empty list = clean). Detection and refusal only.

    Needs the COMPLETE offline series, so ``produce_bars`` calls it only when a trade tape is
    wired (a backtest or batch run); the live and paper path holds a growing prefix of the series
    and no tape and never calls it. A game with a day-late event tail (R1) is judged by the
    real-time check alone: its spans mean nothing here.
    """
    plays = _live_play_seconds(pbp)
    if not plays.size:
        return []  # no live play, no tip-off to read the series against
    tip, end = plays.min(), plays.max()
    if (_epoch_seconds(pbp["real_time"]) > tip + NBA_PBP_TAIL_MAX_SECONDS).any():
        return []
    raw_times = np.fromiter((t.timestamp() for t, _ in price_ticks), dtype=float)
    raw_prices = np.fromiter((float(p) for _, p in price_ticks), dtype=float)
    order = np.argsort(raw_times, kind="stable")
    times, prices = raw_times[order], raw_prices[order]
    keep = np.append(np.diff(times) > 0, True)  # the same timestamp keeps its last price
    times, prices = times[keep], prices[keep]
    tape = np.sort(np.fromiter((t.timestamp() for t in trade_times), dtype=float))

    found = _start_violations(times, tip)
    q3 = _live_play_seconds(pbp, NBA_Q3_PERIOD)
    if q3.size:
        found += _q3_violations(times, prices, tape, q3, (tip, end))
    home_won = _home_won(pbp)
    found += _post_game_violations(times, prices, end, home_won)
    found += _orientation_violations(times, prices, end, pbp, home_won)
    return found


def find_real_time_violations(
    pbp: pd.DataFrame, game_date: str, latest_price_timestamp: datetime
) -> List[NbaQualityViolation]:
    """The four real-time invariants over the cached PBP rows (empty list = clean).

    Public so ``produce_bars`` can refuse a corrupt game BEFORE reading prices or the tape.
    """
    found: List[NbaQualityViolation] = []
    plays = _live_play_seconds(pbp)
    if plays.size:  # no live play, no tip-off to measure the span from
        tail = int(
            (_epoch_seconds(pbp["real_time"]) > plays.min() + NBA_PBP_TAIL_MAX_SECONDS).sum()
        )
        live_span = plays.max() - plays.min()
        if tail or live_span > NBA_LIVE_SPAN_MAX_SECONDS:
            found.append(
                NbaQualityViolation(
                    NbaQualityInvariant.REAL_TIME_SPAN_EXCEEDS_GAME,
                    f"{tail} events more than {NBA_PBP_TAIL_MAX_SECONDS}s after tip-off; live "
                    f"span {live_span:.0f}s (limit {NBA_LIVE_SPAN_MAX_SECONDS}s): the event "
                    "times are not one game's real times (a day-late tail); refused. Re-run "
                    "scripts/recache_nba_pbp_real_time.py for this game: the join repairs a "
                    "one-day ESPN tail",
                )
            )
    live = pbp[pbp["period"] >= 1]
    real = live["real_time"]

    inversion = (real.cummax() - real).max()
    if inversion > timedelta(seconds=NBA_MAX_REAL_TIME_INVERSION_SECONDS):
        found.append(
            NbaQualityViolation(
                NbaQualityInvariant.REAL_TIME_OUT_OF_ORDER,
                f"an event is {inversion.total_seconds():.0f}s earlier in real time than one "
                f"before it in PBP order (tolerance {NBA_MAX_REAL_TIME_INVERSION_SECONDS}s)",
            )
        )

    parts = live["game_clock"].str.extract(r"^(\d+):(\d+)$").astype(float)
    clock = parts[0] * 60 + parts[1]  # NaN on period-boundary rows with an empty clock
    for period, rows in live.groupby("period"):
        length = (
            NBA_OVERTIME_PERIOD_SECONDS
            if period >= NBA_FIRST_OVERTIME_PERIOD
            else NBA_REGULATION_PERIOD_SECONDS
        )
        elapsed = clock[rows.index].max() - clock[rows.index].min()
        if elapsed < NBA_PERIOD_MIN_ELAPSED_SHARE * length:
            continue
        span = (rows["real_time"].max() - rows["real_time"].min()).total_seconds()
        if span < NBA_MIN_PERIOD_REAL_TO_GAME_CLOCK_RATIO * elapsed:
            found.append(
                NbaQualityViolation(
                    NbaQualityInvariant.PERIOD_REAL_SPAN_EQUALS_GAME_CLOCK,
                    f"period {period} took {span:.0f}s of real time for {elapsed:.0f}s of game "
                    f"clock (ratio {span / elapsed:.2f} < "
                    f"{NBA_MIN_PERIOD_REAL_TO_GAME_CLOCK_RATIO}): "
                    "the event times follow the game clock, not real time",
                )
            )

    anchor = date.fromisoformat(game_date)
    event_dates = set(real.dt.tz_convert(_EASTERN).dt.date)
    if not event_dates <= {anchor, anchor + timedelta(days=1)} or real.max() > (
        latest_price_timestamp + timedelta(seconds=NBA_REAL_TIME_PRICE_SPAN_SLACK_SECONDS)
    ):
        found.append(
            NbaQualityViolation(
                NbaQualityInvariant.REAL_TIME_OUTSIDE_GAME_SPAN,
                f"event times span {real.min().isoformat()} .. {real.max().isoformat()}; game "
                f"date {game_date}, price series ends {latest_price_timestamp.isoformat()}",
            )
        )

    boundaries = live[live["event_type"].isin(NBA_PERIOD_BOUNDARY_EVENT_TYPES)]
    minutes = boundaries["event_description"].str.extract(_BOUNDARY_MINUTE).dropna()
    if not minutes.empty:
        # The NBA's minute, read on the game's ET date as an absolute instant, so a whole-day
        # shift of the event times (ESPN once dated a game's overtime +24 h) is caught.
        hour = minutes[0].astype(int) % 12 + 12 * (minutes[2] == "PM")
        expected = [
            nba_minute_instant(anchor, int(h), int(m))
            for h, m in zip(hour, minutes[1].astype(int), strict=False)
        ]
        offset = (real[minutes.index] - pd.Series(expected, index=minutes.index)).dt.total_seconds()
        is_end = boundaries.loc[minutes.index, "event_type"] == NBA_PERIOD_END_EVENT_TYPE
        low = is_end.map(
            {True: NBA_PERIOD_END_OFFSET_SECONDS_MIN, False: NBA_PERIOD_START_OFFSET_SECONDS_MIN}
        )
        high = is_end.map(
            {True: NBA_PERIOD_END_OFFSET_SECONDS_MAX, False: NBA_PERIOD_START_OFFSET_SECONDS_MAX}
        )
        # The FINAL period's end row has no next period to time against and ESPN may stamp it
        # after the game ended: it is also accepted when its last LIVE play
        # agrees with the NBA minute and the end row trails it by a long gap (constant.py has
        # why this is "or", not "instead").
        last_play = boundaries.loc[minutes.index, "period"].map(
            live[_live_play_mask(live)].groupby("period")["real_time"].last()
        )
        last_play_offset = (last_play - pd.Series(expected, index=minutes.index)).dt.total_seconds()
        is_final_end = is_end & (boundaries.loc[minutes.index, "period"] == live["period"].max())
        late_but_played_out = (
            is_final_end
            & offset.between(NBA_PERIOD_END_OFFSET_SECONDS_MAX, NBA_FINAL_END_ROW_MAX_LATE_SECONDS)
            & ((offset - last_play_offset) >= NBA_FINAL_END_ROW_MIN_GAP_AFTER_LAST_PLAY_SECONDS)
            & last_play_offset.between(
                NBA_FINAL_LAST_PLAY_OFFSET_SECONDS_MIN, NBA_PERIOD_END_OFFSET_SECONDS_MAX
            )
        )
        bad = offset[((offset < low) | (offset > high)) & ~late_but_played_out]
        if not bad.empty:
            found.append(
                NbaQualityViolation(
                    NbaQualityInvariant.PERIOD_BOUNDARY_CONTRADICTS_REAL_TIME,
                    f"{len(bad)} of {len(minutes)} period start/end rows are outside the measured "
                    f"offset window of the NBA's own period minute (end rows "
                    f"[{NBA_PERIOD_END_OFFSET_SECONDS_MIN}, {NBA_PERIOD_END_OFFSET_SECONDS_MAX}]s, "
                    f"start rows [{NBA_PERIOD_START_OFFSET_SECONDS_MIN}, "
                    f"{NBA_PERIOD_START_OFFSET_SECONDS_MAX}]s); largest offset "
                    f"{bad.abs().max():.0f}s",
                )
            )

    found.extend(_break_violations(live, game_date))
    return found


def _live_play_mask(live: pd.DataFrame) -> pd.Series:
    """Rows that are live play: not a substitution, period boundary or "Instant Replay" row."""
    return ~live["event_type"].isin(NBA_NON_LIVE_PLAY_EVENT_TYPES) & ~live[
        "event_description"
    ].str.startswith(NBA_INSTANT_REPLAY_DESCRIPTION_PREFIX, na=False)


def _break_violations(live: pd.DataFrame, game_date: str) -> List[NbaQualityViolation]:
    """Breaks between consecutive periods: last live play of one to the first live play of the next.

    The "End of Nth Period" row is NOT the start of the break: ESPN and the NBA text stamp it at
    the END of the break for some games, as they do substitutions made during the break and the
    "Instant Replay" row (constant.py has the measurement). Only a period that has an end row has
    a break to time; a period with a next period but no end row is logged as untimed.
    """
    plays = live[_live_play_mask(live)].groupby("period")["real_time"]
    lasts, firsts = plays.last(), plays.first()
    ended = set(live[live["event_type"] == NBA_PERIOD_END_EVENT_TYPE]["period"])
    bad: List[str] = []
    for period, last in lasts.items():
        if period + 1 not in firsts.index:
            continue
        if period not in ended:
            logger.warning(
                "nba_period_break_untimed",
                extra={"game_date": game_date, "period": int(period)},
            )
            continue
        gap = (firsts[period + 1] - last).total_seconds()
        low, high = (
            (NBA_HALFTIME_BREAK_SECONDS_MIN, NBA_HALFTIME_BREAK_SECONDS_MAX)
            if period == _HALFTIME_AFTER_PERIOD
            else (NBA_QUARTER_BREAK_SECONDS_MIN, NBA_QUARTER_BREAK_SECONDS_MAX)
        )
        if not low <= gap <= high:
            bad.append(f"period {period}->{period + 1}: {gap:.0f}s (allowed {low}..{high}s)")
    if not bad:
        return []
    return [NbaQualityViolation(NbaQualityInvariant.PERIOD_BREAK_OUT_OF_BOUNDS, "; ".join(bad))]


def _pbp_feed_violations(
    pbp: pd.DataFrame, check_pbp_class: bool, reconcile_espn_only_score: bool
) -> List[NbaQualityViolation]:
    """PBP class-vs-score consistency and ESPN-only final-score reconciliation checks."""
    found: List[NbaQualityViolation] = []
    # Needs only the rows already held; the caller says whether they have the cached feed shape
    # (see ``nba_pbp_class_consistency``).
    if check_pbp_class:
        consistency = check_pbp_class_consistency(pbp)
        if consistency.contradicting_rows > NBA_MAX_PBP_CLASS_SCORE_CONTRADICTIONS_PER_GAME:
            found.append(
                NbaQualityViolation(
                    NbaQualityInvariant.PBP_CLASS_CONTRADICTS_SCORE,
                    f"{consistency.contradicting_rows} PBP rows whose text-derived made/missed "
                    f"class contradicts the score the row reports; first: "
                    f"{consistency.first_contradiction}",
                )
            )

    if reconcile_espn_only_score:
        reconciliation = reconcile_espn_only_final_score(pbp)
        if reconciliation.mismatch_points > NBA_MAX_ESPN_ONLY_FINAL_SCORE_MISMATCH_POINTS:
            found.append(
                NbaQualityViolation(
                    NbaQualityInvariant.ESPN_ONLY_FINAL_SCORE_MISMATCH,
                    f"the scoring plays credit (home, away) {reconciliation.scored} but the "
                    f"frame ends on {reconciliation.final}: a made-shot flag, a point value or a "
                    "scoring play of the ESPN list is wrong (or the list is short)",
                )
            )
    return found


def _bar_span_violations(
    bars: pd.DataFrame,
    gamestate: pd.DataFrame,
    span_start: datetime,
    span_end: datetime,
    step: timedelta,
) -> List[NbaQualityViolation]:
    """Bar/gamestate alignment and bars outside the game span."""
    found: List[NbaQualityViolation] = []
    bar_closes = (bars["timestamp"] + step).reset_index(drop=True)
    if (
        len(bars) != len(gamestate)
        or not (bar_closes == gamestate["timestamp"].reset_index(drop=True)).all()
    ):
        found.append(
            NbaQualityViolation(
                NbaQualityInvariant.GAMESTATE_BAR_MISALIGNED,
                f"{len(bars)} bars vs {len(gamestate)} gamestate rows; every gamestate "
                "timestamp must equal its bar timestamp + step",
            )
        )

    outside = bars[(bars["timestamp"] <= span_start - step) | (bars["timestamp"] > span_end + step)]
    if not outside.empty:
        found.append(
            NbaQualityViolation(
                NbaQualityInvariant.BAR_OUTSIDE_GAME_SPAN,
                f"{len(outside)} bars outside the game span {span_start.isoformat()} .. "
                f"{span_end.isoformat()} (+- one step); first at {outside['timestamp'].iloc[0]}",
            )
        )
    return found


def _gamestate_counter_violations(gamestate: pd.DataFrame) -> List[NbaQualityViolation]:
    """Negative values, score regressions and non-cumulative assist counters."""
    found: List[NbaQualityViolation] = []
    for column in _NON_NEGATIVE_COLUMNS:
        negative = gamestate[gamestate[column] < 0]
        if not negative.empty:
            found.append(
                NbaQualityViolation(
                    NbaQualityInvariant.NEGATIVE_VALUE,
                    f"{column} < 0 in {len(negative)} rows; first at "
                    f"{negative['timestamp'].iloc[0]}",
                )
            )

    home, away = gamestate["home_score"], gamestate["away_score"]
    was_scored = (home.shift() > 0) | (away.shift() > 0)
    to_zero = gamestate[was_scored & (home == 0) & (away == 0)]
    if not to_zero.empty:
        found.append(
            NbaQualityViolation(
                NbaQualityInvariant.SCORE_REGRESSED_TO_ZERO,
                f"score returned to 0-0 after a reported score in {len(to_zero)} of "
                f"{len(gamestate)} rows; first at {to_zero['timestamp'].iloc[0]}",
            )
        )
    unrecovered = count_unrecovered_score_decreases(home, away)
    if unrecovered > NBA_MAX_UNRECOVERED_SCORE_DECREASES_PER_GAME:
        found.append(
            NbaQualityViolation(
                NbaQualityInvariant.SCORE_DECREASES_EXCEEDED,
                f"{unrecovered} unrecovered score decreases exceed the tolerance of "
                f"{NBA_MAX_UNRECOVERED_SCORE_DECREASES_PER_GAME} per game",
            )
        )

    for column in ("home_ast", "away_ast"):
        if (gamestate[column].diff() < 0).any():
            found.append(
                NbaQualityViolation(
                    NbaQualityInvariant.ASSIST_COUNTER_DECREASED, f"{column} is not cumulative"
                )
            )
    return found


@dataclass(frozen=True, eq=False)
class NbaGameEvidence:
    """Everything the invariants of one game are judged on.

    Attributes:
        bars: the main bar frame (``timestamp`` = bucket START).
        gamestate: the sidecar frame (``timestamp`` = bar close), in emission order.
        credited_assists: home + away assists the parser credited by the game's last event.
        assisted_made_fgs: made-FG PBP rows whose description ends in the assist token; the
            credited total must equal it exactly.
        winner_side_settlement_price: the market's resolved yes price read on the winner's
            side (``None`` = game undecided or no resolved price to judge).
        span_start: first live PBP event timestamp of the game.
        span_end: last live PBP event timestamp of the game.
        frequency_seconds: the bar cadence.
        pbp: the cached PBP frame (``real_time``, ``game_clock``, ``period``, ``event_type``,
            ``event_description``) the gamestate was parsed from.
        game_date: the game's ET calendar date; event times must fall on it or the next day.
        latest_price_timestamp: the newest price the loader holds for the game.
        check_pbp_class: run the PBP class-vs-score consistency check. True for the cached feed
            (batch producer, backtest); False for the live/paper feed (REPORT policy), whose rows
            repeat the running score and list late-edited plays out of order.
        reconcile_espn_only_score: run the final-score reconciliation instead, True only for an
            ``espn_only`` frame under RAISE; never together with ``check_pbp_class``.
    """

    bars: pd.DataFrame
    gamestate: pd.DataFrame
    credited_assists: int
    assisted_made_fgs: int
    winner_side_settlement_price: Optional[Decimal]
    span_start: datetime
    span_end: datetime
    frequency_seconds: int
    pbp: pd.DataFrame
    game_date: str
    latest_price_timestamp: datetime
    check_pbp_class: bool
    reconcile_espn_only_score: bool


def find_violations(evidence: NbaGameEvidence) -> Tuple[NbaQualityViolation, ...]:
    """Return every violated invariant for one game (empty tuple = clean)."""
    found: List[NbaQualityViolation] = []
    found.extend(
        find_real_time_violations(evidence.pbp, evidence.game_date, evidence.latest_price_timestamp)
    )
    found.extend(
        _pbp_feed_violations(
            evidence.pbp, evidence.check_pbp_class, evidence.reconcile_espn_only_score
        )
    )

    if evidence.gamestate.empty:
        found.append(
            NbaQualityViolation(
                NbaQualityInvariant.NO_GAMESTATE_ROWS,
                f"{len(evidence.bars)} bars but no gamestate rows",
            )
        )
        return tuple(found)

    found.extend(
        _bar_span_violations(
            evidence.bars,
            evidence.gamestate,
            evidence.span_start,
            evidence.span_end,
            timedelta(seconds=evidence.frequency_seconds),
        )
    )
    found.extend(_gamestate_counter_violations(evidence.gamestate))

    if evidence.credited_assists != evidence.assisted_made_fgs:
        found.append(
            NbaQualityViolation(
                NbaQualityInvariant.ASSIST_COUNT_MISMATCH,
                f"PBP holds {evidence.assisted_made_fgs} assisted made FGs but "
                f"{evidence.credited_assists} assists were credited",
            )
        )

    if (
        evidence.winner_side_settlement_price is not None
        and evidence.winner_side_settlement_price < NBA_MIN_WINNER_SIDE_SETTLEMENT_PRICE
    ):
        found.append(
            NbaQualityViolation(
                NbaQualityInvariant.SETTLEMENT_CONTRADICTS_OUTCOME,
                f"the resolved market price is {evidence.winner_side_settlement_price} on the "
                f"winner's side (< {NBA_MIN_WINNER_SIDE_SETTLEMENT_PRICE}); the price series is "
                "likely inverted",
            )
        )
    return tuple(found)


def log_violations(game_id: str, violations: Tuple[NbaQualityViolation, ...]) -> None:
    """Log each violation at ERROR with structured extras (game id, invariant, detail)."""
    for violation in violations:
        logger.error(
            "nba_game_data_quality_violation",
            extra={
                "game_id": game_id,
                "invariant": violation.invariant.value,
                "detail": violation.detail,
            },
        )
