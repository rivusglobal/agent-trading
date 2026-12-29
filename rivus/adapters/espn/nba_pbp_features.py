"""Pure, deterministic causal derivation of NBA in-game PBP features from ESPN summaries.

Reads strictly ``header``, ``boxscore.players`` (pre-tipoff starters), and ``plays[]`` — never
``injuries[]``. Every feature at play ``i`` is a strict causal function of plays ``0..i`` plus
pre-tipoff starters, stamped at the play's monotonic ESPN UTC ``wallclock`` (running maximum so
rare out-of-order ESPN wallclocks can only delay visibility, never advance it).

Plays sharing the same monotonic UTC second collapse to the post-last-play state at that second,
producing strictly increasing ``FieldObservation`` series ready for ``FieldStore`` with
``FieldCadence.EVENT`` + ``AlignmentPolicy.FFILL`` (``UNBOUNDED_CARRY``) for exact 15s ``BarGrid``
parity.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from rivus.adapters.espn.constant import (
    ESPN_NBA_AWAY_BLK,
    ESPN_NBA_AWAY_BONUS,
    ESPN_NBA_AWAY_EFG_PCT,
    ESPN_NBA_AWAY_FTR,
    ESPN_NBA_AWAY_MAX_PLAYER_FOULS,
    ESPN_NBA_AWAY_ON_COURT_MAX_FOULS,
    ESPN_NBA_AWAY_ORB_PCT,
    ESPN_NBA_AWAY_QUARTER_FOULS,
    ESPN_NBA_AWAY_STARTERS_ON_COURT,
    ESPN_NBA_AWAY_STL,
    ESPN_NBA_AWAY_TIMEOUTS_REMAINING,
    ESPN_NBA_AWAY_TIMEOUTS_USED,
    ESPN_NBA_AWAY_TOV_PCT,
    ESPN_NBA_FOUR_FACTORS_FTA_WEIGHT,
    ESPN_NBA_HOME_BLK,
    ESPN_NBA_HOME_BONUS,
    ESPN_NBA_HOME_EFG_PCT,
    ESPN_NBA_HOME_FTR,
    ESPN_NBA_HOME_MAX_PLAYER_FOULS,
    ESPN_NBA_HOME_ON_COURT_MAX_FOULS,
    ESPN_NBA_HOME_ORB_PCT,
    ESPN_NBA_HOME_POSSESSION,
    ESPN_NBA_HOME_QUARTER_FOULS,
    ESPN_NBA_HOME_STARTERS_ON_COURT,
    ESPN_NBA_HOME_STL,
    ESPN_NBA_HOME_TIMEOUTS_REMAINING,
    ESPN_NBA_HOME_TIMEOUTS_USED,
    ESPN_NBA_HOME_TOV_PCT,
    ESPN_NBA_LAST_TWO_MINUTES_BONUS_FOUL_THRESHOLD,
    ESPN_NBA_LAST_TWO_MINUTES_SECONDS,
    ESPN_NBA_OVERTIME_BONUS_FOUL_THRESHOLD,
    ESPN_NBA_OVERTIME_TIMEOUTS,
    ESPN_NBA_PBP_FEATURES_FIELD_NAMES,
    ESPN_NBA_Q4_FINAL_3M_MAX_TIMEOUTS,
    ESPN_NBA_Q4_FINAL_3M_SECONDS,
    ESPN_NBA_Q4_MAX_TIMEOUTS,
    ESPN_NBA_REGULATION_BONUS_FOUL_THRESHOLD,
    ESPN_NBA_REGULATION_PERIODS,
    ESPN_NBA_REGULATION_TIMEOUTS,
    ESPN_NBA_STARTERS_PER_TEAM,
)
from rivus.adapters.espn.core_odds_parser import parse_espn_utc_timestamp
from rivus.adapters.espn.errors import EspnNbaPbpFeaturesError
from rivus.adapters.espn.market_data.constant import ESPN_TO_NBA_TRICODE
from rivus.adapters.espn.market_data.summary_parser import espn_clock_seconds
from rivus.adapters.espn.types import EspnPlay, EspnSummary
from rivus.core.market_data.fields.field.types import FieldObservation

_EXACT_TURNOVER_TYPES: frozenset[str] = frozenset(
    {
        "traveling",
        "offensive charge",
        "double dribble",
        "discontinue dribble",
        "palming",
        "backcourt",
        "5-second violation",
        "8-second violation",
        "shot clock violation",
        "bad pass",
        "lost ball",
        "step out of bounds",
    }
)
_FINAL_FT_MARKERS: tuple[str, ...] = ("1 of 1", "2 of 2", "3 of 3")
_NON_POSSESSION_FT_MARKERS: tuple[str, ...] = ("technical", "flagrant", "clear path")


class _EspnExactPlayType(StrEnum):
    END_PERIOD = "end period"
    END_GAME = "end game"
    SUBSTITUTION = "substitution"
    JUMPBALL = "jumpball"
    JUMP_BALL = "jump ball"


_END_PERIOD_TYPES: frozenset[str] = frozenset(
    {_EspnExactPlayType.END_PERIOD, _EspnExactPlayType.END_GAME}
)
_JUMPBALL_TYPES: frozenset[str] = frozenset(
    {_EspnExactPlayType.JUMPBALL, _EspnExactPlayType.JUMP_BALL}
)


class _TeamSide(StrEnum):
    HOME = "home"
    AWAY = "away"

    def opponent(self) -> _TeamSide:
        return _TeamSide.AWAY if self is _TeamSide.HOME else _TeamSide.HOME


@dataclass(frozen=True)
class NbaSummaryTeams:
    """Resolved home/away ESPN team ids, canonical NBA tricodes, and completion flag."""

    home_team_id: str
    away_team_id: str
    home_tricode: str
    away_tricode: str
    completed: bool


@dataclass(frozen=True)
class NbaPbpFeatureSnapshot:
    """Immutable causal feature vector at one monotonic ESPN wallclock second."""

    timestamp: datetime
    home_efg_pct: float
    away_efg_pct: float
    home_tov_pct: float
    away_tov_pct: float
    home_orb_pct: float
    away_orb_pct: float
    home_ftr: float
    away_ftr: float
    home_stl: float
    away_stl: float
    home_blk: float
    away_blk: float
    home_quarter_fouls: float
    away_quarter_fouls: float
    home_bonus: float
    away_bonus: float
    home_max_player_fouls: float
    away_max_player_fouls: float
    home_on_court_max_fouls: float
    away_on_court_max_fouls: float
    home_timeouts_used: float
    away_timeouts_used: float
    home_timeouts_remaining: float
    away_timeouts_remaining: float
    home_possession: float
    home_starters_on_court: float
    away_starters_on_court: float
    home_on_court_plus_minus: float
    away_on_court_plus_minus: float

    def field_values(self) -> dict[str, float]:
        return {
            ESPN_NBA_HOME_EFG_PCT: self.home_efg_pct,
            ESPN_NBA_AWAY_EFG_PCT: self.away_efg_pct,
            ESPN_NBA_HOME_TOV_PCT: self.home_tov_pct,
            ESPN_NBA_AWAY_TOV_PCT: self.away_tov_pct,
            ESPN_NBA_HOME_ORB_PCT: self.home_orb_pct,
            ESPN_NBA_AWAY_ORB_PCT: self.away_orb_pct,
            ESPN_NBA_HOME_FTR: self.home_ftr,
            ESPN_NBA_AWAY_FTR: self.away_ftr,
            ESPN_NBA_HOME_STL: self.home_stl,
            ESPN_NBA_AWAY_STL: self.away_stl,
            ESPN_NBA_HOME_BLK: self.home_blk,
            ESPN_NBA_AWAY_BLK: self.away_blk,
            ESPN_NBA_HOME_QUARTER_FOULS: self.home_quarter_fouls,
            ESPN_NBA_AWAY_QUARTER_FOULS: self.away_quarter_fouls,
            ESPN_NBA_HOME_BONUS: self.home_bonus,
            ESPN_NBA_AWAY_BONUS: self.away_bonus,
            ESPN_NBA_HOME_MAX_PLAYER_FOULS: self.home_max_player_fouls,
            ESPN_NBA_AWAY_MAX_PLAYER_FOULS: self.away_max_player_fouls,
            ESPN_NBA_HOME_ON_COURT_MAX_FOULS: self.home_on_court_max_fouls,
            ESPN_NBA_AWAY_ON_COURT_MAX_FOULS: self.away_on_court_max_fouls,
            ESPN_NBA_HOME_TIMEOUTS_USED: self.home_timeouts_used,
            ESPN_NBA_AWAY_TIMEOUTS_USED: self.away_timeouts_used,
            ESPN_NBA_HOME_TIMEOUTS_REMAINING: self.home_timeouts_remaining,
            ESPN_NBA_AWAY_TIMEOUTS_REMAINING: self.away_timeouts_remaining,
            ESPN_NBA_HOME_POSSESSION: self.home_possession,
            ESPN_NBA_HOME_STARTERS_ON_COURT: self.home_starters_on_court,
            ESPN_NBA_AWAY_STARTERS_ON_COURT: self.away_starters_on_court,
        }


@dataclass
class _TeamAccumulator:
    fgm: int = 0
    fga: int = 0
    fg3m: int = 0
    fta: int = 0
    oreb: int = 0
    dreb: int = 0
    tov: int = 0
    stl: int = 0
    blk: int = 0
    quarter_fouls: int = 0
    last_2min_fouls: int = 0
    timeouts_used: int = 0
    timeouts_remaining: int = ESPN_NBA_REGULATION_TIMEOUTS
    player_fouls: dict[str, int] = field(default_factory=dict)
    starters: set[str] = field(default_factory=set)
    on_court: set[str] = field(default_factory=set)
    subbed_in_before: set[str] = field(default_factory=set)
    plus_minus: dict[str, int] = field(default_factory=dict)

    def note_pre_sub_participant(self, player_id: str) -> None:
        """Causally recognize a starter when boxscore starters were absent or incomplete."""
        if (
            len(self.starters) < ESPN_NBA_STARTERS_PER_TEAM
            and player_id
            and player_id not in self.subbed_in_before
        ):
            self.starters.add(player_id)
            self.on_court.add(player_id)

    def max_player_fouls(self) -> float:
        return float(max(self.player_fouls.values(), default=0))

    def on_court_max_fouls(self) -> float:
        return float(max((self.player_fouls.get(pid, 0) for pid in self.on_court), default=0))

    def starters_on_court(self) -> float:
        return float(len(self.on_court & self.starters))

    def on_court_plus_minus(self) -> float:
        """Mean in-game plus-minus of the five on court; NaN when the lineup is not five."""
        if len(self.on_court) != ESPN_NBA_STARTERS_PER_TEAM:
            return math.nan
        return sum(self.plus_minus.get(pid, 0) for pid in self.on_court) / len(self.on_court)


def _canonical_tricode(raw_abbr: str) -> str:
    upper = raw_abbr.strip().upper()
    return ESPN_TO_NBA_TRICODE.get(upper, upper)


def _normalize_type_text(raw: str) -> str:
    """Collapse internal newlines and repeated spaces (e.g. ``'Bad Pass\\nTurnover'``)."""
    return " ".join(raw.lower().split())


def _safe_ratio(num: float, denom: float) -> float:
    return num / denom if denom > 0.0 else math.nan


def _participant_ids(play: EspnPlay) -> tuple[str, ...]:
    raw_participants = play.get("participants")
    if not isinstance(raw_participants, list):
        return ()
    ids: list[str] = []
    for entry in raw_participants:
        if not isinstance(entry, dict):
            continue
        athlete = entry.get("athlete")
        if isinstance(athlete, dict):
            raw_id = athlete.get("id")
            if raw_id is not None and str(raw_id).strip():
                ids.append(str(raw_id).strip())
    return tuple(ids)


def resolve_summary_teams(
    summary: Mapping[str, object],
    *,
    expected_home_tricode: str | None = None,
    expected_away_tricode: str | None = None,
    game_label: str = "",
) -> NbaSummaryTeams:
    """Extract and validate home/away team ids, tricodes, and completion status from ``header``."""
    label = f" ({game_label})" if game_label else ""
    header = summary.get("header")
    competitions = header.get("competitions") if isinstance(header, Mapping) else None
    if (
        not isinstance(competitions, list)
        or not competitions
        or not isinstance(competitions[0], Mapping)
    ):
        raise EspnNbaPbpFeaturesError(f"ESPN summary{label}: missing header.competitions[0]")
    comp = competitions[0]
    status = comp.get("status")
    status_type = status.get("type") if isinstance(status, Mapping) else None
    completed = bool(status_type.get("completed")) if isinstance(status_type, Mapping) else False

    competitors = comp.get("competitors")
    if not isinstance(competitors, list) or len(competitors) < 2:
        raise EspnNbaPbpFeaturesError(f"ESPN summary{label}: missing header competitors")

    home_id = ""
    away_id = ""
    home_code = ""
    away_code = ""
    for competitor in competitors:
        if not isinstance(competitor, Mapping):
            continue
        side = str(competitor.get("homeAway") or "").strip().lower()
        team_obj = competitor.get("team")
        if not isinstance(team_obj, Mapping):
            continue
        tid = str(team_obj.get("id") or competitor.get("id") or "").strip()
        abbr = _canonical_tricode(str(team_obj.get("abbreviation") or ""))
        if side == _TeamSide.HOME.value:
            home_id, home_code = tid, abbr
        elif side == _TeamSide.AWAY.value:
            away_id, away_code = tid, abbr

    if not (home_id and away_id and home_code and away_code) or home_id == away_id:
        raise EspnNbaPbpFeaturesError(
            f"ESPN summary{label}: incomplete home/away team mapping "
            f"(home={home_id!r}/{home_code!r}, away={away_id!r}/{away_code!r})"
        )
    if expected_home_tricode is not None and home_code != expected_home_tricode:
        raise EspnNbaPbpFeaturesError(
            f"ESPN summary{label}: home tricode mismatch: expected {expected_home_tricode!r}, "
            f"got {home_code!r}"
        )
    if expected_away_tricode is not None and away_code != expected_away_tricode:
        raise EspnNbaPbpFeaturesError(
            f"ESPN summary{label}: away tricode mismatch: expected {expected_away_tricode!r}, "
            f"got {away_code!r}"
        )
    return NbaSummaryTeams(
        home_team_id=home_id,
        away_team_id=away_id,
        home_tricode=home_code,
        away_tricode=away_code,
        completed=completed,
    )


def summary_is_completed(summary: Mapping[str, object]) -> bool:
    """True when ``header.competitions[0].status.type.completed`` is explicitly True."""
    header = summary.get("header")
    competitions = header.get("competitions") if isinstance(header, Mapping) else None
    if (
        not isinstance(competitions, list)
        or not competitions
        or not isinstance(competitions[0], Mapping)
    ):
        return False
    status = competitions[0].get("status")
    status_type = status.get("type") if isinstance(status, Mapping) else None
    return bool(status_type.get("completed")) if isinstance(status_type, Mapping) else False


def _starter_ids_from_team_block(team_block: Mapping[str, object]) -> set[str]:
    starter_ids: set[str] = set()
    statistics = team_block.get("statistics")
    if not isinstance(statistics, list):
        return starter_ids
    for stat_group in statistics:
        athletes = stat_group.get("athletes") if isinstance(stat_group, Mapping) else None
        if not isinstance(athletes, list):
            continue
        for entry in athletes:
            if not isinstance(entry, Mapping) or entry.get("starter") is not True:
                continue
            athlete = entry.get("athlete")
            aid = str(athlete.get("id") or "").strip() if isinstance(athlete, Mapping) else ""
            if aid:
                starter_ids.add(aid)
    return starter_ids


def _extract_boxscore_starters(
    summary: Mapping[str, object],
    teams: NbaSummaryTeams,
) -> tuple[set[str], set[str]]:
    """Read pre-tipoff starter athlete ids per side from ``boxscore.players[]`` only."""
    home_starters: set[str] = set()
    away_starters: set[str] = set()
    boxscore = summary.get("boxscore")
    players_by_team = boxscore.get("players") if isinstance(boxscore, Mapping) else None
    if not isinstance(players_by_team, list):
        return home_starters, away_starters

    for team_block in players_by_team:
        team_info = team_block.get("team") if isinstance(team_block, Mapping) else None
        if not isinstance(team_block, Mapping) or not isinstance(team_info, Mapping):
            continue
        tid = str(team_info.get("id") or "").strip()
        abbr = _canonical_tricode(str(team_info.get("abbreviation") or ""))
        if tid == teams.home_team_id or (not tid and abbr == teams.home_tricode):
            home_starters.update(_starter_ids_from_team_block(team_block))
        elif tid == teams.away_team_id or (not tid and abbr == teams.away_tricode):
            away_starters.update(_starter_ids_from_team_block(team_block))
    return home_starters, away_starters


class _NbaPbpTracker:
    """Stateful single-pass causal accumulator over one game's ESPN ``plays[]``."""

    def __init__(
        self,
        teams: NbaSummaryTeams,
        home_starters: set[str],
        away_starters: set[str],
    ) -> None:
        self._teams = teams
        self._sides: dict[_TeamSide, _TeamAccumulator] = {
            _TeamSide.HOME: _TeamAccumulator(
                starters=set(home_starters),
                on_court=set(home_starters),
            ),
            _TeamSide.AWAY: _TeamAccumulator(
                starters=set(away_starters),
                on_court=set(away_starters),
            ),
        }
        self._current_period = 0
        self._q4_final_3m_capped = False
        self._possession: _TeamSide | None = None
        self._home_margin = 0
        self._foul_lineups: dict[_TeamSide, frozenset[str]] = {}

    def _side_of_play(self, play: EspnPlay) -> _TeamSide | None:
        team_obj = play.get("team")
        if not isinstance(team_obj, Mapping):
            return None
        tid = str(team_obj.get("id") or "").strip()
        if tid == self._teams.home_team_id:
            return _TeamSide.HOME
        if tid == self._teams.away_team_id:
            return _TeamSide.AWAY
        return None

    def _current_timeout_cap(self) -> int:
        if self._current_period >= ESPN_NBA_REGULATION_PERIODS + 1:
            return ESPN_NBA_OVERTIME_TIMEOUTS
        if self._current_period == ESPN_NBA_REGULATION_PERIODS:
            return (
                ESPN_NBA_Q4_FINAL_3M_MAX_TIMEOUTS
                if self._q4_final_3m_capped
                else ESPN_NBA_Q4_MAX_TIMEOUTS
            )
        return ESPN_NBA_REGULATION_TIMEOUTS

    def _advance_clock(self, period: int, clock_seconds: int) -> None:
        if period != self._current_period:
            for acc in self._sides.values():
                acc.quarter_fouls = 0
                acc.last_2min_fouls = 0
                if period == ESPN_NBA_REGULATION_PERIODS:
                    acc.timeouts_remaining = min(acc.timeouts_remaining, ESPN_NBA_Q4_MAX_TIMEOUTS)
                elif period > ESPN_NBA_REGULATION_PERIODS:
                    acc.timeouts_remaining = ESPN_NBA_OVERTIME_TIMEOUTS
            self._current_period = period
        if (
            period == ESPN_NBA_REGULATION_PERIODS
            and clock_seconds <= ESPN_NBA_Q4_FINAL_3M_SECONDS
            and not self._q4_final_3m_capped
        ):
            for acc in self._sides.values():
                acc.timeouts_remaining = min(
                    acc.timeouts_remaining, ESPN_NBA_Q4_FINAL_3M_MAX_TIMEOUTS
                )
            self._q4_final_3m_capped = True

    def _handle_shooting_play(
        self,
        play: EspnPlay,
        norm_type: str,
        raw_text: str,
        side: _TeamSide | None,
        participants: tuple[str, ...],
    ) -> None:
        if side is None:
            return
        acc = self._sides[side]
        opp_side = side.opponent()
        if participants:
            acc.note_pre_sub_participant(participants[0])
        points_attempted = int(play.get("pointsAttempted") or 0)
        made = bool(play.get("scoringPlay", False))
        score_value = int(play.get("scoreValue") or 0)

        if points_attempted == 1 or "free throw" in norm_type:
            acc.fta += 1
            if any(marker in norm_type for marker in _NON_POSSESSION_FT_MARKERS):
                return
            if any(marker in norm_type for marker in _FINAL_FT_MARKERS):
                self._possession = opp_side if made else side
            else:
                self._possession = side
            return

        acc.fga += 1
        is_three = (
            points_attempted == 3
            or (made and score_value == 3)
            or "three point" in raw_text.lower()
        )
        if made:
            acc.fgm += 1
            if is_three:
                acc.fg3m += 1
            if len(participants) >= 2:
                acc.note_pre_sub_participant(participants[1])
            self._possession = opp_side
        else:
            if " blocks " in raw_text.lower():
                self._sides[opp_side].blk += 1
            self._possession = side

    def _handle_substitution(
        self,
        side: _TeamSide | None,
        participants: tuple[str, ...],
    ) -> None:
        if side is None or len(participants) < 2:
            return
        acc = self._sides[side]
        player_in, player_out = participants[0], participants[1]
        acc.note_pre_sub_participant(player_out)
        acc.on_court.discard(player_out)
        acc.on_court.add(player_in)
        acc.subbed_in_before.add(player_in)

    def _handle_turnover(
        self,
        raw_text: str,
        side: _TeamSide | None,
        participants: tuple[str, ...],
    ) -> None:
        if side is None:
            return
        acc = self._sides[side]
        opp_side = side.opponent()
        if participants:
            acc.note_pre_sub_participant(participants[0])
        acc.tov += 1
        if raw_text.rstrip().lower().endswith("steals)"):
            self._sides[opp_side].stl += 1
        self._possession = opp_side

    def _handle_foul(
        self,
        norm_type: str,
        clock_seconds: int,
        side: _TeamSide | None,
        participants: tuple[str, ...],
    ) -> None:
        if side is None or "technical" in norm_type:
            return
        acc = self._sides[side]
        if participants:
            pid = participants[0]
            acc.note_pre_sub_participant(pid)
            acc.player_fouls[pid] = acc.player_fouls.get(pid, 0) + 1
        if "double" in norm_type:
            return
        if "offensive" in norm_type:
            self._possession = side.opponent()
            return
        acc.quarter_fouls += 1
        if clock_seconds <= ESPN_NBA_LAST_TWO_MINUTES_SECONDS:
            acc.last_2min_fouls += 1
        self._possession = side.opponent()

    def _handle_challenge(self, raw_text: str, side: _TeamSide | None) -> None:
        if side is None or "retain their timeout" not in raw_text.lower():
            return
        acc = self._sides[side]
        if acc.timeouts_used > 0:
            acc.timeouts_used -= 1
            acc.timeouts_remaining = min(self._current_timeout_cap(), acc.timeouts_remaining + 1)

    def _handle_timeout(self, norm_type: str, side: _TeamSide | None) -> None:
        if side is None or "official" in norm_type or "tv" in norm_type:
            return
        acc = self._sides[side]
        acc.timeouts_used += 1
        acc.timeouts_remaining = max(0, acc.timeouts_remaining - 1)

    def _handle_rebound(
        self,
        norm_type: str,
        side: _TeamSide | None,
        participants: tuple[str, ...],
    ) -> None:
        if side is None:
            return
        self._possession = side
        if not participants:
            return
        acc = self._sides[side]
        acc.note_pre_sub_participant(participants[0])
        if "offensive" in norm_type:
            acc.oreb += 1
        elif "defensive" in norm_type:
            acc.dreb += 1

    def _credit_plus_minus(self, play: EspnPlay, norm_type: str) -> None:
        """Credit a score change to the lineup on court, or for a free throw at the foul."""
        lineups = {side: frozenset(acc.on_court) for side, acc in self._sides.items()}
        if "foul" in norm_type or "technical" in norm_type:
            if "free throw" not in norm_type:
                self._foul_lineups = lineups
        home_score, away_score = play.get("homeScore"), play.get("awayScore")
        if home_score is None or away_score is None:
            return
        delta = int(home_score) - int(away_score) - self._home_margin
        if delta == 0:
            return
        self._home_margin += delta
        is_free_throw = play.get("pointsAttempted") == 1 or "free throw" in norm_type
        if is_free_throw and self._foul_lineups:
            lineups = self._foul_lineups
        for side, players in lineups.items():
            signed = delta if side is _TeamSide.HOME else -delta
            plus_minus = self._sides[side].plus_minus
            for pid in players:
                plus_minus[pid] = plus_minus.get(pid, 0) + signed

    def apply(self, play: EspnPlay, period: int, clock_seconds: int) -> None:
        self._advance_clock(period, clock_seconds)
        raw_type = str((play.get("type") or {}).get("text") or "")
        norm_type = _normalize_type_text(raw_type)
        raw_text = str(play.get("text") or "")
        side = self._side_of_play(play)
        participants = _participant_ids(play)

        if norm_type in _END_PERIOD_TYPES:
            self._possession = None
        elif bool(play.get("shootingPlay", False)):
            self._handle_shooting_play(play, norm_type, raw_text, side, participants)
        elif norm_type == _EspnExactPlayType.SUBSTITUTION:
            self._handle_substitution(side, participants)
        elif "challenge" in norm_type or "review" in norm_type:
            self._handle_challenge(raw_text, side)
        elif "timeout" in norm_type:
            self._handle_timeout(norm_type, side)
        elif norm_type in _JUMPBALL_TYPES:
            if side is not None:
                self._possession = side
        elif "rebound" in norm_type:
            self._handle_rebound(norm_type, side, participants)
        elif "turnover" in norm_type or norm_type in _EXACT_TURNOVER_TYPES:
            self._handle_turnover(raw_text, side, participants)
        elif "foul" in norm_type or "technical" in norm_type:
            self._handle_foul(norm_type, clock_seconds, side, participants)
        self._credit_plus_minus(play, norm_type)

    def snapshot(self, timestamp: datetime) -> NbaPbpFeatureSnapshot:
        home = self._sides[_TeamSide.HOME]
        away = self._sides[_TeamSide.AWAY]
        bonus_threshold = (
            ESPN_NBA_REGULATION_BONUS_FOUL_THRESHOLD
            if self._current_period <= ESPN_NBA_REGULATION_PERIODS
            else ESPN_NBA_OVERTIME_BONUS_FOUL_THRESHOLD
        )
        home_bonus = (
            1.0
            if (
                away.quarter_fouls >= bonus_threshold
                or away.last_2min_fouls >= ESPN_NBA_LAST_TWO_MINUTES_BONUS_FOUL_THRESHOLD
            )
            else 0.0
        )
        away_bonus = (
            1.0
            if (
                home.quarter_fouls >= bonus_threshold
                or home.last_2min_fouls >= ESPN_NBA_LAST_TWO_MINUTES_BONUS_FOUL_THRESHOLD
            )
            else 0.0
        )
        if self._possession is _TeamSide.HOME:
            home_possession = 1.0
        elif self._possession is _TeamSide.AWAY:
            home_possession = 0.0
        else:
            home_possession = math.nan

        home_tov_denom = home.fga + ESPN_NBA_FOUR_FACTORS_FTA_WEIGHT * home.fta + home.tov
        away_tov_denom = away.fga + ESPN_NBA_FOUR_FACTORS_FTA_WEIGHT * away.fta + away.tov
        return NbaPbpFeatureSnapshot(
            timestamp=timestamp,
            home_efg_pct=_safe_ratio(home.fgm + 0.5 * home.fg3m, float(home.fga)),
            away_efg_pct=_safe_ratio(away.fgm + 0.5 * away.fg3m, float(away.fga)),
            home_tov_pct=_safe_ratio(float(home.tov), home_tov_denom),
            away_tov_pct=_safe_ratio(float(away.tov), away_tov_denom),
            home_orb_pct=_safe_ratio(float(home.oreb), float(home.oreb + away.dreb)),
            away_orb_pct=_safe_ratio(float(away.oreb), float(away.oreb + home.dreb)),
            home_ftr=_safe_ratio(float(home.fta), float(home.fga)),
            away_ftr=_safe_ratio(float(away.fta), float(away.fga)),
            home_stl=float(home.stl),
            away_stl=float(away.stl),
            home_blk=float(home.blk),
            away_blk=float(away.blk),
            home_quarter_fouls=float(home.quarter_fouls),
            away_quarter_fouls=float(away.quarter_fouls),
            home_bonus=home_bonus,
            away_bonus=away_bonus,
            home_max_player_fouls=home.max_player_fouls(),
            away_max_player_fouls=away.max_player_fouls(),
            home_on_court_max_fouls=home.on_court_max_fouls(),
            away_on_court_max_fouls=away.on_court_max_fouls(),
            home_timeouts_used=float(home.timeouts_used),
            away_timeouts_used=float(away.timeouts_used),
            home_timeouts_remaining=float(home.timeouts_remaining),
            away_timeouts_remaining=float(away.timeouts_remaining),
            home_possession=home_possession,
            home_starters_on_court=home.starters_on_court(),
            away_starters_on_court=away.starters_on_court(),
            home_on_court_plus_minus=home.on_court_plus_minus(),
            away_on_court_plus_minus=away.on_court_plus_minus(),
        )


def _parse_play_timing(play: EspnPlay, index: int, label: str) -> tuple[int, int, datetime]:
    period_obj = play.get("period")
    clock_obj = play.get("clock")
    raw_wallclock = play.get("wallclock")
    if not isinstance(period_obj, Mapping) or "number" not in period_obj:
        raise EspnNbaPbpFeaturesError(f"ESPN summary{label}: play[{index}] missing period.number")
    if not isinstance(clock_obj, Mapping) or "displayValue" not in clock_obj:
        raise EspnNbaPbpFeaturesError(
            f"ESPN summary{label}: play[{index}] missing clock.displayValue"
        )
    if not isinstance(raw_wallclock, str) or not raw_wallclock.strip():
        raise EspnNbaPbpFeaturesError(f"ESPN summary{label}: play[{index}] missing wallclock")
    try:
        period = int(period_obj["number"])
        clock_seconds = espn_clock_seconds(str(clock_obj["displayValue"]))
        wallclock = parse_espn_utc_timestamp(
            raw_wallclock, f"ESPN summary{label} play[{index}] wallclock"
        )
    except (TypeError, ValueError) as exc:
        raise EspnNbaPbpFeaturesError(
            f"ESPN summary{label}: play[{index}] invalid timing: {exc}"
        ) from exc
    return period, clock_seconds, wallclock


def parse_nba_pbp_features(
    summary: EspnSummary,
    *,
    expected_home_tricode: str | None = None,
    expected_away_tricode: str | None = None,
    game_label: str = "",
) -> tuple[NbaPbpFeatureSnapshot, ...]:
    """Derive strictly increasing monotonic-wallclock causal feature snapshots from one summary."""
    label = f" ({game_label})" if game_label else ""
    teams = resolve_summary_teams(
        summary,
        expected_home_tricode=expected_home_tricode,
        expected_away_tricode=expected_away_tricode,
        game_label=game_label,
    )
    raw_plays = summary.get("plays")
    if not isinstance(raw_plays, list) or not raw_plays:
        raise EspnNbaPbpFeaturesError(f"ESPN summary{label}: missing or empty plays[]")

    home_starters, away_starters = _extract_boxscore_starters(summary, teams)
    tracker = _NbaPbpTracker(teams, home_starters, away_starters)

    snapshots: list[NbaPbpFeatureSnapshot] = []
    last_ts: datetime | None = None
    for idx, play in enumerate(raw_plays):
        if not isinstance(play, Mapping):
            raise EspnNbaPbpFeaturesError(f"ESPN summary{label}: play[{idx}] is not an object")
        period, clock_seconds, raw_ts = _parse_play_timing(play, idx, label)
        # Running-maximum monotonic wallclock: rare out-of-order ESPN wallclocks can only delay
        # visibility, never advance a later play ahead of an earlier play.
        ts = last_ts if (last_ts is not None and raw_ts < last_ts) else raw_ts
        last_ts = ts
        tracker.apply(play, period, clock_seconds)
        snap = tracker.snapshot(ts)
        if snapshots and snapshots[-1].timestamp == ts:
            snapshots[-1] = snap
        else:
            snapshots.append(snap)
    return tuple(snapshots)


def _values_equal(left: float, right: float) -> bool:
    return (math.isnan(left) and math.isnan(right)) or left == right


def change_compressed_observations(
    field_names: tuple[str, ...],
    rows: Sequence[tuple[datetime, Mapping[str, float]]],
) -> dict[str, tuple[FieldObservation, ...]]:
    """Per field: the first row, every change of value, and the last row.

    FFILL alignment is mathematically identical to emitting every row while keeping per-game
    parquet files compact and spanning the full game's observation dates.
    """
    per_field: dict[str, list[FieldObservation]] = {name: [] for name in field_names}
    last_index = len(rows) - 1
    for idx, (timestamp, values) in enumerate(rows):
        is_boundary = idx == 0 or idx == last_index
        for name in field_names:
            series = per_field[name]
            val = values[name]
            if is_boundary or not series or not _values_equal(series[-1].value, val):
                series.append(FieldObservation(timestamp=timestamp, value=val))
    return {name: tuple(per_field[name]) for name in field_names}


def pbp_feature_observations(
    snapshots: tuple[NbaPbpFeatureSnapshot, ...],
) -> dict[str, tuple[FieldObservation, ...]]:
    """Change-compressed per-field ``FieldObservation`` tuples of ordered snapshots."""
    return change_compressed_observations(
        ESPN_NBA_PBP_FEATURES_FIELD_NAMES,
        [(snap.timestamp, snap.field_values()) for snap in snapshots],
    )
