"""Pure, deterministic causal derivation of NFL in-game PBP features from ESPN feeds.

Reads strictly sanitized ESPN ``summary`` (``header`` and ``drives`` only — never ``injuries[]``
or post-game ``boxscore``) plus ESPN Core ``/plays`` ``participants[]`` (joined by play ``id`` /
``sequenceNumber`` for causal Q1+3m QB confirmation and mid-game QB changes).

Every feature at play ``i`` is a strict causal function of plays ``0..i`` stamped at the play's
monotonic ESPN UTC ``wallclock`` (running maximum so rare out-of-order stamps only delay
visibility, never advance it). Plays on the same monotonic second collapse to the post-last-play
state at that second, producing strictly increasing ``FieldObservation`` series for ``FieldStore``
with ``FieldCadence.EVENT`` + ``AlignmentPolicy.FFILL`` (``UNBOUNDED_CARRY``) for exact ``1m``
``BarGrid`` parity.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import cast

from rivus.adapters.espn.constant import (
    ESPN_NFL_AWAY_COMPLETIONS,
    ESPN_NFL_AWAY_NET_PASS_YARDS,
    ESPN_NFL_AWAY_PASS_ATTEMPTS,
    ESPN_NFL_AWAY_PENALTY_YARDS,
    ESPN_NFL_AWAY_Q1_3M_QB_CONFIRMED,
    ESPN_NFL_AWAY_QB_CHANGED,
    ESPN_NFL_AWAY_QB_STARTED,
    ESPN_NFL_AWAY_RUSH_ATTEMPTS,
    ESPN_NFL_AWAY_RUSH_YARDS,
    ESPN_NFL_AWAY_SACKS_TAKEN,
    ESPN_NFL_AWAY_TIMEOUTS_REMAINING,
    ESPN_NFL_AWAY_TIMEOUTS_USED,
    ESPN_NFL_AWAY_TURNOVERS,
    ESPN_NFL_HALF_TIMEOUTS,
    ESPN_NFL_HOME_COMPLETIONS,
    ESPN_NFL_HOME_NET_PASS_YARDS,
    ESPN_NFL_HOME_PASS_ATTEMPTS,
    ESPN_NFL_HOME_PENALTY_YARDS,
    ESPN_NFL_HOME_Q1_3M_QB_CONFIRMED,
    ESPN_NFL_HOME_QB_CHANGED,
    ESPN_NFL_HOME_QB_STARTED,
    ESPN_NFL_HOME_RUSH_ATTEMPTS,
    ESPN_NFL_HOME_RUSH_YARDS,
    ESPN_NFL_HOME_SACKS_TAKEN,
    ESPN_NFL_HOME_TIMEOUTS_REMAINING,
    ESPN_NFL_HOME_TIMEOUTS_USED,
    ESPN_NFL_HOME_TURNOVERS,
    ESPN_NFL_MAX_PLAYS_PER_PAYLOAD,
    ESPN_NFL_PBP_FEATURES_FIELD_NAMES,
    ESPN_NFL_POST_OT_TIMEOUTS,
    ESPN_NFL_Q1_CONFIRM_ELAPSED_SECONDS,
    ESPN_NFL_QB_POSITION_ID,
    ESPN_NFL_QUARTER_SECONDS,
    ESPN_NFL_REG_OT_TIMEOUTS,
    ESPN_NFL_REGULATION_PERIODS,
    ESPN_NFL_SEASON_TYPE_POSTSEASON,
    ESPN_NFL_SEASON_TYPE_REGULAR,
    ESPN_NFL_TEXT_ABBR_ALIASES,
)
from rivus.adapters.espn.core_odds_parser import parse_espn_utc_timestamp
from rivus.adapters.espn.errors import EspnNflPbpFeaturesError
from rivus.adapters.espn.market_data.summary_parser import espn_clock_seconds
from rivus.adapters.espn.nfl_scoreboard import _ESPN_NFL_ABBR_TO_CANONICAL
from rivus.adapters.espn.types import EspnPlay, EspnSummary
from rivus.core.market_data.fields.field.types import FieldObservation


class _TeamSide(StrEnum):
    HOME = "home"
    AWAY = "away"

    def opponent(self) -> _TeamSide:
        return _TeamSide.AWAY if self is _TeamSide.HOME else _TeamSide.HOME


class _TypeId(StrEnum):
    PASS_INCOMPLETION = "3"
    RUSH = "5"
    SACK = "7"
    PENALTY = "8"
    FUMBLE_OWN = "9"
    BLOCKED_FG = "18"
    TIMEOUT = "21"
    PASS_RECEPTION = "24"
    PASS_INT_RETURN = "26"
    FUMBLE_OPP = "29"
    KICK_RETURN_TD = "32"
    PUNT_RETURN_TD = "34"
    INT_RETURN_TD = "36"
    FUMBLE_RETURN_TD = "39"
    PUNT = "52"
    KICKOFF = "53"
    FG_GOOD = "59"
    FG_MISSED = "60"
    PASSING_TD = "67"
    RUSHING_TD = "68"
    OFFICIAL_TIMEOUT = "74"
    TWO_MINUTE_WARNING = "75"
    SACK_OPP_FUMBLE = "80"


class _TypeText(StrEnum):
    TIMEOUT = "timeout"


_KICKING_TYPE_IDS: frozenset[str] = frozenset(
    {
        _TypeId.BLOCKED_FG,
        _TypeId.PUNT,
        _TypeId.KICKOFF,
        _TypeId.FG_GOOD,
        _TypeId.FG_MISSED,
        _TypeId.KICK_RETURN_TD,
        _TypeId.PUNT_RETURN_TD,
    }
)
_NON_SCRIMMAGE_EXACT_TEXTS: frozenset[str] = frozenset(
    {
        "coin toss",
        "official timeout",
        "two-minute warning",
        "injury timeout",
        "timeout",
        "end period",
        "end of half",
        "end of regulation",
        "end of game",
    }
)
_NON_OFFENSIVE_PARTICIPANT_ROLES: frozenset[str] = frozenset(
    {"sackedBy", "tackler", "assistedBy", "forcedBy", "passDefender", "interceptor"}
)

_TIMEOUT_BY_RE = re.compile(r"\bTimeout\s+#\d+\s+by\s+([A-Za-z]{2,5})\b")
_CHALLENGE_TIMEOUT_RE = re.compile(
    r"(?:^|[.\]])\s*([^.\]]+?)\s+challenged\b.*?\(\s*Timeout\s+#\d+\.?\s*\)",
    re.IGNORECASE,
)
_HEAD_SPLIT_RE = re.compile(
    r"(?:\.?\s*(?:FUMBLES|PENALTY|Penalty|TWO-POINT|Two-point)|\.\s+[A-Z][^.]*extra point)"
)
_FOR_YARDS_RE = re.compile(r"\bfor\s+(-?\d+)\s+yards?\b")
_PENALTY_CLAUSE_RE = re.compile(
    r"\bPENALTY\s+on\s+([A-Za-z]{2,5})(?:-[^,]+)?,\s*[^,]+,\s*(\d+)\s+yards?"
)
_RECOVERED_BY_RE = re.compile(r"\bRECOVERED\s+by\s+([A-Za-z]{2,5})-")


@dataclass(frozen=True)
class NflSummaryTeams:
    """Resolved home/away ESPN team ids, team lookup aliases, season type, and completion flag."""

    home_team_id: str
    away_team_id: str
    home_code: str
    away_code: str
    season_type: int
    completed: bool
    alias_to_side: Mapping[str, _TeamSide]


@dataclass(frozen=True)
class CorePlayParticipant:
    """One compact participant extracted causally from ESPN Core ``/plays``."""

    role: str
    athlete_id: str
    position_id: str


@dataclass(frozen=True)
class NflPbpFeatureSnapshot:
    """Immutable causal NFL PBP feature vector at one monotonic ESPN UTC wallclock second."""

    timestamp: datetime
    home_timeouts_used: float
    away_timeouts_used: float
    home_timeouts_remaining: float
    away_timeouts_remaining: float
    home_pass_attempts: float
    away_pass_attempts: float
    home_completions: float
    away_completions: float
    home_net_pass_yards: float
    away_net_pass_yards: float
    home_rush_attempts: float
    away_rush_attempts: float
    home_rush_yards: float
    away_rush_yards: float
    home_sacks_taken: float
    away_sacks_taken: float
    home_turnovers: float
    away_turnovers: float
    home_penalty_yards: float
    away_penalty_yards: float
    home_qb_started: float
    away_qb_started: float
    home_q1_3m_qb_confirmed: float
    away_q1_3m_qb_confirmed: float
    home_qb_changed: float
    away_qb_changed: float

    def field_values(self) -> dict[str, float]:
        return {
            ESPN_NFL_HOME_TIMEOUTS_USED: self.home_timeouts_used,
            ESPN_NFL_AWAY_TIMEOUTS_USED: self.away_timeouts_used,
            ESPN_NFL_HOME_TIMEOUTS_REMAINING: self.home_timeouts_remaining,
            ESPN_NFL_AWAY_TIMEOUTS_REMAINING: self.away_timeouts_remaining,
            ESPN_NFL_HOME_PASS_ATTEMPTS: self.home_pass_attempts,
            ESPN_NFL_AWAY_PASS_ATTEMPTS: self.away_pass_attempts,
            ESPN_NFL_HOME_COMPLETIONS: self.home_completions,
            ESPN_NFL_AWAY_COMPLETIONS: self.away_completions,
            ESPN_NFL_HOME_NET_PASS_YARDS: self.home_net_pass_yards,
            ESPN_NFL_AWAY_NET_PASS_YARDS: self.away_net_pass_yards,
            ESPN_NFL_HOME_RUSH_ATTEMPTS: self.home_rush_attempts,
            ESPN_NFL_AWAY_RUSH_ATTEMPTS: self.away_rush_attempts,
            ESPN_NFL_HOME_RUSH_YARDS: self.home_rush_yards,
            ESPN_NFL_AWAY_RUSH_YARDS: self.away_rush_yards,
            ESPN_NFL_HOME_SACKS_TAKEN: self.home_sacks_taken,
            ESPN_NFL_AWAY_SACKS_TAKEN: self.away_sacks_taken,
            ESPN_NFL_HOME_TURNOVERS: self.home_turnovers,
            ESPN_NFL_AWAY_TURNOVERS: self.away_turnovers,
            ESPN_NFL_HOME_PENALTY_YARDS: self.home_penalty_yards,
            ESPN_NFL_AWAY_PENALTY_YARDS: self.away_penalty_yards,
            ESPN_NFL_HOME_QB_STARTED: self.home_qb_started,
            ESPN_NFL_AWAY_QB_STARTED: self.away_qb_started,
            ESPN_NFL_HOME_Q1_3M_QB_CONFIRMED: self.home_q1_3m_qb_confirmed,
            ESPN_NFL_AWAY_Q1_3M_QB_CONFIRMED: self.away_q1_3m_qb_confirmed,
            ESPN_NFL_HOME_QB_CHANGED: self.home_qb_changed,
            ESPN_NFL_AWAY_QB_CHANGED: self.away_qb_changed,
        }


@dataclass
class _TeamAccumulator:
    timeouts_used: int = 0
    timeouts_remaining: int = ESPN_NFL_HALF_TIMEOUTS
    pass_attempts: int = 0
    completions: int = 0
    net_pass_yards: int = 0
    rush_attempts: int = 0
    rush_yards: int = 0
    sacks_taken: int = 0
    turnovers: int = 0
    penalty_yards: int = 0
    first_qb_id: str | None = None
    active_qb_id: str | None = None
    qb_changed: bool = False


def _canonical_nfl_abbr(raw: str) -> str:
    upper = raw.strip().upper()
    if upper in _ESPN_NFL_ABBR_TO_CANONICAL:
        return _ESPN_NFL_ABBR_TO_CANONICAL[upper]
    return upper.lower()


def _normalize_text(raw: str) -> str:
    return " ".join(raw.lower().split())


def _trailing_ref_id(ref_val: object) -> str:
    if not isinstance(ref_val, str):
        return ""
    stripped = ref_val.strip().split("?", 1)[0].rstrip("/")
    if not stripped:
        return ""
    return stripped.rsplit("/", 1)[-1]


def _extract_core_participants(raw_participants: object) -> tuple[CorePlayParticipant, ...]:
    if not isinstance(raw_participants, list):
        return ()
    out: list[CorePlayParticipant] = []
    for entry in raw_participants:
        if not isinstance(entry, Mapping):
            continue
        raw_role = entry.get("type")
        role = raw_role.strip() if isinstance(raw_role, str) else ""
        if "athlete_id" in entry and isinstance(entry["athlete_id"], str):
            athlete_id = entry["athlete_id"].strip()
        else:
            ath = entry.get("athlete")
            athlete_id = _trailing_ref_id(ath.get("$ref") if isinstance(ath, Mapping) else ath)
        if not athlete_id:
            continue
        if "position_id" in entry and isinstance(entry["position_id"], str):
            position_id = entry["position_id"].strip()
        else:
            pos = entry.get("position")
            position_id = _trailing_ref_id(pos.get("$ref") if isinstance(pos, Mapping) else pos)
        out.append(CorePlayParticipant(role=role, athlete_id=athlete_id, position_id=position_id))
    return tuple(out)


def _index_core_participants(
    core_plays: Sequence[Mapping[str, object]],
) -> tuple[dict[str, tuple[CorePlayParticipant, ...]], dict[int, tuple[CorePlayParticipant, ...]]]:
    by_play_id: dict[str, tuple[CorePlayParticipant, ...]] = {}
    by_sequence: dict[int, tuple[CorePlayParticipant, ...]] = {}
    for play in core_plays:
        participants = _extract_core_participants(play.get("participants"))
        if not participants:
            continue
        raw_id = play.get("id")
        if isinstance(raw_id, str) and raw_id.strip():
            by_play_id[raw_id.strip()] = participants
        raw_seq = play.get("sequenceNumber")
        if isinstance(raw_seq, str) and raw_seq.strip().isdigit():
            by_sequence[int(raw_seq.strip())] = participants
        elif isinstance(raw_seq, int) and not isinstance(raw_seq, bool):
            by_sequence[raw_seq] = participants
    return by_play_id, by_sequence


def _register_team_aliases(
    alias_map: dict[str, _TeamSide], team: Mapping[str, object], side: _TeamSide
) -> str:
    abbr_raw = team.get("abbreviation")
    if not isinstance(abbr_raw, str) or not abbr_raw.strip():
        raise EspnNflPbpFeaturesError(
            "ESPN NFL summary header competitor missing team.abbreviation"
        )
    abbr_upper = abbr_raw.strip().upper()
    canonical_code = _canonical_nfl_abbr(abbr_upper)
    candidates: list[str] = [abbr_upper, canonical_code.upper()]
    if abbr_upper in ESPN_NFL_TEXT_ABBR_ALIASES:
        candidates.append(ESPN_NFL_TEXT_ABBR_ALIASES[abbr_upper])
    for alias_abbr, target_abbr in ESPN_NFL_TEXT_ABBR_ALIASES.items():
        if target_abbr == abbr_upper or _canonical_nfl_abbr(target_abbr) == canonical_code:
            candidates.append(alias_abbr)
    for field in ("displayName", "shortDisplayName", "location", "name"):
        val = team.get(field)
        if isinstance(val, str) and val.strip():
            candidates.append(val.strip().upper())
    for key in candidates:
        alias_map[key] = side
    return canonical_code


def _parse_competitor_entry(
    entry: object, alias_to_side: dict[str, _TeamSide], label: str
) -> tuple[_TeamSide, str, str]:
    if not isinstance(entry, Mapping):
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: competitor entry is not object")
    side_raw = entry.get("homeAway")
    team = entry.get("team")
    if not isinstance(team, Mapping):
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: competitor missing team object")
    raw_id = team.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: competitor missing team.id")
    if side_raw == _TeamSide.HOME:
        side = _TeamSide.HOME
    elif side_raw == _TeamSide.AWAY:
        side = _TeamSide.AWAY
    else:
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: invalid homeAway {side_raw!r}")
    code = _register_team_aliases(alias_to_side, team, side)
    return side, raw_id.strip(), code


def resolve_nfl_summary_teams(
    summary: EspnSummary,
    *,
    expected_home_code: str | None = None,
    expected_away_code: str | None = None,
    game_label: str = "",
) -> NflSummaryTeams:
    """Resolve home/away team IDs, canonical codes, and text aliases from ``summary.header``."""
    label = f" ({game_label})" if game_label else ""
    header = summary.get("header")
    competitions = header.get("competitions") if isinstance(header, Mapping) else None
    if (
        not isinstance(competitions, list)
        or not competitions
        or not isinstance(competitions[0], Mapping)
    ):
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: missing header.competitions[0]")
    comp = competitions[0]

    season_obj = header.get("season") if isinstance(header, Mapping) else None
    raw_season_type = season_obj.get("type") if isinstance(season_obj, Mapping) else None
    season_type = (
        raw_season_type
        if isinstance(raw_season_type, int) and not isinstance(raw_season_type, bool)
        else ESPN_NFL_SEASON_TYPE_REGULAR
    )

    status = comp.get("status")
    status_type = status.get("type") if isinstance(status, Mapping) else None
    completed_val = status_type.get("completed") if isinstance(status_type, Mapping) else None
    if not isinstance(completed_val, bool):
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: invalid status.type.completed")

    competitors = comp.get("competitors")
    if not isinstance(competitors, list) or len(competitors) != 2:
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: expected 2 competitors")

    alias_to_side: dict[str, _TeamSide] = {}
    by_side: dict[_TeamSide, tuple[str, str]] = {}
    for entry in competitors:
        side, team_id, code = _parse_competitor_entry(entry, alias_to_side, label)
        by_side[side] = (team_id, code)

    if _TeamSide.HOME not in by_side or _TeamSide.AWAY not in by_side:
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: incomplete or duplicate competitors")
    home_id, home_code = by_side[_TeamSide.HOME]
    away_id, away_code = by_side[_TeamSide.AWAY]
    if home_id == away_id:
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: incomplete or duplicate competitors")

    if expected_home_code is not None and home_code != expected_home_code.lower():
        raise EspnNflPbpFeaturesError(
            f"ESPN summary{label}: home mismatch {home_code!r} != expected {expected_home_code!r}"
        )
    if expected_away_code is not None and away_code != expected_away_code.lower():
        raise EspnNflPbpFeaturesError(
            f"ESPN summary{label}: away mismatch {away_code!r} != expected {expected_away_code!r}"
        )
    return NflSummaryTeams(
        home_team_id=home_id,
        away_team_id=away_id,
        home_code=home_code,
        away_code=away_code,
        season_type=season_type,
        completed=completed_val,
        alias_to_side=dict(alias_to_side),
    )


def nfl_summary_is_completed(summary: EspnSummary) -> bool:
    """True when ``header.competitions[0].status.type.completed`` is ``True``."""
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
    return isinstance(status_type, Mapping) and status_type.get("completed") is True


def _drive_plays_list(drive: object, label: str) -> Sequence[object]:
    if not isinstance(drive, Mapping):
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: drive entry is not an object")
    plays = drive.get("plays")
    if plays is None:
        return ()
    if not isinstance(plays, list):
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: drive.plays must be list")
    return plays


def _sequence_of_play(play: object, label: str) -> tuple[int, EspnPlay]:
    if not isinstance(play, Mapping):
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: play is not object")
    seq_raw = play.get("sequenceNumber")
    if isinstance(seq_raw, str) and seq_raw.strip().isdigit():
        return int(seq_raw.strip()), cast(EspnPlay, play)
    if isinstance(seq_raw, int) and not isinstance(seq_raw, bool):
        return seq_raw, cast(EspnPlay, play)
    raise EspnNflPbpFeaturesError(f"ESPN summary{label}: play missing integer sequenceNumber")


def _extract_ordered_drive_plays(summary: EspnSummary, label: str) -> list[EspnPlay]:
    drives = summary.get("drives")
    if not isinstance(drives, Mapping):
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: missing drives object")
    raw_plays: list[tuple[int, EspnPlay]] = []
    for group in ("previous", "current"):
        if group not in drives:
            continue
        group_val = drives[group]
        if isinstance(group_val, Mapping):
            drive_list: Sequence[object] = (group_val,)
        elif isinstance(group_val, list):
            drive_list = group_val
        else:
            raise EspnNflPbpFeaturesError(
                f"ESPN summary{label}: drives.{group} has invalid type {type(group_val).__name__}"
            )
        for drive in drive_list:
            for play in _drive_plays_list(drive, label):
                raw_plays.append(_sequence_of_play(play, label))
                if len(raw_plays) > ESPN_NFL_MAX_PLAYS_PER_PAYLOAD:
                    raise EspnNflPbpFeaturesError(
                        f"ESPN summary{label}: exceeds {ESPN_NFL_MAX_PLAYS_PER_PAYLOAD} plays"
                    )
    if not raw_plays:
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: empty drives plays")
    raw_plays.sort(key=lambda pair: pair[0])
    return [pair[1] for pair in raw_plays]


def _resolve_play_side(play: Mapping[str, object], teams: NflSummaryTeams) -> _TeamSide | None:
    start = play.get("start")
    if isinstance(start, Mapping):
        start_team = start.get("team")
        if isinstance(start_team, Mapping):
            raw_id = start_team.get("id")
            if isinstance(raw_id, str):
                tid = raw_id.strip()
                if tid == teams.home_team_id:
                    return _TeamSide.HOME
                if tid == teams.away_team_id:
                    return _TeamSide.AWAY
    return None


def _resolve_alias_side(token: str, teams: NflSummaryTeams) -> _TeamSide | None:
    upper = token.strip().upper()
    if upper in teams.alias_to_side:
        return teams.alias_to_side[upper]
    return None


def _primary_action_head(text: str) -> str:
    return _HEAD_SPLIT_RE.split(text, maxsplit=1)[0]


def _head_yards(head: str) -> int | None:
    match = _FOR_YARDS_RE.search(head)
    if match is not None:
        return int(match.group(1))
    if "for no gain" in head.lower():
        return 0
    return None


def _safe_int_stat_yardage(play: Mapping[str, object]) -> int | None:
    raw = play.get("statYardage")
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return None


def _identify_play_qb(participants: tuple[CorePlayParticipant, ...]) -> str | None:
    for part in participants:
        if part.position_id == ESPN_NFL_QB_POSITION_ID and part.role == "passer":
            return part.athlete_id
    for part in participants:
        if (
            part.position_id == ESPN_NFL_QB_POSITION_ID
            and part.role not in _NON_OFFENSIVE_PARTICIPANT_ROLES
        ):
            return part.athlete_id
    for part in participants:
        if not part.position_id and part.role == "passer":
            return part.athlete_id
    return None


class _NflPbpTracker:
    def __init__(
        self,
        teams: NflSummaryTeams,
        by_play_id: Mapping[str, tuple[CorePlayParticipant, ...]],
        by_sequence: Mapping[int, tuple[CorePlayParticipant, ...]],
    ) -> None:
        self._teams = teams
        self._by_play_id = by_play_id
        self._by_sequence = by_sequence
        self._acc: dict[_TeamSide, _TeamAccumulator] = {
            _TeamSide.HOME: _TeamAccumulator(),
            _TeamSide.AWAY: _TeamAccumulator(),
        }
        self._current_period = 1
        self._past_q1_3m = False

    def _on_period_transition(self, period: int) -> None:
        if period <= self._current_period:
            return
        for p in range(self._current_period + 1, period + 1):
            if p == 3:
                for side in (_TeamSide.HOME, _TeamSide.AWAY):
                    self._acc[side].timeouts_remaining = ESPN_NFL_HALF_TIMEOUTS
            elif p >= ESPN_NFL_REGULATION_PERIODS + 1:
                if self._teams.season_type == ESPN_NFL_SEASON_TYPE_POSTSEASON:
                    if (p - (ESPN_NFL_REGULATION_PERIODS + 1)) % 2 == 0:
                        for side in (_TeamSide.HOME, _TeamSide.AWAY):
                            self._acc[side].timeouts_remaining = ESPN_NFL_POST_OT_TIMEOUTS
                elif p == ESPN_NFL_REGULATION_PERIODS + 1:
                    for side in (_TeamSide.HOME, _TeamSide.AWAY):
                        self._acc[side].timeouts_remaining = ESPN_NFL_REG_OT_TIMEOUTS
        self._current_period = period

    def _charge_timeout(self, side: _TeamSide) -> None:
        acc = self._acc[side]
        acc.timeouts_used += 1
        if acc.timeouts_remaining > 0:
            acc.timeouts_remaining -= 1

    def _apply_timeouts(self, type_id: str, type_norm: str, text: str) -> None:
        if type_id == _TypeId.TIMEOUT or type_norm == _TypeText.TIMEOUT:
            match = _TIMEOUT_BY_RE.search(text)
            if match is not None:
                side = _resolve_alias_side(match.group(1), self._teams)
                if side is not None:
                    self._charge_timeout(side)
            return
        challenge_match = _CHALLENGE_TIMEOUT_RE.search(text)
        if challenge_match is not None:
            side = _resolve_alias_side(challenge_match.group(1), self._teams)
            if side is not None:
                self._charge_timeout(side)

    def _apply_accepted_penalties(self, play: Mapping[str, object], text: str) -> None:
        is_penalty = play.get("isPenalty") is True
        if not is_penalty:
            return
        penalty = play.get("penalty")
        if isinstance(penalty, Mapping):
            status = penalty.get("status")
            slug = status.get("slug") if isinstance(status, Mapping) else None
            if isinstance(slug, str) and slug.strip().lower() != "accepted":
                return
            raw_yards = penalty.get("yards")
            structured_yards = (
                raw_yards
                if isinstance(raw_yards, int) and not isinstance(raw_yards, bool)
                else None
            )
        else:
            structured_yards = None

        matches = list(_PENALTY_CLAUSE_RE.finditer(text))
        if not matches:
            return
        if len(matches) == 1 and structured_yards is not None:
            side = _resolve_alias_side(matches[0].group(1), self._teams)
            if side is not None:
                self._acc[side].penalty_yards += max(0, structured_yards)
            return
        for match in matches:
            side = _resolve_alias_side(match.group(1), self._teams)
            if side is not None:
                self._acc[side].penalty_yards += max(0, int(match.group(2)))

    def _participants_for_play(self, play: Mapping[str, object]) -> tuple[CorePlayParticipant, ...]:
        raw_id = play.get("id")
        if isinstance(raw_id, str) and raw_id.strip() in self._by_play_id:
            return self._by_play_id[raw_id.strip()]
        raw_seq = play.get("sequenceNumber")
        if isinstance(raw_seq, str) and raw_seq.strip().isdigit():
            return self._by_sequence.get(int(raw_seq.strip()), ())
        if isinstance(raw_seq, int) and not isinstance(raw_seq, bool):
            return self._by_sequence.get(raw_seq, ())
        return ()

    def _apply_qb_confirmation(
        self, play: Mapping[str, object], off_side: _TeamSide | None, type_id: str, type_norm: str
    ) -> None:
        if off_side is None:
            return
        if type_id in _KICKING_TYPE_IDS or type_norm in _NON_SCRIMMAGE_EXACT_TEXTS:
            return
        participants = self._participants_for_play(play)
        if not participants:
            return
        qb_id = _identify_play_qb(participants)
        if not qb_id:
            return
        acc = self._acc[off_side]
        if acc.first_qb_id is None:
            acc.first_qb_id = qb_id
            acc.active_qb_id = qb_id
            return
        if qb_id != acc.active_qb_id:
            acc.active_qb_id = qb_id
            if qb_id != acc.first_qb_id:
                acc.qb_changed = True

    def _apply_kicking_fumble_turnover(self, kick_side: _TeamSide | None, text: str) -> None:
        if kick_side is None or "FUMBLES" not in text:
            return
        rec = _RECOVERED_BY_RE.search(text)
        if rec is None:
            return
        rec_side = _resolve_alias_side(rec.group(1), self._teams)
        if rec_side is not None and rec_side is kick_side:
            self._acc[kick_side.opponent()].turnovers += 1

    def _scrimmage_yards(
        self,
        play: Mapping[str, object],
        type_id: str,
        head: str,
        clean_stat: int | None,
    ) -> int:
        parsed_yd = _head_yards(head)
        is_penalty = play.get("isPenalty") is True
        if type_id == _TypeId.FUMBLE_OWN and not is_penalty:
            stat_yd = _safe_int_stat_yardage(play)
            if stat_yd is not None:
                return stat_yd
        if parsed_yd is not None:
            return parsed_yd
        return 0 if clean_stat is None else clean_stat

    def _apply_sack_play(
        self,
        acc: _TeamAccumulator,
        play: Mapping[str, object],
        type_id: str,
        head: str,
    ) -> None:
        is_penalty = play.get("isPenalty") is True
        parsed_yd = _head_yards(head)
        if parsed_yd is None:
            parsed_yd = _safe_int_stat_yardage(play) if type_id == _TypeId.SACK else 0
        acc.sacks_taken += 1
        if type_id == _TypeId.FUMBLE_OWN and not is_penalty:
            own_net = _safe_int_stat_yardage(play)
            loss = (0 if parsed_yd is None else parsed_yd) if own_net is None else own_net
            acc.net_pass_yards -= abs(loss)
        else:
            acc.net_pass_yards -= (
                0 if parsed_yd is None else abs(parsed_yd) if parsed_yd is not None else 0
            )
        if type_id in (_TypeId.SACK_OPP_FUMBLE, _TypeId.FUMBLE_OPP, _TypeId.FUMBLE_RETURN_TD):
            acc.turnovers += 1

    def _apply_fumble_rush_or_muff(
        self,
        acc: _TeamAccumulator,
        play: Mapping[str, object],
        type_id: str,
        head: str,
        clean_stat: int | None,
    ) -> None:
        head_lower = head.lower()
        text = str(play.get("text") or "")
        if type_id in (_TypeId.FUMBLE_OWN, _TypeId.FUMBLE_OPP, _TypeId.FUMBLE_RETURN_TD) and (
            "punt" in head_lower or "kicks" in head_lower or "muffs" in head_lower
        ):
            if type_id in (_TypeId.FUMBLE_OPP, _TypeId.FUMBLE_RETURN_TD):
                rec = _RECOVERED_BY_RE.search(text)
                if rec is not None:
                    rec_side = _resolve_alias_side(rec.group(1), self._teams)
                    if rec_side is not None:
                        self._acc[rec_side.opponent()].turnovers += 1
            return
        acc.rush_attempts += 1
        acc.rush_yards += self._scrimmage_yards(play, type_id, head, clean_stat)
        if type_id in (_TypeId.FUMBLE_OPP, _TypeId.FUMBLE_RETURN_TD):
            acc.turnovers += 1

    def _apply_scrimmage_box(
        self,
        play: Mapping[str, object],
        off_side: _TeamSide,
        type_id: str,
        text: str,
    ) -> None:
        acc = self._acc[off_side]
        head = _primary_action_head(text)
        head_lower = head.lower()
        is_penalty = play.get("isPenalty") is True
        has_fumble = "FUMBLES" in text or type_id in (
            _TypeId.FUMBLE_OWN,
            _TypeId.FUMBLE_OPP,
            _TypeId.FUMBLE_RETURN_TD,
            _TypeId.SACK_OPP_FUMBLE,
        )
        clean_stat = None if (is_penalty or has_fumble) else _safe_int_stat_yardage(play)

        if type_id in (_TypeId.SACK, _TypeId.SACK_OPP_FUMBLE) or "sacked" in head_lower:
            self._apply_sack_play(acc, play, type_id, head)
            return
        if type_id in (_TypeId.PASS_INT_RETURN, _TypeId.INT_RETURN_TD):
            acc.pass_attempts += 1
            acc.turnovers += 1
            return
        if type_id == _TypeId.PASS_INCOMPLETION:
            acc.pass_attempts += 1
            return
        is_completed_pass = type_id in (_TypeId.PASS_RECEPTION, _TypeId.PASSING_TD) or (
            type_id in (_TypeId.FUMBLE_OWN, _TypeId.FUMBLE_OPP, _TypeId.FUMBLE_RETURN_TD)
            and " pass " in head_lower
            and "incomplete" not in head_lower
            and "intercepted" not in head_lower
        )
        if is_completed_pass:
            acc.pass_attempts += 1
            acc.completions += 1
            acc.net_pass_yards += self._scrimmage_yards(play, type_id, head, clean_stat)
            if type_id in (_TypeId.FUMBLE_OPP, _TypeId.FUMBLE_RETURN_TD):
                acc.turnovers += 1
            return
        if type_id in (
            _TypeId.RUSH,
            _TypeId.RUSHING_TD,
            _TypeId.FUMBLE_OWN,
            _TypeId.FUMBLE_OPP,
            _TypeId.FUMBLE_RETURN_TD,
        ):
            self._apply_fumble_rush_or_muff(acc, play, type_id, head, clean_stat)

    def apply(self, play: Mapping[str, object], period: int, clock_seconds: int) -> None:
        self._on_period_transition(period)
        q1_threshold = ESPN_NFL_QUARTER_SECONDS - ESPN_NFL_Q1_CONFIRM_ELAPSED_SECONDS
        if period > 1 or (period == 1 and clock_seconds <= q1_threshold):
            self._past_q1_3m = True

        type_obj = play.get("type")
        type_id = str(type_obj.get("id", "")).strip() if isinstance(type_obj, Mapping) else ""
        type_norm = (
            _normalize_text(str(type_obj.get("text", ""))) if isinstance(type_obj, Mapping) else ""
        )
        raw_text = play.get("text")
        text = raw_text if isinstance(raw_text, str) else ""

        self._apply_timeouts(type_id, type_norm, text)
        self._apply_accepted_penalties(play, text)

        off_side = _resolve_play_side(play, self._teams)
        self._apply_qb_confirmation(play, off_side, type_id, type_norm)

        if type_id == _TypeId.PENALTY or "no play" in text.lower():
            return
        if type_id in _KICKING_TYPE_IDS:
            if type_id in (_TypeId.KICKOFF, _TypeId.PUNT):
                self._apply_kicking_fumble_turnover(off_side, text)
            return
        if type_norm in _NON_SCRIMMAGE_EXACT_TEXTS or off_side is None:
            return
        self._apply_scrimmage_box(play, off_side, type_id, text)

    def snapshot(self, timestamp: datetime) -> NflPbpFeatureSnapshot:
        home = self._acc[_TeamSide.HOME]
        away = self._acc[_TeamSide.AWAY]
        home_confirmed = (
            1.0
            if (self._past_q1_3m and home.first_qb_id is not None and not home.qb_changed)
            else 0.0
        )
        away_confirmed = (
            1.0
            if (self._past_q1_3m and away.first_qb_id is not None and not away.qb_changed)
            else 0.0
        )
        return NflPbpFeatureSnapshot(
            timestamp=timestamp,
            home_timeouts_used=float(home.timeouts_used),
            away_timeouts_used=float(away.timeouts_used),
            home_timeouts_remaining=float(home.timeouts_remaining),
            away_timeouts_remaining=float(away.timeouts_remaining),
            home_pass_attempts=float(home.pass_attempts),
            away_pass_attempts=float(away.pass_attempts),
            home_completions=float(home.completions),
            away_completions=float(away.completions),
            home_net_pass_yards=float(home.net_pass_yards),
            away_net_pass_yards=float(away.net_pass_yards),
            home_rush_attempts=float(home.rush_attempts),
            away_rush_attempts=float(away.rush_attempts),
            home_rush_yards=float(home.rush_yards),
            away_rush_yards=float(away.rush_yards),
            home_sacks_taken=float(home.sacks_taken),
            away_sacks_taken=float(away.sacks_taken),
            home_turnovers=float(home.turnovers),
            away_turnovers=float(away.turnovers),
            home_penalty_yards=float(home.penalty_yards),
            away_penalty_yards=float(away.penalty_yards),
            home_qb_started=1.0 if home.first_qb_id is not None else 0.0,
            away_qb_started=1.0 if away.first_qb_id is not None else 0.0,
            home_q1_3m_qb_confirmed=home_confirmed,
            away_q1_3m_qb_confirmed=away_confirmed,
            home_qb_changed=1.0 if home.qb_changed else 0.0,
            away_qb_changed=1.0 if away.qb_changed else 0.0,
        )


def _parse_play_timing(
    play: Mapping[str, object], index: int, label: str
) -> tuple[int, int, datetime | None]:
    period_obj = play.get("period")
    clock_obj = play.get("clock")
    if not isinstance(period_obj, Mapping) or "number" not in period_obj:
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: play[{index}] missing period.number")
    if not isinstance(clock_obj, Mapping) or "displayValue" not in clock_obj:
        raise EspnNflPbpFeaturesError(
            f"ESPN summary{label}: play[{index}] missing clock.displayValue"
        )
    try:
        period = int(period_obj["number"])
        clock_seconds = espn_clock_seconds(str(clock_obj["displayValue"]))
    except (TypeError, ValueError) as exc:
        raise EspnNflPbpFeaturesError(
            f"ESPN summary{label}: play[{index}] invalid timing: {exc}"
        ) from exc

    raw_wallclock = play.get("wallclock")
    if raw_wallclock is None:
        return period, clock_seconds, None
    if not isinstance(raw_wallclock, str) or not raw_wallclock.strip():
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: play[{index}] invalid wallclock")
    try:
        wallclock = parse_espn_utc_timestamp(
            raw_wallclock, f"ESPN summary{label} play[{index}] wallclock"
        )
    except ValueError as exc:
        raise EspnNflPbpFeaturesError(str(exc)) from exc
    return period, clock_seconds, wallclock


def parse_nfl_pbp_features(
    summary: EspnSummary,
    *,
    core_plays: Sequence[Mapping[str, object]] = (),
    expected_home_code: str | None = None,
    expected_away_code: str | None = None,
    game_label: str = "",
) -> tuple[NflPbpFeatureSnapshot, ...]:
    """Derive strictly increasing monotonic-wallclock causal NFL Package A snapshots."""
    label = f" ({game_label})" if game_label else ""
    teams = resolve_nfl_summary_teams(
        summary,
        expected_home_code=expected_home_code,
        expected_away_code=expected_away_code,
        game_label=game_label,
    )
    plays = _extract_ordered_drive_plays(summary, label)
    by_play_id, by_sequence = _index_core_participants(core_plays)
    tracker = _NflPbpTracker(teams, by_play_id, by_sequence)

    snapshots: list[NflPbpFeatureSnapshot] = []
    last_ts: datetime | None = None
    for idx, play in enumerate(plays):
        period, clock_seconds, raw_ts = _parse_play_timing(play, idx, label)
        tracker.apply(play, period, clock_seconds)
        if raw_ts is None:
            continue
        ts = last_ts if (last_ts is not None and raw_ts < last_ts) else raw_ts
        last_ts = ts
        snap = tracker.snapshot(ts)
        if snapshots and snapshots[-1].timestamp == ts:
            snapshots[-1] = snap
        else:
            snapshots.append(snap)
    if not snapshots:
        raise EspnNflPbpFeaturesError(f"ESPN summary{label}: no plays carried a valid wallclock")
    return tuple(snapshots)


def nfl_pbp_feature_observations(
    snapshots: tuple[NflPbpFeatureSnapshot, ...],
) -> dict[str, tuple[FieldObservation, ...]]:
    """Convert ordered snapshots into change-compressed per-field ``FieldObservation`` tuples."""
    if not snapshots:
        return {name: () for name in ESPN_NFL_PBP_FEATURES_FIELD_NAMES}
    per_field: dict[str, list[FieldObservation]] = {
        name: [] for name in ESPN_NFL_PBP_FEATURES_FIELD_NAMES
    }
    last_index = len(snapshots) - 1
    for idx, snap in enumerate(snapshots):
        vals = snap.field_values()
        is_boundary = idx == 0 or idx == last_index
        for name in ESPN_NFL_PBP_FEATURES_FIELD_NAMES:
            series = per_field[name]
            val = vals[name]
            if is_boundary or not series or series[-1].value != val:
                series.append(FieldObservation(timestamp=snap.timestamp, value=val))
    return {name: tuple(per_field[name]) for name in ESPN_NFL_PBP_FEATURES_FIELD_NAMES}
