"""ESPN ``summary`` JSON (NFL drives, NBA/NHL/CBB flat plays) -> :class:`EspnPlayRow` rows -> sg_*
field values."""

from __future__ import annotations

import bisect
import dataclasses
import math
import re
from datetime import datetime, timedelta, timezone
from enum import StrEnum

from rivus.adapters.espn.constant import ESPN_NFL_MAX_PLAYS_PER_PAYLOAD
from rivus.adapters.espn.types import EspnDrive, EspnPlay, EspnPlayRow, EspnPlayState, EspnSummary
from rivus.core.market_data.errors.code import stored_repr
from rivus.core.prediction_markets.game_market.gamestate_fields import (
    SG_AWAY_3PA,
    SG_AWAY_3PM,
    SG_AWAY_AST,
    SG_AWAY_DREB,
    SG_AWAY_FG_PCT,
    SG_AWAY_FGA,
    SG_AWAY_FGM,
    SG_AWAY_FT_PCT,
    SG_AWAY_FTA,
    SG_AWAY_FTM,
    SG_AWAY_OREB,
    SG_AWAY_REB,
    SG_AWAY_SCORE,
    SG_AWAY_SKATERS,
    SG_AWAY_TOV,
    SG_DISTANCE,
    SG_DOWN,
    SG_ENDED,
    SG_HOME_3PA,
    SG_HOME_3PM,
    SG_HOME_AST,
    SG_HOME_DREB,
    SG_HOME_FG_PCT,
    SG_HOME_FGA,
    SG_HOME_FGM,
    SG_HOME_FT_PCT,
    SG_HOME_FTA,
    SG_HOME_FTM,
    SG_HOME_OREB,
    SG_HOME_POSSESSION,
    SG_HOME_REB,
    SG_HOME_SCORE,
    SG_HOME_SKATERS,
    SG_HOME_TOV,
    SG_IS_EMPTY_NET,
    SG_IS_TURNOVER,
    SG_LIVE,
    SG_PERIOD,
    SG_PERIOD_SECONDS_REMAINING,
    SG_YARD_LINE,
    SG_YARDS_TO_ENDZONE,
)
from rivus.core.prediction_markets.game_market.types import GamestateParserKey


class EspnSummaryInvalidError(ValueError):
    """A vendor ESPN summary carries a field of the wrong type (game state, ``completed``).

    A vendor data failure, not a caller bug: a ``ValueError`` because the game-state poller and
    the sports ingest drop or count a malformed summary by catching ``ValueError``.
    """


_CLOCK_PATTERN = re.compile(r"([0-9]{1,2}):([0-5][0-9])")
# ESPN NBA shows the last minute of a period as tenths: "45.3", "0.0".
_SUB_MINUTE_CLOCK_PATTERN = re.compile(r"([0-5]?[0-9])\.[0-9]")
_WALLCLOCK_PATTERN = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_SEQUENCE_PATTERN = re.compile(r"[0-9]{1,9}")
_SECONDS_PER_MINUTE = 60
MAX_INT_VALUE = 10**9
_NFL_MAX_DOWN = 4
_NFL_FIELD_YARDS = 100
_DRIVE_GROUPS = ("previous", "current")
_FLAT_PLAYS_PARSERS: frozenset[GamestateParserKey] = frozenset(
    {GamestateParserKey.CBB_PLAYS, GamestateParserKey.NBA_PLAYS, GamestateParserKey.NHL_PLAYS}
)
_CBB_REGULATION_PERIODS = 2
_CBB_HALF_SECONDS = 1200
_CBB_OT_SECONDS = 300
MAX_CBB_RETROACTIVE_EDIT_FRACTION = 0.05
# Floor the live (not-completed) denominator so early partial-game prefixes with a few
# scorekeeper edits do not trip the 5% cap calibrated on full games (~450-550 plays),
# while still capping the dropped share of the observed prefix so corrupted feeds fail closed.
CBB_LIVE_MIN_PLAYS_DENOMINATOR = 200
MAX_CBB_LIVE_RETROACTIVE_EDIT_FRACTION = 0.25
_CBB_EXACT_TURNOVER_TYPES: frozenset[str] = frozenset(
    {
        "traveling",
        "double dribble",
        "discontinue dribble",
        "palming",
        "backcourt",
        "3-second violation",
        "5-second violation",
        "8-second violation",
        "10-second violation",
        "shot clock violation",
        "bad pass",
        "lost ball",
        "step out of bounds",
    }
)
_CBB_MAX_PLAY_POINTS = 10
_COMPETITOR_SCORE_PATTERN = re.compile(r"[0-9]{1,4}")
_PENALTY_MINUTES_PATTERN = re.compile(r"[0-9]{1,2}")
_NHL_REGULATION_PERIODS = 3
_NHL_REGULATION_SECONDS = 1200
_NHL_REG_OT_SECONDS = 300
_NHL_SHOOTOUT_PERIOD = 5
_NHL_PLAYOFF_SEASON_TYPE = 3
_NHL_MINOR_SECONDS = 120
_NHL_MAJOR_SECONDS = 300
_NHL_MAX_PENALTY_MINUTES = 60
_NHL_BASE_SKATERS = 5
_NHL_REG_OT_BASE_SKATERS = 3
_NHL_MIN_SKATERS = 3
_NHL_MAX_ACTIVE_PENALTIES = 2
_NHL_GOAL_TYPE_ID = "505"
_NHL_LEGACY_PENALTY_TYPE_ID = "509"
_NHL_PP_STRENGTH_ID = "702"
_NHL_EMPTY_NET_STRENGTH_ID = "903"
_NHL_NON_MANPOWER_TYPES = frozenset({"misconduct", "game", "game misconduct"})
_NHL_NON_MANPOWER_MINUTES = frozenset({0, 10})
# Largest delay applied to an out-of-order stamp. Real game 401772636 shows 5 s; a larger
# skew is corrupt data and raises instead of silently freezing the rest of the game.
MAX_WALLCLOCK_SKEW = timedelta(seconds=60)
# ESPN NBA lists late stamp corrections: measured across a full NBA slate, the largest
# backwards step in list order is 196 s (two games exceed the NFL 60 s bound).
MAX_NBA_WALLCLOCK_SKEW = timedelta(minutes=5)


class _NhlPenaltyKind(StrEnum):
    MINOR = "minor"
    DOUBLE_MINOR = "double_minor"
    MAJOR = "major"


_NHL_PENALTY_KIND_BY_TYPE: dict[str, _NhlPenaltyKind] = {
    "minor": _NhlPenaltyKind.MINOR,
    "bench": _NhlPenaltyKind.MINOR,
    "double minor": _NhlPenaltyKind.DOUBLE_MINOR,
    "major": _NhlPenaltyKind.MAJOR,
    "match": _NhlPenaltyKind.MAJOR,
}
_NHL_PENALTY_KIND_BY_MINUTES: dict[int, _NhlPenaltyKind] = {
    2: _NhlPenaltyKind.MINOR,
    4: _NhlPenaltyKind.DOUBLE_MINOR,
    5: _NhlPenaltyKind.MAJOR,
}


@dataclasses.dataclass
class _NhlPenalty:
    assessed_at: int
    start_at: int
    duration: int
    is_minor: bool
    chained_minor: bool = False


def parse_clock_seconds(display_value: str) -> int:
    """Parse ESPN ``"MM:SS"`` (seconds 00-59) or the sub-minute ``"SS.t"`` into whole seconds.
    A non-str raises ``TypeError``."""
    sub_minute = _SUB_MINUTE_CLOCK_PATTERN.fullmatch(display_value)
    if sub_minute is not None:
        return int(sub_minute.group(1))
    match = _CLOCK_PATTERN.fullmatch(display_value)
    if match is None:
        raise ValueError(f"malformed ESPN clock {display_value[:40]!r}, expected MM:SS")
    return int(match.group(1)) * _SECONDS_PER_MINUTE + int(match.group(2))


def parse_wallclock(value: str) -> datetime:
    """Parse ESPN ISO-UTC ``wallclock`` (``YYYY-MM-DDTHH:MM:SSZ``, no offset, no fraction). A
    non-str raises ``TypeError``."""
    if _WALLCLOCK_PATTERN.fullmatch(value) is None:
        raise ValueError(f"ESPN wallclock {value[:40]!r} is not YYYY-MM-DDTHH:MM:SSZ")
    return datetime.fromisoformat(value[:-1]).replace(tzinfo=timezone.utc)


def bounded_int(value: object, name: str, minimum: int, maximum: int = MAX_INT_VALUE) -> int:
    # Boundary validation of untrusted JSON: bool/float/str/huge ints must not pass int().
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"ESPN {name} {str(value)[:40]!r} is not an int in [{minimum}, {maximum}]")
    return value


def _sequence_number(value: str) -> int:
    # ESPN sends sequenceNumber as a digit string ("456700"); anything else is malformed.
    # A non-str raises TypeError in fullmatch, which parse_nfl_summary wraps as ValueError.
    if _SEQUENCE_PATTERN.fullmatch(value) is None:
        raise ValueError(f"ESPN sequenceNumber {str(value)[:40]!r} is not 1-9 ASCII digits")
    return int(value)


def _competitor_side_and_id(competitor: object) -> tuple[str | None, str | None]:
    if not isinstance(competitor, dict):
        raise TypeError(f"ESPN competitor entry must be a dict, got {type(competitor).__name__}")
    team = competitor["team"] if "team" in competitor else None
    if team is None:
        return (None, None)
    if not isinstance(team, dict):
        raise TypeError(f"ESPN competitor team must be a dict, got {type(team).__name__}")
    raw_id = team["id"] if "id" in team else None
    if raw_id is None:
        return (None, None)
    if not isinstance(raw_id, str):
        raise TypeError(f"ESPN competitor team.id must be str, got {str(raw_id)[:40]!r}")
    side = competitor["homeAway"] if "homeAway" in competitor else None
    return (side if isinstance(side, str) else None, raw_id or None)


def _competitor_team_ids(summary: EspnSummary) -> tuple[str | None, str | None]:
    """Resolve ``(home_team_id, away_team_id)`` from ``header.competitions[0].competitors``."""
    competition = summary["header"]["competitions"][0]
    if "competitors" not in competition or competition["competitors"] is None:
        return (None, None)
    competitors = competition["competitors"]
    if not isinstance(competitors, list):
        raise TypeError(f"ESPN header competitors must be a list, got {type(competitors).__name__}")
    by_side: dict[str, str] = {}
    for competitor in competitors:
        side, team_id = _competitor_side_and_id(competitor)
        if side not in ("home", "away") or team_id is None:
            continue
        if side in by_side:
            raise ValueError(f"duplicate {side} competitor in ESPN summary")
        by_side[side] = team_id
    home_id = by_side["home"] if "home" in by_side else None
    away_id = by_side["away"] if "away" in by_side else None
    if home_id is not None and away_id is not None and home_id == away_id:
        raise ValueError(f"ESPN home and away competitors share team id {home_id!r}")
    return (home_id, away_id)


def _parse_is_turnover(play: EspnPlay) -> bool | None:
    if "isTurnover" not in play or play["isTurnover"] is None:
        return None
    raw_turnover = play["isTurnover"]
    if type(raw_turnover) is not bool:
        raise ValueError(f"ESPN isTurnover must be bool, got {str(raw_turnover)[:40]!r}")
    return raw_turnover


def _parse_end_scrimmage(
    end: EspnPlayState,
) -> tuple[int | None, int | None, int | None, int | None]:
    down: int | None = None
    if "down" in end and end["down"] is not None:
        raw_down = bounded_int(end["down"], "end.down", -1, _NFL_MAX_DOWN)
        if raw_down >= 1:
            down = raw_down
    if down is None:
        return (None, None, None, None)
    distance: int | None = None
    if "distance" in end and end["distance"] is not None:
        raw_distance = bounded_int(end["distance"], "end.distance", 0, _NFL_FIELD_YARDS)
        if raw_distance >= 1:
            distance = raw_distance
    yard_line: int | None = None
    if "yardLine" in end and end["yardLine"] is not None:
        yard_line = bounded_int(end["yardLine"], "end.yardLine", 0, _NFL_FIELD_YARDS)
    yards_to_endzone: int | None = None
    if "yardsToEndzone" in end and end["yardsToEndzone"] is not None:
        raw_yte = bounded_int(end["yardsToEndzone"], "end.yardsToEndzone", 0, _NFL_FIELD_YARDS)
        if raw_yte >= 1:
            yards_to_endzone = raw_yte
    return (down, distance, yard_line, yards_to_endzone)


def _parse_end_possession(
    end: EspnPlayState,
    home_team_id: str | None,
    away_team_id: str | None,
) -> bool | None:
    if "team" not in end or end["team"] is None:
        return None
    end_team = end["team"]
    if not isinstance(end_team, dict):
        raise TypeError(f"ESPN play end.team must be a dict, got {type(end_team).__name__}")
    if "id" not in end_team or end_team["id"] is None:
        return None
    team_id = end_team["id"]
    if not isinstance(team_id, str):
        raise TypeError(f"ESPN play end.team.id must be str, got {str(team_id)[:40]!r}")
    if home_team_id is None or away_team_id is None:
        return None
    if team_id == home_team_id:
        return True
    if team_id == away_team_id:
        return False
    return None


def _nfl_play_state(
    play: EspnPlay,
    home_team_id: str | None,
    away_team_id: str | None,
) -> tuple[int | None, int | None, int | None, int | None, bool | None, bool | None]:
    """Post-play NFL state from ``play["end"]`` and ``play["isTurnover"]`` (never next play)."""
    is_turnover = _parse_is_turnover(play)
    if "end" not in play or play["end"] is None:
        return (None, None, None, None, None, is_turnover)
    end = play["end"]
    if not isinstance(end, dict):
        raise TypeError(f"ESPN play end must be a dict, got {type(end).__name__}")
    down, distance, yard_line, yards_to_endzone = _parse_end_scrimmage(end)
    home_possession = _parse_end_possession(end, home_team_id, away_team_id)
    return (down, distance, yard_line, yards_to_endzone, home_possession, is_turnover)


def _play_row(
    play: EspnPlay,
    sequence: int,
    *,
    parser_key: GamestateParserKey,
    home_team_id: str | None = None,
    away_team_id: str | None = None,
) -> EspnPlayRow:
    if parser_key is GamestateParserKey.NFL_SUMMARY:
        down, distance, yard_line, yards_to_endzone, home_possession, is_turnover = _nfl_play_state(
            play, home_team_id, away_team_id
        )
    else:
        down = distance = yard_line = yards_to_endzone = None
        home_possession = is_turnover = None
    return EspnPlayRow(
        sequence=sequence,
        wallclock=parse_wallclock(play["wallclock"]),
        home_score=bounded_int(play["homeScore"], "homeScore", 0),
        away_score=bounded_int(play["awayScore"], "awayScore", 0),
        period=bounded_int(play["period"]["number"], "period", 1),
        period_seconds_remaining=parse_clock_seconds(play["clock"]["displayValue"]),
        ended=False,
        down=down,
        distance=distance,
        yard_line=yard_line,
        yards_to_endzone=yards_to_endzone,
        home_possession=home_possession,
        is_turnover=is_turnover,
    )


def _header_season_type(summary: EspnSummary) -> int | None:
    header = summary["header"]
    if "season" not in header or header["season"] is None:
        return None
    season = header["season"]
    if not isinstance(season, dict):
        raise TypeError(f"ESPN header.season must be a dict, got {type(season).__name__}")
    if "type" not in season or season["type"] is None:
        return None
    return bounded_int(season["type"], "header.season.type", 1)


def _parse_competitor_score(raw: object) -> int:
    if type(raw) is int:
        return bounded_int(raw, "competitor.score", 0)
    if isinstance(raw, str) and _COMPETITOR_SCORE_PATTERN.fullmatch(raw) is not None:
        return int(raw)
    raise ValueError(f"ESPN competitor score {str(raw)[:40]!r} is not a non-negative integer")


def _competitor_final_scores(summary: EspnSummary) -> tuple[int, int]:
    """Read official final ``(home_score, away_score)`` from ``header.competitions[0]``."""
    competition = summary["header"]["competitions"][0]
    if "competitors" not in competition or competition["competitors"] is None:
        raise ValueError("ESPN shootout summary missing header competitors for final score")
    competitors = competition["competitors"]
    if not isinstance(competitors, list):
        raise TypeError(f"ESPN header competitors must be a list, got {type(competitors).__name__}")
    by_side: dict[str, int] = {}
    for competitor in competitors:
        if not isinstance(competitor, dict):
            raise TypeError(
                f"ESPN competitor entry must be a dict, got {type(competitor).__name__}"
            )
        side = competitor["homeAway"] if "homeAway" in competitor else None
        if side not in ("home", "away"):
            continue
        if side in by_side:
            raise ValueError(f"duplicate {side} competitor in ESPN summary")
        if "score" not in competitor or competitor["score"] is None:
            raise ValueError(f"ESPN {side} competitor missing official final score")
        by_side[side] = _parse_competitor_score(competitor["score"])
    if "home" not in by_side or "away" not in by_side:
        raise ValueError("ESPN shootout summary missing home or away competitor score")
    return (by_side["home"], by_side["away"])


def _nhl_period_seconds(period: int, season_type: int | None) -> int:
    if period <= _NHL_REGULATION_PERIODS:
        return _NHL_REGULATION_SECONDS
    if season_type is None:
        raise ValueError(f"NHL period {period} requires header.season.type")
    if season_type == _NHL_PLAYOFF_SEASON_TYPE:
        return _NHL_REGULATION_SECONDS
    if period == _NHL_REGULATION_PERIODS + 1:
        return _NHL_REG_OT_SECONDS
    if period == _NHL_SHOOTOUT_PERIOD:
        return 0
    raise ValueError(f"unexpected NHL non-playoff period {period}")


def _nhl_is_shootout(period: int, season_type: int | None) -> bool:
    return (
        period == _NHL_SHOOTOUT_PERIOD
        and season_type is not None
        and season_type != _NHL_PLAYOFF_SEASON_TYPE
    )


def _nhl_game_elapsed(period: int, elapsed: int, season_type: int | None) -> int:
    if period <= _NHL_REGULATION_PERIODS:
        return (period - 1) * _NHL_REGULATION_SECONDS + elapsed
    base = _NHL_REGULATION_PERIODS * _NHL_REGULATION_SECONDS
    if season_type == _NHL_PLAYOFF_SEASON_TYPE:
        return base + (period - (_NHL_REGULATION_PERIODS + 1)) * _NHL_REGULATION_SECONDS + elapsed
    return base + elapsed


def _nhl_strength_id(play: EspnPlay) -> str | None:
    if "strength" not in play or play["strength"] is None:
        return None
    strength = play["strength"]
    if not isinstance(strength, dict):
        raise TypeError(f"ESPN play strength must be a dict, got {type(strength).__name__}")
    if "id" not in strength or strength["id"] is None:
        return None
    raw_id = strength["id"]
    if not isinstance(raw_id, str):
        raise TypeError(f"ESPN play strength.id must be str, got {str(raw_id)[:40]!r}")
    return raw_id


def _nhl_play_side(
    play: EspnPlay, home_team_id: str | None, away_team_id: str | None
) -> str | None:
    if "team" not in play or play["team"] is None:
        return None
    team = play["team"]
    if not isinstance(team, dict):
        raise TypeError(f"ESPN play team must be a dict, got {type(team).__name__}")
    if "id" not in team or team["id"] is None:
        return None
    team_id = team["id"]
    if not isinstance(team_id, str):
        raise TypeError(f"ESPN play team.id must be str, got {str(team_id)[:40]!r}")
    if home_team_id is None or away_team_id is None:
        return None
    if team_id == home_team_id:
        return "home"
    if team_id == away_team_id:
        return "away"
    return None


def _nhl_is_goal(play: EspnPlay) -> bool:
    if "scoringPlay" in play and play["scoringPlay"] is not None:
        raw_scoring = play["scoringPlay"]
        if type(raw_scoring) is not bool:
            raise ValueError(f"ESPN scoringPlay must be bool, got {str(raw_scoring)[:40]!r}")
        if raw_scoring:
            return True
    if "type" not in play or play["type"] is None:
        return False
    play_type = play["type"]
    if not isinstance(play_type, dict):
        raise TypeError(f"ESPN play type must be a dict, got {type(play_type).__name__}")
    raw_id = play_type["id"] if "id" in play_type else None
    if raw_id is not None and not isinstance(raw_id, str):
        raise TypeError(f"ESPN play type.id must be str, got {str(raw_id)[:40]!r}")
    return raw_id == _NHL_GOAL_TYPE_ID


def _parse_penalty_minutes(raw: object) -> int:
    if type(raw) is int:
        return bounded_int(raw, "type.penaltyMinutes", 0, _NHL_MAX_PENALTY_MINUTES)
    if isinstance(raw, str) and _PENALTY_MINUTES_PATTERN.fullmatch(raw) is not None:
        return bounded_int(int(raw), "type.penaltyMinutes", 0, _NHL_MAX_PENALTY_MINUTES)
    raise ValueError(f"ESPN type.penaltyMinutes {str(raw)[:40]!r} is invalid")


def _nhl_structured_penalty_kind(
    play_type: object,
    *,
    has_minutes: bool,
    has_ptype: bool,
) -> _NhlPenaltyKind | None:
    if not isinstance(play_type, dict):
        raise TypeError(f"ESPN play type must be a dict, got {type(play_type).__name__}")
    minutes = _parse_penalty_minutes(play_type["penaltyMinutes"]) if has_minutes else None
    raw_label = play_type["penaltyType"] if has_ptype else ""
    if not isinstance(raw_label, str):
        raise TypeError(f"ESPN type.penaltyType must be str, got {str(raw_label)[:40]!r}")
    label = raw_label.strip().lower()
    if label in _NHL_NON_MANPOWER_TYPES or (
        minutes is not None and minutes in _NHL_NON_MANPOWER_MINUTES
    ):
        return None
    if label in _NHL_PENALTY_KIND_BY_TYPE:
        return _NHL_PENALTY_KIND_BY_TYPE[label]
    if minutes is not None and minutes in _NHL_PENALTY_KIND_BY_MINUTES:
        return _NHL_PENALTY_KIND_BY_MINUTES[minutes]
    return None


def _nhl_legacy_penalty_kind(play: EspnPlay, raw_id: object) -> _NhlPenaltyKind | None:
    if raw_id is not None and not isinstance(raw_id, str):
        raise TypeError(f"ESPN play type.id must be str, got {str(raw_id)[:40]!r}")
    if raw_id != _NHL_LEGACY_PENALTY_TYPE_ID:
        return None
    raw_text = play["text"] if "text" in play and play["text"] is not None else ""
    if not isinstance(raw_text, str):
        raise TypeError(f"ESPN play text must be str, got {str(raw_text)[:40]!r}")
    text = raw_text.lower()
    if "misconduct" in text or "penalty shot" in text:
        return None
    if "double minor" in text or "4 min" in text:
        return _NhlPenaltyKind.DOUBLE_MINOR
    if "fighting" in text or "major" in text or "match" in text or "5 min" in text:
        return _NhlPenaltyKind.MAJOR
    return _NhlPenaltyKind.MINOR


def _nhl_penalty_kind(play: EspnPlay) -> _NhlPenaltyKind | None:
    if "type" not in play or play["type"] is None:
        return None
    play_type = play["type"]
    if not isinstance(play_type, dict):
        raise TypeError(f"ESPN play type must be a dict, got {type(play_type).__name__}")
    has_minutes = "penaltyMinutes" in play_type and play_type["penaltyMinutes"] is not None
    has_ptype = "penaltyType" in play_type and play_type["penaltyType"] is not None
    if has_minutes or has_ptype:
        return _nhl_structured_penalty_kind(play_type, has_minutes=has_minutes, has_ptype=has_ptype)
    raw_id = play_type["id"] if "id" in play_type else None
    return _nhl_legacy_penalty_kind(play, raw_id)


class _NhlPenaltyTracker:
    """Causal NHL penalty-box clock tracker for on-ice skater counts (excluding goalies)."""

    def __init__(self, home_team_id: str | None, away_team_id: str | None) -> None:
        self._home_team_id = home_team_id
        self._away_team_id = away_team_id
        self._last_scores: tuple[int, int] = (0, 0)
        self._serving: dict[str, list[_NhlPenalty]] = {"home": [], "away": []}
        self._queued: dict[str, list[_NhlPenalty]] = {"home": [], "away": []}

    def _enqueue_or_serve(self, side: str, penalty: _NhlPenalty) -> None:
        if len(self._serving[side]) < _NHL_MAX_ACTIVE_PENALTIES:
            self._serving[side].append(penalty)
        else:
            self._queued[side].append(penalty)

    def _promote_if_slot_open(self, side: str, now: int) -> None:
        while len(self._serving[side]) < _NHL_MAX_ACTIVE_PENALTIES and self._queued[side]:
            nxt = self._queued[side].pop(0)
            nxt.start_at = now
            self._serving[side].append(nxt)

    def _cancel_matching(
        self,
        side: str,
        now: int,
        *,
        is_minor: bool,
        chained_minor: bool | None = None,
    ) -> bool:
        for bucket, promote in ((self._serving[side], True), (self._queued[side], False)):
            for idx, pen in enumerate(bucket):
                if pen.assessed_at == now and pen.is_minor == is_minor:
                    if chained_minor is not None and pen.chained_minor != chained_minor:
                        continue
                    bucket.pop(idx)
                    if promote:
                        self._promote_if_slot_open(side, now)
                    return True
        return False

    def _downgrade_double_minor(self, side: str, now: int) -> bool:
        for bucket in (self._serving[side], self._queued[side]):
            for pen in bucket:
                if pen.assessed_at == now and pen.is_minor and pen.chained_minor:
                    pen.chained_minor = False
                    return True
        return False

    def advance(self, now: int) -> None:
        for side in ("home", "away"):
            serving = self._serving[side]
            while True:
                expired = [
                    (p.start_at + p.duration, idx)
                    for idx, p in enumerate(serving)
                    if p.start_at + p.duration <= now
                ]
                if not expired:
                    break
                exp_time, idx = min(expired)
                pen = serving.pop(idx)
                if pen.chained_minor:
                    serving.append(
                        _NhlPenalty(
                            assessed_at=pen.assessed_at,
                            start_at=exp_time,
                            duration=_NHL_MINOR_SECONDS,
                            is_minor=True,
                            chained_minor=False,
                        )
                    )
                else:
                    self._promote_if_slot_open(side, exp_time)

    def skaters(self, *, is_reg_ot: bool) -> tuple[int, int]:
        h_pen = min(len(self._serving["home"]), _NHL_MAX_ACTIVE_PENALTIES)
        a_pen = min(len(self._serving["away"]), _NHL_MAX_ACTIVE_PENALTIES)
        if is_reg_ot:
            if h_pen > a_pen:
                return (
                    _NHL_MIN_SKATERS,
                    min(_NHL_BASE_SKATERS, _NHL_REG_OT_BASE_SKATERS + (h_pen - a_pen)),
                )
            if a_pen > h_pen:
                return (
                    min(_NHL_BASE_SKATERS, _NHL_REG_OT_BASE_SKATERS + (a_pen - h_pen)),
                    _NHL_MIN_SKATERS,
                )
            return (_NHL_REG_OT_BASE_SKATERS, _NHL_REG_OT_BASE_SKATERS)
        return (
            max(_NHL_MIN_SKATERS, _NHL_BASE_SKATERS - h_pen),
            max(_NHL_MIN_SKATERS, _NHL_BASE_SKATERS - a_pen),
        )

    def add_penalty(self, side: str, kind: _NhlPenaltyKind, now: int) -> None:
        opp = "away" if side == "home" else "home"
        if kind is _NhlPenaltyKind.MAJOR:
            if self._cancel_matching(opp, now, is_minor=False):
                return
            self._enqueue_or_serve(
                side,
                _NhlPenalty(
                    assessed_at=now,
                    start_at=now,
                    duration=_NHL_MAJOR_SECONDS,
                    is_minor=False,
                ),
            )
            return
        if kind is _NhlPenaltyKind.DOUBLE_MINOR:
            if self._cancel_matching(opp, now, is_minor=True, chained_minor=True):
                return
            if self._cancel_matching(opp, now, is_minor=True, chained_minor=False):
                self._enqueue_or_serve(
                    side,
                    _NhlPenalty(
                        assessed_at=now,
                        start_at=now,
                        duration=_NHL_MINOR_SECONDS,
                        is_minor=True,
                    ),
                )
                return
            self._enqueue_or_serve(
                side,
                _NhlPenalty(
                    assessed_at=now,
                    start_at=now,
                    duration=_NHL_MINOR_SECONDS,
                    is_minor=True,
                    chained_minor=True,
                ),
            )
            return
        if self._downgrade_double_minor(opp, now):
            return
        already_penalized = len(self._serving[opp]) > 1 or len(self._serving[side]) > 0
        if already_penalized and self._cancel_matching(
            opp, now, is_minor=True, chained_minor=False
        ):
            return
        self._enqueue_or_serve(
            side,
            _NhlPenalty(
                assessed_at=now,
                start_at=now,
                duration=_NHL_MINOR_SECONDS,
                is_minor=True,
            ),
        )

    def on_goal(
        self,
        scorer_side: str | None,
        strength_id: str | None,
        *,
        is_reg_ot: bool,
        now: int,
    ) -> None:
        if scorer_side is None:
            return
        h_skaters, a_skaters = self.skaters(is_reg_ot=is_reg_ot)
        has_adv = (h_skaters > a_skaters) if scorer_side == "home" else (a_skaters > h_skaters)
        if not (has_adv or strength_id == _NHL_PP_STRENGTH_ID):
            return
        defending = "away" if scorer_side == "home" else "home"
        serving = self._serving[defending]
        minors = [(p.start_at + p.duration, idx) for idx, p in enumerate(serving) if p.is_minor]
        if not minors:
            return
        _, idx = min(minors)
        pen = serving.pop(idx)
        if pen.chained_minor:
            serving.append(
                _NhlPenalty(
                    assessed_at=pen.assessed_at,
                    start_at=now,
                    duration=_NHL_MINOR_SECONDS,
                    is_minor=True,
                    chained_minor=False,
                )
            )
        else:
            self._promote_if_slot_open(defending, now)

    def process_play(
        self,
        play: EspnPlay,
        now: int,
        scores: tuple[int, int],
        *,
        is_reg_ot: bool,
    ) -> tuple[int, int]:
        self.advance(now)
        if _nhl_is_goal(play):
            scorer_side = _inferred_goal_side(
                play, self._last_scores, scores, self._home_team_id, self._away_team_id
            )
            self.on_goal(scorer_side, _nhl_strength_id(play), is_reg_ot=is_reg_ot, now=now)
        else:
            penalty_kind = _nhl_penalty_kind(play)
            if penalty_kind is not None:
                pen_side = _nhl_play_side(play, self._home_team_id, self._away_team_id)
                if pen_side is not None:
                    self.add_penalty(pen_side, penalty_kind, now)
        self._last_scores = scores
        return self.skaters(is_reg_ot=is_reg_ot)


def _inferred_goal_side(
    play: EspnPlay,
    prev_scores: tuple[int, int],
    new_scores: tuple[int, int],
    home_team_id: str | None,
    away_team_id: str | None,
) -> str | None:
    side = _nhl_play_side(play, home_team_id, away_team_id)
    if side is not None:
        return side
    prev_home, prev_away = prev_scores
    home_score, away_score = new_scores
    if home_score > prev_home and away_score == prev_away:
        return "home"
    if away_score > prev_away and home_score == prev_home:
        return "away"
    return None


def _timed_nhl_rows(
    plays: list[EspnPlay],
    *,
    season_type: int | None,
    home_team_id: str | None,
    away_team_id: str | None,
) -> list[EspnPlayRow]:
    ordered_plays = sorted(
        ((_sequence_number(p["sequenceNumber"]), p) for p in plays if "wallclock" in p),
        key=lambda item: item[0],
    )
    for (prev_seq, _), (nxt_seq, _) in zip(ordered_plays, ordered_plays[1:], strict=False):
        if nxt_seq == prev_seq:
            raise ValueError(f"duplicate play sequence {nxt_seq}")
    tracker = _NhlPenaltyTracker(home_team_id, away_team_id)
    last_pre_so_scores: tuple[int, int] | None = None
    rows: list[EspnPlayRow] = []
    for seq, play in ordered_plays:
        wallclock = parse_wallclock(play["wallclock"])
        period = bounded_int(play["period"]["number"], "period", 1)
        elapsed = parse_clock_seconds(play["clock"]["displayValue"])
        period_seconds = _nhl_period_seconds(period, season_type)
        if elapsed > period_seconds:
            raise ValueError(
                f"NHL elapsed clock {elapsed}s exceeds period length {period_seconds}s "
                f"in period {period}"
            )
        remaining = period_seconds - elapsed
        raw_home = bounded_int(play["homeScore"], "homeScore", 0)
        raw_away = bounded_int(play["awayScore"], "awayScore", 0)
        is_empty_net = _nhl_strength_id(play) == _NHL_EMPTY_NET_STRENGTH_ID
        if _nhl_is_shootout(period, season_type):
            if last_pre_so_scores is None:
                raise ValueError("NHL shootout play without preceding regulation/OT score")
            home_score, away_score = last_pre_so_scores
            home_skaters: int | None = None
            away_skaters: int | None = None
        else:
            home_score, away_score = raw_home, raw_away
            last_pre_so_scores = (home_score, away_score)
            home_skaters, away_skaters = tracker.process_play(
                play,
                _nhl_game_elapsed(period, elapsed, season_type),
                last_pre_so_scores,
                is_reg_ot=(
                    season_type != _NHL_PLAYOFF_SEASON_TYPE
                    and period == _NHL_REGULATION_PERIODS + 1
                ),
            )
        rows.append(
            EspnPlayRow(
                sequence=seq,
                wallclock=wallclock,
                home_score=home_score,
                away_score=away_score,
                period=period,
                period_seconds_remaining=remaining,
                ended=False,
                home_skaters=home_skaters,
                away_skaters=away_skaters,
                is_empty_net=is_empty_net,
            )
        )
    return rows


def _listed_plays(summary: EspnSummary, parser_key: GamestateParserKey) -> list[EspnPlay]:
    if parser_key in _FLAT_PLAYS_PARSERS:
        plays = summary["plays"]
        if not isinstance(plays, list):
            raise ValueError(f"ESPN summary plays must be a list, got {type(plays).__name__}")
        if len(plays) > ESPN_NFL_MAX_PLAYS_PER_PAYLOAD:
            raise ValueError(f"ESPN summary has more than {ESPN_NFL_MAX_PLAYS_PER_PAYLOAD} plays")
        return plays
    return _drive_plays(summary)


def _drive_plays(summary: EspnSummary) -> list[EspnPlay]:
    drives = summary["drives"]
    plays: list[EspnPlay] = []
    for group in _DRIVE_GROUPS:
        if group not in drives:
            continue
        group_drives = drives[group]
        listed: list[EspnDrive] = [group_drives] if isinstance(group_drives, dict) else group_drives
        for drive in listed:
            plays.extend(drive["plays"])
            if len(plays) > ESPN_NFL_MAX_PLAYS_PER_PAYLOAD:
                raise ValueError(
                    f"ESPN summary has more than {ESPN_NFL_MAX_PLAYS_PER_PAYLOAD} plays"
                )
    return plays


def espn_game_state(summary: EspnSummary) -> str:
    """``header.competitions[0].status.type.state`` (``pre``/``in``/``post``); else
    ``ValueError``."""
    try:
        state = summary["header"]["competitions"][0]["status"]["type"]["state"]
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"malformed ESPN summary: no game state ({stored_repr(exc)})") from exc
    if not isinstance(state, str):
        raise EspnSummaryInvalidError(f"ESPN game state must be str, got {str(state)[:40]!r}")
    return state


def summary_has_plays(summary: EspnSummary, parser_key: GamestateParserKey) -> bool:
    """Whether the summary lists at least one play; a missing ``drives`` / ``plays`` key means
    none yet."""
    try:
        if ("plays" if parser_key in _FLAT_PLAYS_PARSERS else "drives") not in summary:
            return False
        return bool(_listed_plays(summary, parser_key))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"malformed ESPN summary drives: {stored_repr(exc)}") from exc


@dataclasses.dataclass(frozen=True)
class _CbbBoxscoreDelta:
    side: str
    fgm: int = 0
    fga: int = 0
    fg3m: int = 0
    fg3a: int = 0
    ftm: int = 0
    fta: int = 0
    oreb: int = 0
    dreb: int = 0
    tov: int = 0
    ast: int = 0


@dataclasses.dataclass
class _CbbTeamBoxscore:
    """Causal CBB cumulative team box-score counters derived strictly from ``plays[]``.

    ``ast`` counts made FGs with ``len(participants) >= 2`` (covering both Nov 2025
    ``"Assisted by ..."`` and Jan-Dec 2026 ``"(... assists)"`` ESPN text formats without
    regexes). ESPN PBP omits 0-24% of final boxscore assists on some games; ``boxscore[]``
    carries no timestamps and is never read, keeping backtest and live feeds 100% consistent.
    """

    fgm: int = 0
    fga: int = 0
    fg3m: int = 0
    fg3a: int = 0
    ftm: int = 0
    fta: int = 0
    oreb: int = 0
    dreb: int = 0
    tov: int = 0
    ast: int = 0

    @property
    def reb(self) -> int:
        return self.oreb + self.dreb

    @property
    def fg_pct(self) -> float | None:
        return self.fgm / self.fga if self.fga > 0 else None

    @property
    def ft_pct(self) -> float | None:
        return self.ftm / self.fta if self.fta > 0 else None

    def apply(self, delta: _CbbBoxscoreDelta) -> None:
        self.fgm += delta.fgm
        self.fga += delta.fga
        self.fg3m += delta.fg3m
        self.fg3a += delta.fg3a
        self.ftm += delta.ftm
        self.fta += delta.fta
        self.oreb += delta.oreb
        self.dreb += delta.dreb
        self.tov += delta.tov
        self.ast += delta.ast


def _normalize_play_text(raw: object, name: str) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise TypeError(f"ESPN {name} must be str, got {str(raw)[:40]!r}")
    return " ".join(raw.lower().split())


def _cbb_play_type_text(play: EspnPlay) -> str:
    if "type" not in play or play["type"] is None:
        return ""
    play_type = play["type"]
    if not isinstance(play_type, dict):
        raise TypeError(f"ESPN play type must be a dict, got {type(play_type).__name__}")
    raw_text = play_type["text"] if "text" in play_type else None
    return _normalize_play_text(raw_text, "play.type.text")


def _cbb_opt_bool(raw: object, name: str) -> bool:
    if raw is None:
        return False
    if type(raw) is not bool:
        raise ValueError(f"ESPN play {name} must be bool, got {str(raw)[:40]!r}")
    return raw


def _cbb_opt_points(raw: object, name: str) -> int:
    if raw is None:
        return 0
    return bounded_int(raw, f"play.{name}", 0, _CBB_MAX_PLAY_POINTS)


def _cbb_made_fg_has_assist(play: EspnPlay) -> bool:
    if "participants" not in play or play["participants"] is None:
        return False
    participants = play["participants"]
    if not isinstance(participants, list):
        raise TypeError(f"ESPN play participants must be a list, got {type(participants).__name__}")
    return len(participants) >= 2


def _cbb_shooting_delta(
    play: EspnPlay, side: str, norm_type: str, norm_text: str
) -> _CbbBoxscoreDelta:
    made = _cbb_opt_bool(play["scoringPlay"] if "scoringPlay" in play else None, "scoringPlay")
    points_attempted = _cbb_opt_points(
        play["pointsAttempted"] if "pointsAttempted" in play else None, "pointsAttempted"
    )
    score_value = _cbb_opt_points(
        play["scoreValue"] if "scoreValue" in play else None, "scoreValue"
    )
    if points_attempted == 1 or "free throw" in norm_type or "freethrow" in norm_type:
        return _CbbBoxscoreDelta(side=side, ftm=1 if made else 0, fta=1)
    is_three = (
        points_attempted == 3
        or (made and score_value == 3)
        or "three point" in norm_text
        or "three point" in norm_type
    )
    ast = 1 if (made and _cbb_made_fg_has_assist(play)) else 0
    return _CbbBoxscoreDelta(
        side=side,
        fgm=1 if made else 0,
        fga=1,
        fg3m=1 if (made and is_three) else 0,
        fg3a=1 if is_three else 0,
        ast=ast,
    )


def _cbb_rebound_delta(side: str, norm_type: str, norm_text: str) -> _CbbBoxscoreDelta | None:
    if (
        "dead ball" in norm_type
        or "deadball" in norm_type
        or "dead ball" in norm_text
        or "deadball" in norm_text
    ):
        return None
    if "offensive" in norm_type or ("defensive" not in norm_type and "offensive" in norm_text):
        return _CbbBoxscoreDelta(side=side, oreb=1)
    if "defensive" in norm_type or "defensive" in norm_text:
        return _CbbBoxscoreDelta(side=side, dreb=1)
    return None


def _cbb_play_boxscore_delta(
    play: EspnPlay,
    home_team_id: str,
    away_team_id: str,
) -> _CbbBoxscoreDelta | None:
    side = _nhl_play_side(play, home_team_id, away_team_id)
    if side is None:
        return None
    norm_type = _cbb_play_type_text(play)
    norm_text = _normalize_play_text(play["text"] if "text" in play else None, "play.text")
    if _cbb_opt_bool(play["shootingPlay"] if "shootingPlay" in play else None, "shootingPlay"):
        return _cbb_shooting_delta(play, side, norm_type, norm_text)
    if "rebound" in norm_type:
        return _cbb_rebound_delta(side, norm_type, norm_text)
    if "turnover" in norm_type or norm_type in _CBB_EXACT_TURNOVER_TYPES:
        return _CbbBoxscoreDelta(side=side, tov=1)
    return None


def _apply_cbb_delta(
    delta: _CbbBoxscoreDelta,
    home: _CbbTeamBoxscore,
    away: _CbbTeamBoxscore,
) -> None:
    if delta.side == "home":
        home.apply(delta)
    else:
        away.apply(delta)


def _flush_deferred_cbb_deltas(
    deferred: list[tuple[datetime, _CbbBoxscoreDelta]],
    as_of: datetime,
    home: _CbbTeamBoxscore,
    away: _CbbTeamBoxscore,
) -> list[tuple[datetime, _CbbBoxscoreDelta]]:
    still_pending: list[tuple[datetime, _CbbBoxscoreDelta]] = []
    for edit_wc, edit_delta in deferred:
        if edit_wc <= as_of:
            _apply_cbb_delta(edit_delta, home, away)
        else:
            still_pending.append((edit_wc, edit_delta))
    return still_pending


def _cbb_row_with_boxscore(
    row: EspnPlayRow,
    wallclock: datetime,
    home: _CbbTeamBoxscore,
    away: _CbbTeamBoxscore,
) -> EspnPlayRow:
    return dataclasses.replace(
        row,
        wallclock=wallclock,
        home_fgm=home.fgm,
        away_fgm=away.fgm,
        home_fga=home.fga,
        away_fga=away.fga,
        home_fg_pct=home.fg_pct,
        away_fg_pct=away.fg_pct,
        home_3pm=home.fg3m,
        away_3pm=away.fg3m,
        home_3pa=home.fg3a,
        away_3pa=away.fg3a,
        home_ftm=home.ftm,
        away_ftm=away.ftm,
        home_fta=home.fta,
        away_fta=away.fta,
        home_ft_pct=home.ft_pct,
        away_ft_pct=away.ft_pct,
        home_oreb=home.oreb,
        away_oreb=away.oreb,
        home_dreb=home.dreb,
        away_dreb=away.dreb,
        home_reb=home.reb,
        away_reb=away.reb,
        home_tov=home.tov,
        away_tov=away.tov,
        home_ast=home.ast,
        away_ast=away.ast,
    )


def _accumulate_cbb_rows(
    raw_entries: list[tuple[EspnPlayRow, EspnPlay]],
    is_retro: list[bool],
    home_team_id: str,
    away_team_id: str,
) -> list[EspnPlayRow]:
    home_box = _CbbTeamBoxscore()
    away_box = _CbbTeamBoxscore()
    deferred: list[tuple[datetime, _CbbBoxscoreDelta]] = []
    running_max_wc: datetime | None = None
    kept: list[EspnPlayRow] = []
    for (row, play), retro in zip(raw_entries, is_retro, strict=True):
        delta = _cbb_play_boxscore_delta(play, home_team_id, away_team_id)
        if retro:
            if delta is not None:
                deferred.append((row.wallclock, delta))
            continue
        if running_max_wc is None or row.wallclock >= running_max_wc:
            running_max_wc = row.wallclock
        if deferred:
            deferred = _flush_deferred_cbb_deltas(deferred, running_max_wc, home_box, away_box)
        if delta is not None:
            _apply_cbb_delta(delta, home_box, away_box)
        kept.append(_cbb_row_with_boxscore(row, running_max_wc, home_box, away_box))
    return kept


class _RankFenwick:
    """1-indexed Fenwick tree over compressed timestamp ranks for O(log n) order statistics."""

    __slots__ = ("_n", "_tree")

    def __init__(self, size: int) -> None:
        self._n = size
        self._tree = [0] * (size + 1)

    def add(self, idx: int, delta: int) -> None:
        n = self._n
        tree = self._tree
        while idx <= n:
            tree[idx] += delta
            idx += idx & -idx

    def prefix_sum(self, idx: int) -> int:
        total = 0
        tree = self._tree
        while idx > 0:
            total += tree[idx]
            idx -= idx & -idx
        return total

    def kth(self, k: int) -> int:
        idx = 0
        acc = 0
        bit = 1 << (self._n.bit_length() - 1) if self._n > 0 else 0
        tree = self._tree
        n = self._n
        while bit > 0:
            nxt = idx + bit
            if nxt <= n and acc + tree[nxt] < k:
                idx = nxt
                acc += tree[nxt]
            bit >>= 1
        return idx + 1


def _skew_valid_keep_mask(
    wallclocks: list[datetime],
    max_skew: timedelta,
) -> list[bool]:
    """Return the lexicographically first maximum-length skew-valid keep-mask in ``O(n log n)``.

    A subsequence ``S`` is skew-valid iff ``wallclocks[i] - wallclocks[j] <= max_skew`` for all
    ``i < j`` in ``S`` (equivalently every kept play is within ``max_skew`` of the running max).
    Exact minimum-drop selection avoids cascading false positives from isolated clock-reset dips,
    and forward reconstruction preserves earlier normal plays on equal-length ties.
    """
    if max_skew < timedelta(0):
        raise ValueError(f"max_skew must be non-negative, got {max_skew}")
    n = len(wallclocks)
    if n <= 1:
        return [True] * n
    unique = sorted(set(wallclocks))
    if unique[-1] - unique[0] <= max_skew:
        return [True] * n
    m = len(unique)
    rev_rank_of = {wc: m - idx for idx, wc in enumerate(unique)}
    rev_ranks = [rev_rank_of[wc] for wc in wallclocks]
    min_safe = datetime.min.replace(tzinfo=unique[0].tzinfo) + max_skew
    hi_rev_ranks = [
        m if wc < min_safe else m - bisect.bisect_left(unique, wc - max_skew) for wc in wallclocks
    ]

    bit = _RankFenwick(m)
    removed = [0] * n
    cur_len = 0
    for idx in range(n - 1, -1, -1):
        cnt_le = bit.prefix_sum(hi_rev_ranks[idx])
        if cnt_le < cur_len:
            r_y = bit.kth(cnt_le + 1)
            bit.add(r_y, -1)
            removed[idx] = r_y
        else:
            cur_len += 1
        bit.add(rev_ranks[idx], 1)

    keep = [False] * n
    rem = cur_len
    upper_rev_rank = m
    for idx in range(n):
        r_x = rev_ranks[idx]
        bit.add(r_x, -1)
        r_y = removed[idx]
        if r_y != 0:
            bit.add(r_y, 1)
        if r_x <= upper_rev_rank:
            next_upper = min(upper_rev_rank, hi_rev_ranks[idx])
            if bit.prefix_sum(next_upper) >= rem - 1:
                keep[idx] = True
                rem -= 1
                upper_rev_rank = next_upper
                if rem == 0:
                    break
    return keep


def _timed_cbb_rows(
    plays: list[EspnPlay],
    *,
    completed: bool = True,
    home_team_id: str | None = None,
    away_team_id: str | None = None,
) -> list[EspnPlayRow]:
    raw_entries: list[tuple[EspnPlayRow, EspnPlay]] = []
    for idx, play in enumerate(plays, 1):
        if "wallclock" not in play:
            continue
        row = _play_row(play, idx, parser_key=GamestateParserKey.CBB_PLAYS)
        period_max = _CBB_HALF_SECONDS if row.period <= _CBB_REGULATION_PERIODS else _CBB_OT_SECONDS
        if row.period_seconds_remaining > period_max:
            raise ValueError(
                f"CBB clock {row.period_seconds_remaining}s exceeds period length {period_max}s "
                f"in period {row.period}"
            )
        raw_entries.append((row, play))
    if not raw_entries:
        return []
    total = len(raw_entries)
    keep = _skew_valid_keep_mask([row.wallclock for row, _ in raw_entries], MAX_WALLCLOCK_SKEW)
    is_retro = [not flag for flag in keep]
    dropped = sum(1 for flag in is_retro if flag)
    exceeds_cap = (
        dropped / total > MAX_CBB_RETROACTIVE_EDIT_FRACTION
        if completed
        else (
            dropped / max(total, CBB_LIVE_MIN_PLAYS_DENOMINATOR) > MAX_CBB_RETROACTIVE_EDIT_FRACTION
            or dropped / total > MAX_CBB_LIVE_RETROACTIVE_EDIT_FRACTION
        )
    )
    if exceeds_cap:
        raise ValueError(
            f"CBB summary has {dropped}/{total} retroactive-edit plays "
            f"(max fraction {MAX_CBB_RETROACTIVE_EDIT_FRACTION:.2f})"
        )
    if home_team_id is None or away_team_id is None:
        return [row for (row, _), retro in zip(raw_entries, is_retro, strict=True) if not retro]
    return _accumulate_cbb_rows(raw_entries, is_retro, home_team_id, away_team_id)


def _enforce_nba_wallclock_skew(raw_entries: list[tuple[EspnPlayRow, EspnPlay]]) -> None:
    if not raw_entries:
        return
    running_max = raw_entries[0][0].wallclock
    for row, _ in raw_entries[1:]:
        delay = running_max - row.wallclock
        if delay > MAX_NBA_WALLCLOCK_SKEW:
            raise ValueError(
                f"wallclock at sequence {row.sequence} is {delay} before the preceding "
                f"play (max {MAX_NBA_WALLCLOCK_SKEW}); refusing to delay the rest of the game"
            )
        if row.wallclock > running_max:
            running_max = row.wallclock


def _timed_rows(
    plays: list[EspnPlay],
    parser_key: GamestateParserKey,
    *,
    completed: bool = True,
    season_type: int | None = None,
    team_ids: tuple[str | None, str | None] = (None, None),
) -> list[EspnPlayRow]:
    """The rows of the plays that carry a ``wallclock``. NFL/NHL: ordered by ESPN's sequence
    number. NBA/CBB: in ESPN's list order, numbered by list position, because the sequence number
    is reshuffled for late-added plays (measured: list order has 0-7 stamp regressions per game,
    the sequence order 12+)."""
    home_team_id, away_team_id = team_ids
    if parser_key is GamestateParserKey.CBB_PLAYS:
        return _timed_cbb_rows(
            plays,
            completed=completed,
            home_team_id=home_team_id,
            away_team_id=away_team_id,
        )
    if parser_key is GamestateParserKey.NBA_PLAYS:
        raw_entries = [
            (_play_row(p, i, parser_key=parser_key), p)
            for i, p in enumerate(plays, 1)
            if "wallclock" in p
        ]
        if home_team_id is None or away_team_id is None:
            return [row for row, _ in raw_entries]
        _enforce_nba_wallclock_skew(raw_entries)
        return _accumulate_cbb_rows(
            raw_entries, [False] * len(raw_entries), home_team_id, away_team_id
        )
    if parser_key is GamestateParserKey.NHL_PLAYS:
        return _timed_nhl_rows(
            plays,
            season_type=season_type,
            home_team_id=home_team_id,
            away_team_id=away_team_id,
        )
    return sorted(
        (
            _play_row(
                p,
                _sequence_number(p["sequenceNumber"]),
                parser_key=parser_key,
                home_team_id=home_team_id,
                away_team_id=away_team_id,
            )
            for p in plays
            if "wallclock" in p
        ),
        key=lambda r: r.sequence,
    )


def _finalize_completed_row(
    summary: EspnSummary,
    last_row: EspnPlayRow,
    parser_key: GamestateParserKey,
    season_type: int | None,
) -> EspnPlayRow:
    if parser_key is GamestateParserKey.NHL_PLAYS and _nhl_is_shootout(
        last_row.period, season_type
    ):
        try:
            final_home, final_away = _competitor_final_scores(summary)
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"malformed ESPN summary: {stored_repr(exc)}") from exc
        if final_home < last_row.home_score or final_away < last_row.away_score:
            raise ValueError(
                f"NHL shootout header score ({final_home}, {final_away}) below pre-shootout "
                f"score ({last_row.home_score}, {last_row.away_score})"
            )
        return dataclasses.replace(
            last_row, home_score=final_home, away_score=final_away, ended=True
        )
    return dataclasses.replace(last_row, ended=True)


def parse_nfl_summary(summary: EspnSummary, parser_key: GamestateParserKey) -> list[EspnPlayRow]:
    """Return the game's rows in play order (``_timed_rows``), wallclock non-decreasing.

    A play without a ``wallclock`` key (ESPN omits it on a stray penalty or timeout, whose
    score can also be stale) has no event time and is skipped, never given an invented one;
    the next timed play carries the cumulative score. A game with no timed play raises.

    Raises ``ValueError`` on a missing/ill-typed/out-of-range field, a game with no
    plays, a duplicate sequence number, or a wallclock more than
    the league's maximum skew before the preceding play. A smaller backwards step is
    repaired by delaying that row to the preceding stamp (never advancing it).
    """
    try:
        completed = summary["header"]["competitions"][0]["status"]["type"]["completed"]
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"malformed ESPN summary: {stored_repr(exc)}") from exc
    if not isinstance(completed, bool):  # boundary check: ESPN JSON could carry "yes"/1
        raise EspnSummaryInvalidError(f"status.type.completed must be bool, got {completed!r}")
    try:
        season_type = (
            _header_season_type(summary) if parser_key is GamestateParserKey.NHL_PLAYS else None
        )
        team_ids = (
            _competitor_team_ids(summary)
            if parser_key
            in (
                GamestateParserKey.NFL_SUMMARY,
                GamestateParserKey.NHL_PLAYS,
                GamestateParserKey.CBB_PLAYS,
                GamestateParserKey.NBA_PLAYS,
            )
            else (None, None)
        )
        rows = _timed_rows(
            _listed_plays(summary, parser_key),
            parser_key,
            completed=completed,
            season_type=season_type,
            team_ids=team_ids,
        )
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"malformed ESPN summary: {stored_repr(exc)}") from exc
    if not rows:
        raise ValueError("ESPN summary has no plays")
    for prev, nxt in zip(rows, rows[1:], strict=False):
        if nxt.sequence == prev.sequence:
            raise ValueError(f"duplicate play sequence {nxt.sequence}")
    # ESPN stamps are not monotonic in sequence order (real game 401772636: a timeout at
    # 17:20:08 precedes a touchdown stamped 17:20:03). Sequence order is the truth (scores
    # only rise), so a row is known no earlier than the latest stamp seen so far: delay it,
    # never advance it (no look-ahead).
    max_skew = (
        MAX_NBA_WALLCLOCK_SKEW if parser_key is GamestateParserKey.NBA_PLAYS else MAX_WALLCLOCK_SKEW
    )
    for i in range(1, len(rows)):
        delay = rows[i - 1].wallclock - rows[i].wallclock
        if delay > max_skew:
            raise ValueError(
                f"wallclock at sequence {rows[i].sequence} is {delay} before the preceding "
                f"play (max {max_skew}); refusing to delay the rest of the game"
            )
        if delay > timedelta(0):
            rows[i] = dataclasses.replace(rows[i], wallclock=rows[i - 1].wallclock)
    if completed:
        rows[-1] = _finalize_completed_row(summary, rows[-1], parser_key, season_type)
    return rows


def _opt_float(value: int | None) -> float:
    return math.nan if value is None else float(value)


def _opt_real(value: float | None) -> float:
    return math.nan if value is None else float(value)


def _opt_flag(value: bool | None) -> float:
    if value is None:
        return math.nan
    return 1.0 if value else 0.0


def row_field_values(row: EspnPlayRow) -> dict[str, float]:
    """Map one row to the sg_* field values (floats, per the observation plane)."""
    return {
        SG_HOME_SCORE: float(row.home_score),
        SG_AWAY_SCORE: float(row.away_score),
        SG_PERIOD: float(row.period),
        SG_PERIOD_SECONDS_REMAINING: float(row.period_seconds_remaining),
        SG_LIVE: 0.0 if row.ended else 1.0,
        SG_ENDED: 1.0 if row.ended else 0.0,
        SG_DOWN: _opt_float(row.down),
        SG_DISTANCE: _opt_float(row.distance),
        SG_YARD_LINE: _opt_float(row.yard_line),
        SG_YARDS_TO_ENDZONE: _opt_float(row.yards_to_endzone),
        SG_HOME_POSSESSION: _opt_flag(row.home_possession),
        SG_IS_TURNOVER: _opt_flag(row.is_turnover),
        SG_HOME_SKATERS: _opt_float(row.home_skaters),
        SG_AWAY_SKATERS: _opt_float(row.away_skaters),
        SG_IS_EMPTY_NET: _opt_flag(row.is_empty_net),
        SG_HOME_FGM: _opt_float(row.home_fgm),
        SG_AWAY_FGM: _opt_float(row.away_fgm),
        SG_HOME_FGA: _opt_float(row.home_fga),
        SG_AWAY_FGA: _opt_float(row.away_fga),
        SG_HOME_FG_PCT: _opt_real(row.home_fg_pct),
        SG_AWAY_FG_PCT: _opt_real(row.away_fg_pct),
        SG_HOME_3PM: _opt_float(row.home_3pm),
        SG_AWAY_3PM: _opt_float(row.away_3pm),
        SG_HOME_3PA: _opt_float(row.home_3pa),
        SG_AWAY_3PA: _opt_float(row.away_3pa),
        SG_HOME_FTM: _opt_float(row.home_ftm),
        SG_AWAY_FTM: _opt_float(row.away_ftm),
        SG_HOME_FTA: _opt_float(row.home_fta),
        SG_AWAY_FTA: _opt_float(row.away_fta),
        SG_HOME_FT_PCT: _opt_real(row.home_ft_pct),
        SG_AWAY_FT_PCT: _opt_real(row.away_ft_pct),
        SG_HOME_OREB: _opt_float(row.home_oreb),
        SG_AWAY_OREB: _opt_float(row.away_oreb),
        SG_HOME_DREB: _opt_float(row.home_dreb),
        SG_AWAY_DREB: _opt_float(row.away_dreb),
        SG_HOME_REB: _opt_float(row.home_reb),
        SG_AWAY_REB: _opt_float(row.away_reb),
        SG_HOME_TOV: _opt_float(row.home_tov),
        SG_AWAY_TOV: _opt_float(row.away_tov),
        SG_HOME_AST: _opt_float(row.home_ast),
        SG_AWAY_AST: _opt_float(row.away_ast),
    }
