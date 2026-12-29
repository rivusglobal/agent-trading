"""Pure, deterministic PIT calculation of pre-tipoff NBA schedule fatigue fields.

Every feature for a target game on Eastern date ``target_et_date`` with scheduled tipoff
``tipoff_utc`` is computed strictly from prior completed competitive NBA games
(``REGULAR``, ``CUP_FINAL``, ``PLAY_IN``, ``PLAYOFF``; preseason and All-Star games are
excluded) whose Eastern date is strictly earlier than ``target_et_date`` and whose tipoff
timestamp is strictly earlier than ``observation_ts`` (``tipoff_utc - pre_game_window``,
which is strictly ``< tipoff_utc``).

Exact field definitions and rest-day cap convention:
- ``nba_home_rest_days`` / ``nba_away_rest_days``: calendar days elapsed since the team's
  most recent prior completed competitive NBA game: ``min((target_et_date - prev_et_date).days,
  7.0)``. A back-to-back (played yesterday) is ``1.0``; one day off is ``2.0``. Season openers
  and layoffs of 7 or more calendar days (including the All-Star break) saturate cleanly at
  ``ESPN_NBA_REST_DAYS_CAP`` (``7.0``), so a 7-day lookback before ``target_et_date`` is
  mathematically exact with zero boundary truncation artifacts.
- ``nba_home_is_b2b`` / ``nba_away_is_b2b``: ``1.0`` if the team has a completed competitive
  NBA game on ``target_et_date - 1 day`` (with ``tipoff_utc < observation_ts``), else ``0.0``.
- ``nba_home_games_in_4_nights`` / ``nba_away_games_in_4_nights``: count of completed
  competitive NBA games played by that team on the 4 calendar nights strictly before
  ``target_et_date``, i.e., ``1 <= (target_et_date - prior_et_date).days <= 4`` (in ``[0.0, 4.0]``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone

from rivus.adapters.espn.constant import (
    ESPN_NBA_AWAY_GAMES_IN_4_NIGHTS,
    ESPN_NBA_AWAY_IS_B2B,
    ESPN_NBA_AWAY_REST_DAYS,
    ESPN_NBA_HOME_GAMES_IN_4_NIGHTS,
    ESPN_NBA_HOME_IS_B2B,
    ESPN_NBA_HOME_REST_DAYS,
    ESPN_NBA_REST_DAYS_CAP,
    ESPN_NBA_SCHEDULE_FATIGUE_COUNTED_GAME_TYPES,
    ESPN_NBA_SCHEDULE_FATIGUE_FIELD_NAMES,
    ESPN_NBA_SCHEDULE_FATIGUE_FOUR_NIGHT_WINDOW_DAYS,
    ESPN_NBA_SCHEDULE_FATIGUE_LOOKBACK_DAYS,
)
from rivus.adapters.espn.core_odds_parser import parse_espn_utc_timestamp
from rivus.adapters.espn.errors import EspnNbaScheduleFatigueError
from rivus.adapters.espn.types import NbaFeedGame
from rivus.core.market_data.constant import NBA_TRICODES
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.prediction_markets.data.nba_schedule_constant import (
    NBA_CDN_STATUS_BY_CODE,
    NbaGameStatus,
    NbaGameType,
)

_COUNTED_GAME_TYPE_VALUES: frozenset[str] = frozenset(
    game_type.value for game_type in ESPN_NBA_SCHEDULE_FATIGUE_COUNTED_GAME_TYPES
)
_UTC_ZERO_OFFSET = timezone.utc.utcoffset(None)


@dataclass(frozen=True)
class NbaScheduleGame:
    """One normalized ESPN scoreboard game used for schedule fatigue calculation."""

    espn_event_id: str
    et_date: date
    tipoff_utc: datetime
    home_tricode: str
    away_tricode: str
    status: NbaGameStatus
    game_type: NbaGameType


@dataclass(frozen=True)
class NbaTeamFatigue:
    """Deterministic pre-tipoff fatigue metrics for one NBA team."""

    rest_days: float
    is_b2b: float
    games_in_4_nights: float


@dataclass(frozen=True)
class NbaGameScheduleFatigue:
    """Pre-tipoff schedule fatigue metrics for both sides of one NBA game."""

    espn_event_id: str
    target_et_date: date
    tipoff_utc: datetime
    observation_ts: datetime
    home: NbaTeamFatigue
    away: NbaTeamFatigue


def _require_utc(ts: datetime, label: str) -> datetime:
    if ts.tzinfo is None or ts.utcoffset() != _UTC_ZERO_OFFSET:
        raise EspnNbaScheduleFatigueError(f"{label} must be tz-aware UTC, got {ts!r}")
    return ts


def parse_schedule_game(feed_game: NbaFeedGame) -> NbaScheduleGame:
    """Convert one :class:`NbaFeedGame` from ``nba_scoreboard`` into :class:`NbaScheduleGame`."""
    event_id = str(feed_game["espnEventId"] or feed_game["gameId"])
    if not event_id:
        raise EspnNbaScheduleFatigueError("NBA scoreboard game has empty event id")
    try:
        et_date = date.fromisoformat(feed_game["gameDateEst"])
    except ValueError as exc:
        raise EspnNbaScheduleFatigueError(
            f"ESPN NBA event {event_id}: invalid gameDateEst {feed_game['gameDateEst']!r}"
        ) from exc
    tipoff_utc = parse_espn_utc_timestamp(
        feed_game["tipoffUtc"], f"NBA scoreboard event {event_id} tipoffUtc"
    )
    home = feed_game["homeTeam"]["teamTricode"]
    away = feed_game["awayTeam"]["teamTricode"]
    raw_status = int(feed_game["gameStatus"])
    if raw_status not in NBA_CDN_STATUS_BY_CODE:
        raise EspnNbaScheduleFatigueError(
            f"ESPN NBA event {event_id}: unmapped gameStatus {raw_status!r}"
        )
    try:
        game_type = NbaGameType(feed_game["gameType"])
    except ValueError as exc:
        raise EspnNbaScheduleFatigueError(
            f"ESPN NBA event {event_id}: unmapped gameType {feed_game['gameType']!r}"
        ) from exc
    return NbaScheduleGame(
        espn_event_id=event_id,
        et_date=et_date,
        tipoff_utc=tipoff_utc,
        home_tricode=home,
        away_tricode=away,
        status=NBA_CDN_STATUS_BY_CODE[raw_status],
        game_type=game_type,
    )


def is_counted_nba_game(game: NbaScheduleGame) -> bool:
    return (
        game.game_type.value in _COUNTED_GAME_TYPE_VALUES
        and game.home_tricode in NBA_TRICODES
        and game.away_tricode in NBA_TRICODES
        and game.home_tricode != game.away_tricode
    )


def has_unsettled_prior_game(
    team_tricode: str,
    *,
    target_et_date: date,
    target_tipoff_utc: datetime,
    schedule_games: Sequence[NbaScheduleGame],
) -> bool:
    """True when ``team_tricode`` has an unfinished competitive game in the lookback window.

    Prevents a daily run executed while yesterday's late game is still live from silently
    omitting that game and miscomputing rest days / B2B status.
    """
    tipoff = _require_utc(target_tipoff_utc, "target_tipoff_utc")
    for game in schedule_games:
        if not is_counted_nba_game(game):
            continue
        if team_tricode not in (game.home_tricode, game.away_tricode):
            continue
        delta_days = (target_et_date - game.et_date).days
        if not (1 <= delta_days <= ESPN_NBA_SCHEDULE_FATIGUE_LOOKBACK_DAYS):
            continue
        if game.tipoff_utc < tipoff and game.status is not NbaGameStatus.FINAL:
            return True
    return False


def compute_team_fatigue(
    team_tricode: str,
    *,
    target_et_date: date,
    observation_ts: datetime,
    schedule_games: Sequence[NbaScheduleGame],
) -> NbaTeamFatigue:
    """Compute strict-PIT rest days, B2B flag, and prior-4-nights count for ``team_tricode``."""
    obs_ts = _require_utc(observation_ts, "observation_ts")
    if team_tricode not in NBA_TRICODES:
        raise EspnNbaScheduleFatigueError(f"unknown NBA team tricode {team_tricode!r}")

    prior_by_event: dict[str, NbaScheduleGame] = {}
    for game in schedule_games:
        if not is_counted_nba_game(game):
            continue
        if game.status is not NbaGameStatus.FINAL:
            continue
        if team_tricode not in (game.home_tricode, game.away_tricode):
            continue
        delta_days = (target_et_date - game.et_date).days
        if not (1 <= delta_days <= ESPN_NBA_SCHEDULE_FATIGUE_LOOKBACK_DAYS):
            continue
        if game.tipoff_utc >= obs_ts:
            continue
        prior_by_event[game.espn_event_id] = game

    if not prior_by_event:
        return NbaTeamFatigue(
            rest_days=ESPN_NBA_REST_DAYS_CAP,
            is_b2b=0.0,
            games_in_4_nights=0.0,
        )

    deltas = [(target_et_date - g.et_date).days for g in prior_by_event.values()]
    min_delta = min(deltas)
    rest_days = min(float(min_delta), ESPN_NBA_REST_DAYS_CAP)
    is_b2b = 1.0 if min_delta == 1 else 0.0
    games_in_4_nights = float(
        sum(1 for d in deltas if 1 <= d <= ESPN_NBA_SCHEDULE_FATIGUE_FOUR_NIGHT_WINDOW_DAYS)
    )
    return NbaTeamFatigue(
        rest_days=rest_days,
        is_b2b=is_b2b,
        games_in_4_nights=games_in_4_nights,
    )


def compute_nba_game_schedule_fatigue(
    target_game: NbaScheduleGame,
    *,
    observation_ts: datetime,
    schedule_games: Sequence[NbaScheduleGame],
) -> NbaGameScheduleFatigue:
    """Compute pre-tipoff schedule fatigue for both sides of ``target_game``."""
    tipoff = _require_utc(target_game.tipoff_utc, "target_game.tipoff_utc")
    obs_ts = _require_utc(observation_ts, "observation_ts")
    if obs_ts >= tipoff:
        raise EspnNbaScheduleFatigueError(
            f"observation_ts ({obs_ts.isoformat()}) must be strictly before "
            f"tipoff_utc ({tipoff.isoformat()}) for event {target_game.espn_event_id}"
        )
    if target_game.home_tricode == target_game.away_tricode:
        raise EspnNbaScheduleFatigueError(
            f"target event {target_game.espn_event_id} has identical home and away tricode "
            f"{target_game.home_tricode!r}"
        )

    home_fatigue = compute_team_fatigue(
        target_game.home_tricode,
        target_et_date=target_game.et_date,
        observation_ts=obs_ts,
        schedule_games=schedule_games,
    )
    away_fatigue = compute_team_fatigue(
        target_game.away_tricode,
        target_et_date=target_game.et_date,
        observation_ts=obs_ts,
        schedule_games=schedule_games,
    )
    return NbaGameScheduleFatigue(
        espn_event_id=target_game.espn_event_id,
        target_et_date=target_game.et_date,
        tipoff_utc=tipoff,
        observation_ts=obs_ts,
        home=home_fatigue,
        away=away_fatigue,
    )


def fatigue_field_observations(
    fatigue: NbaGameScheduleFatigue,
) -> dict[str, tuple[FieldObservation, ...]]:
    """Map one :class:`NbaGameScheduleFatigue` to ordered per-field ``FieldObservation`` tuples."""
    ts = fatigue.observation_ts
    values: dict[str, float] = {
        ESPN_NBA_HOME_REST_DAYS: fatigue.home.rest_days,
        ESPN_NBA_AWAY_REST_DAYS: fatigue.away.rest_days,
        ESPN_NBA_HOME_IS_B2B: fatigue.home.is_b2b,
        ESPN_NBA_AWAY_IS_B2B: fatigue.away.is_b2b,
        ESPN_NBA_HOME_GAMES_IN_4_NIGHTS: fatigue.home.games_in_4_nights,
        ESPN_NBA_AWAY_GAMES_IN_4_NIGHTS: fatigue.away.games_in_4_nights,
    }
    return {
        field_name: (FieldObservation(timestamp=ts, value=values[field_name]),)
        for field_name in ESPN_NBA_SCHEDULE_FATIGUE_FIELD_NAMES
    }
