"""Pure PIT computation of pre-kickoff ESPN NFL schedule fatigue and static venue features.

Every rest/fatigue feature for a target NFL game at scheduled kickoff ``kickoff_utc`` is derived
strictly from prior completed competitive NFL games (regular season ``season_type=2`` and
postseason ``season_type=3``; preseason games excluded) with ``prior.et_date < target.et_date``
and ``prior.kickoff_utc < observation_ts`` (``kickoff_utc - 3h``).

Static venue fields (``nfl_roof_type``, ``nfl_surface``) come strictly from
``nfl_venue_table.lookup_nfl_venue(target.venue_id)``:
- NEVER post-game retractable open/closed state
- NEVER observed weather (temperature, wind, precipitation)
- NEVER referee crew or ``summary.injuries[]``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from rivus.adapters.espn.constant import (
    ESPN_NFL_AWAY_IS_POST_BYE,
    ESPN_NFL_AWAY_IS_SHORT_WEEK,
    ESPN_NFL_AWAY_REST_DAYS,
    ESPN_NFL_BYE_MIN_REST_DAYS,
    ESPN_NFL_HOME_IS_POST_BYE,
    ESPN_NFL_HOME_IS_SHORT_WEEK,
    ESPN_NFL_HOME_REST_DAYS,
    ESPN_NFL_IS_NEUTRAL_SITE,
    ESPN_NFL_REST_DAYS_CAP,
    ESPN_NFL_ROOF_TYPE,
    ESPN_NFL_SCHEDULE_FATIGUE_COUNTED_SEASON_TYPES,
    ESPN_NFL_SCHEDULE_FATIGUE_LOOKBACK_DAYS,
    ESPN_NFL_SEASON_TYPE_REGULAR,
    ESPN_NFL_SHORT_WEEK_MAX_REST_DAYS,
    ESPN_NFL_SURFACE,
)
from rivus.adapters.espn.errors import EspnNflScheduleFatigueError
from rivus.adapters.espn.nfl_scoreboard import NflScheduleGame
from rivus.adapters.espn.nfl_venue_table import NflVenueMetadata, lookup_nfl_venue
from rivus.core.market_data.fields.field.types import FieldObservation


@dataclass(frozen=True)
class NflTeamFatigue:
    """PIT-safe schedule rest and short-week / post-bye flags for one NFL team."""

    rest_days: float
    is_short_week: float
    is_post_bye: float


@dataclass(frozen=True)
class NflGameScheduleFatigue:
    """All nine pre-kickoff schedule fatigue and static venue values for one NFL game."""

    observation_ts: datetime
    home: NflTeamFatigue
    away: NflTeamFatigue
    is_neutral_site: float
    roof_type: float
    surface: float


def _is_competitive_game(game: NflScheduleGame) -> bool:
    return (
        game.season_type is None
        or game.season_type in ESPN_NFL_SCHEDULE_FATIGUE_COUNTED_SEASON_TYPES
    )


def _involves_team(game: NflScheduleGame, team_code: str) -> bool:
    return game.home_team_code == team_code or game.away_team_code == team_code


def _is_prior_candidate(
    game: NflScheduleGame,
    *,
    team_code: str,
    target_et_date: date,
    cutoff_utc: datetime,
    lookback_start: date,
) -> bool:
    if not _is_competitive_game(game):
        return False
    if not _involves_team(game, team_code):
        return False
    if game.et_date < lookback_start or game.et_date >= target_et_date:
        return False
    return game.kickoff_utc < cutoff_utc


def has_unsettled_prior_nfl_game(
    team_code: str,
    *,
    target_et_date: date,
    target_kickoff_utc: datetime,
    schedule_games: Iterable[NflScheduleGame],
) -> bool:
    """True if an earlier lookback game before ``target_kickoff_utc`` is incomplete."""
    lookback_start = target_et_date - timedelta(days=ESPN_NFL_SCHEDULE_FATIGUE_LOOKBACK_DAYS)
    for game in schedule_games:
        if (
            _is_prior_candidate(
                game,
                team_code=team_code,
                target_et_date=target_et_date,
                cutoff_utc=target_kickoff_utc,
                lookback_start=lookback_start,
            )
            and not game.completed
        ):
            return True
    return False


def _is_post_bye_gap(prior: NflScheduleGame, target: NflScheduleGame, delta_days: int) -> bool:
    if delta_days >= ESPN_NFL_BYE_MIN_REST_DAYS:
        return True
    return (
        prior.season_year is not None
        and target.season_year == prior.season_year
        and prior.season_type == ESPN_NFL_SEASON_TYPE_REGULAR
        and target.season_type == ESPN_NFL_SEASON_TYPE_REGULAR
        and prior.week is not None
        and target.week is not None
        and target.week - prior.week >= 2
    )


def compute_nfl_team_fatigue(
    team_code: str,
    *,
    target_game: NflScheduleGame,
    observation_ts: datetime,
    schedule_games: Iterable[NflScheduleGame],
) -> NflTeamFatigue:
    """Compute PIT-safe rest days, short week, and post-bye flags for ``team_code``."""
    obs_ts = observation_ts
    if obs_ts.tzinfo is None:
        raise EspnNflScheduleFatigueError("observation_ts must be timezone-aware")
    if obs_ts > target_game.kickoff_utc:
        raise EspnNflScheduleFatigueError(
            f"observation_ts {obs_ts.isoformat()} exceeds kickoff_utc "
            f"{target_game.kickoff_utc.isoformat()}"
        )

    lookback_start = target_game.et_date - timedelta(days=ESPN_NFL_SCHEDULE_FATIGUE_LOOKBACK_DAYS)
    prior_by_event: dict[str, NflScheduleGame] = {}
    for game in schedule_games:
        if not game.completed:
            continue
        if not _is_prior_candidate(
            game,
            team_code=team_code,
            target_et_date=target_game.et_date,
            cutoff_utc=obs_ts,
            lookback_start=lookback_start,
        ):
            continue
        prior_by_event[game.espn_event_id] = game

    if not prior_by_event:
        return NflTeamFatigue(
            rest_days=ESPN_NFL_REST_DAYS_CAP,
            is_short_week=0.0,
            is_post_bye=0.0,
        )

    most_recent = max(prior_by_event.values(), key=lambda g: (g.et_date, g.kickoff_utc))
    delta_days = (target_game.et_date - most_recent.et_date).days
    rest_days = min(float(delta_days), ESPN_NFL_REST_DAYS_CAP)
    is_short_week = 1.0 if delta_days <= ESPN_NFL_SHORT_WEEK_MAX_REST_DAYS else 0.0
    is_post_bye = 1.0 if _is_post_bye_gap(most_recent, target_game, delta_days) else 0.0
    return NflTeamFatigue(
        rest_days=rest_days,
        is_short_week=is_short_week,
        is_post_bye=is_post_bye,
    )


def compute_nfl_game_schedule_fatigue(
    target_game: NflScheduleGame,
    *,
    observation_ts: datetime,
    schedule_games: Iterable[NflScheduleGame],
    venue_metadata: NflVenueMetadata | None = None,
) -> NflGameScheduleFatigue:
    """Compute all 9 pre-kickoff schedule fatigue + static venue values for ``target_game``."""
    games = tuple(schedule_games)
    home_fatigue = compute_nfl_team_fatigue(
        target_game.home_team_code,
        target_game=target_game,
        observation_ts=observation_ts,
        schedule_games=games,
    )
    away_fatigue = compute_nfl_team_fatigue(
        target_game.away_team_code,
        target_game=target_game,
        observation_ts=observation_ts,
        schedule_games=games,
    )
    venue = venue_metadata if venue_metadata is not None else lookup_nfl_venue(target_game.venue_id)
    return NflGameScheduleFatigue(
        observation_ts=observation_ts,
        home=home_fatigue,
        away=away_fatigue,
        is_neutral_site=1.0 if target_game.neutral_site else 0.0,
        roof_type=float(venue.roof_type.value),
        surface=float(venue.surface.value),
    )


def nfl_fatigue_field_observations(
    fatigue: NflGameScheduleFatigue,
) -> dict[str, tuple[FieldObservation, ...]]:
    """Expand ``NflGameScheduleFatigue`` into single-point ``FieldObservation`` series per field."""
    ts = fatigue.observation_ts
    return {
        ESPN_NFL_HOME_REST_DAYS: (FieldObservation(timestamp=ts, value=fatigue.home.rest_days),),
        ESPN_NFL_AWAY_REST_DAYS: (FieldObservation(timestamp=ts, value=fatigue.away.rest_days),),
        ESPN_NFL_HOME_IS_SHORT_WEEK: (
            FieldObservation(timestamp=ts, value=fatigue.home.is_short_week),
        ),
        ESPN_NFL_AWAY_IS_SHORT_WEEK: (
            FieldObservation(timestamp=ts, value=fatigue.away.is_short_week),
        ),
        ESPN_NFL_HOME_IS_POST_BYE: (
            FieldObservation(timestamp=ts, value=fatigue.home.is_post_bye),
        ),
        ESPN_NFL_AWAY_IS_POST_BYE: (
            FieldObservation(timestamp=ts, value=fatigue.away.is_post_bye),
        ),
        ESPN_NFL_IS_NEUTRAL_SITE: (FieldObservation(timestamp=ts, value=fatigue.is_neutral_site),),
        ESPN_NFL_ROOF_TYPE: (FieldObservation(timestamp=ts, value=fatigue.roof_type),),
        ESPN_NFL_SURFACE: (FieldObservation(timestamp=ts, value=fatigue.surface),),
    }
