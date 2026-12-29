"""Pure PIT-safe parser and aggregator for nflverse weekly NFL injury reports.

Point-in-time & zero-leakage contract:
- **2024 schema** (``date_modified`` column populated):
  - Every row with ``date_modified > kickoff_utc - 2h`` is dropped (excludes post-cutoff updates
    and 90-minute game-day inactives).
  - Qualifying rows are replayed chronologically at their exact ``date_modified`` UTC timestamps
    (also clamped ``<= observed_at``), deduplicating each player to their latest known status at
    or before each snapshot timestamp.
- **2025 / 2026+ schema** (``date_modified`` column absent):
  - Rows are deduplicated per player within ``(team, season, game_type, week)`` and aggregated at
    team level.
  - Historical / post-cutoff observations (``observed_at >= kickoff_utc - 2h``) are stamped
    STRICTLY at ``kickoff_utc - 2h`` (never at kickoff or post-game).
  - Live pre-cutoff captures (e.g. Wed/Fri/Sat 21:30Z runs when ``observed_at < kickoff_utc - 2h``)
    are stamped at exact ``observed_at``, preserving exact capture timestamps.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone

from rivus.adapters.espn.constant import (
    ESPN_NFL_SEASON_TYPE_POSTSEASON,
    ESPN_NFL_SEASON_TYPE_REGULAR,
)
from rivus.adapters.nflverse.constant import (
    NFL_AWAY_DEF_OUT,
    NFL_AWAY_OL_OUT,
    NFL_AWAY_QB_OUT,
    NFL_AWAY_QB_QUESTIONABLE,
    NFL_AWAY_SKILL_OUT,
    NFL_AWAY_TOTAL_DOUBTFUL,
    NFL_AWAY_TOTAL_OUT,
    NFL_AWAY_TOTAL_QUESTIONABLE,
    NFL_HOME_DEF_OUT,
    NFL_HOME_OL_OUT,
    NFL_HOME_QB_OUT,
    NFL_HOME_QB_QUESTIONABLE,
    NFL_HOME_SKILL_OUT,
    NFL_HOME_TOTAL_DOUBTFUL,
    NFL_HOME_TOTAL_OUT,
    NFL_HOME_TOTAL_QUESTIONABLE,
    NFLVERSE_DEF_POSITIONS,
    NFLVERSE_INJURIES_CUTOFF_LEAD,
    NFLVERSE_OL_POSITIONS,
    NFLVERSE_QB_POSITIONS,
    NFLVERSE_SKILL_POSITIONS,
)
from rivus.adapters.nflverse.errors import NflverseInjuriesParseError
from rivus.adapters.nflverse.types import (
    NflverseGameType,
    NflverseInjuryRow,
    NflverseInjuryTarget,
    NflverseReportStatus,
    NflverseTeamCounts,
)
from rivus.core.market_data.fields.field.types import FieldObservation

_REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {"season", "game_type", "team", "week", "position", "report_status"}
)

_ESPN_POSTSEASON_GAME_TYPES: dict[int, NflverseGameType] = {
    1: NflverseGameType.WC,
    2: NflverseGameType.DIV,
    3: NflverseGameType.CON,
    4: NflverseGameType.SB,
    5: NflverseGameType.SB,
}


def parse_nflverse_timestamp(raw: str) -> datetime:
    """Parse an nflverse ISO-8601 UTC ``date_modified`` string into aware UTC ``datetime``."""
    cleaned = raw.strip()
    if not cleaned:
        raise NflverseInjuriesParseError("Empty nflverse date_modified value")
    normalized = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise NflverseInjuriesParseError(f"Malformed nflverse timestamp {raw!r}") from exc
    if dt.tzinfo is None:
        raise NflverseInjuriesParseError(f"Naive nflverse timestamp {raw!r}; expected timezone")
    return dt.astimezone(timezone.utc)


def _parse_required_int(raw: object, column: str, row_idx: int) -> int:
    if not isinstance(raw, str) or not raw.strip():
        raise NflverseInjuriesParseError(f"Row {row_idx} missing integer column {column!r}")
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise NflverseInjuriesParseError(
            f"Row {row_idx} invalid integer {column!r}={raw!r}"
        ) from exc


def parse_nflverse_injuries_csv(raw_csv: str) -> tuple[NflverseInjuryRow, ...]:
    """Strictly parse an nflverse ``injuries_<season>.csv`` text payload."""
    if not raw_csv.strip():
        return ()
    reader = csv.DictReader(io.StringIO(raw_csv))
    if reader.fieldnames is None:
        raise NflverseInjuriesParseError("nflverse CSV has no header row")
    headers = {name.strip() for name in reader.fieldnames if name is not None}
    missing = sorted(_REQUIRED_COLUMNS - headers)
    if missing:
        raise NflverseInjuriesParseError(f"nflverse CSV missing required columns: {missing}")

    rows: list[NflverseInjuryRow] = []
    has_date_modified_col = "date_modified" in headers
    for idx, raw_row in enumerate(reader, start=2):
        season = _parse_required_int(raw_row.get("season"), "season", idx)
        week = _parse_required_int(raw_row.get("week"), "week", idx)
        game_type = str(raw_row.get("game_type") or "").strip().upper()
        team = str(raw_row.get("team") or "").strip().upper()
        if not game_type or not team:
            raise NflverseInjuriesParseError(f"Row {idx} missing game_type or team")

        gsis_id = str(raw_row.get("gsis_id") or "").strip()
        full_name = str(raw_row.get("full_name") or "").strip()
        position = str(raw_row.get("position") or "").strip().upper()
        report_status = NflverseReportStatus.from_raw(str(raw_row.get("report_status") or ""))
        practice_status = str(raw_row.get("practice_status") or "").strip()
        player_key = gsis_id or f"{team}:{full_name}:{position}" or f"row:{idx}"

        date_modified: datetime | None = None
        if has_date_modified_col:
            raw_dm = str(raw_row.get("date_modified") or "").strip()
            if raw_dm:
                date_modified = parse_nflverse_timestamp(raw_dm)

        rows.append(
            NflverseInjuryRow(
                season=season,
                game_type=NflverseGameType.from_raw(game_type),
                team=team,
                week=week,
                player_key=player_key,
                position=position,
                report_status=report_status,
                practice_status=practice_status,
                date_modified=date_modified,
            )
        )
    return tuple(rows)


def _matches_target_week(
    row: NflverseInjuryRow,
    *,
    season_year: int,
    season_type: int,
    week: int,
) -> bool:
    if row.season != season_year:
        return False
    if season_type == ESPN_NFL_SEASON_TYPE_REGULAR:
        return row.game_type is NflverseGameType.REG and row.week == week
    if season_type == ESPN_NFL_SEASON_TYPE_POSTSEASON:
        expected_post = _ESPN_POSTSEASON_GAME_TYPES.get(week)
        return expected_post is not None and row.game_type is expected_post
    return False


def aggregate_team_injury_counts(player_rows: Sequence[NflverseInjuryRow]) -> NflverseTeamCounts:
    """Aggregate deduplicated latest rows for one team into exact numeric counts."""
    qb_out = qb_quest = ol_out = skill_out = def_out = 0
    total_out = total_doubtful = total_questionable = 0

    for row in player_rows:
        pos = row.position
        if row.report_status is NflverseReportStatus.OUT:
            total_out += 1
            if pos in NFLVERSE_QB_POSITIONS:
                qb_out += 1
            elif pos in NFLVERSE_OL_POSITIONS:
                ol_out += 1
            elif pos in NFLVERSE_SKILL_POSITIONS:
                skill_out += 1
            elif pos in NFLVERSE_DEF_POSITIONS:
                def_out += 1
        elif row.report_status is NflverseReportStatus.DOUBTFUL:
            total_doubtful += 1
            if pos in NFLVERSE_QB_POSITIONS:
                qb_quest += 1
        elif row.report_status is NflverseReportStatus.QUESTIONABLE:
            total_questionable += 1
            if pos in NFLVERSE_QB_POSITIONS:
                qb_quest += 1

    return NflverseTeamCounts(
        qb_out=qb_out,
        qb_questionable=qb_quest,
        ol_out=ol_out,
        skill_out=skill_out,
        def_out=def_out,
        total_out=total_out,
        total_doubtful=total_doubtful,
        total_questionable=total_questionable,
    )


def _snapshot_dict(
    ts: datetime,
    home: NflverseTeamCounts,
    away: NflverseTeamCounts,
) -> dict[str, FieldObservation]:
    return {
        NFL_HOME_QB_OUT: FieldObservation(ts, float(home.qb_out)),
        NFL_AWAY_QB_OUT: FieldObservation(ts, float(away.qb_out)),
        NFL_HOME_QB_QUESTIONABLE: FieldObservation(ts, float(home.qb_questionable)),
        NFL_AWAY_QB_QUESTIONABLE: FieldObservation(ts, float(away.qb_questionable)),
        NFL_HOME_OL_OUT: FieldObservation(ts, float(home.ol_out)),
        NFL_AWAY_OL_OUT: FieldObservation(ts, float(away.ol_out)),
        NFL_HOME_SKILL_OUT: FieldObservation(ts, float(home.skill_out)),
        NFL_AWAY_SKILL_OUT: FieldObservation(ts, float(away.skill_out)),
        NFL_HOME_DEF_OUT: FieldObservation(ts, float(home.def_out)),
        NFL_AWAY_DEF_OUT: FieldObservation(ts, float(away.def_out)),
        NFL_HOME_TOTAL_OUT: FieldObservation(ts, float(home.total_out)),
        NFL_AWAY_TOTAL_OUT: FieldObservation(ts, float(away.total_out)),
        NFL_HOME_TOTAL_DOUBTFUL: FieldObservation(ts, float(home.total_doubtful)),
        NFL_AWAY_TOTAL_DOUBTFUL: FieldObservation(ts, float(away.total_doubtful)),
        NFL_HOME_TOTAL_QUESTIONABLE: FieldObservation(ts, float(home.total_questionable)),
        NFL_AWAY_TOTAL_QUESTIONABLE: FieldObservation(ts, float(away.total_questionable)),
    }


def _empty_series_map() -> dict[str, list[FieldObservation]]:
    return {
        name: []
        for name in (
            NFL_HOME_QB_OUT,
            NFL_AWAY_QB_OUT,
            NFL_HOME_QB_QUESTIONABLE,
            NFL_AWAY_QB_QUESTIONABLE,
            NFL_HOME_OL_OUT,
            NFL_AWAY_OL_OUT,
            NFL_HOME_SKILL_OUT,
            NFL_AWAY_SKILL_OUT,
            NFL_HOME_DEF_OUT,
            NFL_AWAY_DEF_OUT,
            NFL_HOME_TOTAL_OUT,
            NFL_AWAY_TOTAL_OUT,
            NFL_HOME_TOTAL_DOUBTFUL,
            NFL_AWAY_TOTAL_DOUBTFUL,
            NFL_HOME_TOTAL_QUESTIONABLE,
            NFL_AWAY_TOTAL_QUESTIONABLE,
        )
    }


def _timeline_with_date_modified(
    qualifying: list[NflverseInjuryRow],
    *,
    home_code: str,
    away_code: str,
    cutoff_ts: datetime,
) -> dict[str, tuple[FieldObservation, ...]]:
    qualifying.sort(key=lambda row: row.date_modified or cutoff_ts)
    home_players: dict[str, NflverseInjuryRow] = {}
    away_players: dict[str, NflverseInjuryRow] = {}
    series_map = _empty_series_map()

    idx = 0
    while idx < len(qualifying):
        ts = qualifying[idx].date_modified
        if ts is None:
            idx += 1
            continue
        while idx < len(qualifying) and qualifying[idx].date_modified == ts:
            row = qualifying[idx]
            if row.team == home_code:
                home_players[row.player_key] = row
            else:
                away_players[row.player_key] = row
            idx += 1
        snap = _snapshot_dict(
            ts,
            aggregate_team_injury_counts(list(home_players.values())),
            aggregate_team_injury_counts(list(away_players.values())),
        )
        for field_name, obs in snap.items():
            series_map[field_name].append(obs)
    return {k: tuple(v) for k, v in series_map.items()}


def _single_snapshot_no_date_modified(
    game_rows: list[NflverseInjuryRow],
    *,
    home_code: str,
    away_code: str,
    stamp_ts: datetime,
) -> dict[str, tuple[FieldObservation, ...]]:
    home_players: dict[str, NflverseInjuryRow] = {}
    away_players: dict[str, NflverseInjuryRow] = {}
    for row in game_rows:
        if row.team == home_code:
            home_players[row.player_key] = row
        else:
            away_players[row.player_key] = row
    snap = _snapshot_dict(
        stamp_ts,
        aggregate_team_injury_counts(list(home_players.values())),
        aggregate_team_injury_counts(list(away_players.values())),
    )
    return {field_name: (obs,) for field_name, obs in snap.items()}


def compute_nflverse_injury_observations(
    target: NflverseInjuryTarget,
    season_rows: Sequence[NflverseInjuryRow],
    *,
    observed_at: datetime,
    cutoff_lead: timedelta = NFLVERSE_INJURIES_CUTOFF_LEAD,
) -> dict[str, tuple[FieldObservation, ...]]:
    """Compute PIT-safe ``FieldObservation`` series for one NFL game target.

    Returns an empty observation tuple per field when ``target`` lacks season/week metadata,
    when no rows exist yet for the target week (e.g. unpublished upcoming week), or when every
    2024 row carried ``date_modified > min(cutoff_ts, observed_at)``.
    """
    if observed_at.tzinfo is None:
        raise NflverseInjuriesParseError("observed_at must be timezone-aware UTC")
    obs_utc = observed_at.astimezone(timezone.utc)
    if target.season_year is None or target.season_type is None or target.week is None:
        return {k: () for k in _empty_series_map()}

    cutoff_ts = target.kickoff_utc - cutoff_lead
    effective_ceiling = min(cutoff_ts, obs_utc)

    week_rows = [
        row
        for row in season_rows
        if _matches_target_week(
            row,
            season_year=target.season_year,
            season_type=target.season_type,
            week=target.week,
        )
    ]
    if not week_rows:
        return {k: () for k in _empty_series_map()}

    home_code = target.home_team.upper()
    away_code = target.away_team.upper()
    game_rows = [row for row in week_rows if row.team in (home_code, away_code)]
    if any(row.date_modified is not None for row in week_rows):
        # 2024 schema: drop rows > kickoff_utc - 2h and stamp exact date_modified.
        qualifying = [
            row
            for row in game_rows
            if row.date_modified is not None and row.date_modified <= effective_ceiling
        ]
        if not qualifying:
            return {k: () for k in _empty_series_map()}
        return _timeline_with_date_modified(
            qualifying,
            home_code=home_code,
            away_code=away_code,
            cutoff_ts=cutoff_ts,
        )

    # 2025/2026+ schema (no date_modified): live pre-cutoff -> observed_at; else kickoff - 2h.
    stamp_ts = obs_utc if obs_utc < cutoff_ts else cutoff_ts
    return _single_snapshot_no_date_modified(
        game_rows,
        home_code=home_code,
        away_code=away_code,
        stamp_ts=stamp_ts,
    )
