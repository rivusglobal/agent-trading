"""``SOURCE`` manifest and ``FieldDefinition`` builders for nflverse weekly NFL injuries."""

from __future__ import annotations

from rivus.adapters.nflverse.constant import (
    CLIENT_NFLVERSE_INJURIES,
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
    NFLVERSE_INJURIES_CLI_NAME,
    NFLVERSE_INJURIES_DAILY_MAX_WINDOW_DAYS,
    NFLVERSE_INJURIES_FIELD_NAMES,
    NFLVERSE_INJURIES_OWNED_SCOPE,
    NFLVERSE_INJURIES_SEED_LOOKBACK_DAYS,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import (
    NFL_INJURY_CAPTURE_GRACE_MINUTES,
    NFL_INJURY_CAPTURE_HOUR_UTC,
    NFL_INJURY_CAPTURE_MINUTE_UTC,
    NFL_INJURY_CAPTURE_WEEKDAYS_UTC,
    REFRESH_SWEEP_EVERY_RUN_DAYS,
)
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
)
from rivus.core.market_data.fields.ingestion.types import (
    CaptureWindowUtc,
    IngestionFamily,
    RefreshPolicy,
)
from rivus.core.market_data.fields.types import AlignmentPolicy

_FIELD_DESCRIPTIONS: dict[str, str] = {
    NFL_HOME_QB_OUT: (
        "Pre-kickoff (<= kickoff_utc - 2h) home NFL quarterback count listed Out. "
        "EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    NFL_AWAY_QB_OUT: (
        "Pre-kickoff (<= kickoff_utc - 2h) away NFL quarterback count listed Out. "
        "EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    NFL_HOME_QB_QUESTIONABLE: (
        "Pre-kickoff (<= kickoff_utc - 2h) home NFL quarterback count listed Questionable "
        "or Doubtful. EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    NFL_AWAY_QB_QUESTIONABLE: (
        "Pre-kickoff (<= kickoff_utc - 2h) away NFL quarterback count listed Questionable "
        "or Doubtful. EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    NFL_HOME_OL_OUT: (
        "Pre-kickoff (<= kickoff_utc - 2h) home NFL offensive line (C/G/T) count Out. "
        "EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    NFL_AWAY_OL_OUT: (
        "Pre-kickoff (<= kickoff_utc - 2h) away NFL offensive line (C/G/T) count Out. "
        "EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    NFL_HOME_SKILL_OUT: (
        "Pre-kickoff (<= kickoff_utc - 2h) home NFL skill (RB/FB/WR/TE) count Out. "
        "EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    NFL_AWAY_SKILL_OUT: (
        "Pre-kickoff (<= kickoff_utc - 2h) away NFL skill (RB/FB/WR/TE) count Out. "
        "EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    NFL_HOME_DEF_OUT: (
        "Pre-kickoff (<= kickoff_utc - 2h) home NFL defense (DE/DT/LB/CB/S) count Out. "
        "EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    NFL_AWAY_DEF_OUT: (
        "Pre-kickoff (<= kickoff_utc - 2h) away NFL defense (DE/DT/LB/CB/S) count Out. "
        "EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    NFL_HOME_TOTAL_OUT: (
        "Pre-kickoff (<= kickoff_utc - 2h) total home NFL players listed Out. "
        "EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    NFL_AWAY_TOTAL_OUT: (
        "Pre-kickoff (<= kickoff_utc - 2h) total away NFL players listed Out. "
        "EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    NFL_HOME_TOTAL_DOUBTFUL: (
        "Pre-kickoff (<= kickoff_utc - 2h) total home NFL players listed Doubtful. "
        "EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    NFL_AWAY_TOTAL_DOUBTFUL: (
        "Pre-kickoff (<= kickoff_utc - 2h) total away NFL players listed Doubtful. "
        "EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    NFL_HOME_TOTAL_QUESTIONABLE: (
        "Pre-kickoff (<= kickoff_utc - 2h) total home NFL players listed Questionable. "
        "EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    NFL_AWAY_TOTAL_QUESTIONABLE: (
        "Pre-kickoff (<= kickoff_utc - 2h) total away NFL players listed Questionable. "
        "EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
}


def nflverse_injuries_field_definitions() -> tuple[FieldDefinition, ...]:
    """Return the 16 pre-kickoff nflverse NFL injury aggregate :class:`FieldDefinition`s."""
    return tuple(
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_FIELD_DESCRIPTIONS[name],
        )
        for name in NFLVERSE_INJURIES_FIELD_NAMES
    )


SOURCE = IngestionSource(
    client=CLIENT_NFLVERSE_INJURIES,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.SOURCE_OWNED,
    owned_scope=NFLVERSE_INJURIES_OWNED_SCOPE,
    coverage=CatalogCoverage(asset_classes=frozenset(), listed_only=True),
    field_definitions=nflverse_injuries_field_definitions(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=NFLVERSE_INJURIES_SEED_LOOKBACK_DAYS,
    daily_max_window_days=NFLVERSE_INJURIES_DAILY_MAX_WINDOW_DAYS,
    serves_older_rows=False,
    intraday=False,
    dry_run_backfill=True,
    lists_own_instruments=True,
    cli_name=NFLVERSE_INJURIES_CLI_NAME,
    description=(
        "Zero-spend nflverse weekly NFL injury report aggregates (<= kickoff_utc - 2h PIT "
        "cutoff; exact date_modified for 2024, kickoff_utc - 2h or Wed/Fri/Sat 21:30Z capture "
        "for 2025+)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
    capture_windows=(
        CaptureWindowUtc(
            weekdays_utc=frozenset(NFL_INJURY_CAPTURE_WEEKDAYS_UTC),
            hour_utc=NFL_INJURY_CAPTURE_HOUR_UTC,
            minute_utc=NFL_INJURY_CAPTURE_MINUTE_UTC,
            grace_minutes=NFL_INJURY_CAPTURE_GRACE_MINUTES,
        ),
    ),
)
