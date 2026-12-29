"""``SOURCE`` manifest and ``FieldDefinition`` builders for ESPN NBA schedule fatigue."""

from __future__ import annotations

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NBA_SCHEDULE_FATIGUE,
    ESPN_NBA_AWAY_GAMES_IN_4_NIGHTS,
    ESPN_NBA_AWAY_IS_B2B,
    ESPN_NBA_AWAY_REST_DAYS,
    ESPN_NBA_HOME_GAMES_IN_4_NIGHTS,
    ESPN_NBA_HOME_IS_B2B,
    ESPN_NBA_HOME_REST_DAYS,
    ESPN_NBA_SCHEDULE_FATIGUE_CLI_NAME,
    ESPN_NBA_SCHEDULE_FATIGUE_DAILY_MAX_WINDOW_DAYS,
    ESPN_NBA_SCHEDULE_FATIGUE_FIELD_NAMES,
    ESPN_NBA_SCHEDULE_FATIGUE_OWNED_SCOPE,
    ESPN_NBA_SCHEDULE_FATIGUE_SEED_LOOKBACK_DAYS,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import REFRESH_SWEEP_EVERY_RUN_DAYS
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy
from rivus.core.market_data.fields.types import AlignmentPolicy

_FIELD_DESCRIPTIONS: dict[str, str] = {
    ESPN_NBA_HOME_REST_DAYS: (
        "Calendar days elapsed since the home NBA team's most recent completed competitive game "
        "(regular/cup_final/playin/playoff) strictly before tipoff (ET date delta, 1.0 = B2B), "
        "capped at 7.0 (season openers and >=7d layoffs = 7.0). Stamped strictly pre-tipoff at "
        "tipoff_utc - 3h on polymarket_sports:nba-<slug>. EVENT / FFILL (UNBOUNDED_CARRY for "
        "15s BarGrid parity)."
    ),
    ESPN_NBA_AWAY_REST_DAYS: (
        "Calendar days elapsed since the away NBA team's most recent completed competitive game "
        "(regular/cup_final/playin/playoff) strictly before tipoff (ET date delta, 1.0 = B2B), "
        "capped at 7.0 (season openers and >=7d layoffs = 7.0). Stamped strictly pre-tipoff at "
        "tipoff_utc - 3h on polymarket_sports:nba-<slug>. EVENT / FFILL (UNBOUNDED_CARRY for "
        "15s BarGrid parity)."
    ),
    ESPN_NBA_HOME_IS_B2B: (
        "Back-to-back indicator (1.0 if the home NBA team played a completed competitive game on "
        "target_et_date - 1 day strictly before tipoff, else 0.0). Stamped strictly pre-tipoff "
        "at tipoff_utc - 3h on polymarket_sports:nba-<slug>. EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    ESPN_NBA_AWAY_IS_B2B: (
        "Back-to-back indicator (1.0 if the away NBA team played a completed competitive game on "
        "target_et_date - 1 day strictly before tipoff, else 0.0). Stamped strictly pre-tipoff "
        "at tipoff_utc - 3h on polymarket_sports:nba-<slug>. EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    ESPN_NBA_HOME_GAMES_IN_4_NIGHTS: (
        "Count of completed competitive NBA games played by the home team during the 4 calendar "
        "nights strictly before target_et_date (1 <= delta_days <= 4, in [0.0, 4.0]). Stamped "
        "strictly pre-tipoff at tipoff_utc - 3h on polymarket_sports:nba-<slug>. EVENT / FFILL "
        "(UNBOUNDED_CARRY)."
    ),
    ESPN_NBA_AWAY_GAMES_IN_4_NIGHTS: (
        "Count of completed competitive NBA games played by the away team during the 4 calendar "
        "nights strictly before target_et_date (1 <= delta_days <= 4, in [0.0, 4.0]). Stamped "
        "strictly pre-tipoff at tipoff_utc - 3h on polymarket_sports:nba-<slug>. EVENT / FFILL "
        "(UNBOUNDED_CARRY)."
    ),
}


def nba_schedule_fatigue_field_definitions() -> tuple[FieldDefinition, ...]:
    """Return the six pre-tipoff NBA schedule fatigue EVENT :class:`FieldDefinition`s."""
    return tuple(
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_FIELD_DESCRIPTIONS[name],
        )
        for name in ESPN_NBA_SCHEDULE_FATIGUE_FIELD_NAMES
    )


SOURCE = IngestionSource(
    client=CLIENT_ESPN_NBA_SCHEDULE_FATIGUE,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.SOURCE_OWNED,
    owned_scope=ESPN_NBA_SCHEDULE_FATIGUE_OWNED_SCOPE,
    coverage=CatalogCoverage(asset_classes=frozenset(), listed_only=True),
    field_definitions=nba_schedule_fatigue_field_definitions(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=ESPN_NBA_SCHEDULE_FATIGUE_SEED_LOOKBACK_DAYS,
    daily_max_window_days=ESPN_NBA_SCHEDULE_FATIGUE_DAILY_MAX_WINDOW_DAYS,
    serves_older_rows=False,
    intraday=False,
    dry_run_backfill=True,
    lists_own_instruments=True,
    cli_name=ESPN_NBA_SCHEDULE_FATIGUE_CLI_NAME,
    description=(
        "Zero-spend, unauthenticated ESPN NBA scoreboard pre-tipoff schedule fatigue fields "
        "(home/away rest days capped at 7.0, back-to-back indicator, completed games in prior 4 "
        "nights strictly before tipoff date) keyed on polymarket_sports:nba-<slug>."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)
