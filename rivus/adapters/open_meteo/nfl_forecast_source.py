"""``SOURCE`` manifest and ``FieldDefinition`` builders for Open-Meteo NFL weather forecasts."""

from __future__ import annotations

from rivus.adapters.open_meteo.constant import (
    CLIENT_OPEN_METEO_NFL_FORECAST,
    NFL_FORECAST_LEAD_HOURS,
    NFL_FORECAST_PRECIP_PCT,
    NFL_FORECAST_TEMP_F,
    NFL_FORECAST_WIND_GUST_MPH,
    NFL_FORECAST_WIND_MPH,
    OPEN_METEO_NFL_FORECAST_CLI_NAME,
    OPEN_METEO_NFL_FORECAST_DAILY_MAX_WINDOW_DAYS,
    OPEN_METEO_NFL_FORECAST_FIELD_NAMES,
    OPEN_METEO_NFL_FORECAST_OWNED_SCOPE,
    OPEN_METEO_NFL_FORECAST_SEED_LOOKBACK_DAYS,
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
    NFL_FORECAST_TEMP_F: (
        "Pre-kickoff ambient 2m temperature forecast (°F) at floor_hour(kickoff_utc) from "
        "Open-Meteo Previous Runs temperature_2m_previous_day1 (models=best_match, "
        "run_init_utc <= target_hour_utc - 24h). Stamped at target_hour_utc - 12h on "
        "polymarket_sports:nfl-<slug> for all venues (gate roof via nfl_roof_type). "
        "EVENT / FFILL (UNBOUNDED_CARRY); UNAVAILABLE (NaN) on vendor null."
    ),
    NFL_FORECAST_WIND_MPH: (
        "Pre-kickoff ambient 10m wind speed forecast (mph) at floor_hour(kickoff_utc) from "
        "Open-Meteo Previous Runs wind_speed_10m_previous_day1 (models=best_match, "
        "run_init_utc <= target_hour_utc - 24h). Stamped at target_hour_utc - 12h on "
        "polymarket_sports:nfl-<slug> for all venues (gate roof via nfl_roof_type). "
        "EVENT / FFILL (UNBOUNDED_CARRY); UNAVAILABLE (NaN) on vendor null."
    ),
    NFL_FORECAST_WIND_GUST_MPH: (
        "Pre-kickoff ambient 10m wind gust forecast (mph) at floor_hour(kickoff_utc) from "
        "Open-Meteo Previous Runs wind_gusts_10m_previous_day1 (models=best_match, "
        "run_init_utc <= target_hour_utc - 24h). Stamped at target_hour_utc - 12h on "
        "polymarket_sports:nfl-<slug> for all venues (gate roof via nfl_roof_type). "
        "EVENT / FFILL (UNBOUNDED_CARRY); UNAVAILABLE (NaN) on vendor null."
    ),
    NFL_FORECAST_PRECIP_PCT: (
        "Pre-kickoff ambient precipitation probability forecast (% in [0, 100]) at "
        "floor_hour(kickoff_utc) from Open-Meteo Previous Runs "
        "precipitation_probability_previous_day1 (models=best_match, "
        "run_init_utc <= target_hour_utc - 24h). Stamped at target_hour_utc - 12h on "
        "polymarket_sports:nfl-<slug>; CONUS-only in Open-Meteo (UNAVAILABLE / NaN on "
        "international venues, never substituted with 0.0). EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
    NFL_FORECAST_LEAD_HOURS: (
        "Provable minimum forecast lead time in hours ([24.0, 25.0)) between the latest "
        "Open-Meteo Previous Runs skip=24 model initialization (floor_hour(kickoff_utc) - 24h) "
        "and scheduled kickoff_utc. Stamped at target_hour_utc - 12h whenever at least one "
        "weather forecast field is non-null; UNAVAILABLE (NaN) when all 4 weather fields are "
        "null. EVENT / FFILL (UNBOUNDED_CARRY)."
    ),
}


def open_meteo_nfl_forecast_field_definitions() -> tuple[FieldDefinition, ...]:
    """Return the five pre-kickoff Open-Meteo NFL weather forecast :class:`FieldDefinition`s."""
    return tuple(
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_FIELD_DESCRIPTIONS[name],
        )
        for name in OPEN_METEO_NFL_FORECAST_FIELD_NAMES
    )


SOURCE = IngestionSource(
    client=CLIENT_OPEN_METEO_NFL_FORECAST,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.SOURCE_OWNED,
    owned_scope=OPEN_METEO_NFL_FORECAST_OWNED_SCOPE,
    coverage=CatalogCoverage(asset_classes=frozenset(), listed_only=True),
    field_definitions=open_meteo_nfl_forecast_field_definitions(),
    credentials=(),
    shared_client=None,
    seed_lookback_days=OPEN_METEO_NFL_FORECAST_SEED_LOOKBACK_DAYS,
    daily_max_window_days=OPEN_METEO_NFL_FORECAST_DAILY_MAX_WINDOW_DAYS,
    serves_older_rows=False,
    intraday=False,
    dry_run_backfill=True,
    lists_own_instruments=True,
    cli_name=OPEN_METEO_NFL_FORECAST_CLI_NAME,
    description=(
        "Zero-spend Open-Meteo Previous Runs PIT pre-kickoff NFL ambient weather forecasts "
        "(temp_f, wind_mph, wind_gust_mph, precip_pct, lead_hours) from *_previous_day1 "
        "(models=best_match) stamped at floor_hour(kickoff_utc) - 12h on "
        "polymarket_sports:nfl-<slug>. Optional OPEN_METEO_API_KEY env var switches to "
        "customer-previous-runs-api.open-meteo.com."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)
