"""Constants for Open-Meteo Previous Runs PIT pre-kickoff NFL forecast weather ingestion."""

from __future__ import annotations

from datetime import timedelta
from typing import Final

CLIENT_OPEN_METEO_NFL_FORECAST: Final[str] = "open_meteo_nfl_forecast"
OPEN_METEO_NFL_FORECAST_CLI_NAME: Final[str] = "open-meteo-nfl-forecast"
OPEN_METEO_NFL_FORECAST_OWNED_SCOPE: Final[tuple[str, ...]] = ("nfl",)

OPEN_METEO_NFL_FORECAST_SEED_LOOKBACK_DAYS: Final[int] = 14
OPEN_METEO_NFL_FORECAST_DAILY_MAX_WINDOW_DAYS: Final[int] = 14

OPEN_METEO_PREVIOUS_RUNS_URL: Final[str] = "https://previous-runs-api.open-meteo.com/v1/forecast"
OPEN_METEO_CUSTOMER_PREVIOUS_RUNS_URL: Final[str] = (
    "https://customer-previous-runs-api.open-meteo.com/v1/forecast"
)
OPEN_METEO_ALLOWED_HOSTS: Final[frozenset[str]] = frozenset(
    {
        "previous-runs-api.open-meteo.com",
        "customer-previous-runs-api.open-meteo.com",
    }
)
OPEN_METEO_API_KEY_ENV: Final[str] = "OPEN_METEO_API_KEY"

OPEN_METEO_MODEL: Final[str] = "best_match"
OPEN_METEO_TEMPERATURE_UNIT: Final[str] = "fahrenheit"
OPEN_METEO_WIND_SPEED_UNIT: Final[str] = "mph"
OPEN_METEO_TIMEZONE: Final[str] = "UTC"

OPEN_METEO_BATCH_MAX_VENUES: Final[int] = 8
OPEN_METEO_BATCH_MAX_WINDOW_DAYS: Final[int] = 14
OPEN_METEO_TIMEOUT_SECONDS: Final[float] = 30.0
OPEN_METEO_MAX_BODY_BYTES: Final[int] = 16 * 1024 * 1024
OPEN_METEO_CHUNK_BYTES: Final[int] = 64 * 1024

OPEN_METEO_MAX_RETRY_ATTEMPTS: Final[int] = 4
OPEN_METEO_TRANSIENT_BACKOFF_SECONDS: Final[tuple[float, ...]] = (1.0, 2.0, 4.0)
OPEN_METEO_RATE_LIMIT_BACKOFF_SECONDS: Final[tuple[float, ...]] = (2.0, 5.0, 10.0)
OPEN_METEO_RETRY_AFTER_CAP_SECONDS: Final[float] = 60.0

# Open-Meteo Previous Runs skip=24 guarantees run_init_utc <= target_hour_utc - 24h for
# *_previous_day1 hourly values. Gating ingestion at target_hour_utc - 12h ensures NWP
# dissemination is complete, values are permanently frozen (identical live vs backfill),
# and obs_ts <= kickoff_utc - 12h << kickoff_utc - 2h.
OPEN_METEO_PREVIOUS_DAY1_SKIP_HOURS: Final[int] = 24
OPEN_METEO_FREEZE_MARGIN: Final[timedelta] = timedelta(hours=12)
OPEN_METEO_MIN_PIT_LEAD: Final[timedelta] = timedelta(hours=2)

# Strictly *_previous_day1 variables only; un-suffixed day-0 variables are never requested.
OPEN_METEO_VAR_TEMP_PREV_DAY1: Final[str] = "temperature_2m_previous_day1"
OPEN_METEO_VAR_WIND_PREV_DAY1: Final[str] = "wind_speed_10m_previous_day1"
OPEN_METEO_VAR_WIND_GUST_PREV_DAY1: Final[str] = "wind_gusts_10m_previous_day1"
OPEN_METEO_VAR_PRECIP_PROB_PREV_DAY1: Final[str] = "precipitation_probability_previous_day1"

OPEN_METEO_HOURLY_VARIABLES: Final[tuple[str, ...]] = (
    OPEN_METEO_VAR_TEMP_PREV_DAY1,
    OPEN_METEO_VAR_WIND_PREV_DAY1,
    OPEN_METEO_VAR_WIND_GUST_PREV_DAY1,
    OPEN_METEO_VAR_PRECIP_PROB_PREV_DAY1,
)

OPEN_METEO_EXPECTED_HOURLY_UNITS: Final[dict[str, str]] = {
    OPEN_METEO_VAR_TEMP_PREV_DAY1: "°F",
    OPEN_METEO_VAR_WIND_PREV_DAY1: "mp/h",
    OPEN_METEO_VAR_WIND_GUST_PREV_DAY1: "mp/h",
    OPEN_METEO_VAR_PRECIP_PROB_PREV_DAY1: "%",
}

# Five EVENT / FFILL (UNBOUNDED_CARRY) FieldStore fields.
NFL_FORECAST_TEMP_F: Final[str] = "nfl_forecast_temp_f"
NFL_FORECAST_WIND_MPH: Final[str] = "nfl_forecast_wind_mph"
NFL_FORECAST_WIND_GUST_MPH: Final[str] = "nfl_forecast_wind_gust_mph"
NFL_FORECAST_PRECIP_PCT: Final[str] = "nfl_forecast_precip_pct"
NFL_FORECAST_LEAD_HOURS: Final[str] = "nfl_forecast_lead_hours"

OPEN_METEO_NFL_FORECAST_FIELD_NAMES: Final[tuple[str, ...]] = (
    NFL_FORECAST_TEMP_F,
    NFL_FORECAST_WIND_MPH,
    NFL_FORECAST_WIND_GUST_MPH,
    NFL_FORECAST_PRECIP_PCT,
    NFL_FORECAST_LEAD_HOURS,
)
