"""Pure parser and PIT observation builder for Open-Meteo Previous Runs NFL forecasts."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from rivus.adapters.open_meteo.constant import (
    NFL_FORECAST_LEAD_HOURS,
    NFL_FORECAST_PRECIP_PCT,
    NFL_FORECAST_TEMP_F,
    NFL_FORECAST_WIND_GUST_MPH,
    NFL_FORECAST_WIND_MPH,
    OPEN_METEO_EXPECTED_HOURLY_UNITS,
    OPEN_METEO_FREEZE_MARGIN,
    OPEN_METEO_HOURLY_VARIABLES,
    OPEN_METEO_MIN_PIT_LEAD,
    OPEN_METEO_PREVIOUS_DAY1_SKIP_HOURS,
    OPEN_METEO_VAR_PRECIP_PROB_PREV_DAY1,
    OPEN_METEO_VAR_TEMP_PREV_DAY1,
    OPEN_METEO_VAR_WIND_GUST_PREV_DAY1,
    OPEN_METEO_VAR_WIND_PREV_DAY1,
)
from rivus.adapters.open_meteo.errors import OpenMeteoParseError
from rivus.adapters.open_meteo.nfl_forecast_fetch import OpenMeteoLocation
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.fields.field.types import FieldObservation


@dataclass(frozen=True)
class OpenMeteoHourlyWeatherPoint:
    """One UTC hour of ``*_previous_day1`` forecast values; ``None`` means genuine vendor null."""

    temp_f: float | None
    wind_mph: float | None
    wind_gust_mph: float | None
    precip_pct: float | None


@dataclass(frozen=True)
class OpenMeteoHourlyForecastSeries:
    """Parsed hourly ``*_previous_day1`` forecast map for one NFL stadium venue."""

    venue_id: str
    latitude: float
    longitude: float
    by_hour_utc: Mapping[datetime, OpenMeteoHourlyWeatherPoint]


def floor_utc_hour(kickoff_utc: datetime) -> datetime:
    """Return ``kickoff_utc`` converted to UTC and floored to the hour."""
    if kickoff_utc.tzinfo is None:
        raise OpenMeteoParseError("kickoff_utc must be timezone-aware")
    utc_dt = kickoff_utc.astimezone(timezone.utc)
    return utc_dt.replace(minute=0, second=0, microsecond=0)


def compute_forecast_observation_ts(kickoff_utc: datetime) -> datetime:
    """Return the PIT observation timestamp ``floor_utc_hour(kickoff_utc) - 12h``."""
    target_hour = floor_utc_hour(kickoff_utc)
    utc_kickoff = kickoff_utc.astimezone(timezone.utc)
    obs_ts = target_hour - OPEN_METEO_FREEZE_MARGIN
    latest_allowed = utc_kickoff - OPEN_METEO_MIN_PIT_LEAD
    if obs_ts > latest_allowed:
        raise OpenMeteoParseError(
            f"PIT violation: obs_ts {obs_ts.isoformat()} exceeds "
            f"kickoff_utc - 2h ({latest_allowed.isoformat()})"
        )
    return obs_ts


def compute_forecast_lead_hours(kickoff_utc: datetime) -> float:
    """Return exact provable minimum lead time in hours ``[24.0, 25.0)`` for ``_previous_day1``."""
    target_hour = floor_utc_hour(kickoff_utc)
    utc_kickoff = kickoff_utc.astimezone(timezone.utc)
    latest_run_init = target_hour - timedelta(hours=OPEN_METEO_PREVIOUS_DAY1_SKIP_HOURS)
    return (utc_kickoff - latest_run_init).total_seconds() / 3600.0


def _parse_utc_hour_iso(raw: JsonValue, *, venue_id: str) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise OpenMeteoParseError(
            f"Open-Meteo hourly.time entry for venue {venue_id!r} must be a non-empty ISO string"
        )
    text = raw.strip()
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise OpenMeteoParseError(
            f"Open-Meteo hourly.time entry {raw!r} for venue {venue_id!r} is not valid ISO-8601"
        ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        offset = dt.utcoffset()
        if offset is None or offset != timedelta(0):
            raise OpenMeteoParseError(
                f"Open-Meteo hourly.time entry {raw!r} for venue {venue_id!r} is not UTC"
            )
        dt = dt.astimezone(timezone.utc)
    if dt.minute != 0 or dt.second != 0 or dt.microsecond != 0:
        raise OpenMeteoParseError(
            f"Open-Meteo hourly.time entry {raw!r} for venue {venue_id!r} is not hour-aligned"
        )
    return dt


def _parse_optional_finite_float(
    raw: JsonValue,
    *,
    venue_id: str,
    variable: str,
    timestamp_iso: str,
) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise OpenMeteoParseError(
            f"Open-Meteo {variable} at {timestamp_iso} for venue {venue_id!r} "
            f"must be numeric or null, got {raw!r}"
        )
    value = float(raw)
    if not math.isfinite(value):
        raise OpenMeteoParseError(
            f"Open-Meteo {variable} at {timestamp_iso} for venue {venue_id!r} "
            f"is non-finite: {raw!r}"
        )
    return value


def _validate_hourly_units(item: Mapping[str, JsonValue], *, venue_id: str) -> None:
    raw_units = item.get("hourly_units")
    if not isinstance(raw_units, Mapping):
        raise OpenMeteoParseError(
            f"Open-Meteo response for venue {venue_id!r} is missing 'hourly_units' object"
        )
    for var_name, expected_unit in OPEN_METEO_EXPECTED_HOURLY_UNITS.items():
        actual_unit = raw_units.get(var_name)
        if actual_unit != expected_unit:
            raise OpenMeteoParseError(
                f"Open-Meteo unit mismatch for {var_name!r} at venue {venue_id!r}: "
                f"expected {expected_unit!r}, got {actual_unit!r}"
            )


def _parse_single_location_item(
    item: JsonValue,
    location: OpenMeteoLocation,
) -> OpenMeteoHourlyForecastSeries:
    venue_id = location.venue_id
    if not isinstance(item, Mapping):
        raise OpenMeteoParseError(
            f"Open-Meteo response element for venue {venue_id!r} must be a JSON object"
        )
    if item.get("error") is True:
        reason = item.get("reason")
        raise OpenMeteoParseError(
            f"Open-Meteo returned error payload for venue {venue_id!r}: {reason!r}"
        )

    _validate_hourly_units(item, venue_id=venue_id)

    hourly = item.get("hourly")
    if not isinstance(hourly, Mapping):
        raise OpenMeteoParseError(
            f"Open-Meteo response for venue {venue_id!r} is missing 'hourly' object"
        )
    raw_times = hourly.get("time")
    if not isinstance(raw_times, list) or not raw_times:
        raise OpenMeteoParseError(
            f"Open-Meteo response for venue {venue_id!r} is missing non-empty 'hourly.time' list"
        )

    n_rows = len(raw_times)
    arrays: dict[str, list[JsonValue]] = {}
    for var_name in OPEN_METEO_HOURLY_VARIABLES:
        raw_series = hourly.get(var_name)
        if not isinstance(raw_series, list):
            raise OpenMeteoParseError(
                f"Open-Meteo response for venue {venue_id!r} is missing 'hourly.{var_name}' list"
            )
        if len(raw_series) != n_rows:
            raise OpenMeteoParseError(
                f"Open-Meteo 'hourly.{var_name}' length {len(raw_series)} does not match "
                f"'hourly.time' length {n_rows} for venue {venue_id!r}"
            )
        arrays[var_name] = raw_series

    by_hour: dict[datetime, OpenMeteoHourlyWeatherPoint] = {}
    temp_arr = arrays[OPEN_METEO_VAR_TEMP_PREV_DAY1]
    wind_arr = arrays[OPEN_METEO_VAR_WIND_PREV_DAY1]
    gust_arr = arrays[OPEN_METEO_VAR_WIND_GUST_PREV_DAY1]
    precip_arr = arrays[OPEN_METEO_VAR_PRECIP_PROB_PREV_DAY1]

    for idx, raw_ts in enumerate(raw_times):
        hour_utc = _parse_utc_hour_iso(raw_ts, venue_id=venue_id)
        if hour_utc in by_hour:
            raise OpenMeteoParseError(
                f"Duplicate Open-Meteo hourly timestamp {hour_utc.isoformat()} "
                f"for venue {venue_id!r}"
            )
        ts_label = hour_utc.isoformat()
        by_hour[hour_utc] = OpenMeteoHourlyWeatherPoint(
            temp_f=_parse_optional_finite_float(
                temp_arr[idx],
                venue_id=venue_id,
                variable=OPEN_METEO_VAR_TEMP_PREV_DAY1,
                timestamp_iso=ts_label,
            ),
            wind_mph=_parse_optional_finite_float(
                wind_arr[idx],
                venue_id=venue_id,
                variable=OPEN_METEO_VAR_WIND_PREV_DAY1,
                timestamp_iso=ts_label,
            ),
            wind_gust_mph=_parse_optional_finite_float(
                gust_arr[idx],
                venue_id=venue_id,
                variable=OPEN_METEO_VAR_WIND_GUST_PREV_DAY1,
                timestamp_iso=ts_label,
            ),
            precip_pct=_parse_optional_finite_float(
                precip_arr[idx],
                venue_id=venue_id,
                variable=OPEN_METEO_VAR_PRECIP_PROB_PREV_DAY1,
                timestamp_iso=ts_label,
            ),
        )

    return OpenMeteoHourlyForecastSeries(
        venue_id=venue_id,
        latitude=location.latitude,
        longitude=location.longitude,
        by_hour_utc=by_hour,
    )


def parse_open_meteo_batch_payload(
    payload: JsonValue,
    locations: Sequence[OpenMeteoLocation],
) -> dict[str, OpenMeteoHourlyForecastSeries]:
    """Parse a single-location ``dict`` or multi-location ``list[dict]`` Open-Meteo payload."""
    if not locations:
        raise OpenMeteoParseError("locations must be non-empty")

    items: Sequence[JsonValue]
    if isinstance(payload, Mapping):
        if payload.get("error") is True:
            raise OpenMeteoParseError(
                f"Open-Meteo returned error payload: {payload.get('reason')!r}"
            )
        if len(locations) != 1:
            raise OpenMeteoParseError(
                f"Open-Meteo returned a single JSON object for {len(locations)} requested locations"
            )
        items = (payload,)
    elif isinstance(payload, list):
        if len(payload) != len(locations):
            raise OpenMeteoParseError(
                f"Open-Meteo returned {len(payload)} location payload(s) for "
                f"{len(locations)} requested location(s)"
            )
        items = payload
    else:
        raise OpenMeteoParseError(
            f"Open-Meteo payload must be a JSON object or array, got {type(payload).__name__}"
        )

    parsed: dict[str, OpenMeteoHourlyForecastSeries] = {}
    for loc, item in zip(locations, items, strict=True):
        parsed[loc.venue_id] = _parse_single_location_item(item, loc)
    return parsed


def build_nfl_forecast_observations(
    *,
    kickoff_utc: datetime,
    series: OpenMeteoHourlyForecastSeries,
) -> dict[str, tuple[FieldObservation, ...]]:
    """Build PIT pre-kickoff observations for all 5 fields; ``None`` values emit ``()``."""
    target_hour = floor_utc_hour(kickoff_utc)
    obs_ts = compute_forecast_observation_ts(kickoff_utc)
    point = series.by_hour_utc.get(target_hour)
    if point is None:
        raise OpenMeteoParseError(
            f"Open-Meteo forecast for venue {series.venue_id!r} is missing target hour "
            f"{target_hour.isoformat()}"
        )

    weather_values: tuple[tuple[str, float | None], ...] = (
        (NFL_FORECAST_TEMP_F, point.temp_f),
        (NFL_FORECAST_WIND_MPH, point.wind_mph),
        (NFL_FORECAST_WIND_GUST_MPH, point.wind_gust_mph),
        (NFL_FORECAST_PRECIP_PCT, point.precip_pct),
    )

    observations: dict[str, tuple[FieldObservation, ...]] = {}
    has_any_weather = False
    for field_name, val in weather_values:
        if val is None:
            observations[field_name] = ()
        else:
            has_any_weather = True
            observations[field_name] = (FieldObservation(timestamp=obs_ts, value=val),)

    if has_any_weather:
        lead_hours = compute_forecast_lead_hours(kickoff_utc)
        observations[NFL_FORECAST_LEAD_HOURS] = (
            FieldObservation(timestamp=obs_ts, value=lead_hours),
        )
    else:
        observations[NFL_FORECAST_LEAD_HOURS] = ()

    return observations
