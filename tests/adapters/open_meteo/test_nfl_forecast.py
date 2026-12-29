"""Unit, PIT, batching, missing-value, and 1m BarGrid tests for Open-Meteo NFL forecast weather."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pytest
import requests
from numpy.testing import assert_allclose

from rivus.adapters.espn.errors import EspnNflVenueError
from rivus.adapters.espn.nfl_venue_table import (
    NFL_VENUES_BY_ESPN_ID,
    NflRoofType,
    NflSurface,
    NflVenueMetadata,
)
from rivus.adapters.open_meteo.constant import (
    CLIENT_OPEN_METEO_NFL_FORECAST,
    NFL_FORECAST_LEAD_HOURS,
    NFL_FORECAST_PRECIP_PCT,
    NFL_FORECAST_TEMP_F,
    NFL_FORECAST_WIND_GUST_MPH,
    NFL_FORECAST_WIND_MPH,
    OPEN_METEO_API_KEY_ENV,
    OPEN_METEO_BATCH_MAX_VENUES,
    OPEN_METEO_BATCH_MAX_WINDOW_DAYS,
    OPEN_METEO_CUSTOMER_PREVIOUS_RUNS_URL,
    OPEN_METEO_EXPECTED_HOURLY_UNITS,
    OPEN_METEO_HOURLY_VARIABLES,
    OPEN_METEO_MODEL,
    OPEN_METEO_NFL_FORECAST_CLI_NAME,
    OPEN_METEO_NFL_FORECAST_FIELD_NAMES,
    OPEN_METEO_PREVIOUS_RUNS_URL,
    OPEN_METEO_VAR_PRECIP_PROB_PREV_DAY1,
    OPEN_METEO_VAR_TEMP_PREV_DAY1,
    OPEN_METEO_VAR_WIND_GUST_PREV_DAY1,
    OPEN_METEO_VAR_WIND_PREV_DAY1,
)
from rivus.adapters.open_meteo.errors import OpenMeteoFetchError, OpenMeteoParseError
from rivus.adapters.open_meteo.nfl_forecast_fetch import (
    OpenMeteoBatchRequest,
    OpenMeteoFetchTransport,
    OpenMeteoLocation,
    build_open_meteo_query_params,
    fetch_open_meteo_forecast_batch,
    resolve_open_meteo_endpoint,
)
from rivus.adapters.open_meteo.nfl_forecast_job import (
    OpenMeteoNflForecastPorts,
    run_open_meteo_nfl_forecast_job,
    run_source,
)
from rivus.adapters.open_meteo.nfl_forecast_parser import (
    build_nfl_forecast_observations,
    compute_forecast_lead_hours,
    compute_forecast_observation_ts,
    floor_utc_hour,
    parse_open_meteo_batch_payload,
)
from rivus.adapters.open_meteo.nfl_forecast_source import (
    SOURCE,
    open_meteo_nfl_forecast_field_definitions,
)
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.infra.storage.store import StorageBackend
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.coverage_ledger import (
    CoverageInterval,
    SeriesContent,
    SeriesConvention,
    SeriesPin,
    UnrecordableCoverageError,
    ensure_recordable,
    merge_interval,
)
from rivus.core.market_data.fetch.errors import VenueRateLimitError
from rivus.core.market_data.fetch.retry import VenueRetryPolicy
from rivus.core.market_data.fields.constant import EVENT_FIELD_MAX_AGE_DAYS, UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.freshness_policy import freshness_policy_for
from rivus.core.market_data.fields.field.load_plan import resolve_field_load_plan
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion import source_registry
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    FieldSeriesWriteMode,
    read_full_series,
)
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionPorts,
    IngestionRequest,
    SchedulePolicy,
    SharedClientPool,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily
from rivus.core.market_data.fields.types import AlignmentPolicy, CarryRoute
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid
from tests.v3.fields.ingestion.conftest import InMemoryCatalogBackend

UTC = timezone.utc


class _InMemoryLedger:
    def __init__(self) -> None:
        self._pins: dict[str, SeriesPin] = {}
        self._intervals: dict[tuple[str, int], list[CoverageInterval]] = {}
        self._contents: dict[str, SeriesContent] = {}

    def content_of(self, series_keys: Sequence[str]) -> dict[str, SeriesContent]:
        return {k: self._contents[k] for k in series_keys if k in self._contents}

    def swap_content(
        self, series_key: str, expected: SeriesContent | None, content: SeriesContent
    ) -> bool:
        if self._contents.get(series_key) != expected:
            return False
        self._contents[series_key] = content
        return True

    def record_content(self, series_key: str, content: SeriesContent) -> None:
        self._contents[series_key] = content

    def coverage_of(self, series_keys: Sequence[str]) -> dict[str, tuple[CoverageInterval, ...]]:
        out: dict[str, tuple[CoverageInterval, ...]] = {}
        for key in series_keys:
            pin = self._pins.get(key)
            held = self._intervals.get((key, 0 if pin is None else pin.epoch), [])
            if held:
                out[key] = tuple(sorted(held, key=lambda iv: (iv.start, iv.kind)))
        return out

    def pin(self, series_key: str, vendor: str, convention: SeriesConvention) -> SeriesPin:
        return self._pins.setdefault(series_key, SeriesPin(vendor, 0, convention))

    def record(
        self,
        series_key: str,
        convention: SeriesConvention,
        interval: CoverageInterval,
        now: datetime,
    ) -> SeriesPin:
        if interval.vendor is None:
            raise UnrecordableCoverageError("recorded interval needs vendor")
        ensure_recordable(series_key, interval, now)
        pin = self.pin(series_key, interval.vendor, convention)
        held = self._intervals.setdefault((series_key, pin.epoch), [])
        touching = [iv for iv in held if iv.kind is interval.kind and iv.touches(interval)]
        merged = merge_interval(touching, interval)
        self._intervals[(series_key, pin.epoch)] = [iv for iv in held if iv not in touching] + [
            merged
        ]
        return pin


@pytest.fixture
def standalone_store_env(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = _InMemoryLedger()
    monkeypatch.setattr("rivus.core.market_data.coverage_ledger_hook._factory", lambda: ledger)
    existing = dict(source_registry._sources) if source_registry._sources is not None else {}
    monkeypatch.setattr(source_registry, "_sources", {**existing, SOURCE.client: SOURCE})


def _new_catalog() -> FieldCatalogStore:
    return FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))


@dataclass(frozen=True)
class _EspnEventSpec:
    event_id: str
    kickoff_iso: str
    away_abbr: str
    away_name: str
    away_id: str
    home_abbr: str
    home_name: str
    home_id: str
    venue_id: str
    state: str = "post"
    status_name: str = "STATUS_FINAL"


def _espn_event_json(spec: _EspnEventSpec) -> JsonValue:
    is_done = spec.state == "post"
    return {
        "id": spec.event_id,
        "date": spec.kickoff_iso,
        "season": {"year": 2025, "type": 2},
        "week": {"number": 6},
        "status": {"type": {"state": spec.state, "completed": is_done, "name": spec.status_name}},
        "competitions": [
            {
                "id": spec.event_id,
                "date": spec.kickoff_iso,
                "neutralSite": False,
                "venue": {"id": spec.venue_id, "fullName": "Test Venue"},
                "status": {
                    "type": {"state": spec.state, "completed": is_done, "name": spec.status_name}
                },
                "type": {"abbreviation": "STD"},
                "competitors": [
                    {
                        "homeAway": "home",
                        "team": {
                            "id": spec.home_id,
                            "abbreviation": spec.home_abbr,
                            "displayName": spec.home_name,
                        },
                    },
                    {
                        "homeAway": "away",
                        "team": {
                            "id": spec.away_id,
                            "abbreviation": spec.away_abbr,
                            "displayName": spec.away_name,
                        },
                    },
                ],
            }
        ],
    }


@dataclass(frozen=True)
class _HourlyPayloadSpec:
    hours: Sequence[str]
    temps: Sequence[float | None]
    winds: Sequence[float | None]
    gusts: Sequence[float | None]
    precips: Sequence[float | None]
    units: Mapping[str, str] | None = None


def _open_meteo_location_payload(spec: _HourlyPayloadSpec) -> dict[str, JsonValue]:
    resolved_units: dict[str, JsonValue] = dict(spec.units or OPEN_METEO_EXPECTED_HOURLY_UNITS)
    return {
        "timezone": "GMT",
        "hourly_units": resolved_units,
        "hourly": {
            "time": list(spec.hours),
            OPEN_METEO_VAR_TEMP_PREV_DAY1: list(spec.temps),
            OPEN_METEO_VAR_WIND_PREV_DAY1: list(spec.winds),
            OPEN_METEO_VAR_WIND_GUST_PREV_DAY1: list(spec.gusts),
            OPEN_METEO_VAR_PRECIP_PROB_PREV_DAY1: list(spec.precips),
        },
    }


class _FakeHttpResponse:
    def __init__(
        self,
        status_code: int,
        body: bytes = b"{}",
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._body = body
        self.headers = dict(headers or {})
        self.closed = False

    @property
    def text(self) -> str:
        return self._body.decode("utf-8", errors="replace")

    def iter_content(self, chunk_size: int = 65536) -> list[bytes]:
        return [self._body[i : i + chunk_size] for i in range(0, len(self._body), chunk_size)]

    def close(self) -> None:
        self.closed = True


def test_nfl_venue_table_all_45_venues_have_valid_wgs84_coordinates() -> None:
    assert len(NFL_VENUES_BY_ESPN_ID) == 45
    for vid, meta in NFL_VENUES_BY_ESPN_ID.items():
        assert meta.venue_id == vid
        assert math.isfinite(meta.latitude) and -90.0 <= meta.latitude <= 90.0
        assert math.isfinite(meta.longitude) and -180.0 <= meta.longitude <= 180.0
        assert meta.latitude != 0.0 and meta.longitude != 0.0

    # Spot-check hemispheres across CONUS, Europe, South America, and Australia.
    assert_allclose(
        (NFL_VENUES_BY_ESPN_ID["3798"].latitude, NFL_VENUES_BY_ESPN_ID["3798"].longitude),
        (44.5013, -88.0622),
    )
    assert NFL_VENUES_BY_ESPN_ID["9119"].latitude < -30.0
    assert NFL_VENUES_BY_ESPN_ID["9119"].longitude > 140.0
    assert NFL_VENUES_BY_ESPN_ID["8748"].latitude < -20.0
    assert NFL_VENUES_BY_ESPN_ID["2455"].latitude > 50.0

    with pytest.raises(ValueError, match="latitude"):
        NflVenueMetadata("x", "Bad Lat", NflRoofType.OUTDOORS, NflSurface.GRASS, 91.0, 0.0)
    with pytest.raises(ValueError, match="longitude"):
        NflVenueMetadata("x", "Bad Lon", NflRoofType.OUTDOORS, NflSurface.GRASS, 40.0, -181.0)
    with pytest.raises(ValueError, match="latitude"):
        NflVenueMetadata("x", "NaN Lat", NflRoofType.OUTDOORS, NflSurface.GRASS, math.nan, 0.0)


def test_source_manifest_and_field_definitions_contract() -> None:
    assert SOURCE.client == CLIENT_OPEN_METEO_NFL_FORECAST
    assert SOURCE.cli_name == OPEN_METEO_NFL_FORECAST_CLI_NAME
    assert SOURCE.schedule is SchedulePolicy.BACKFILL_AND_DAILY
    assert SOURCE.family is IngestionFamily.MARKET_DERIVED
    assert SOURCE.request_key is RequestKey.SOURCE_OWNED
    assert SOURCE.owned_scope == ("nfl",)
    assert SOURCE.seed_lookback_days == 14
    assert SOURCE.daily_max_window_days == 14
    assert SOURCE.lists_own_instruments is True
    assert SOURCE.credentials == ()
    assert SOURCE.dry_run_backfill is True
    assert SOURCE.intraday is False

    defs = open_meteo_nfl_forecast_field_definitions()
    assert tuple(d.name for d in defs) == OPEN_METEO_NFL_FORECAST_FIELD_NAMES
    assert len(defs) == 5
    for defn in defs:
        assert defn.cadence is FieldCadence.EVENT
        assert defn.alignment_policy is AlignmentPolicy.FFILL
        assert defn.carry is UNBOUNDED_CARRY
        assert defn.name in EVENT_FIELD_MAX_AGE_DAYS
        assert EVENT_FIELD_MAX_AGE_DAYS[defn.name] is None
        freshness_policy_for(defn)


def test_pit_timestamp_and_lead_hours_invariants() -> None:
    for minute in (0, 5, 15, 20, 25, 30, 59):
        kickoff = datetime(2025, 10, 12, 20, minute, tzinfo=UTC)
        target_hour = floor_utc_hour(kickoff)
        assert target_hour == datetime(2025, 10, 12, 20, 0, tzinfo=UTC)
        obs_ts = compute_forecast_observation_ts(kickoff)
        assert obs_ts == target_hour - timedelta(hours=12)
        assert obs_ts <= kickoff - timedelta(hours=2)
        lead_hours = compute_forecast_lead_hours(kickoff)
        assert 24.0 <= lead_hours < 25.0
        assert_allclose(lead_hours, 24.0 + minute / 60.0)

    with pytest.raises(OpenMeteoParseError, match="timezone-aware"):
        floor_utc_hour(datetime(2025, 10, 12, 17, 0))


def test_query_params_request_only_previous_day1_and_optional_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(OPEN_METEO_API_KEY_ENV, raising=False)
    free_url, free_key = resolve_open_meteo_endpoint()
    assert free_url == OPEN_METEO_PREVIOUS_RUNS_URL
    assert free_key is None

    batch = OpenMeteoBatchRequest(
        locations=(OpenMeteoLocation("3798", 44.5013, -88.0622),),
        start_date=date(2025, 10, 12),
        end_date=date(2025, 10, 19),
    )
    params = build_open_meteo_query_params(batch, api_key=free_key)
    assert params["models"] == OPEN_METEO_MODEL
    assert params["temperature_unit"] == "fahrenheit"
    assert params["wind_speed_unit"] == "mph"
    assert params["timezone"] == "UTC"
    assert "apikey" not in params

    requested_vars = params["hourly"].split(",")
    assert tuple(requested_vars) == OPEN_METEO_HOURLY_VARIABLES
    assert all(v.endswith("_previous_day1") for v in requested_vars)
    # Guard against un-suffixed day-0 variable leakage.
    for forbidden in (
        "temperature_2m",
        "wind_speed_10m",
        "wind_gusts_10m",
        "precipitation_probability",
    ):
        assert forbidden not in requested_vars

    monkeypatch.setenv(OPEN_METEO_API_KEY_ENV, "  test-om-secret-key  ")
    paid_url, paid_key = resolve_open_meteo_endpoint()
    assert paid_url == OPEN_METEO_CUSTOMER_PREVIOUS_RUNS_URL
    assert paid_key == "test-om-secret-key"
    paid_params = build_open_meteo_query_params(batch, api_key=paid_key)
    assert paid_params["apikey"] == "test-om-secret-key"


def test_batch_request_enforces_venue_and_window_bounds() -> None:
    locs_9 = tuple(OpenMeteoLocation(f"v{i}", 35.0 + i * 0.1, -90.0) for i in range(9))
    with pytest.raises(ValueError, match=str(OPEN_METEO_BATCH_MAX_VENUES)):
        OpenMeteoBatchRequest(
            locations=locs_9,
            start_date=date(2025, 10, 1),
            end_date=date(2025, 10, 7),
        )
    with pytest.raises(ValueError, match=str(OPEN_METEO_BATCH_MAX_WINDOW_DAYS)):
        OpenMeteoBatchRequest(
            locations=(locs_9[0],),
            start_date=date(2025, 10, 1),
            end_date=date(2025, 10, 15),
        )
    with pytest.raises(ValueError, match="duplicate"):
        OpenMeteoBatchRequest(
            locations=(locs_9[0], locs_9[0]),
            start_date=date(2025, 10, 1),
            end_date=date(2025, 10, 2),
        )


def test_fetcher_retries_5xx_timeout_and_429_with_retry_after() -> None:
    batch = OpenMeteoBatchRequest(
        locations=(OpenMeteoLocation("3798", 44.5013, -88.0622),),
        start_date=date(2025, 10, 12),
        end_date=date(2025, 10, 12),
    )
    ok_body = json.dumps(
        _open_meteo_location_payload(
            _HourlyPayloadSpec(
                hours=["2025-10-12T17:00"],
                temps=[52.5],
                winds=[11.2],
                gusts=[18.4],
                precips=[20.0],
            )
        )
    ).encode("utf-8")

    # 1) Timeout -> 503 -> 200 succeeds cleanly.
    attempts_1: list[int] = []
    sleeps_1: list[float] = []

    class _Session1:
        def get(self, url: str, **kwargs: object) -> _FakeHttpResponse:
            attempts_1.append(1)
            if len(attempts_1) == 1:
                raise requests.Timeout("cold S3 read timeout")
            if len(attempts_1) == 2:
                return _FakeHttpResponse(503, b"service busy")
            return _FakeHttpResponse(200, ok_body)

    policy = VenueRetryPolicy(
        max_attempts=3,
        rate_limit_backoff_seconds=(1.0, 2.0),
        transient_backoff_seconds=(0.5, 1.5),
        retry_after_cap_seconds=10.0,
    )
    payload = fetch_open_meteo_forecast_batch(
        batch,
        api_key="",
        transport=OpenMeteoFetchTransport(
            session=cast(requests.Session, _Session1()),
            policy=policy,
            sleep=sleeps_1.append,
        ),
    )
    assert isinstance(payload, dict)
    assert len(attempts_1) == 3
    assert_allclose(sleeps_1, [0.5, 1.5])

    # 2) Repeated 429 respects Retry-After and raises VenueRateLimitError on exhaustion.
    sleeps_429: list[float] = []

    class _Session429:
        def get(self, url: str, **kwargs: object) -> _FakeHttpResponse:
            return _FakeHttpResponse(429, b"rate limit", headers={"Retry-After": "4"})

    with pytest.raises(VenueRateLimitError) as caught:
        fetch_open_meteo_forecast_batch(
            batch,
            api_key="",
            transport=OpenMeteoFetchTransport(
                session=cast(requests.Session, _Session429()),
                policy=policy,
                sleep=sleeps_429.append,
            ),
        )
    assert caught.value.http_status == 429
    assert_allclose(sleeps_429, [4.0, 4.0])

    # 3) Permanent 400 fails immediately without retry and never leaks apikey.
    attempts_400: list[int] = []

    class _Session400:
        def get(self, url: str, **kwargs: object) -> _FakeHttpResponse:
            attempts_400.append(1)
            return _FakeHttpResponse(400, b"bad request apikey=super-secret-value")

    with pytest.raises(OpenMeteoFetchError) as err_400:
        fetch_open_meteo_forecast_batch(
            batch,
            api_key="super-secret-value",
            transport=OpenMeteoFetchTransport(
                session=cast(requests.Session, _Session400()),
                policy=policy,
                sleep=lambda _d: None,
            ),
        )
    assert len(attempts_400) == 1
    assert err_400.value.status_code == 400
    assert "super-secret-value" not in str(err_400.value)


def test_parser_single_and_multi_location_and_strict_validation() -> None:
    loc_a = OpenMeteoLocation("3798", 44.5013, -88.0622)
    loc_b = OpenMeteoLocation("2455", 51.5560, -0.2795)

    single = _open_meteo_location_payload(
        _HourlyPayloadSpec(
            hours=["2025-10-12T17:00"],
            temps=[48.2],
            winds=[14.5],
            gusts=[22.1],
            precips=[35.0],
        )
    )
    parsed_single = parse_open_meteo_batch_payload(single, (loc_a,))
    assert parsed_single["3798"].by_hour_utc[datetime(2025, 10, 12, 17, 0, tzinfo=UTC)].temp_f == (
        48.2
    )

    intl = _open_meteo_location_payload(
        _HourlyPayloadSpec(
            hours=["2025-10-12T13:00"],
            temps=[57.0],
            winds=[9.0],
            gusts=[16.0],
            precips=[None],
        )
    )
    parsed_multi = parse_open_meteo_batch_payload([single, intl], (loc_a, loc_b))
    assert (
        parsed_multi["2455"].by_hour_utc[datetime(2025, 10, 12, 13, 0, tzinfo=UTC)].precip_pct
        is None
    )

    # Unit mismatch fails loudly.
    bad_units = _open_meteo_location_payload(
        _HourlyPayloadSpec(
            hours=["2025-10-12T17:00"],
            temps=[10.0],
            winds=[10.0],
            gusts=[15.0],
            precips=[20.0],
            units={**OPEN_METEO_EXPECTED_HOURLY_UNITS, OPEN_METEO_VAR_TEMP_PREV_DAY1: "°C"},
        )
    )
    with pytest.raises(OpenMeteoParseError, match="unit mismatch"):
        parse_open_meteo_batch_payload(bad_units, (loc_a,))

    # Non-numeric value fails loudly.
    bad_val = _open_meteo_location_payload(
        _HourlyPayloadSpec(
            hours=["2025-10-12T17:00"],
            temps=[cast(float, "bad")],
            winds=[10.0],
            gusts=[15.0],
            precips=[20.0],
        )
    )
    with pytest.raises(OpenMeteoParseError, match="must be numeric or null"):
        parse_open_meteo_batch_payload(bad_val, (loc_a,))

    # Missing target hour fails loudly.
    with pytest.raises(OpenMeteoParseError, match="missing target hour"):
        build_nfl_forecast_observations(
            kickoff_utc=datetime(2025, 10, 12, 20, 25, tzinfo=UTC),
            series=parsed_single["3798"],
        )

    # Error payload fails loudly.
    with pytest.raises(OpenMeteoParseError, match="error payload"):
        parse_open_meteo_batch_payload({"error": True, "reason": "invalid date"}, (loc_a,))


def test_job_conus_dome_international_all_null_future_gate_and_bargrid(
    tmp_path: Path, standalone_store_env: None
) -> None:
    # 4 games in one window:
    # 1) US outdoor (Lambeau 3798): all 5 fields CACHED.
    # 2) US dome (Superdome 3493): ambient weather still recorded CACHED (strategies gate via roof).
    # 3) International (Wembley 2455): precip_pct is None -> 0 obs + UNAVAILABLE (reads NaN).
    # 4) All-null weather (Arrowhead 3622): all 5 fields (incl. lead_hours) -> UNAVAILABLE.
    # 5) Future game (MetLife 3839, kickoff 2025-10-14T00:15Z -> obs_ts 2025-10-13T12:00Z,
    #    run at 2025-10-13T06:00Z): skipped with 0 writes and 0 Open-Meteo requests.
    gamma_events: list[JsonValue] = [
        {
            "slug": "nfl-chi-gb-2025-10-12",
            "teams": [{"name": "Chicago Bears"}, {"name": "Green Bay Packers"}],
            "endDate": "2025-10-12T17:00:00Z",
        },
        {
            "slug": "nfl-tb-no-2025-10-12",
            "teams": [{"name": "Tampa Bay Buccaneers"}, {"name": "New Orleans Saints"}],
            "endDate": "2025-10-12T20:25:00Z",
        },
        {
            "slug": "nfl-nyj-den-2025-10-12",
            "teams": [{"name": "New York Jets"}, {"name": "Denver Broncos"}],
            "endDate": "2025-10-12T13:30:00Z",
        },
        {
            "slug": "nfl-buf-kc-2025-10-12",
            "teams": [{"name": "Buffalo Bills"}, {"name": "Kansas City Chiefs"}],
            "endDate": "2025-10-13T00:20:00Z",
        },
        {
            "slug": "nfl-phi-nyg-2025-10-13",
            "teams": [{"name": "Philadelphia Eagles"}, {"name": "New York Giants"}],
            "endDate": "2025-10-14T00:15:00Z",
        },
    ]
    scoreboards: dict[str, list[JsonValue]] = {
        "20251012": [
            _espn_event_json(
                _EspnEventSpec(
                    "601",
                    "2025-10-12T17:00:00Z",
                    "CHI",
                    "Chicago Bears",
                    "3",
                    "GB",
                    "Green Bay Packers",
                    "9",
                    "3798",
                )
            ),
            _espn_event_json(
                _EspnEventSpec(
                    "602",
                    "2025-10-12T20:25:00Z",
                    "TB",
                    "Tampa Bay Buccaneers",
                    "27",
                    "NO",
                    "New Orleans Saints",
                    "18",
                    "3493",
                )
            ),
            _espn_event_json(
                _EspnEventSpec(
                    "603",
                    "2025-10-12T13:30:00Z",
                    "NYJ",
                    "New York Jets",
                    "20",
                    "DEN",
                    "Denver Broncos",
                    "7",
                    "2455",
                )
            ),
            _espn_event_json(
                _EspnEventSpec(
                    "604",
                    "2025-10-13T00:20:00Z",
                    "BUF",
                    "Buffalo Bills",
                    "2",
                    "KC",
                    "Kansas City Chiefs",
                    "12",
                    "3622",
                )
            ),
        ],
        "20251013": [
            _espn_event_json(
                _EspnEventSpec(
                    "605",
                    "2025-10-14T00:15:00Z",
                    "PHI",
                    "Philadelphia Eagles",
                    "21",
                    "NYG",
                    "New York Giants",
                    "19",
                    "3839",
                    state="pre",
                    status_name="STATUS_SCHEDULED",
                )
            ),
        ],
    }

    def fake_get(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nfl", "primaryTagId": 450, "tags": "100,450"}]
        if url.endswith("/events"):
            return [] if int(params.get("offset", "0")) > 0 else list(gamma_events)
        return {"events": scoreboards.get(params.get("dates", ""), [])}

    venue_payloads: dict[str, dict[str, JsonValue]] = {
        "3798": _open_meteo_location_payload(
            _HourlyPayloadSpec(
                hours=["2025-10-12T17:00"],
                temps=[41.5],
                winds=[15.2],
                gusts=[26.8],
                precips=[65.0],
            )
        ),
        "3493": _open_meteo_location_payload(
            _HourlyPayloadSpec(
                hours=["2025-10-12T20:00"],
                temps=[82.0],
                winds=[7.5],
                gusts=[12.0],
                precips=[15.0],
            )
        ),
        "2455": _open_meteo_location_payload(
            _HourlyPayloadSpec(
                hours=["2025-10-12T13:00"],
                temps=[58.4],
                winds=[11.0],
                gusts=[19.5],
                precips=[None],
            )
        ),
        "3622": _open_meteo_location_payload(
            _HourlyPayloadSpec(
                hours=["2025-10-13T00:00"],
                temps=[None],
                winds=[None],
                gusts=[None],
                precips=[None],
            )
        ),
    }
    captured_batches: list[OpenMeteoBatchRequest] = []

    def fake_fetch_batch(batch: OpenMeteoBatchRequest) -> dict[str, JsonValue] | list[JsonValue]:
        captured_batches.append(batch)
        if len(batch.locations) == 1:
            return venue_payloads[batch.locations[0].venue_id]
        items: list[JsonValue] = [venue_payloads[loc.venue_id] for loc in batch.locations]
        return items

    catalog = _new_catalog()
    store = FieldStore(
        {d.name: d for d in open_meteo_nfl_forecast_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    ports = OpenMeteoNflForecastPorts(
        get_json=fake_get,
        fetch_forecast_batch=fake_fetch_batch,
        now=lambda: datetime(2025, 10, 13, 6, 0, tzinfo=UTC),
    )
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nfl"],
        start=date(2025, 10, 12),
        end=date(2025, 10, 13),
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )

    dry = run_open_meteo_nfl_forecast_job(scope=scope, dry_run=True, ports=ports)
    assert dry.dry_run is True
    assert dry.targets_discovered == 5
    assert dry.batches_fetched == 0
    assert dry.observations_written == 0
    assert captured_batches == []

    res = run_open_meteo_nfl_forecast_job(scope=scope, dry_run=False, ports=ports)
    assert res.dry_run is False
    assert res.batches_fetched == 1
    assert len(captured_batches) == 1
    assert {loc.venue_id for loc in captured_batches[0].locations} == {
        "2455",
        "3493",
        "3622",
        "3798",
    }
    assert res.games_future_skipped == ("polymarket_sports:nfl-phi-nyg-2025-10-13",)
    assert res.games_unavailable == ("polymarket_sports:nfl-buf-kc-2025-10-12",)
    assert set(res.games_ingested) == {
        "polymarket_sports:nfl-chi-gb-2025-10-12",
        "polymarket_sports:nfl-tb-no-2025-10-12",
        "polymarket_sports:nfl-nyj-den-2025-10-12",
    }
    # 5 obs (Lambeau) + 5 obs (Superdome) + 4 obs (Wembley, precip_pct=None) + 0 obs (all-null) = 14
    assert res.observations_written == 14

    _assert_bargrid_and_unavailable_contract(store, catalog)

    # Re-running the same window is idempotent (still 1 observation per cached field).
    rerun = run_open_meteo_nfl_forecast_job(scope=scope, dry_run=False, ports=ports)
    assert rerun.games_ingested == res.games_ingested
    assert len(
        store.read_stored("polymarket_sports:nfl-chi-gb-2025-10-12", NFL_FORECAST_TEMP_F)
    ) == (1)


def _assert_bargrid_and_unavailable_contract(
    store: FieldStore,
    catalog: FieldCatalogStore,
) -> None:
    lambeau_inst = "polymarket_sports:nfl-chi-gb-2025-10-12"
    grid_1m = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    before_obs = datetime(2025, 10, 12, 4, 59, tzinfo=UTC)
    assert math.isnan(
        store.read_aligned(lambeau_inst, NFL_FORECAST_TEMP_F, 1, grid_1m, before_obs)[0]
    )
    at_kickoff = datetime(2025, 10, 12, 17, 0, tzinfo=UTC)
    expected_lambeau = (
        (NFL_FORECAST_TEMP_F, 41.5),
        (NFL_FORECAST_WIND_MPH, 15.2),
        (NFL_FORECAST_WIND_GUST_MPH, 26.8),
        (NFL_FORECAST_PRECIP_PCT, 65.0),
        (NFL_FORECAST_LEAD_HOURS, 24.0),
    )
    for field_name, expected in expected_lambeau:
        assert_allclose(
            store.read_aligned(lambeau_inst, field_name, 1, grid_1m, at_kickoff), [expected]
        )

    dome_inst = "polymarket_sports:nfl-tb-no-2025-10-12"
    dome_kickoff = datetime(2025, 10, 12, 20, 25, tzinfo=UTC)
    assert_allclose(
        store.read_aligned(dome_inst, NFL_FORECAST_TEMP_F, 1, grid_1m, dome_kickoff), [82.0]
    )
    assert_allclose(
        store.read_aligned(dome_inst, NFL_FORECAST_LEAD_HOURS, 1, grid_1m, dome_kickoff),
        [24.0 + 25.0 / 60.0],
    )

    wembley_inst = "polymarket_sports:nfl-nyj-den-2025-10-12"
    precip_avail = catalog.get_availability(
        NFL_FORECAST_PRECIP_PCT, wembley_inst, CLIENT_OPEN_METEO_NFL_FORECAST
    )
    assert precip_avail is not None and precip_avail.status is AvailabilityStatus.UNAVAILABLE
    assert not store.series_exists(NFL_FORECAST_PRECIP_PCT, wembley_inst)
    assert read_full_series(store, wembley_inst, NFL_FORECAST_PRECIP_PCT) == []
    load_plan = resolve_field_load_plan(
        [NFL_FORECAST_PRECIP_PCT, NFL_FORECAST_TEMP_F],
        [lambeau_inst, wembley_inst],
        catalog,
    )
    assert {s.instrument_id for s in load_plan.selections_for_field(NFL_FORECAST_PRECIP_PCT)} == {
        lambeau_inst
    }
    assert {s.instrument_id for s in load_plan.selections_for_field(NFL_FORECAST_TEMP_F)} == {
        lambeau_inst,
        wembley_inst,
    }
    assert_allclose(
        store.read_aligned(
            wembley_inst,
            NFL_FORECAST_LEAD_HOURS,
            1,
            grid_1m,
            datetime(2025, 10, 12, 13, 30, tzinfo=UTC),
        ),
        [24.5],
    )

    null_inst = "polymarket_sports:nfl-buf-kc-2025-10-12"
    for field_name in OPEN_METEO_NFL_FORECAST_FIELD_NAMES:
        row = catalog.get_availability(field_name, null_inst, CLIENT_OPEN_METEO_NFL_FORECAST)
        assert row is not None and row.status is AvailabilityStatus.UNAVAILABLE
        assert not store.series_exists(field_name, null_inst)


def test_job_chunks_more_than_8_venues_and_more_than_14_days(
    tmp_path: Path, standalone_store_env: None
) -> None:
    # 10 venues on 2025-10-12 (8 + 2 batches) + 1 game 20d later on 2025-11-01 (1 batch).
    matchups = (
        ("chi", "Chicago Bears", "3", "gb", "Green Bay Packers", "9", "3798"),
        ("tb", "Tampa Bay Buccaneers", "27", "no", "New Orleans Saints", "18", "3493"),
        ("buf", "Buffalo Bills", "2", "kc", "Kansas City Chiefs", "12", "3622"),
        ("atl", "Atlanta Falcons", "1", "car", "Carolina Panthers", "29", "3628"),
        ("sf", "San Francisco 49ers", "25", "sea", "Seattle Seahawks", "26", "3673"),
        ("pit", "Pittsburgh Steelers", "23", "cle", "Cleveland Browns", "5", "3679"),
        ("phi", "Philadelphia Eagles", "21", "dal", "Dallas Cowboys", "6", "3687"),
        ("ten", "Tennessee Titans", "10", "jax", "Jacksonville Jaguars", "30", "3712"),
        ("nyg", "New York Giants", "19", "was", "Washington Commanders", "28", "3719"),
        ("min", "Minnesota Vikings", "16", "det", "Detroit Lions", "8", "3727"),
    )
    gamma_events: list[JsonValue] = []
    board_oct12: list[JsonValue] = []
    for idx, (a_code, a_name, a_id, h_code, h_name, h_id, vid) in enumerate(matchups, start=1):
        gamma_events.append(
            {
                "slug": f"nfl-{a_code}-{h_code}-2025-10-12",
                "teams": [{"name": a_name}, {"name": h_name}],
                "endDate": "2025-10-12T17:00:00Z",
            }
        )
        board_oct12.append(
            _espn_event_json(
                _EspnEventSpec(
                    f"70{idx}",
                    "2025-10-12T17:00:00Z",
                    a_code.upper(),
                    a_name,
                    a_id,
                    h_code.upper(),
                    h_name,
                    h_id,
                    vid,
                )
            )
        )
    gamma_events.append(
        {
            "slug": "nfl-mia-ne-2025-11-01",
            "teams": [{"name": "Miami Dolphins"}, {"name": "New England Patriots"}],
            "endDate": "2025-11-01T17:00:00Z",
        }
    )
    board_nov01: list[JsonValue] = [
        _espn_event_json(
            _EspnEventSpec(
                "801",
                "2025-11-01T17:00:00Z",
                "MIA",
                "Miami Dolphins",
                "15",
                "NE",
                "New England Patriots",
                "17",
                "3738",
            )
        )
    ]

    def fake_get(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nfl", "primaryTagId": 450, "tags": "100,450"}]
        if url.endswith("/events"):
            return [] if int(params.get("offset", "0")) > 0 else list(gamma_events)
        if params.get("dates") == "20251012":
            return {"events": board_oct12}
        if params.get("dates") == "20251101":
            return {"events": board_nov01}
        return {"events": []}

    batches: list[OpenMeteoBatchRequest] = []

    def fake_fetch_batch(batch: OpenMeteoBatchRequest) -> dict[str, JsonValue] | list[JsonValue]:
        batches.append(batch)
        hour_str = f"{batch.start_date.isoformat()}T17:00"
        if len(batch.locations) == 1:
            return _open_meteo_location_payload(
                _HourlyPayloadSpec(
                    hours=[hour_str],
                    temps=[60.0],
                    winds=[8.0],
                    gusts=[14.0],
                    precips=[10.0],
                )
            )
        items: list[JsonValue] = [
            _open_meteo_location_payload(
                _HourlyPayloadSpec(
                    hours=[hour_str],
                    temps=[60.0],
                    winds=[8.0],
                    gusts=[14.0],
                    precips=[10.0],
                )
            )
            for _ in batch.locations
        ]
        return items

    catalog = _new_catalog()
    store = FieldStore(
        {d.name: d for d in open_meteo_nfl_forecast_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    res = run_open_meteo_nfl_forecast_job(
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["nfl"],
            start=date(2025, 10, 12),
            end=date(2025, 11, 1),
            write_mode=FieldSeriesWriteMode.INSERT_MISSING,
        ),
        ports=OpenMeteoNflForecastPorts(
            get_json=fake_get,
            fetch_forecast_batch=fake_fetch_batch,
            now=lambda: datetime(2025, 11, 2, 0, 0, tzinfo=UTC),
        ),
    )
    assert res.batches_fetched == 3
    assert [len(b.locations) for b in batches] == [8, 2, 1]
    assert all(len(b.locations) <= OPEN_METEO_BATCH_MAX_VENUES for b in batches)
    assert all(
        (b.end_date - b.start_date).days + 1 <= OPEN_METEO_BATCH_MAX_WINDOW_DAYS for b in batches
    )
    assert len(res.games_ingested) == 11


def test_job_rejects_non_nfl_unmapped_venue_and_runs_via_run_source(
    tmp_path: Path, standalone_store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    gamma_events: list[JsonValue] = [
        {
            "slug": "nfl-chi-gb-2025-10-12",
            "teams": [{"name": "Chicago Bears"}, {"name": "Green Bay Packers"}],
            "endDate": "2025-10-12T17:00:00Z",
        }
    ]
    unmapped_board: list[JsonValue] = [
        _espn_event_json(
            _EspnEventSpec(
                "901",
                "2025-10-12T17:00:00Z",
                "CHI",
                "Chicago Bears",
                "3",
                "GB",
                "Green Bay Packers",
                "9",
                "999999",
            )
        )
    ]

    def fake_get_unmapped(
        url: str, params: Mapping[str, str]
    ) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nfl", "primaryTagId": 450, "tags": "100,450"}]
        if url.endswith("/events"):
            return [] if int(params.get("offset", "0")) > 0 else list(gamma_events)
        return {"events": unmapped_board if params.get("dates") == "20251012" else []}

    catalog = _new_catalog()
    store = FieldStore(
        {d.name: d for d in open_meteo_nfl_forecast_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    ports = OpenMeteoNflForecastPorts(
        get_json=fake_get_unmapped,
        fetch_forecast_batch=lambda _b: {},
        now=lambda: datetime(2025, 10, 13, 0, 0, tzinfo=UTC),
    )

    with pytest.raises(SourceCannotServeInstrumentError):
        run_open_meteo_nfl_forecast_job(
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["polymarket_sports:nba-bos-nyk-2025-11-01"],
                start=date(2025, 11, 1),
                end=date(2025, 11, 1),
            ),
            ports=ports,
        )

    with pytest.raises(EspnNflVenueError, match="999999"):
        run_open_meteo_nfl_forecast_job(
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["nfl"],
                start=date(2025, 10, 12),
                end=date(2025, 10, 12),
            ),
            ports=ports,
        )

    # Verify run_source entrypoint (dry_run and live execute with fixture transport).
    valid_board: list[JsonValue] = [
        _espn_event_json(
            _EspnEventSpec(
                "902",
                "2025-10-12T17:00:00Z",
                "CHI",
                "Chicago Bears",
                "3",
                "GB",
                "Green Bay Packers",
                "9",
                "3798",
            )
        )
    ]

    def fake_get_valid(
        url: str, params: Mapping[str, str]
    ) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nfl", "primaryTagId": 450, "tags": "100,450"}]
        if url.endswith("/events"):
            return [] if int(params.get("offset", "0")) > 0 else list(gamma_events)
        return {"events": valid_board if params.get("dates") == "20251012" else []}

    monkeypatch.setattr(
        "rivus.adapters.open_meteo.nfl_forecast_job.bounded_json_get", fake_get_valid
    )
    monkeypatch.setattr(
        "rivus.adapters.open_meteo.nfl_forecast_job.fetch_open_meteo_forecast_batch",
        lambda _b: _open_meteo_location_payload(
            _HourlyPayloadSpec(
                hours=["2025-10-12T17:00"],
                temps=[51.0],
                winds=[9.0],
                gusts=[15.0],
                precips=[30.0],
            )
        ),
    )
    monkeypatch.setattr(
        "rivus.adapters.open_meteo.nfl_forecast_job._utc_now",
        lambda: datetime(2025, 10, 13, 0, 0, tzinfo=UTC),
    )
    base_ports = IngestionPorts(
        runners={CLIENT_OPEN_METEO_NFL_FORECAST: run_source},
        instrument_lister=lambda _ac: (),
        mark_lister=lambda: (),
        build_producer_lease=MagicMock(),
        wallet_follow=MagicMock(),
        closure=MagicMock(),
        nport_basket_fetcher=MagicMock(),
    )
    req = IngestionRequest(
        instruments=("nfl",),
        window=(date(2025, 10, 12), date(2025, 10, 12)),
        as_of=None,
    )
    dry_outcome = run_source(
        req,
        IngestionContext(
            store=store,
            catalog=catalog,
            clients=SharedClientPool(),
            ports=base_ports,
            dry_run=True,
        ),
    )
    assert dry_outcome.client == CLIENT_OPEN_METEO_NFL_FORECAST
    assert dry_outcome.instruments_ingested == ()
    assert dry_outcome.observations_written == 0

    live_outcome = run_source(
        req,
        IngestionContext(
            store=store,
            catalog=catalog,
            clients=SharedClientPool(),
            ports=base_ports,
            dry_run=False,
        ),
    )
    assert live_outcome.client == CLIENT_OPEN_METEO_NFL_FORECAST
    assert live_outcome.instruments_ingested == ("polymarket_sports:nfl-chi-gb-2025-10-12",)
