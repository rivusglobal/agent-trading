"""Unit, PIT, static venue, and 1m BarGrid tests for ESPN NFL schedule fatigue & venue fields."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pytest
from numpy.testing import assert_allclose

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NFL_SCHEDULE_FATIGUE,
    ESPN_NFL_AWAY_IS_POST_BYE,
    ESPN_NFL_AWAY_IS_SHORT_WEEK,
    ESPN_NFL_AWAY_REST_DAYS,
    ESPN_NFL_HOME_IS_POST_BYE,
    ESPN_NFL_HOME_IS_SHORT_WEEK,
    ESPN_NFL_HOME_REST_DAYS,
    ESPN_NFL_IS_NEUTRAL_SITE,
    ESPN_NFL_REST_DAYS_CAP,
    ESPN_NFL_ROOF_TYPE,
    ESPN_NFL_SCHEDULE_FATIGUE_CLI_NAME,
    ESPN_NFL_SCHEDULE_FATIGUE_FIELD_NAMES,
    ESPN_NFL_SCOREBOARD_EXHIBITION_REASON,
    ESPN_NFL_SURFACE,
)
from rivus.adapters.espn.errors import EspnNflScheduleFatigueError, EspnNflVenueError
from rivus.adapters.espn.nfl_schedule_fatigue import (
    compute_nfl_game_schedule_fatigue,
    has_unsettled_prior_nfl_game,
    nfl_fatigue_field_observations,
)
from rivus.adapters.espn.nfl_schedule_fatigue_job import (
    EspnNflScheduleFatiguePorts,
    run_espn_nfl_schedule_fatigue_job,
    run_source,
)
from rivus.adapters.espn.nfl_schedule_fatigue_source import (
    SOURCE,
    nfl_schedule_fatigue_field_definitions,
)
from rivus.adapters.espn.nfl_scoreboard import (
    NflScheduleGame,
    fetch_nfl_scoreboard_day,
    nfl_games_and_skips_from_espn_scoreboard,
)
from rivus.adapters.espn.nfl_venue_table import (
    NflRoofType,
    NflSurface,
    NflVenueMetadata,
    lookup_nfl_venue,
)
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.infra.storage.store import StorageBackend
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.constant import SCOREBOARD_EVENT_UNPARSEABLE_REASON
from rivus.core.market_data.coverage_ledger import (
    CoverageInterval,
    SeriesContent,
    SeriesConvention,
    SeriesPin,
    UnrecordableCoverageError,
    ensure_recordable,
    merge_interval,
)
from rivus.core.market_data.fields.constant import EVENT_FIELD_MAX_AGE_DAYS, UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.freshness_policy import freshness_policy_for
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion import source_registry
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import FieldSeriesWriteMode
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionPorts,
    IngestionRequest,
    SchedulePolicy,
    SharedClientPool,
)
from rivus.core.market_data.fields.types import AlignmentPolicy, CarryRoute
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.prediction_markets.game_market.json_get import JsonGet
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
class _GameSpec:
    hour_utc: int = 18
    season_year: int = 2025
    season_type: int = 2
    week: int | None = 5
    completed: bool = True
    neutral_site: bool = False
    venue_id: str | None = "3622"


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
    week: int = 5
    state: str = "post"
    venue_id: str = "3622"
    season_year: int = 2025
    season_type: int = 2
    neutral_site: bool = False
    competition_type_abbr: str | None = "STD"


def _nfl_game(
    event_id: str,
    et_day: date,
    away: str,
    home: str,
    spec: _GameSpec | None = None,
) -> NflScheduleGame:
    cfg = spec or _GameSpec()
    kickoff = datetime(et_day.year, et_day.month, et_day.day, cfg.hour_utc, 0, tzinfo=UTC)
    return NflScheduleGame(
        espn_event_id=event_id,
        kickoff_utc=kickoff,
        et_date=et_day,
        season_year=cfg.season_year,
        season_type=cfg.season_type,
        week=cfg.week,
        completed=cfg.completed,
        home_team_id=f"id_{home}",
        away_team_id=f"id_{away}",
        home_team_code=home,
        away_team_code=away,
        neutral_site=cfg.neutral_site,
        venue_id=cfg.venue_id,
    )


def _espn_event_json(spec: _EspnEventSpec) -> JsonValue:
    is_done = spec.state == "post"
    comp: dict[str, JsonValue] = {
        "id": spec.event_id,
        "date": spec.kickoff_iso,
        "neutralSite": spec.neutral_site,
        "venue": {"id": spec.venue_id, "fullName": "Test Venue"},
        "status": {"type": {"state": spec.state, "completed": is_done, "name": "STATUS"}},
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
    if spec.competition_type_abbr is not None:
        comp["type"] = {"abbreviation": spec.competition_type_abbr}
    return {
        "id": spec.event_id,
        "date": spec.kickoff_iso,
        "season": {"year": spec.season_year, "type": spec.season_type},
        "week": {"number": spec.week},
        "status": {"type": {"state": spec.state, "completed": is_done, "name": "STATUS"}},
        "competitions": [comp],
    }


def test_source_and_field_definitions_match_nfl_package_b_contract() -> None:
    assert SOURCE.client == CLIENT_ESPN_NFL_SCHEDULE_FATIGUE
    assert SOURCE.cli_name == ESPN_NFL_SCHEDULE_FATIGUE_CLI_NAME
    assert SOURCE.schedule is SchedulePolicy.BACKFILL_AND_DAILY
    assert SOURCE.request_key is RequestKey.SOURCE_OWNED
    assert SOURCE.owned_scope == ("nfl",)

    defs = nfl_schedule_fatigue_field_definitions()
    assert tuple(d.name for d in defs) == ESPN_NFL_SCHEDULE_FATIGUE_FIELD_NAMES
    for defn in defs:
        assert defn.cadence is FieldCadence.EVENT
        assert defn.alignment_policy is AlignmentPolicy.FFILL
        assert defn.carry is UNBOUNDED_CARRY
        assert defn.name in EVENT_FIELD_MAX_AGE_DAYS
        freshness_policy_for(defn)


def test_static_venue_table_pit_safe_categories() -> None:
    # Retractable roofs MUST stay RETRACTABLE_UNKNOWN (never post-game open/closed).
    for vid in ("3687", "3812", "3891", "3970", "5348", "1353"):
        meta = lookup_nfl_venue(vid)
        assert meta.roof_type is NflRoofType.RETRACTABLE_UNKNOWN

    assert lookup_nfl_venue("3493").roof_type is NflRoofType.DOME
    assert lookup_nfl_venue("3493").surface is NflSurface.TURF
    assert lookup_nfl_venue("7065").roof_type is NflRoofType.DOME
    assert lookup_nfl_venue("6501").roof_type is NflRoofType.DOME
    assert lookup_nfl_venue("6501").surface is NflSurface.GRASS
    assert lookup_nfl_venue("3798").roof_type is NflRoofType.OUTDOORS
    assert lookup_nfl_venue("3798").surface is NflSurface.GRASS
    assert lookup_nfl_venue("11938").roof_type is NflRoofType.OUTDOORS
    assert lookup_nfl_venue("11938").surface is NflSurface.GRASS
    assert lookup_nfl_venue("5534").surface is NflSurface.TURF
    assert lookup_nfl_venue("3718") == NflVenueMetadata(
        "3718",
        "Tom Benson Hall of Fame Stadium",
        NflRoofType.OUTDOORS,
        NflSurface.TURF,
        40.8200,
        -81.3979,
    )

    with pytest.raises(EspnNflVenueError, match="Unmapped ESPN NFL venue_id"):
        lookup_nfl_venue("999999")
    with pytest.raises(EspnNflVenueError, match="missing venue.id"):
        lookup_nfl_venue(None)


def test_pro_bowl_exhibition_skipped_without_dropping_real_games_or_hiding_malformed() -> None:
    pro_bowl_events: list[JsonValue] = [
        _espn_event_json(
            _EspnEventSpec(
                event_id="401831718",
                kickoff_iso="2026-02-04T01:00:00Z",
                away_abbr="NFC",
                away_name="NFC",
                away_id="32",
                home_abbr="AFC",
                home_name="AFC",
                home_id="31",
                week=4,
                venue_id="11634",
                season_year=2025,
                season_type=3,
                competition_type_abbr="ALLSTAR",
            )
        ),
        _espn_event_json(
            _EspnEventSpec(
                event_id="401131046",
                kickoff_iso="2020-01-26T20:00:00Z",
                away_abbr="NFC",
                away_name="NFC All-Stars",
                away_id="32",
                home_abbr="AFC",
                home_name="AFC All-Stars",
                home_id="31",
                week=4,
                venue_id="4013",
                season_year=2019,
                season_type=3,
                competition_type_abbr=None,
            )
        ),
        _espn_event_json(
            _EspnEventSpec(
                event_id="400858208",
                kickoff_iso="2016-01-31T23:00:00Z",
                away_abbr="RIC",
                away_name="Team Rice",
                away_id="35",
                home_abbr="IRV",
                home_name="Team Irvin",
                home_id="36",
                week=4,
                venue_id="3610",
                season_year=2015,
                season_type=3,
                competition_type_abbr="ALLSTAR",
            )
        ),
    ]
    games, skips = nfl_games_and_skips_from_espn_scoreboard(
        {"events": pro_bowl_events}, "2026-02-03"
    )
    assert games == []
    assert [(s.event_id, s.reason) for s in skips] == [
        ("401831718", ESPN_NFL_SCOREBOARD_EXHIBITION_REASON),
        ("401131046", ESPN_NFL_SCOREBOARD_EXHIBITION_REASON),
        ("400858208", ESPN_NFL_SCOREBOARD_EXHIBITION_REASON),
    ]

    def _static_get(payload: dict[str, JsonValue]) -> JsonGet:
        def _get(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
            del url, params
            return payload

        return _get

    day_games, day_not_played = fetch_nfl_scoreboard_day(
        date(2026, 2, 3),
        _static_get({"events": [pro_bowl_events[0]]}),
    )
    assert day_games == []
    assert day_not_played == set()

    # Unknown non-exhibition teams and mixed real+conference matchups stay unparseable and raise.
    for bad_spec in (
        _EspnEventSpec(
            event_id="bad_unknown",
            kickoff_iso="2026-02-08T23:30:00Z",
            away_abbr="ZZZ",
            away_name="Unknown Away",
            away_id="998",
            home_abbr="QQQ",
            home_name="Unknown Home",
            home_id="999",
            season_type=3,
            competition_type_abbr="STD",
        ),
        _EspnEventSpec(
            event_id="bad_mixed_real",
            kickoff_iso="2026-02-08T23:30:00Z",
            away_abbr="SEA",
            away_name="Seattle Seahawks",
            away_id="26",
            home_abbr="AFC",
            home_name="AFC",
            home_id="31",
            season_type=3,
            competition_type_abbr="ALLSTAR",
        ),
        _EspnEventSpec(
            event_id="bad_mismatched_id",
            kickoff_iso="2026-02-03T20:00:00Z",
            away_abbr="NFC",
            away_name="NFC",
            away_id="32",
            home_abbr="AFC",
            home_name="AFC",
            home_id="17",
            season_type=3,
            competition_type_abbr=None,
        ),
    ):
        bad_payload: dict[str, JsonValue] = {"events": [_espn_event_json(bad_spec)]}
        _, bad_skips = nfl_games_and_skips_from_espn_scoreboard(bad_payload, "2026-02-08")
        assert [(s.event_id, s.reason) for s in bad_skips] == [
            (bad_spec.event_id, SCOREBOARD_EVENT_UNPARSEABLE_REASON)
        ]
        with pytest.raises(EspnNflScheduleFatigueError, match="unparseable event"):
            fetch_nfl_scoreboard_day(date(2026, 2, 8), _static_get(bad_payload))


def test_super_bowl_lx_unblocked_with_pro_bowl_in_lookback_and_hof_stadium_supported(
    tmp_path: Path, standalone_store_env: None
) -> None:
    hof_target = _nfl_game(
        "401772971",
        date(2025, 7, 31),
        "lac",
        "det",
        _GameSpec(season_type=1, week=1, venue_id="3718", neutral_site=True),
    )
    hof_fatigue = compute_nfl_game_schedule_fatigue(
        hof_target,
        observation_ts=hof_target.kickoff_utc - timedelta(hours=3),
        schedule_games=[],
    )
    assert hof_fatigue.roof_type == float(NflRoofType.OUTDOORS)
    assert hof_fatigue.surface == float(NflSurface.TURF)

    gamma_events: list[JsonValue] = [
        {
            "slug": "nfl-sea-ne-2026-02-08",
            "teams": [{"name": "Seattle Seahawks"}, {"name": "New England Patriots"}],
            "endDate": "2026-02-08T23:30:00Z",
        }
    ]
    scoreboards: dict[str, list[JsonValue]] = {
        "20260125": [
            _espn_event_json(
                _EspnEventSpec(
                    event_id="401772986",
                    kickoff_iso="2026-01-25T20:00:00Z",
                    away_abbr="BUF",
                    away_name="Buffalo Bills",
                    away_id="2",
                    home_abbr="NE",
                    home_name="New England Patriots",
                    home_id="17",
                    week=3,
                    venue_id="3738",
                    season_year=2025,
                    season_type=3,
                )
            ),
            _espn_event_json(
                _EspnEventSpec(
                    event_id="401772987",
                    kickoff_iso="2026-01-25T23:30:00Z",
                    away_abbr="LAR",
                    away_name="Los Angeles Rams",
                    away_id="14",
                    home_abbr="SEA",
                    home_name="Seattle Seahawks",
                    home_id="26",
                    week=3,
                    venue_id="3673",
                    season_year=2025,
                    season_type=3,
                )
            ),
        ],
        "20260203": [
            _espn_event_json(
                _EspnEventSpec(
                    event_id="401831718",
                    kickoff_iso="2026-02-04T01:00:00Z",
                    away_abbr="NFC",
                    away_name="NFC",
                    away_id="32",
                    home_abbr="AFC",
                    home_name="AFC",
                    home_id="31",
                    week=4,
                    venue_id="11634",
                    season_year=2025,
                    season_type=3,
                    competition_type_abbr="ALLSTAR",
                )
            )
        ],
        "20260208": [
            _espn_event_json(
                _EspnEventSpec(
                    event_id="401772988",
                    kickoff_iso="2026-02-08T23:30:00Z",
                    away_abbr="SEA",
                    away_name="Seattle Seahawks",
                    away_id="26",
                    home_abbr="NE",
                    home_name="New England Patriots",
                    home_id="17",
                    week=5,
                    venue_id="4738",
                    season_year=2025,
                    season_type=3,
                    neutral_site=True,
                )
            )
        ],
    }

    def fake_get(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nfl", "primaryTagId": 450, "tags": "100,450"}]
        if url.endswith("/events"):
            return [] if int(params.get("offset", "0")) > 0 else list(gamma_events)
        return {"events": scoreboards.get(params.get("dates", ""), [])}

    store = FieldStore(
        {d.name: d for d in nfl_schedule_fatigue_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    res = run_espn_nfl_schedule_fatigue_job(
        scope=FieldJobScope(
            store=store,
            catalog=_new_catalog(),
            instruments=["nfl"],
            start=date(2026, 2, 8),
            end=date(2026, 2, 8),
            write_mode=FieldSeriesWriteMode.INSERT_MISSING,
        ),
        ports=EspnNflScheduleFatiguePorts(
            get_json=fake_get,
            now=lambda: datetime(2026, 2, 8, 22, 0, tzinfo=UTC),
        ),
    )
    inst = "polymarket_sports:nfl-sea-ne-2026-02-08"
    assert res.games_ingested == (inst,)
    assert res.observations_written == len(ESPN_NFL_SCHEDULE_FATIGUE_FIELD_NAMES)

    grid_1m = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    asof = datetime(2026, 2, 8, 23, 0, tzinfo=UTC)
    assert_allclose(store.read_aligned(inst, ESPN_NFL_HOME_REST_DAYS, 1, grid_1m, asof), [14.0])
    assert_allclose(store.read_aligned(inst, ESPN_NFL_AWAY_REST_DAYS, 1, grid_1m, asof), [14.0])
    assert_allclose(store.read_aligned(inst, ESPN_NFL_HOME_IS_POST_BYE, 1, grid_1m, asof), [1.0])
    assert_allclose(store.read_aligned(inst, ESPN_NFL_AWAY_IS_POST_BYE, 1, grid_1m, asof), [1.0])
    assert_allclose(store.read_aligned(inst, ESPN_NFL_HOME_IS_SHORT_WEEK, 1, grid_1m, asof), [0.0])
    assert_allclose(store.read_aligned(inst, ESPN_NFL_AWAY_IS_SHORT_WEEK, 1, grid_1m, asof), [0.0])
    assert_allclose(store.read_aligned(inst, ESPN_NFL_IS_NEUTRAL_SITE, 1, grid_1m, asof), [1.0])
    assert_allclose(
        store.read_aligned(inst, ESPN_NFL_ROOF_TYPE, 1, grid_1m, asof),
        [float(NflRoofType.OUTDOORS)],
    )
    assert_allclose(
        store.read_aligned(inst, ESPN_NFL_SURFACE, 1, grid_1m, asof),
        [float(NflSurface.GRASS)],
    )


def test_rest_days_short_week_bye_and_preseason_pit_semantics() -> None:
    target = _nfl_game(
        "t1",
        date(2025, 10, 9),
        "phi",
        "nyg",
        _GameSpec(week=6, venue_id="3839", neutral_site=False),
    )
    obs_ts = target.kickoff_utc - timedelta(hours=3)
    schedule = [
        _nfl_game("p1", date(2025, 10, 5), "nyg", "no", _GameSpec(week=5)),
        _nfl_game("p2", date(2025, 9, 28), "phi", "tb", _GameSpec(week=4)),
        _nfl_game("pre1", date(2025, 10, 7), "phi", "dal", _GameSpec(season_type=1, week=4)),
        _nfl_game("fut1", date(2025, 10, 9), "dal", "was", _GameSpec(hour_utc=22, week=6)),
    ]
    res = compute_nfl_game_schedule_fatigue(target, observation_ts=obs_ts, schedule_games=schedule)
    assert res.home.rest_days == 4.0
    assert res.home.is_short_week == 1.0
    assert res.home.is_post_bye == 0.0

    assert res.away.rest_days == 11.0
    assert res.away.is_short_week == 0.0
    assert res.away.is_post_bye == 1.0

    assert res.is_neutral_site == 0.0
    assert res.roof_type == float(NflRoofType.OUTDOORS)
    assert res.surface == float(NflSurface.TURF)


def test_thu_to_next_sun_mini_bye_is_not_post_bye_and_opener_saturates() -> None:
    target = _nfl_game(
        "t2",
        date(2025, 10, 12),
        "kc",
        "lv",
        _GameSpec(week=6, venue_id="5534", neutral_site=True),
    )
    obs_ts = target.kickoff_utc - timedelta(hours=3)
    prior_thu = _nfl_game("p_thu", date(2025, 10, 2), "lv", "la", _GameSpec(week=5))
    res = compute_nfl_game_schedule_fatigue(
        target, observation_ts=obs_ts, schedule_games=[prior_thu]
    )
    assert res.home.rest_days == 10.0
    assert res.home.is_short_week == 0.0
    assert res.home.is_post_bye == 0.0

    assert res.away.rest_days == ESPN_NFL_REST_DAYS_CAP
    assert res.away.is_short_week == 0.0
    assert res.away.is_post_bye == 0.0

    assert res.is_neutral_site == 1.0
    assert res.roof_type == float(NflRoofType.OUTDOORS)
    assert res.surface == float(NflSurface.TURF)


def test_unsettled_prior_game_detected_and_invalid_obs_ts_rejected() -> None:
    target = _nfl_game("t1", date(2025, 10, 12), "buf", "kc", _GameSpec(week=6))
    unsettled = _nfl_game("u1", date(2025, 10, 5), "kc", "lv", _GameSpec(week=5, completed=False))
    assert has_unsettled_prior_nfl_game(
        "kc",
        target_et_date=target.et_date,
        target_kickoff_utc=target.kickoff_utc,
        schedule_games=[unsettled],
    )
    with pytest.raises(EspnNflScheduleFatigueError, match="exceeds kickoff_utc"):
        compute_nfl_game_schedule_fatigue(
            target,
            observation_ts=target.kickoff_utc + timedelta(minutes=1),
            schedule_games=[],
        )


def test_1m_bargrid_pit_alignment_zero_lookahead(
    tmp_path: Path, standalone_store_env: None
) -> None:
    defs = {d.name: d for d in nfl_schedule_fatigue_field_definitions()}
    store = FieldStore(
        defs,
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    inst = "polymarket_sports:nfl-phi-nyg-2025-10-12"
    kickoff = datetime(2025, 10, 12, 17, 0, tzinfo=UTC)
    obs_ts = kickoff - timedelta(hours=3)  # 14:00Z
    target = NflScheduleGame(
        espn_event_id="401772001",
        kickoff_utc=kickoff,
        et_date=date(2025, 10, 12),
        season_year=2025,
        season_type=2,
        week=6,
        completed=True,
        home_team_id="19",
        away_team_id="21",
        home_team_code="nyg",
        away_team_code="phi",
        neutral_site=True,
        venue_id="3970",  # State Farm Stadium: retractable_unknown + grass
    )
    prior_nyg = _nfl_game("p_nyg", date(2025, 10, 9), "nyg", "dal", _GameSpec(week=5))
    fatigue = compute_nfl_game_schedule_fatigue(
        target, observation_ts=obs_ts, schedule_games=[prior_nyg]
    )
    for field_name, obs in nfl_fatigue_field_observations(fatigue).items():
        store.append_many(inst, field_name, list(obs))

    grid_1m = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    # 1m before obs_ts: invisible (strict PIT zero lookahead).
    for field_name in ESPN_NFL_SCHEDULE_FATIGUE_FIELD_NAMES:
        val = store.read_aligned(inst, field_name, 1, grid_1m, obs_ts - timedelta(minutes=1))[0]
        assert math.isnan(val)

    for asof in (obs_ts, kickoff - timedelta(minutes=1), kickoff, kickoff + timedelta(hours=2)):
        assert_allclose(store.read_aligned(inst, ESPN_NFL_HOME_REST_DAYS, 1, grid_1m, asof), [3.0])
        assert_allclose(
            store.read_aligned(inst, ESPN_NFL_HOME_IS_SHORT_WEEK, 1, grid_1m, asof), [1.0]
        )
        assert_allclose(store.read_aligned(inst, ESPN_NFL_AWAY_REST_DAYS, 1, grid_1m, asof), [14.0])
        assert_allclose(store.read_aligned(inst, ESPN_NFL_IS_NEUTRAL_SITE, 1, grid_1m, asof), [1.0])
        assert_allclose(
            store.read_aligned(inst, ESPN_NFL_ROOF_TYPE, 1, grid_1m, asof),
            [float(NflRoofType.RETRACTABLE_UNKNOWN)],
        )
        assert_allclose(
            store.read_aligned(inst, ESPN_NFL_SURFACE, 1, grid_1m, asof),
            [float(NflSurface.GRASS)],
        )


def test_job_end_to_end_and_future_deferral_and_source_contract(
    tmp_path: Path, standalone_store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    gamma_events: list[JsonValue] = [
        {
            "slug": "nfl-lar-wsh-2025-10-12",  # ESPN LAR -> la, WSH -> was mismatch!
        },
        {
            "slug": "nfl-la-was-2025-10-12",
            "teams": [{"name": "Los Angeles Rams"}, {"name": "Washington Commanders"}],
            "endDate": "2025-10-12T17:00:00Z",
        },
        {
            "slug": "nfl-kc-buf-2025-10-13",
            "teams": [{"name": "Kansas City Chiefs"}, {"name": "Buffalo Bills"}],
            "endDate": "2025-10-13T23:15:00Z",
        },
    ]
    # Note: remove invalid slug from gamma fixture; test valid pair.
    valid_gamma = gamma_events[1:]
    scoreboards: dict[str, list[JsonValue]] = {
        "20251005": [
            _espn_event_json(
                _EspnEventSpec(
                    event_id="401",
                    kickoff_iso="2025-10-05T17:00:00Z",
                    away_abbr="SF",
                    away_name="San Francisco 49ers",
                    away_id="25",
                    home_abbr="LAR",
                    home_name="Los Angeles Rams",
                    home_id="14",
                    week=5,
                    venue_id="7065",
                )
            )
        ],
        "20251012": [
            _espn_event_json(
                _EspnEventSpec(
                    event_id="501",
                    kickoff_iso="2025-10-12T17:00:00Z",
                    away_abbr="LAR",
                    away_name="Los Angeles Rams",
                    away_id="14",
                    home_abbr="WSH",
                    home_name="Washington Commanders",
                    home_id="28",
                    week=6,
                    venue_id="3719",
                    state="post",
                )
            )
        ],
        "20251013": [
            _espn_event_json(
                _EspnEventSpec(
                    event_id="502",
                    kickoff_iso="2025-10-13T23:15:00Z",
                    away_abbr="KC",
                    away_name="Kansas City Chiefs",
                    away_id="12",
                    home_abbr="BUF",
                    home_name="Buffalo Bills",
                    home_id="2",
                    week=6,
                    venue_id="3883",
                    state="pre",
                )
            )
        ],
    }

    def fake_get(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nfl", "primaryTagId": 450, "tags": "100,450"}]
        if url.endswith("/events"):
            if int(params.get("offset", "0")) > 0:
                return []
            return list(valid_gamma)
        return {"events": scoreboards.get(params.get("dates", ""), [])}

    catalog = _new_catalog()
    store = FieldStore(
        {d.name: d for d in nfl_schedule_fatigue_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    # Run at 2025-10-12 16:00Z: 17:00Z game obs_ts (14:00Z) is eligible; 2025-10-13 game is future.
    ports = EspnNflScheduleFatiguePorts(
        get_json=fake_get,
        now=lambda: datetime(2025, 10, 12, 16, 0, tzinfo=UTC),
    )
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nfl"],
        start=date(2025, 10, 12),
        end=date(2025, 10, 13),
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )

    dry = run_espn_nfl_schedule_fatigue_job(scope=scope, dry_run=True, ports=ports)
    assert dry.dry_run is True
    assert dry.targets_discovered == 2

    res = run_espn_nfl_schedule_fatigue_job(scope=scope, dry_run=False, ports=ports)
    assert res.games_ingested == ("polymarket_sports:nfl-la-was-2025-10-12",)
    assert res.games_future_skipped == ("polymarket_sports:nfl-kc-buf-2025-10-13",)
    assert res.observations_written == len(ESPN_NFL_SCHEDULE_FATIGUE_FIELD_NAMES)
    avail = catalog.get_availability(
        ESPN_NFL_ROOF_TYPE,
        "polymarket_sports:nfl-la-was-2025-10-12",
        CLIENT_ESPN_NFL_SCHEDULE_FATIGUE,
    )
    assert avail is not None and avail.status is AvailabilityStatus.CACHED

    # Reject non-NFL instruments cleanly.
    with pytest.raises(SourceCannotServeInstrumentError):
        run_espn_nfl_schedule_fatigue_job(
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["polymarket_sports:nba-bos-nyk-2025-11-01"],
                start=date(2025, 11, 1),
                end=date(2025, 11, 1),
            ),
            ports=ports,
        )

    # Verify dry_run via IngestionSource entrypoint (with fixture HTTP transport).
    monkeypatch.setattr("rivus.adapters.espn.nfl_schedule_fatigue_job.bounded_json_get", fake_get)
    ctx = IngestionContext(
        store=store,
        catalog=catalog,
        clients=SharedClientPool(),
        ports=IngestionPorts(
            runners={CLIENT_ESPN_NFL_SCHEDULE_FATIGUE: run_source},
            instrument_lister=lambda _ac: (),
            mark_lister=lambda: (),
            build_producer_lease=MagicMock(),
            wallet_follow=MagicMock(),
            closure=MagicMock(),
            nport_basket_fetcher=MagicMock(),
        ),
        dry_run=True,
    )
    outcome = run_source(
        IngestionRequest(
            instruments=("nfl",),
            window=(date(2025, 10, 12), date(2025, 10, 13)),
            as_of=None,
        ),
        ctx,
    )
    assert outcome.observations_written == 0
