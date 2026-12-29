"""Unit, causal cutoff, 2024 vs 2025/2026 schema, and 1m BarGrid PIT tests for nflverse."""

from __future__ import annotations

import ast
import gzip
import math
from collections.abc import Iterator, Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pytest
from numpy.testing import assert_allclose

from rivus.adapters.nflverse.constant import (
    CLIENT_NFLVERSE_INJURIES,
    NFL_AWAY_DEF_OUT,
    NFL_AWAY_SKILL_OUT,
    NFL_AWAY_TOTAL_DOUBTFUL,
    NFL_AWAY_TOTAL_OUT,
    NFL_AWAY_TOTAL_QUESTIONABLE,
    NFL_HOME_OL_OUT,
    NFL_HOME_QB_OUT,
    NFL_HOME_QB_QUESTIONABLE,
    NFL_HOME_TOTAL_OUT,
    NFLVERSE_INJURIES_CLI_NAME,
    NFLVERSE_INJURIES_FIELD_NAMES,
)
from rivus.adapters.nflverse.errors import NflverseInjuriesFetchError, NflverseInjuriesParseError
from rivus.adapters.nflverse.injuries_fetch import (
    fetch_nflverse_injuries_csv,
    nflverse_injuries_release_url,
)
from rivus.adapters.nflverse.injuries_job import (
    NflverseInjuriesPorts,
    run_nflverse_injuries_job,
    run_source,
)
from rivus.adapters.nflverse.injuries_parser import (
    compute_nflverse_injury_observations,
    parse_nflverse_injuries_csv,
)
from rivus.adapters.nflverse.injuries_source import (
    SOURCE,
    nflverse_injuries_field_definitions,
)
from rivus.adapters.nflverse.types import NflverseInjuryTarget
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
from rivus.core.research.features.bar.grid import BarGrid
from tests.v3.fields.ingestion.conftest import InMemoryCatalogBackend

UTC = timezone.utc

_CSV_2024 = "\n".join(
    [
        "season,game_type,team,week,gsis_id,position,full_name,first_name,last_name,"
        "report_primary_injury,report_secondary_injury,report_status,practice_primary_injury,"
        "practice_secondary_injury,practice_status,date_modified",
        # Home KC QB Doubtful Wed -> updated Fri 19:00Z to Out
        "2024,REG,KC,2,00-1,QB,Patrick Mahomes,Patrick,Mahomes,Ankle,,Doubtful,"
        "Ankle,,Limited,2024-09-11T21:00:00Z",
        "2024,REG,KC,2,00-1,QB,Patrick Mahomes,Patrick,Mahomes,Ankle,,Out,"
        "Ankle,,DNP,2024-09-13T19:00:00Z",
        # Home KC OL Out on Fri 19:00Z
        "2024,REG,KC,2,00-2,T,Jawaan Taylor,Jawaan,Taylor,Knee,,Out,Knee,,DNP,2024-09-13T19:00:00Z",
        # Blank-whitespace position & 'Note' status must parse cleanly
        '2024,REG,KC,2,00-3,"\n    ",Reserve Guy,Reserve,Guy,Rest,,Note,,,Full,'
        "2024-09-13T19:00:00Z",
        # Away CIN Skill & Def on Fri 20:00Z (<= Sun 20:25Z - 2h = 18:25Z)
        "2024,REG,CIN,2,00-4,WR,Tee Higgins,Tee,Higgins,Hamstring,,Out,"
        "Hamstring,,DNP,2024-09-13T20:00:00Z",
        "2024,REG,CIN,2,00-5,CB,Cam Taylor-Britt,Cam,Taylor-Britt,Knee,,Questionable,"
        "Knee,,Limited,2024-09-13T20:00:00Z",
        # POST-CUTOFF LEAK (> 18:25:00Z): row at 18:25:01Z MUST BE DROPPED
        "2024,REG,CIN,2,00-6,DE,Trey Hendrickson,Trey,Hendrickson,Back,,Out,"
        "Back,,DNP,2024-09-15T18:25:01Z",
    ]
)

_CSV_2025_NO_DM = "\n".join(
    [
        "season,season_type,game_type,team,week,gsis_id,position,full_name,first_name,last_name,"
        "report_primary_injury,report_secondary_injury,report_status,practice_primary_injury,"
        "practice_secondary_injury,practice_status",
        "2025,REG,REG,KC,10,00-10,QB,Patrick Mahomes,Patrick,Mahomes,Hip,,Questionable,,,Limited",
        "2025,REG,REG,KC,10,00-11,C,Creed Humphrey,Creed,Humphrey,Ankle,,Out,,,DNP",
        "2025,REG,REG,BUF,10,00-12,RB,James Cook,James,Cook,Toe,,Out,,,DNP",
        "2025,REG,REG,BUF,10,00-13,LB,Matt Milano,Matt,Milano,Groin,,Out,,,DNP",
        "2025,REG,REG,BUF,10,00-14,WR,Khalil Shakir,Khalil,Shakir,Ankle,,Doubtful,,,DNP",
        # Playoff Super Bowl row
        "2025,POST,SB,PHI,22,00-20,WR,A.J. Brown,A.J.,Brown,Knee,,Out,,,DNP",
    ]
)


def _new_catalog() -> FieldCatalogStore:
    return FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))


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


def test_source_and_wed_fri_sat_capture_window_contract() -> None:
    assert SOURCE.client == CLIENT_NFLVERSE_INJURIES
    assert SOURCE.cli_name == NFLVERSE_INJURIES_CLI_NAME
    assert SOURCE.schedule is SchedulePolicy.BACKFILL_AND_DAILY
    assert SOURCE.request_key is RequestKey.SOURCE_OWNED
    assert SOURCE.owned_scope == ("nfl",)
    assert len(SOURCE.capture_windows) == 1
    win = SOURCE.capture_windows[0]
    assert win.weekdays_utc == frozenset({2, 4, 5})
    assert win.hour_utc == 21
    assert win.minute_utc == 30
    assert win.matches_utc(2, 21, 30) is True  # Wed 21:30Z
    assert win.matches_utc(4, 21, 32) is True  # Fri 21:32Z
    assert win.matches_utc(5, 21, 34) is True  # Sat 21:34Z
    assert win.matches_utc(6, 21, 30) is False  # Sun not scheduled

    defs = nflverse_injuries_field_definitions()
    assert tuple(d.name for d in defs) == NFLVERSE_INJURIES_FIELD_NAMES
    for defn in defs:
        assert defn.cadence is FieldCadence.EVENT
        assert defn.alignment_policy is AlignmentPolicy.FFILL
        assert defn.carry is UNBOUNDED_CARRY
        assert defn.name in EVENT_FIELD_MAX_AGE_DAYS
        freshness_policy_for(defn)


def test_2024_date_modified_stamps_exact_ts_and_drops_post_cutoff_leaks(
    tmp_path: Path, standalone_store_env: None
) -> None:
    rows = parse_nflverse_injuries_csv(_CSV_2024)
    kickoff = datetime(2024, 9, 15, 20, 25, tzinfo=UTC)
    target = NflverseInjuryTarget(
        instrument_id="polymarket_sports:nfl-cin-kc-2024-09-15",
        slug="nfl-cin-kc-2024-09-15",
        espn_event_id="401671601",
        away_team="CIN",
        home_team="KC",
        kickoff_utc=kickoff,
        season_year=2024,
        season_type=2,
        week=2,
    )
    obs_by_field = compute_nflverse_injury_observations(
        target,
        rows,
        observed_at=datetime(2024, 9, 16, 0, 0, tzinfo=UTC),
    )
    # 3 distinct pre-cutoff timestamps: Wed 21:00Z, Fri 19:00Z, Fri 20:00Z. 18:25:01Z DROPPED!
    qb_out = obs_by_field[NFL_HOME_QB_OUT]
    assert [o.timestamp for o in qb_out] == [
        datetime(2024, 9, 11, 21, 0, tzinfo=UTC),
        datetime(2024, 9, 13, 19, 0, tzinfo=UTC),
        datetime(2024, 9, 13, 20, 0, tzinfo=UTC),
    ]
    assert [o.value for o in qb_out] == [0.0, 1.0, 1.0]
    assert [o.value for o in obs_by_field[NFL_HOME_QB_QUESTIONABLE]] == [1.0, 0.0, 0.0]
    assert [o.value for o in obs_by_field[NFL_HOME_OL_OUT]] == [0.0, 1.0, 1.0]
    assert [o.value for o in obs_by_field[NFL_AWAY_DEF_OUT]] == [0.0, 0.0, 0.0]
    assert [o.value for o in obs_by_field[NFL_AWAY_SKILL_OUT]] == [0.0, 0.0, 1.0]
    assert [o.value for o in obs_by_field[NFL_AWAY_TOTAL_QUESTIONABLE]] == [0.0, 0.0, 1.0]

    # Check 1m BarGrid progressive visibility across Wed/Fri and invariance across cutoff/kickoff.
    defs = {d.name: d for d in nflverse_injuries_field_definitions()}
    store = FieldStore(
        defs,
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    for field_name, obs in obs_by_field.items():
        store.append_many(target.instrument_id, field_name, list(obs))

    grid_1m = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    wed = datetime(2024, 9, 11, 21, 0, tzinfo=UTC)
    assert math.isnan(
        store.read_aligned(
            target.instrument_id, NFL_HOME_QB_OUT, 1, grid_1m, wed - timedelta(minutes=1)
        )[0]
    )
    assert_allclose(
        store.read_aligned(target.instrument_id, NFL_HOME_QB_OUT, 1, grid_1m, wed), [0.0]
    )
    assert_allclose(
        store.read_aligned(target.instrument_id, NFL_HOME_QB_QUESTIONABLE, 1, grid_1m, wed), [1.0]
    )
    # At kickoff - 2h + 10m (after dropped 18:25:01Z leak): away_def_out MUST stay 0.0.
    assert_allclose(
        store.read_aligned(
            target.instrument_id, NFL_AWAY_DEF_OUT, 1, grid_1m, kickoff - timedelta(minutes=90)
        ),
        [0.0],
    )
    assert_allclose(
        store.read_aligned(target.instrument_id, NFL_HOME_QB_OUT, 1, grid_1m, kickoff), [1.0]
    )


def test_2025_2026_no_date_modified_backfill_and_live_capture_timestamps() -> None:
    rows = parse_nflverse_injuries_csv(_CSV_2025_NO_DM)
    kickoff = datetime(2025, 11, 9, 18, 0, tzinfo=UTC)
    cutoff = kickoff - timedelta(hours=2)  # 16:00Z
    target = NflverseInjuryTarget(
        instrument_id="polymarket_sports:nfl-buf-kc-2025-11-09",
        slug="nfl-buf-kc-2025-11-09",
        espn_event_id="401772701",
        away_team="BUF",
        home_team="KC",
        kickoff_utc=kickoff,
        season_year=2025,
        season_type=2,
        week=10,
    )

    # Historical backfill (post-cutoff observed_at) -> strictly stamped at kickoff - 2h.
    backfill_obs = compute_nflverse_injury_observations(
        target, rows, observed_at=kickoff + timedelta(days=1)
    )
    for field_name in NFLVERSE_INJURIES_FIELD_NAMES:
        assert len(backfill_obs[field_name]) == 1
        assert backfill_obs[field_name][0].timestamp == cutoff

    assert backfill_obs[NFL_HOME_QB_OUT][0].value == 0.0
    assert backfill_obs[NFL_HOME_QB_QUESTIONABLE][0].value == 1.0
    assert backfill_obs[NFL_HOME_OL_OUT][0].value == 1.0
    assert backfill_obs[NFL_AWAY_SKILL_OUT][0].value == 1.0
    assert backfill_obs[NFL_AWAY_DEF_OUT][0].value == 1.0
    assert backfill_obs[NFL_AWAY_TOTAL_OUT][0].value == 2.0
    assert backfill_obs[NFL_AWAY_TOTAL_DOUBTFUL][0].value == 1.0
    assert backfill_obs[NFL_AWAY_TOTAL_QUESTIONABLE][0].value == 0.0

    # Live Wed 21:30Z capture (observed_at < kickoff - 2h) -> exact capture timestamp.
    live_wed = datetime(2025, 11, 5, 21, 30, tzinfo=UTC)
    live_obs = compute_nflverse_injury_observations(target, rows, observed_at=live_wed)
    assert live_obs[NFL_HOME_OL_OUT][0].timestamp == live_wed

    # Unpublished week -> empty series (zero fabricated zeros).
    unpub_target = NflverseInjuryTarget(
        instrument_id="polymarket_sports:nfl-buf-kc-2025-11-16",
        slug="nfl-buf-kc-2025-11-16",
        espn_event_id="401772799",
        away_team="BUF",
        home_team="KC",
        kickoff_utc=datetime(2025, 11, 16, 18, 0, tzinfo=UTC),
        season_year=2025,
        season_type=2,
        week=11,
    )
    assert (
        compute_nflverse_injury_observations(unpub_target, rows, observed_at=live_wed)[
            NFL_HOME_TOTAL_OUT
        ]
        == ()
    )

    # Playoff Super Bowl match (ESPN season_type=3, week=5 -> SB).
    sb_target = NflverseInjuryTarget(
        instrument_id="polymarket_sports:nfl-phi-kc-2026-02-08",
        slug="nfl-phi-kc-2026-02-08",
        espn_event_id="401773000",
        away_team="PHI",
        home_team="KC",
        kickoff_utc=datetime(2026, 2, 8, 23, 30, tzinfo=UTC),
        season_year=2025,
        season_type=3,
        week=5,
    )
    sb_obs = compute_nflverse_injury_observations(
        sb_target, rows, observed_at=datetime(2026, 2, 9, 5, 0, tzinfo=UTC)
    )
    assert sb_obs[NFL_AWAY_SKILL_OUT][0].value == 1.0
    assert sb_obs[NFL_AWAY_SKILL_OUT][0].timestamp == datetime(2026, 2, 8, 21, 30, tzinfo=UTC)


def test_parse_validation_rejects_malformed_csv_and_naive_timestamps() -> None:
    with pytest.raises(NflverseInjuriesParseError, match="missing required columns"):
        parse_nflverse_injuries_csv("season,team\n2025,KC\n")
    with pytest.raises(NflverseInjuriesParseError, match="Malformed nflverse timestamp"):
        parse_nflverse_injuries_csv(
            "season,game_type,team,week,position,report_status,date_modified\n"
            "2024,REG,KC,1,QB,Out,not-a-timestamp\n"
        )


def test_job_end_to_end_and_live_wed_capture(
    tmp_path: Path, standalone_store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    gamma_events: list[JsonValue] = [
        {
            "slug": "nfl-buf-kc-2025-11-09",
            "teams": [{"name": "Buffalo Bills"}, {"name": "Kansas City Chiefs"}],
            "endDate": "2025-11-09T18:00:00Z",
        }
    ]
    scoreboard_ev: list[JsonValue] = [
        {
            "id": "401772701",
            "date": "2025-11-09T18:00:00Z",
            "season": {"year": 2025, "type": 2},
            "week": {"number": 10},
            "status": {"type": {"state": "pre", "completed": False, "name": "PRE"}},
            "competitions": [
                {
                    "id": "401772701",
                    "date": "2025-11-09T18:00:00Z",
                    "status": {"type": {"state": "pre", "completed": False, "name": "PRE"}},
                    "competitors": [
                        {
                            "homeAway": "home",
                            "team": {
                                "id": "12",
                                "abbreviation": "KC",
                                "displayName": "Kansas City Chiefs",
                            },
                        },
                        {
                            "homeAway": "away",
                            "team": {
                                "id": "2",
                                "abbreviation": "BUF",
                                "displayName": "Buffalo Bills",
                            },
                        },
                    ],
                }
            ],
        }
    ]

    def fake_get(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nfl", "primaryTagId": 450, "tags": "100,450"}]
        if url.endswith("/events"):
            return [] if int(params.get("offset", "0")) > 0 else list(gamma_events)
        return {"events": scoreboard_ev if params.get("dates") == "20251109" else []}

    fetched_seasons: list[int] = []

    def fake_csv(season: int) -> str:
        fetched_seasons.append(season)
        return _CSV_2025_NO_DM if season == 2025 else ""

    catalog = _new_catalog()
    store = FieldStore(
        {d.name: d for d in nflverse_injuries_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    wed_capture_ts = datetime(2025, 11, 5, 21, 30, tzinfo=UTC)
    ports = NflverseInjuriesPorts(
        get_json=fake_get,
        fetch_season_csv=fake_csv,
        now=lambda: wed_capture_ts,
    )
    # Capture window on Wed 2025-11-05 must discover upcoming Sun 2025-11-09 game!
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nfl"],
        start=date(2025, 11, 4),
        end=date(2025, 11, 5),
        write_mode=FieldSeriesWriteMode.APPEND_NEWER,
    )
    res = run_nflverse_injuries_job(scope=scope, dry_run=False, ports=ports)
    assert fetched_seasons == [2025]
    assert res.games_ingested == ("polymarket_sports:nfl-buf-kc-2025-11-09",)
    assert res.observations_written == len(NFLVERSE_INJURIES_FIELD_NAMES)
    avail = catalog.get_availability(
        NFL_HOME_OL_OUT, "polymarket_sports:nfl-buf-kc-2025-11-09", CLIENT_NFLVERSE_INJURIES
    )
    assert avail is not None and avail.status is AvailabilityStatus.CACHED
    grid_1m = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
    assert math.isnan(
        store.read_aligned(
            "polymarket_sports:nfl-buf-kc-2025-11-09",
            NFL_HOME_OL_OUT,
            1,
            grid_1m,
            wed_capture_ts - timedelta(minutes=1),
        )[0]
    )
    assert_allclose(
        store.read_aligned(
            "polymarket_sports:nfl-buf-kc-2025-11-09",
            NFL_HOME_OL_OUT,
            1,
            grid_1m,
            wed_capture_ts,
        ),
        [1.0],
    )

    with pytest.raises(SourceCannotServeInstrumentError):
        run_nflverse_injuries_job(
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["polymarket_sports:nba-bos-nyk-2025-11-05"],
                start=date(2025, 11, 5),
                end=date(2025, 11, 5),
            ),
            ports=ports,
        )

    monkeypatch.setattr("rivus.adapters.nflverse.injuries_job.bounded_json_get", fake_get)
    monkeypatch.setattr(
        "rivus.adapters.nflverse.injuries_job.fetch_nflverse_injuries_csv", fake_csv
    )
    ctx = IngestionContext(
        store=store,
        catalog=catalog,
        clients=SharedClientPool(),
        ports=IngestionPorts(
            runners={CLIENT_NFLVERSE_INJURIES: run_source},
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
            window=(date(2025, 11, 4), date(2025, 11, 5)),
            as_of=None,
        ),
        ctx,
    )
    assert outcome.observations_written == 0


def test_strict_ban_zero_espn_summary_injuries_reads() -> None:
    root = Path(__file__).resolve().parents[3]
    for folder in (root / "rivus" / "adapters" / "espn", root / "rivus" / "adapters" / "nflverse"):
        is_espn = folder.name == "espn"
        for py_file in sorted(folder.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "injuries":
                    raise AssertionError(f"Forbidden '.injuries' attribute access in {py_file}")
                if not is_espn:
                    continue
                if isinstance(node, ast.Subscript):
                    sl = node.slice
                    if isinstance(sl, ast.Constant) and sl.value == "injuries":
                        raise AssertionError(f"Forbidden summary['injuries'] in {py_file}")
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr == "get" and node.args:
                        arg0 = node.args[0]
                        if isinstance(arg0, ast.Constant) and arg0.value == "injuries":
                            raise AssertionError(f"Forbidden .get('injuries') in {py_file}")


class _StubFetchResponse:
    def __init__(
        self,
        *,
        status_code: int,
        url: str,
        body: bytes = b"",
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.url = url
        self._body = body
        self.headers = dict(headers or {})
        self.closed = False

    def iter_content(self, chunk_size: int = 65536) -> Iterator[bytes]:
        for idx in range(0, len(self._body), chunk_size):
            yield self._body[idx : idx + chunk_size]

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize("bad_season", [True, False, 0, -1, 1999, 2008, 2101, "2024", None])
def test_fetch_rejects_invalid_season_upfront(bad_season: object) -> None:
    with pytest.raises(NflverseInjuriesFetchError, match="Invalid nflverse NFL season"):
        nflverse_injuries_release_url(cast(int, bad_season))
    with pytest.raises(NflverseInjuriesFetchError, match="Invalid nflverse NFL season"):
        fetch_nflverse_injuries_csv(cast(int, bad_season))


def test_fetch_validates_redirects_and_allows_github_cdn(monkeypatch: pytest.MonkeyPatch) -> None:
    requested: list[tuple[str, bool]] = []
    payload_bytes = gzip.compress(_CSV_2025_NO_DM.encode("utf-8"))

    def fake_get_allowed(
        url: str, *, timeout: float, stream: bool, allow_redirects: bool, headers: Mapping[str, str]
    ) -> _StubFetchResponse:
        del timeout, stream, headers
        requested.append((url, allow_redirects))
        if len(requested) == 1:
            return _StubFetchResponse(
                status_code=302,
                url=url,
                headers={
                    "Location": "https://objects.githubusercontent.com/assets/injuries_2025.csv.gz"
                },
            )
        return _StubFetchResponse(status_code=200, url=url, body=payload_bytes)

    monkeypatch.setattr("rivus.adapters.nflverse.injuries_fetch.requests.get", fake_get_allowed)
    csv_text = fetch_nflverse_injuries_csv(2025)
    assert "Patrick Mahomes" in csv_text
    assert [r[1] for r in requested] == [False, False]
    assert requested[1][0].startswith("https://objects.githubusercontent.com/")

    for evil_target in (
        "https://evil.example.com/injuries.csv.gz",
        "http://objects.githubusercontent.com/injuries.csv.gz",
        "https://user:pass@objects.githubusercontent.com/injuries.csv.gz",
    ):

        def fake_get_evil(
            url: str,
            *,
            timeout: float,
            stream: bool,
            allow_redirects: bool,
            headers: Mapping[str, str],
            _target: str = evil_target,
        ) -> _StubFetchResponse:
            del timeout, stream, allow_redirects, headers
            return _StubFetchResponse(status_code=302, url=url, headers={"Location": _target})

        monkeypatch.setattr("rivus.adapters.nflverse.injuries_fetch.requests.get", fake_get_evil)
        with pytest.raises(NflverseInjuriesFetchError, match="Disallowed nflverse URL"):
            fetch_nflverse_injuries_csv(2025)


def test_fetch_bounds_gzip_decompression_size(monkeypatch: pytest.MonkeyPatch) -> None:
    bomb_bytes = gzip.compress(("X" * 4096).encode("utf-8"))

    def fake_get(
        url: str, *, timeout: float, stream: bool, allow_redirects: bool, headers: Mapping[str, str]
    ) -> _StubFetchResponse:
        del timeout, stream, allow_redirects, headers
        return _StubFetchResponse(status_code=200, url=url, body=bomb_bytes)

    monkeypatch.setattr("rivus.adapters.nflverse.injuries_fetch.requests.get", fake_get)
    with pytest.raises(NflverseInjuriesFetchError, match="decompressed payload exceeded"):
        fetch_nflverse_injuries_csv(2025, max_decompressed_bytes=512)

    ok_text = fetch_nflverse_injuries_csv(2025, max_decompressed_bytes=4096)
    assert len(ok_text) == 4096

    def fake_get_truncated(
        url: str, *, timeout: float, stream: bool, allow_redirects: bool, headers: Mapping[str, str]
    ) -> _StubFetchResponse:
        del timeout, stream, allow_redirects, headers
        return _StubFetchResponse(status_code=200, url=url, body=bomb_bytes[:-4])

    monkeypatch.setattr("rivus.adapters.nflverse.injuries_fetch.requests.get", fake_get_truncated)
    with pytest.raises(NflverseInjuriesFetchError, match="Corrupt gzip payload"):
        fetch_nflverse_injuries_csv(2025, max_decompressed_bytes=8192)
