"""Unit, property, PIT, and 15s BarGrid tests for ESPN NBA schedule fatigue (Package B)."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NBA_SCHEDULE_FATIGUE,
    ESPN_NBA_AWAY_GAMES_IN_4_NIGHTS,
    ESPN_NBA_AWAY_IS_B2B,
    ESPN_NBA_AWAY_REST_DAYS,
    ESPN_NBA_HOME_GAMES_IN_4_NIGHTS,
    ESPN_NBA_HOME_IS_B2B,
    ESPN_NBA_HOME_REST_DAYS,
    ESPN_NBA_REST_DAYS_CAP,
    ESPN_NBA_SCHEDULE_FATIGUE_CLI_NAME,
    ESPN_NBA_SCHEDULE_FATIGUE_FIELD_NAMES,
)
from rivus.adapters.espn.errors import EspnNbaScheduleFatigueError
from rivus.adapters.espn.nba_schedule_fatigue import (
    NbaScheduleGame,
    compute_nba_game_schedule_fatigue,
    fatigue_field_observations,
    has_unsettled_prior_game,
)
from rivus.adapters.espn.nba_schedule_fatigue_job import (
    EspnNbaScheduleFatiguePorts,
    run_espn_nba_schedule_fatigue_job,
    run_source,
)
from rivus.adapters.espn.nba_schedule_fatigue_source import (
    SOURCE,
    nba_schedule_fatigue_field_definitions,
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
from rivus.core.market_data.fields.constant import EVENT_FIELD_MAX_AGE_DAYS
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
from rivus.core.prediction_markets.data.nba_schedule_constant import NbaGameStatus, NbaGameType
from rivus.core.research.features.bar.grid import BarGrid
from tests.v3.fields.ingestion.conftest import InMemoryCatalogBackend

UTC = timezone.utc


class _InMemoryCoverageLedger:
    """Minimal standalone coverage ledger for FieldStore tests (zero Product dependency)."""

    def __init__(self) -> None:
        self._pins: dict[str, SeriesPin] = {}
        self._intervals: dict[tuple[str, int], list[CoverageInterval]] = {}
        self._contents: dict[str, SeriesContent] = {}

    def content_of(self, series_keys: Sequence[str]) -> dict[str, SeriesContent]:
        return {k: self._contents[k] for k in series_keys if k in self._contents}

    def record_content(self, series_key: str, content: SeriesContent) -> None:
        self._contents[series_key] = content

    def swap_content(
        self, series_key: str, expected: SeriesContent | None, content: SeriesContent
    ) -> bool:
        if self._contents.get(series_key) != expected:
            return False
        self._contents[series_key] = content
        return True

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
            raise UnrecordableCoverageError("a recorded interval names its vendor")
        ensure_recordable(series_key, interval, now)
        pin = self.pin(series_key, interval.vendor, convention)
        held = self._intervals.setdefault((series_key, pin.epoch), [])
        touching = [iv for iv in held if iv.kind is interval.kind and iv.touches(interval)]
        merged = merge_interval(touching, interval)
        self._intervals[(series_key, pin.epoch)] = [iv for iv in held if iv not in touching] + [
            merged
        ]
        return pin


@pytest.fixture(autouse=True)
def _standalone_ledger_and_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    ledger = _InMemoryCoverageLedger()
    monkeypatch.setattr("rivus.core.market_data.coverage_ledger_hook._factory", lambda: ledger)
    existing = dict(source_registry._sources) if source_registry._sources is not None else {}
    monkeypatch.setattr(source_registry, "_sources", {**existing, SOURCE.client: SOURCE})
    yield


def _new_catalog() -> FieldCatalogStore:
    return FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))


@dataclass(frozen=True)
class _EventSpec:
    event_id: str
    kickoff_iso: str
    home_abbr: str
    home_short: str
    away_abbr: str
    away_short: str
    state: str = "post"
    completed: bool | None = None
    season_type: int = 2
    comp_type: str = "STD"


def _sched_game(
    event_id: str,
    et_day: date,
    matchup: tuple[str, str],
    *,
    status: NbaGameStatus = NbaGameStatus.FINAL,
    game_type: NbaGameType = NbaGameType.REGULAR,
) -> NbaScheduleGame:
    away, home = matchup
    # Default tipoff: 19:30 ET == 00:30 UTC the following calendar day.
    ts = datetime(et_day.year, et_day.month, et_day.day, 0, 30, tzinfo=UTC) + timedelta(days=1)
    return NbaScheduleGame(
        espn_event_id=event_id,
        et_date=et_day,
        tipoff_utc=ts,
        home_tricode=home,
        away_tricode=away,
        status=status,
        game_type=game_type,
    )


def _espn_event_payload(spec: _EventSpec) -> dict[str, JsonValue]:
    is_completed = (spec.state == "post") if spec.completed is None else spec.completed
    return {
        "id": spec.event_id,
        "date": spec.kickoff_iso,
        "season": {"type": spec.season_type},
        "status": {
            "type": {
                "name": "STATUS_FINAL" if is_completed else "STATUS_SCHEDULED",
                "state": spec.state,
                "completed": is_completed,
            }
        },
        "competitions": [
            {
                "type": {"abbreviation": spec.comp_type},
                "competitors": [
                    {
                        "homeAway": "home",
                        "score": "112" if is_completed else "0",
                        "team": {
                            "abbreviation": spec.home_abbr,
                            "shortDisplayName": spec.home_short,
                        },
                    },
                    {
                        "homeAway": "away",
                        "score": "104" if is_completed else "0",
                        "team": {
                            "abbreviation": spec.away_abbr,
                            "shortDisplayName": spec.away_short,
                        },
                    },
                ],
            }
        ],
    }


def test_source_manifest_and_field_definitions_contract() -> None:
    assert SOURCE.client == CLIENT_ESPN_NBA_SCHEDULE_FATIGUE
    assert SOURCE.cli_name == ESPN_NBA_SCHEDULE_FATIGUE_CLI_NAME
    assert SOURCE.schedule is SchedulePolicy.BACKFILL_AND_DAILY
    assert SOURCE.request_key is RequestKey.SOURCE_OWNED
    assert SOURCE.owned_scope == ("nba",)
    assert SOURCE.credentials == ()
    assert SOURCE.dry_run_backfill is True
    assert SOURCE.lists_own_instruments is True
    assert SOURCE.serves_older_rows is False
    assert SOURCE.intraday is False
    assert SOURCE.refresh is not None
    assert SOURCE.refresh.cadence is FieldCadence.EVENT

    defs = nba_schedule_fatigue_field_definitions()
    assert tuple(d.name for d in defs) == ESPN_NBA_SCHEDULE_FATIGUE_FIELD_NAMES
    for defn in defs:
        assert defn.cadence is FieldCadence.EVENT
        assert defn.alignment_policy is AlignmentPolicy.FFILL
        assert defn.name in EVENT_FIELD_MAX_AGE_DAYS
        policy = freshness_policy_for(defn)
        assert policy.live_capable is True
        assert policy.max_age_days is None


def test_compute_schedule_fatigue_exact_values_boundaries_and_cap() -> None:
    target_day = date(2025, 11, 15)
    target = _sched_game("401810083", target_day, ("MEM", "CLE"))
    obs_ts = target.tipoff_utc - timedelta(hours=3)

    history = [
        # CLE (home): played d-1 (B2B), d-4 (inside 4-night window), and d-5 (outside 4-night!).
        _sched_game("101", target_day - timedelta(days=1), ("CLE", "TOR")),
        _sched_game("102", target_day - timedelta(days=4), ("BOS", "CLE")),
        _sched_game("103", target_day - timedelta(days=5), ("CLE", "MIA")),
        # Duplicate event id must not double-count.
        _sched_game("102", target_day - timedelta(days=4), ("BOS", "CLE")),
        # MEM (away): played d-3 (cup final) and d-6; plus a preseason game on d-1 (ignored!)
        # and an All-Star game on d-1 (ignored!) and a future game on d+1 (ignored!).
        _sched_game(
            "201",
            target_day - timedelta(days=3),
            ("MEM", "SAS"),
            game_type=NbaGameType.CUP_FINAL,
        ),
        _sched_game("202", target_day - timedelta(days=6), ("DAL", "MEM")),
        _sched_game(
            "203",
            target_day - timedelta(days=1),
            ("MEM", "HOU"),
            game_type=NbaGameType.PRESEASON,
        ),
        _sched_game(
            "204",
            target_day - timedelta(days=1),
            ("MEM", "LAL"),
            game_type=NbaGameType.ALL_STAR,
        ),
        _sched_game("205", target_day + timedelta(days=1), ("MEM", "DEN")),
        # Target game itself (same ET day) must never count.
        target,
    ]

    fatigue = compute_nba_game_schedule_fatigue(
        target, observation_ts=obs_ts, schedule_games=history
    )
    assert fatigue.observation_ts == obs_ts
    assert fatigue.observation_ts < fatigue.tipoff_utc

    assert_allclose(fatigue.home.rest_days, 1.0)
    assert_allclose(fatigue.home.is_b2b, 1.0)
    assert_allclose(fatigue.home.games_in_4_nights, 2.0)

    assert_allclose(fatigue.away.rest_days, 3.0)
    assert_allclose(fatigue.away.is_b2b, 0.0)
    assert_allclose(fatigue.away.games_in_4_nights, 1.0)

    # Season opener / >= 7-day layoff saturates cleanly at ESPN_NBA_REST_DAYS_CAP (7.0).
    opener = _sched_game("401800001", date(2025, 10, 21), ("HOU", "OKC"))
    opener_fatigue = compute_nba_game_schedule_fatigue(
        opener,
        observation_ts=opener.tipoff_utc - timedelta(hours=3),
        schedule_games=[
            _sched_game(
                "pre1",
                date(2025, 10, 20),
                ("HOU", "OKC"),
                game_type=NbaGameType.PRESEASON,
            ),
            # 10-day layoff game outside the 7-day cap window also saturates at 7.0.
            _sched_game("old1", date(2025, 10, 11), ("OKC", "DAL")),
        ],
    )
    assert_allclose(opener_fatigue.home.rest_days, ESPN_NBA_REST_DAYS_CAP)
    assert_allclose(opener_fatigue.home.is_b2b, 0.0)
    assert_allclose(opener_fatigue.home.games_in_4_nights, 0.0)
    assert_allclose(opener_fatigue.away.rest_days, ESPN_NBA_REST_DAYS_CAP)
    assert_allclose(opener_fatigue.away.is_b2b, 0.0)
    assert_allclose(opener_fatigue.away.games_in_4_nights, 0.0)


def test_compute_schedule_fatigue_refuses_non_pit_or_naive_timestamps() -> None:
    target = _sched_game("401810083", date(2025, 11, 15), ("MEM", "CLE"))
    with pytest.raises(EspnNbaScheduleFatigueError, match="strictly before"):
        compute_nba_game_schedule_fatigue(
            target, observation_ts=target.tipoff_utc, schedule_games=()
        )
    with pytest.raises(EspnNbaScheduleFatigueError, match="tz-aware UTC"):
        compute_nba_game_schedule_fatigue(
            target,
            observation_ts=datetime(2025, 11, 15, 21, 0),
            schedule_games=(),
        )


@settings(max_examples=60)
@given(
    home_offsets=st.sets(st.integers(min_value=1, max_value=12), max_size=8),
    away_offsets=st.sets(st.integers(min_value=1, max_value=12), max_size=8),
    future_offsets=st.sets(st.integers(min_value=0, max_value=5), max_size=4),
)
def test_schedule_fatigue_invariants_and_zero_future_leakage(
    home_offsets: set[int],
    away_offsets: set[int],
    future_offsets: set[int],
) -> None:
    target_day = date(2026, 1, 15)
    target = _sched_game("9000", target_day, ("BOS", "NYK"))
    obs_ts = target.tipoff_utc - timedelta(hours=3)

    past_games: list[NbaScheduleGame] = []
    for idx, off in enumerate(sorted(home_offsets)):
        past_games.append(_sched_game(f"h{idx}", target_day - timedelta(days=off), ("MIA", "NYK")))
    for idx, off in enumerate(sorted(away_offsets)):
        past_games.append(_sched_game(f"a{idx}", target_day - timedelta(days=off), ("BOS", "PHI")))

    future_games = [
        _sched_game(f"f{idx}", target_day + timedelta(days=off), ("BOS", "NYK"))
        for idx, off in enumerate(sorted(future_offsets))
    ]

    base = compute_nba_game_schedule_fatigue(
        target, observation_ts=obs_ts, schedule_games=past_games
    )
    with_future = compute_nba_game_schedule_fatigue(
        target, observation_ts=obs_ts, schedule_games=[*past_games, *future_games]
    )

    assert base == with_future
    for side in (base.home, base.away):
        assert 1.0 <= side.rest_days <= ESPN_NBA_REST_DAYS_CAP
        assert side.is_b2b in (0.0, 1.0)
        assert (side.is_b2b == 1.0) == (side.rest_days == 1.0)
        assert 0.0 <= side.games_in_4_nights <= 4.0
        if side.games_in_4_nights == 0.0:
            assert side.rest_days >= 5.0


def test_field_store_15s_bar_grid_parity_and_strict_pit_zero_lookahead(tmp_path: Path) -> None:
    defs = {d.name: d for d in nba_schedule_fatigue_field_definitions()}
    store = FieldStore(
        defs,
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    inst = "polymarket_sports:nba-sas-nyk-2025-12-16"
    tipoff = datetime(2025, 12, 17, 1, 30, tzinfo=UTC)
    obs_ts = tipoff - timedelta(hours=3)
    target = NbaScheduleGame(
        espn_event_id="401809839",
        et_date=date(2025, 12, 16),
        tipoff_utc=tipoff,
        home_tricode="NYK",
        away_tricode="SAS",
        status=NbaGameStatus.FINAL,
        game_type=NbaGameType.CUP_FINAL,
    )
    fatigue = compute_nba_game_schedule_fatigue(
        target,
        observation_ts=obs_ts,
        schedule_games=[
            _sched_game("1", date(2025, 12, 15), ("NYK", "ORL")),
            _sched_game("2", date(2025, 12, 13), ("SAS", "OKC")),
        ],
    )
    for field_name, obs in fatigue_field_observations(fatigue).items():
        store.append_many(inst, field_name, list(obs))

    grid_15s = BarGrid(Frequency.S_15, MarketCalendar.CONTINUOUS)
    # 15s before obs_ts: invisible (strict PIT zero lookahead).
    for field_name in ESPN_NBA_SCHEDULE_FATIGUE_FIELD_NAMES:
        val = store.read_aligned(inst, field_name, 1, grid_15s, obs_ts - timedelta(seconds=15))[0]
        assert math.isnan(val)

    # At obs_ts, pre-tipoff (tipoff - 15s), at tipoff, and 2h into the game: carries cleanly.
    for asof in (obs_ts, tipoff - timedelta(seconds=15), tipoff, tipoff + timedelta(hours=2)):
        assert_allclose(store.read_aligned(inst, ESPN_NBA_HOME_REST_DAYS, 1, grid_15s, asof), [1.0])
        assert_allclose(store.read_aligned(inst, ESPN_NBA_HOME_IS_B2B, 1, grid_15s, asof), [1.0])
        assert_allclose(
            store.read_aligned(inst, ESPN_NBA_HOME_GAMES_IN_4_NIGHTS, 1, grid_15s, asof), [1.0]
        )
        assert_allclose(store.read_aligned(inst, ESPN_NBA_AWAY_REST_DAYS, 1, grid_15s, asof), [3.0])
        assert_allclose(store.read_aligned(inst, ESPN_NBA_AWAY_IS_B2B, 1, grid_15s, asof), [0.0])
        assert_allclose(
            store.read_aligned(inst, ESPN_NBA_AWAY_GAMES_IN_4_NIGHTS, 1, grid_15s, asof), [1.0]
        )


def test_job_end_to_end_utc_slug_lag_cup_postponed_future_idempotent_and_memoized(
    tmp_path: Path,
) -> None:
    """Exercise the full job: dry-run, execute, idempotent re-run, UTC slug-date lag
    (nba-nyk-chi-2025-11-01 whose true ESPN ET date is 2025-10-31), NBA Cup Final, postponed
    game skip, unsettled prior-game deferral, and single-fetch scoreboard memoization."""
    gamma_events: list[JsonValue] = [
        # Real-world UTC slug-date lag: slug says 2025-11-01, true ESPN ET date is 2025-10-31.
        {
            "slug": "nba-nyk-chi-2025-11-01",
            "teams": [{"name": "Knicks"}, {"name": "Bulls"}],
            "endDate": "2025-11-01T00:00:00Z",
        },
        # Postponed game on 2025-11-01 (ESPN state=post, completed=False -> skipped cleanly).
        {
            "slug": "nba-bos-mia-2025-11-01",
            "teams": [{"name": "Celtics"}, {"name": "Heat"}],
            "endDate": "2025-11-02T00:00:00Z",
        },
        # Future game on 2025-11-02 (obs_ts > now -> deferred cleanly).
        {
            "slug": "nba-sas-lal-2025-11-02",
            "teams": [{"name": "Spurs"}, {"name": "Lakers"}],
            "endDate": "2025-11-03T03:00:00Z",
        },
    ]

    scoreboards: dict[str, list[JsonValue]] = {
        # Prior completed games for NYK (played 2025-10-30 -> B2B on true ET date 2025-10-31!)
        # and CHI (played 2025-10-28 -> 3 days rest on 2025-10-31, 1 game in prior 4 nights).
        "20251028": [
            _espn_event_payload(
                _EventSpec(
                    event_id="401800100",
                    kickoff_iso="2025-10-29T00:00:00Z",
                    home_abbr="CHI",
                    home_short="Bulls",
                    away_abbr="DET",
                    away_short="Pistons",
                )
            )
        ],
        "20251030": [
            _espn_event_payload(
                _EventSpec(
                    event_id="401800101",
                    kickoff_iso="2025-10-30T23:30:00Z",
                    home_abbr="NY",
                    home_short="Knicks",
                    away_abbr="MIL",
                    away_short="Bucks",
                )
            )
        ],
        "20251031": [
            _espn_event_payload(
                _EventSpec(
                    event_id="401800200",
                    kickoff_iso="2025-11-01T00:00:00Z",
                    home_abbr="CHI",
                    home_short="Bulls",
                    away_abbr="NY",
                    away_short="Knicks",
                )
            )
        ],
        "20251101": [
            _espn_event_payload(
                _EventSpec(
                    event_id="401800201",
                    kickoff_iso="2025-11-02T00:00:00Z",
                    home_abbr="MIA",
                    home_short="Heat",
                    away_abbr="BOS",
                    away_short="Celtics",
                    state="post",
                    completed=False,
                )
            )
        ],
        "20251102": [
            _espn_event_payload(
                _EventSpec(
                    event_id="401800202",
                    kickoff_iso="2025-11-03T03:00:00Z",
                    home_abbr="LAL",
                    home_short="Lakers",
                    away_abbr="SA",
                    away_short="Spurs",
                    state="pre",
                    completed=False,
                )
            )
        ],
    }

    sb_calls: Counter[str] = Counter()

    def fake_get_json(
        url: str, params: Mapping[str, str]
    ) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nba", "primaryTagId": 745, "tags": "100,745"}]
        if url.endswith("/events"):
            return [] if int(params.get("offset", "0")) > 0 else gamma_events
        if url.endswith("/scoreboard"):
            day_key = params["dates"]
            sb_calls[day_key] += 1
            return {"events": scoreboards.get(day_key, [])}
        raise AssertionError(f"unexpected URL {url}")

    now_ts = datetime(2025, 11, 2, 12, 0, tzinfo=UTC)
    ports = EspnNbaScheduleFatiguePorts(get_json=fake_get_json, now=lambda: now_ts)
    catalog = _new_catalog()
    store = FieldStore(
        {d.name: d for d in nba_schedule_fatigue_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["nba"],
        start=date(2025, 11, 1),
        end=date(2025, 11, 2),
        write_mode=FieldSeriesWriteMode.INSERT_MISSING,
    )

    dry_events: list[dict[str, object]] = []
    dry_res = run_espn_nba_schedule_fatigue_job(
        scope=scope, dry_run=True, events=dry_events, ports=ports
    )
    assert dry_res.dry_run is True
    assert dry_res.targets_discovered == 3
    assert dry_res.observations_written == 0
    assert dry_events[0]["event"] == "espn_nba_schedule_fatigue_dry_run"

    sb_calls.clear()
    exec_events: list[dict[str, object]] = []
    exec_res = run_espn_nba_schedule_fatigue_job(
        scope=scope, dry_run=False, events=exec_events, ports=ports
    )
    assert exec_res.dry_run is False
    assert exec_res.games_ingested == ("polymarket_sports:nba-nyk-chi-2025-11-01",)
    assert exec_res.games_not_played_skipped == ("polymarket_sports:nba-bos-mia-2025-11-01",)
    assert exec_res.games_future_skipped == ("polymarket_sports:nba-sas-lal-2025-11-02",)
    assert exec_res.observations_written == 6
    # Every scoreboard day in the window + lookback is requested at most once (memoized).
    assert max(sb_calls.values()) == 1

    inst = "polymarket_sports:nba-nyk-chi-2025-11-01"
    expected_obs_ts = datetime(2025, 10, 31, 21, 0, tzinfo=UTC)
    # NYK (away) played 2025-10-30 -> B2B on true ET date 2025-10-31!
    assert store.read_stored(inst, ESPN_NBA_AWAY_REST_DAYS)[0].timestamp == expected_obs_ts
    assert_allclose(store.read_stored(inst, ESPN_NBA_AWAY_REST_DAYS)[0].value, 1.0)
    assert_allclose(store.read_stored(inst, ESPN_NBA_AWAY_IS_B2B)[0].value, 1.0)
    assert_allclose(store.read_stored(inst, ESPN_NBA_AWAY_GAMES_IN_4_NIGHTS)[0].value, 1.0)
    # CHI (home) played 2025-10-28 -> 3 rest days on true ET date 2025-10-31.
    assert_allclose(store.read_stored(inst, ESPN_NBA_HOME_REST_DAYS)[0].value, 3.0)
    assert_allclose(store.read_stored(inst, ESPN_NBA_HOME_IS_B2B)[0].value, 0.0)
    assert_allclose(store.read_stored(inst, ESPN_NBA_HOME_GAMES_IN_4_NIGHTS)[0].value, 1.0)

    for field_name in ESPN_NBA_SCHEDULE_FATIGUE_FIELD_NAMES:
        row = catalog.get_availability(field_name, inst, CLIENT_ESPN_NBA_SCHEDULE_FATIGUE)
        assert row is not None
        assert row.status is AvailabilityStatus.CACHED
        # Zero bogus "nba" scope token rows.
        assert catalog.get_availability(field_name, "nba", CLIENT_ESPN_NBA_SCHEDULE_FATIGUE) is None

    # Idempotent re-run succeeds cleanly.
    rerun = run_espn_nba_schedule_fatigue_job(scope=scope, dry_run=False, ports=ports)
    assert rerun.games_ingested == exec_res.games_ingested
    assert rerun.observations_written == 6


def test_job_defers_when_prior_game_still_in_progress(tmp_path: Path) -> None:
    target_day = date(2026, 1, 16)
    prior_day = date(2026, 1, 15)
    assert has_unsettled_prior_game(
        "BOS",
        target_et_date=target_day,
        target_tipoff_utc=datetime(2026, 1, 17, 0, 0, tzinfo=UTC),
        schedule_games=[
            _sched_game("1", prior_day, ("BOS", "MIA"), status=NbaGameStatus.IN_PROGRESS)
        ],
    )

    def fake_get_json(
        url: str, params: Mapping[str, str]
    ) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nba", "primaryTagId": 745, "tags": "100,745"}]
        if url.endswith("/events"):
            if int(params.get("offset", "0")) > 0:
                return []
            return [
                {
                    "slug": "nba-bos-nyk-2026-01-16",
                    "teams": [{"name": "Celtics"}, {"name": "Knicks"}],
                    "endDate": "2026-01-17T00:00:00Z",
                }
            ]
        if url.endswith("/scoreboard"):
            if params["dates"] == "20260115":
                return {
                    "events": [
                        _espn_event_payload(
                            _EventSpec(
                                event_id="501",
                                kickoff_iso="2026-01-16T03:00:00Z",
                                home_abbr="MIA",
                                home_short="Heat",
                                away_abbr="BOS",
                                away_short="Celtics",
                                state="in",
                                completed=False,
                            )
                        )
                    ]
                }
            if params["dates"] == "20260116":
                return {
                    "events": [
                        _espn_event_payload(
                            _EventSpec(
                                event_id="502",
                                kickoff_iso="2026-01-17T00:00:00Z",
                                home_abbr="NY",
                                home_short="Knicks",
                                away_abbr="BOS",
                                away_short="Celtics",
                                state="pre",
                                completed=False,
                            )
                        )
                    ]
                }
            return {"events": []}
        raise AssertionError(f"unexpected URL {url}")

    catalog = _new_catalog()
    store = FieldStore(
        {d.name: d for d in nba_schedule_fatigue_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    res = run_espn_nba_schedule_fatigue_job(
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["nba"],
            start=target_day,
            end=target_day,
            write_mode=FieldSeriesWriteMode.APPEND_NEWER,
        ),
        ports=EspnNbaScheduleFatiguePorts(
            get_json=fake_get_json,
            now=lambda: datetime(2026, 1, 16, 22, 0, tzinfo=UTC),
        ),
    )
    assert res.games_ingested == ()
    assert res.games_future_skipped == ("polymarket_sports:nba-bos-nyk-2026-01-16",)
    assert res.observations_written == 0


def test_job_empty_all_star_break_writes_zero_nba_unavailable_rows(tmp_path: Path) -> None:
    def empty_get_json(
        url: str, params: Mapping[str, str]
    ) -> dict[str, JsonValue] | list[JsonValue]:
        del params
        if url.endswith("/sports"):
            return [{"sport": "nba", "primaryTagId": 745, "tags": "100,745"}]
        if url.endswith("/events"):
            return []
        if url.endswith("/scoreboard"):
            return {"events": []}
        raise AssertionError(f"unexpected URL {url}")

    catalog = _new_catalog()
    store = FieldStore(
        {d.name: d for d in nba_schedule_fatigue_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    res = run_espn_nba_schedule_fatigue_job(
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["nba"],
            start=date(2026, 2, 15),
            end=date(2026, 2, 17),
            write_mode=FieldSeriesWriteMode.APPEND_NEWER,
        ),
        ports=EspnNbaScheduleFatiguePorts(
            get_json=empty_get_json,
            now=lambda: datetime(2026, 2, 18, 0, 0, tzinfo=UTC),
        ),
    )
    assert res.targets_discovered == 0
    assert res.games_ingested == ()
    assert res.observations_written == 0
    for field_name in ESPN_NBA_SCHEDULE_FATIGUE_FIELD_NAMES:
        assert catalog.get_availability(field_name, "nba", CLIENT_ESPN_NBA_SCHEDULE_FATIGUE) is None


def test_job_rejects_non_nba_instruments_and_orientation_mismatch(tmp_path: Path) -> None:
    catalog = _new_catalog()
    store = FieldStore(
        {d.name: d for d in nba_schedule_fatigue_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    for bad_id in ("AAPL", "polymarket_sports:nfl-kc-buf-2025-11-16", "nba-bos-bos-2025-11-16"):
        with pytest.raises(SourceCannotServeInstrumentError):
            run_espn_nba_schedule_fatigue_job(
                scope=FieldJobScope(
                    store=store,
                    catalog=catalog,
                    instruments=[bad_id],
                    start=date(2025, 11, 1),
                    end=date(2025, 11, 30),
                ),
                ports=EspnNbaScheduleFatiguePorts(get_json=lambda _u, _p: {}),
            )

    def swapped_get(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nba", "primaryTagId": 745, "tags": "100,745"}]
        if url.endswith("/events"):
            if int(params.get("offset", "0")) > 0:
                return []
            return [
                {
                    "slug": "nba-bos-nyk-2025-11-15",
                    "teams": [{"name": "Celtics"}, {"name": "Knicks"}],
                    "endDate": "2025-11-16T00:00:00Z",
                }
            ]
        if url.endswith("/scoreboard"):
            if params["dates"] == "20251115":
                # ESPN says BOS is home while slug says NYK is home -> orientation error!
                return {
                    "events": [
                        _espn_event_payload(
                            _EventSpec(
                                event_id="999",
                                kickoff_iso="2025-11-16T00:00:00Z",
                                home_abbr="BOS",
                                home_short="Celtics",
                                away_abbr="NY",
                                away_short="Knicks",
                            )
                        )
                    ]
                }
            return {"events": []}
        raise AssertionError(f"unexpected URL {url}")

    with pytest.raises(EspnNbaScheduleFatigueError, match="orientation mismatch"):
        run_espn_nba_schedule_fatigue_job(
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["polymarket_sports:nba-bos-nyk-2025-11-15"],
                start=date(2025, 11, 15),
                end=date(2025, 11, 15),
            ),
            ports=EspnNbaScheduleFatiguePorts(
                get_json=swapped_get,
                now=lambda: datetime(2025, 11, 17, 0, 0, tzinfo=UTC),
            ),
        )


def test_run_source_entrypoint_dry_run_returns_empty_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def empty_get_json(
        url: str, params: Mapping[str, str]
    ) -> dict[str, JsonValue] | list[JsonValue]:
        del params
        if url.endswith("/sports"):
            return [{"sport": "nba", "primaryTagId": 745, "tags": "100,745"}]
        if url.endswith("/events"):
            return []
        if url.endswith("/scoreboard"):
            return {"events": []}
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(
        "rivus.adapters.espn.nba_schedule_fatigue_job.bounded_json_get", empty_get_json
    )
    catalog = _new_catalog()
    store = FieldStore(
        {d.name: d for d in nba_schedule_fatigue_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    ctx = IngestionContext(
        store=store,
        catalog=catalog,
        clients=SharedClientPool(),
        ports=IngestionPorts(
            runners={CLIENT_ESPN_NBA_SCHEDULE_FATIGUE: run_source},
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
            instruments=("nba",),
            window=(date(2026, 2, 15), date(2026, 2, 17)),
            as_of=None,
        ),
        ctx,
    )
    assert outcome.client == CLIENT_ESPN_NBA_SCHEDULE_FATIGUE
    assert outcome.instruments_ingested == ()
    assert outcome.observations_written == 0


def test_job_fails_loudly_on_lookback_scoreboard_outage(tmp_path: Path) -> None:
    """A failing ESPN lookback scoreboard day must raise rather than fabricate rest_days/is_b2b."""

    def failing_lookback_get(
        url: str, params: Mapping[str, str]
    ) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nba", "primaryTagId": 745, "tags": "100,745"}]
        if url.endswith("/events"):
            if int(params.get("offset", "0")) > 0:
                return []
            return [
                {
                    "slug": "nba-bos-nyk-2025-11-15",
                    "teams": [{"name": "Celtics"}, {"name": "Knicks"}],
                    "endDate": "2025-11-16T00:00:00Z",
                }
            ]
        if url.endswith("/scoreboard"):
            if params["dates"] == "20251112":
                raise OSError("simulated ESPN scoreboard outage on lookback day")
            if params["dates"] == "20251115":
                return {
                    "events": [
                        _espn_event_payload(
                            _EventSpec(
                                event_id="888",
                                kickoff_iso="2025-11-16T00:00:00Z",
                                home_abbr="NY",
                                home_short="Knicks",
                                away_abbr="BOS",
                                away_short="Celtics",
                            )
                        )
                    ]
                }
            return {"events": []}
        raise AssertionError(f"unexpected URL {url}")

    catalog = _new_catalog()
    store = FieldStore(
        {d.name: d for d in nba_schedule_fatigue_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    with pytest.raises(OSError, match="simulated ESPN scoreboard outage"):
        run_espn_nba_schedule_fatigue_job(
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["nba"],
                start=date(2025, 11, 15),
                end=date(2025, 11, 15),
            ),
            ports=EspnNbaScheduleFatiguePorts(
                get_json=failing_lookback_get,
                now=lambda: datetime(2025, 11, 17, 0, 0, tzinfo=UTC),
            ),
        )
