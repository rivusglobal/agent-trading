"""NFL 1m game-market bars, read-only 5m coexistence, and league-window backfill."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from rivus.adapters.espn.types import EspnSummary
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.discovery import stored_universe_bars
from rivus.adapters.polymarket.discovery.universe_bar_extent import stored_bar_extent
from rivus.adapters.polymarket.game_markets.game_join_types import ExclusionReason
from rivus.adapters.polymarket.game_markets.resolve_game_market_filter import (
    resolve_game_market_filter,
)
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import (
    plan_sports_bars,
    plan_sports_objects,
    run_sports_bar_ingest,
    slug_day,
)
from rivus.adapters.polymarket.game_markets.sports_ensure_types import SportsObjectSpec
from rivus.adapters.polymarket.game_markets.sports_game_bars_job import (
    SportsGameBarsPorts,
    run_sports_game_bars,
)
from rivus.adapters.polymarket.game_markets.sports_gamestate_ingest import (
    run_sports_gamestate_ingest,
)
from rivus.adapters.polymarket.game_markets.sports_object_fetcher import SportsObjectFetcher
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.bars.ensure.constant import (
    CLIENT_VENUE_SPORTS,
    CLIENT_VENUE_SPORTS_BARS,
    SPORTS_BARS_SOURCE,
    SPORTS_GAMESTATE_SOURCE,
)
from rivus.core.market_data.bars.ensure.deadline import EnsureDeadline
from rivus.core.market_data.bars.ensure.types import Outcomes
from rivus.core.market_data.bars.timestamp_convention import (
    ensure_data_convention,
    stamped_parquet_bytes,
)
from rivus.core.market_data.client import Bar
from rivus.core.market_data.closure.object import (
    declared_object_path,
    sports_object_requirements,
    stage_closure_objects,
    stored_object_keys,
)
from rivus.core.market_data.closure.types import ClosureObjectKind
from rivus.core.market_data.fields.ingestion.errors import SportsBarIngestFailedError
from rivus.core.market_data.fields.ingestion.source_manifest import IngestionRequest
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.discovery.game_spec_store import (
    GAME_SPECS_KEY,
    GameSpecStore,
)
from rivus.core.prediction_markets.discovery.types import BarExtent, BarGap
from rivus.core.prediction_markets.game_market.filter import GameMarketFilter
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.league_table import league_spec
from rivus.core.prediction_markets.game_market.types import (
    GamestateParserKey,
    ScoreboardTeamNameKey,
)
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec
from rivus.core.prediction_markets.stored_coverage_gate import StoredCoverageEnsure

_UTC = timezone.utc
_SLUG_NOV = "nfl-ari-kc-2026-11-22"
_SLUG_DEC = "nfl-buf-ne-2026-12-06"
_ID_NOV = f"polymarket_sports:{_SLUG_NOV}"
_ID_DEC = f"polymarket_sports:{_SLUG_DEC}"
_NFL_FILTER: dict[str, JsonValue] = {
    "asset_class": "game_market",
    "league": "nfl",
    "start_date": "2026-11-20",
    "end_date": "2026-12-10",
}


@dataclass(frozen=True)
class _NflEventSpec:
    slug: str
    event_id: str
    home_name: str
    home_alias: str
    away_name: str
    away_alias: str
    kickoff: str
    closed_time: str
    end_date: str
    condition_id: str
    yes_token: str
    no_token: str


def _gamma_nfl_event(spec: _NflEventSpec) -> dict[str, JsonValue]:
    return {
        "id": spec.event_id,
        "slug": spec.slug,
        "endDate": spec.end_date,
        "closed": True,
        "teams": [
            {"name": spec.home_name, "alias": spec.home_alias},
            {"name": spec.away_name, "alias": spec.away_alias},
        ],
        "markets": [
            {
                "sportsMarketType": "moneyline",
                "question": f"{spec.away_alias} vs. {spec.home_alias}",
                "outcomes": json.dumps([spec.home_alias, spec.away_alias]),
                "clobTokenIds": json.dumps([spec.yes_token, spec.no_token]),
                "conditionId": spec.condition_id,
                "gameStartTime": spec.kickoff,
                "closedTime": spec.closed_time,
                "closed": True,
                "negRisk": False,
                "orderPriceMinTickSize": 0.01,
            }
        ],
    }


def _espn_scoreboard_event(
    event_id: str,
    *,
    game_date: str,
    home_name: str,
    away_name: str,
) -> dict[str, JsonValue]:
    return {
        "id": event_id,
        "date": game_date,
        "competitions": [
            {
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": home_name}},
                    {"homeAway": "away", "team": {"displayName": away_name}},
                ]
            }
        ],
    }


def _espn_nfl_summary(event_id: str, start_iso: str, end_iso: str) -> EspnSummary:
    return cast(
        EspnSummary,
        {
            "header": {
                "id": event_id,
                "competitions": [
                    {"status": {"type": {"state": "post", "completed": True}}},
                ],
            },
            "drives": {
                "previous": [
                    {
                        "plays": [
                            {
                                "sequenceNumber": "1",
                                "homeScore": 7,
                                "awayScore": 0,
                                "period": {"number": 1},
                                "clock": {"displayValue": "10:00"},
                                "wallclock": start_iso,
                            },
                            {
                                "sequenceNumber": "2",
                                "homeScore": 24,
                                "awayScore": 17,
                                "period": {"number": 4},
                                "clock": {"displayValue": "0:00"},
                                "wallclock": end_iso,
                            },
                        ]
                    }
                ]
            },
        },
    )


def _sample_bars(instrument_id: str, start: datetime, step: timedelta, close_a: float) -> list[Bar]:
    return [
        Bar(
            instrument_id=instrument_id,
            timestamp=start,
            open=close_a - 0.02,
            high=close_a + 0.01,
            low=close_a - 0.03,
            close=close_a,
            volume=150.0,
        ),
        Bar(
            instrument_id=instrument_id,
            timestamp=start + step,
            open=close_a,
            high=close_a + 0.04,
            low=close_a - 0.01,
            close=close_a + 0.03,
            volume=220.0,
        ),
    ]


def _nfl_router() -> tuple[JsonGet, dict[str, EspnSummary]]:
    nov_ev = _gamma_nfl_event(
        _NflEventSpec(
            slug=_SLUG_NOV,
            event_id="9101",
            home_name="Kansas City Chiefs",
            home_alias="Chiefs",
            away_name="Arizona Cardinals",
            away_alias="Cardinals",
            kickoff="2026-11-22 18:00:00+00",
            closed_time="2026-11-22 21:05:00+00",
            end_date="2026-11-29T18:00:00Z",
            condition_id="0x" + "aa" * 32,
            yes_token="1111111111111111111111111111111111111111",
            no_token="2222222222222222222222222222222222222222",
        )
    )
    dec_ev = _gamma_nfl_event(
        _NflEventSpec(
            slug=_SLUG_DEC,
            event_id="9102",
            home_name="New England Patriots",
            home_alias="Patriots",
            away_name="Buffalo Bills",
            away_alias="Bills",
            kickoff="2026-12-06 21:25:00+00",
            closed_time="2026-12-07 00:46:00+00",
            end_date="2026-12-13T21:25:00Z",
            condition_id="0x" + "bb" * 32,
            yes_token="3333333333333333333333333333333333333333",
            no_token="4444444444444444444444444444444444444444",
        )
    )
    events = [nov_ev, dec_ev]
    by_slug = {_SLUG_NOV: nov_ev, _SLUG_DEC: dec_ev}
    espn_by_date: dict[str, list[dict[str, JsonValue]]] = {
        "20261122": [
            _espn_scoreboard_event(
                "401873067",
                game_date="2026-11-22T18:00Z",
                home_name="Kansas City Chiefs",
                away_name="Arizona Cardinals",
            )
        ],
        "20261206": [
            _espn_scoreboard_event(
                "401873105",
                game_date="2026-12-06T21:25Z",
                home_name="New England Patriots",
                away_name="Buffalo Bills",
            )
        ],
    }
    summaries = {
        "401873067": _espn_nfl_summary("401873067", "2026-11-22T18:10:00Z", "2026-11-22T20:55:00Z"),
        "401873105": _espn_nfl_summary("401873105", "2026-12-06T21:35:00Z", "2026-12-07T00:35:00Z"),
    }

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nfl", "series": "10187", "primaryTagId": 450}]
        if url.endswith("/events"):
            if "slug" in params:
                ev = by_slug.get(params["slug"])
                return [ev] if ev is not None else []
            end_min = params["end_date_min"]
            end_max = params["end_date_max"]
            matched: list[JsonValue] = [
                ev for ev in events if end_min <= str(ev["endDate"]) <= end_max
            ]
            offset, limit = int(params["offset"]), int(params["limit"])
            return matched[offset : offset + limit]
        if url.endswith("/scoreboard"):
            day = params["dates"]
            return {"events": list(espn_by_date.get(day, []))}
        raise AssertionError(f"unexpected URL: {url}")

    return get_json, summaries


def _write_stored_game(
    backend: LocalStorageBackend,
    instrument_id: str,
    frequency: str,
    day_token: str,
    close_price: float,
) -> None:
    stem = f"bar/{instrument_id.replace(':', '_')}_{frequency}_{day_token}_{day_token}"
    day = datetime.strptime(day_token, "%Y%m%d").replace(tzinfo=_UTC)
    frame = pd.DataFrame(
        {
            "instrument_id": [instrument_id],
            "timestamp": [pd.Timestamp(day + timedelta(hours=18))],
            "open": [close_price],
            "high": [close_price],
            "low": [close_price],
            "close": [close_price],
            "volume": [100.0],
        }
    )
    backend.write_bytes(f"{stem}.parquet", stamped_parquet_bytes(frame))
    gs = pd.DataFrame(
        {
            "sequence": [1],
            "wallclock": [pd.Timestamp(day + timedelta(hours=18, minutes=10))],
            "home_score": [7],
            "away_score": [0],
            "period": [1],
            "period_seconds_remaining": [600],
            "ended": [True],
        }
    )
    backend.write_bytes(f"{stem}_sg_gamestate.parquet", gs.to_parquet(index=False))


def _nfl_ensure_step(
    backend: LocalStorageBackend,
    get_json: JsonGet,
    summaries: Mapping[str, EspnSummary],
    produced_bars: list[tuple[str, str]],
) -> StoredCoverageEnsure:
    def fetch_1m_bars(spec: PredictionContractSpec, freq: str) -> list[Bar]:
        produced_bars.append((spec.slug or "", freq))
        return _sample_bars(spec.instrument_id, spec.market_start, timedelta(minutes=1), 0.62)

    def produce_bars(slug: str):
        day = slug_day(slug)
        return run_sports_bar_ingest(
            plan_sports_bars([slug], (day, day)),
            get_json=get_json,
            fetch_bars=fetch_1m_bars,
            backend=backend,
        )

    def produce_gamestate(slug: str):
        day = slug_day(slug)
        return run_sports_gamestate_ingest(
            plan_sports_objects([slug], (day, day), ClosureObjectKind.SPORTS_GAME_GAMESTATE),
            get_json=get_json,
            fetch_summary=lambda _league, event_id: summaries[event_id],
            backend=backend,
        )

    bars_fetcher = SportsObjectFetcher(
        SportsObjectSpec(
            CLIENT_VENUE_SPORTS_BARS,
            ClosureObjectKind.SPORTS_GAME_BARS,
            SPORTS_BARS_SOURCE,
            0,
        ),
        backend,
        produce_bars,
        EnsureDeadline.after(60.0),
    )
    gs_fetcher = SportsObjectFetcher(
        SportsObjectSpec(
            CLIENT_VENUE_SPORTS,
            ClosureObjectKind.SPORTS_GAME_GAMESTATE,
            SPORTS_GAMESTATE_SOURCE,
            2,
        ),
        backend,
        produce_gamestate,
        EnsureDeadline.after(60.0),
    )
    return StoredCoverageEnsure(
        ensure_nba_games=lambda *_a, **_k: Outcomes(()),
        nba_bar_key_prefix="bar/polymarket_nba_",
        sports_fetchers=lambda _store: {
            CLIENT_VENUE_SPORTS_BARS: bars_fetcher,
            CLIENT_VENUE_SPORTS: gs_fetcher,
        },
        slug_day=slug_day,
    )


def test_nfl_league_spec_declares_1m_native_with_5m_read_only_and_validates_invariants() -> None:
    nfl = league_spec("nfl")
    assert nfl.bar_frequency is Frequency.M_1
    assert nfl.read_only_bar_frequencies == (Frequency.M_5,)
    assert nfl.supported_bar_frequencies == (Frequency.M_1, Frequency.M_5)
    assert nfl.supports_frequency("1m")
    assert nfl.supports_frequency("5m")
    assert not nfl.supports_frequency("15s")
    assert not nfl.supports_frequency("300s")

    with pytest.raises(ValueError, match="must not repeat bar_frequency"):
        LeagueSpec(
            "test",
            "football",
            "nfl",
            ScoreboardTeamNameKey.DISPLAY_NAME,
            GamestateParserKey.NFL_SUMMARY,
            Frequency.M_1,
            timedelta(hours=3),
            16,
            read_only_bar_frequencies=(Frequency.M_1,),
        )
    with pytest.raises(ValueError, match="duplicate"):
        VenueOnlyLeagueSpec(
            "test",
            Frequency.M_1,
            timedelta(hours=3),
            50,
            read_only_bar_frequencies=(Frequency.M_5, Frequency.M_5),
        )
    with pytest.raises(ValueError, match="not supported"):
        GameMarketFilter(nfl, date(2026, 11, 20), date(2026, 12, 10), bar_frequency="15s")


def test_nfl_5m_and_1m_coexist_with_no_cross_frequency_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    get_json, summaries = _nfl_router()
    backend = LocalStorageBackend(tmp_path / "store")
    _write_stored_game(backend, _ID_NOV, "5m", "20261122", 0.55)
    produced_bars: list[tuple[str, str]] = []
    ensure_step = _nfl_ensure_step(backend, get_json, summaries, produced_bars)

    filt_5m = GameMarketFilter(league_spec("nfl"), date(2026, 11, 20), date(2026, 12, 10), "5m")
    res_5m = resolve_game_market_filter(filt_5m, get_json, ensure_step, bar_backend=backend)
    assert res_5m.instrument_ids == (_ID_NOV,)
    assert {e.slug: e.reason for e in res_5m.excluded} == {_SLUG_DEC: ExclusionReason.NO_BARS}
    assert produced_bars == []

    assert stored_bar_extent([_NFL_FILTER], worldview_frequency="5m", backend=backend) == BarExtent(
        date(2026, 11, 22), date(2026, 11, 22)
    )
    assert isinstance(
        stored_bar_extent([_NFL_FILTER], worldview_frequency="1m", backend=backend), BarGap
    )
    monkeypatch.setattr(stored_universe_bars, "get_storage_backend", lambda: backend)
    stored_5m = stored_universe_bars.nba_stored_bars(
        [_NFL_FILTER], "5m", "2026-11-20", "2026-12-11"
    )
    stored_1m = stored_universe_bars.nba_stored_bars(
        [_NFL_FILTER], "1m", "2026-11-20", "2026-12-11"
    )
    assert stored_5m is not None and [g.instrument_id for g in stored_5m.scheduled] == [_ID_NOV]
    assert stored_1m is not None and stored_1m.scheduled == ()

    filt_1m = GameMarketFilter(league_spec("nfl"), date(2026, 11, 20), date(2026, 12, 10), "1m")
    res_1m = resolve_game_market_filter(filt_1m, get_json, ensure_step, bar_backend=backend)
    assert res_1m.instrument_ids == (_ID_NOV, _ID_DEC)
    assert produced_bars == [(_SLUG_NOV, "1m"), (_SLUG_DEC, "1m")]

    reqs_5m = sports_object_requirements(_ID_NOV, "5m")
    reqs_1m = sports_object_requirements(_ID_NOV, "1m")
    assert [len(stored_object_keys(backend, r)) for r in reqs_5m] == [1, 1]
    assert [len(stored_object_keys(backend, r)) for r in reqs_1m] == [1, 1]

    scratch_5m = tmp_path / "scratch_5m"
    assert (
        stage_closure_objects(
            reqs_5m, backend, scratch_5m, config=RivusConfig(instruments=[_ID_NOV])
        )
        == {}
    )
    assert list(pd.read_parquet(declared_object_path(scratch_5m, reqs_5m[0]))["close"]) == (
        pytest.approx([0.55])
    )

    scratch_1m = tmp_path / "scratch_1m"
    assert (
        stage_closure_objects(
            reqs_1m, backend, scratch_1m, config=RivusConfig(instruments=[_ID_NOV])
        )
        == {}
    )
    assert list(pd.read_parquet(declared_object_path(scratch_1m, reqs_1m[0]))["close"]) == (
        pytest.approx([0.62, 0.65])
    )
    assert stored_bar_extent([_NFL_FILTER], worldview_frequency="1m", backend=backend) == BarExtent(
        date(2026, 11, 22), date(2026, 12, 6)
    )
    assert stored_bar_extent([_NFL_FILTER], worldview_frequency="5m", backend=backend) == BarExtent(
        date(2026, 11, 22), date(2026, 11, 22)
    )


def test_sports_game_bars_idempotent_nfl_league_window_backfills_1m_bars_gamestate_and_specs(
    tmp_path: Path,
) -> None:
    get_json, summaries = _nfl_router()
    backend = LocalStorageBackend(tmp_path)
    _write_stored_game(backend, _ID_NOV, "5m", "20261122", 0.55)
    bar_calls: list[tuple[str, str]] = []
    summary_calls: list[str] = []

    def fetch_bars(spec: PredictionContractSpec, freq: str) -> list[Bar]:
        bar_calls.append((spec.slug or "", freq))
        return _sample_bars(spec.instrument_id, spec.market_start, timedelta(minutes=1), 0.70)

    def fetch_summary(_league: LeagueSpec, event_id: str) -> EspnSummary:
        summary_calls.append(event_id)
        return summaries[event_id]

    ports = SportsGameBarsPorts(
        get_json=get_json,
        backend=lambda: backend,
        fetch_bars=fetch_bars,
        fetch_summary=fetch_summary,
        sleep=lambda _s: None,
    )
    req = IngestionRequest(
        instruments=("nfl",),
        window=(date(2026, 11, 21), date(2026, 12, 12)),
        as_of=None,
    )

    dry_events: list[dict[str, object]] = []
    dry_outcome = run_sports_game_bars(req, dry_run=True, events=dry_events, ports=ports)
    assert dry_outcome.instruments_ingested == ()
    assert dry_events == [
        {
            "event": "sports_game_bars_league_plan",
            "league": "nfl",
            "frequency": "1m",
            "discovered": 2,
            "already_stored": 0,
            "to_write": 2,
            "excluded_discovery": 0,
            "writes": 0,
            "gamestate_already_stored": 0,
            "gamestate_to_write": 2,
        }
    ]
    assert bar_calls == [] and summary_calls == []

    exec_events: list[dict[str, object]] = []
    exec_outcome = run_sports_game_bars(req, dry_run=False, events=exec_events, ports=ports)
    assert exec_outcome.instruments_ingested == (_SLUG_NOV, _SLUG_DEC)
    assert exec_outcome.observations_written == 4
    assert exec_events[0]["frequency"] == "1m"
    assert exec_events[0]["produced"] == 2
    assert exec_events[0]["gamestate_produced"] == 2
    assert exec_events[0]["gamestate_rows"] == 4
    assert bar_calls == [(_SLUG_NOV, "1m"), (_SLUG_DEC, "1m")]
    assert sorted(summary_calls) == ["401873067", "401873105"]

    for iid in (_ID_NOV, _ID_DEC):
        reqs = sports_object_requirements(iid, "1m")
        bar_keys = stored_object_keys(backend, reqs[0])
        gs_keys = stored_object_keys(backend, reqs[1])
        assert len(bar_keys) == 1 and len(gs_keys) == 1
        ensure_data_convention(backend.read_bytes(bar_keys[0]), ".parquet", bar_keys[0])
    assert set(GameSpecStore(backend).load_by_ids([_ID_NOV, _ID_DEC])) == {_ID_NOV, _ID_DEC}

    bar_calls.clear()
    summary_calls.clear()
    (tmp_path / GAME_SPECS_KEY).unlink()  # games stored by a run that was killed before the rows
    rerun_events: list[dict[str, object]] = []
    rerun_outcome = run_sports_game_bars(req, dry_run=False, events=rerun_events, ports=ports)
    assert rerun_outcome.instruments_ingested == ()
    assert bar_calls == [] and summary_calls == []
    assert rerun_events[0]["already_stored"] == 2
    assert rerun_events[0]["gamestate_already_stored"] == 2
    assert set(GameSpecStore(backend).load_by_ids([_ID_NOV, _ID_DEC])) == {_ID_NOV, _ID_DEC}


def test_sports_bar_run_that_fails_half_way_keeps_the_finished_games_spec_rows(
    tmp_path: Path,
) -> None:
    get_json, _ = _nfl_router()
    backend = LocalStorageBackend(tmp_path)

    def fetch_bars(spec: PredictionContractSpec, _freq: str) -> list[Bar]:
        if spec.slug == _SLUG_DEC:
            raise RuntimeError("venue down")
        return _sample_bars(spec.instrument_id, spec.market_start, timedelta(minutes=1), 0.7)

    plans = plan_sports_bars([_SLUG_NOV, _SLUG_DEC], (date(2026, 11, 21), date(2026, 12, 12)))
    with pytest.raises(RuntimeError, match="venue down"):
        run_sports_bar_ingest(plans, get_json=get_json, fetch_bars=fetch_bars, backend=backend)

    assert set(GameSpecStore(backend).load_by_ids([_ID_NOV, _ID_DEC])) == {_ID_NOV}


def test_sports_game_bars_nfl_partial_gamestate_recovery_and_failure_guards(
    tmp_path: Path,
) -> None:
    get_json, summaries = _nfl_router()
    backend = LocalStorageBackend(tmp_path)
    _write_stored_game(backend, _ID_DEC, "1m", "20261206", 0.68)
    dec_gs_key = stored_object_keys(backend, sports_object_requirements(_ID_DEC, "1m")[1])[0]
    (tmp_path / dec_gs_key).unlink()

    bar_calls: list[str] = []
    summary_calls: list[str] = []

    def fetch_bars(spec: PredictionContractSpec, _freq: str) -> list[Bar]:
        bar_calls.append(spec.slug or "")
        return _sample_bars(spec.instrument_id, spec.market_start, timedelta(minutes=1), 0.70)

    def fetch_summary(_league: LeagueSpec, event_id: str) -> EspnSummary:
        summary_calls.append(event_id)
        return summaries[event_id]

    ports = SportsGameBarsPorts(
        get_json=get_json,
        backend=lambda: backend,
        fetch_bars=fetch_bars,
        fetch_summary=fetch_summary,
        sleep=lambda _s: None,
    )
    req = IngestionRequest(
        instruments=("nfl",),
        window=(date(2026, 12, 6), date(2026, 12, 6)),
        as_of=None,
    )

    partial_events: list[dict[str, object]] = []
    partial_outcome = run_sports_game_bars(req, dry_run=False, events=partial_events, ports=ports)
    assert partial_outcome.instruments_ingested == (_SLUG_DEC,)
    assert partial_outcome.observations_written == 0
    assert bar_calls == []
    assert summary_calls == ["401873105"]
    assert partial_events[0]["gamestate_produced"] == 1

    mixed = IngestionRequest(
        instruments=("nfl", _SLUG_DEC),
        window=(date(2026, 12, 6), date(2026, 12, 6)),
        as_of=None,
    )
    with pytest.raises(ValueError, match="not both"):
        run_sports_game_bars(mixed, dry_run=True, events=[], ports=ports)

    for key in stored_object_keys(backend, sports_object_requirements(_ID_DEC, "1m")[1]):
        (tmp_path / key).unlink()
    failing_gs_ports = SportsGameBarsPorts(
        get_json=get_json,
        backend=lambda: backend,
        fetch_bars=fetch_bars,
        fetch_summary=lambda _league, _event_id: cast(
            EspnSummary,
            {"header": {"competitions": [{"status": {"type": {"state": "in"}}}]}},
        ),
        sleep=lambda _s: None,
    )
    with pytest.raises(SportsBarIngestFailedError, match="0 of 1 pending games produced gamestate"):
        run_sports_game_bars(req, dry_run=False, events=[], ports=failing_gs_ports)
