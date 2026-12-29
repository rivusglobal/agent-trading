"""End-to-end tests for venue-only game markets (ATP / WTA at 1m) without ESPN."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.discovery import stored_universe_bars
from rivus.adapters.polymarket.discovery.universe_bar_extent import stored_bar_extent
from rivus.adapters.polymarket.game_markets.events_games import gamma_series_events_games
from rivus.adapters.polymarket.game_markets.game_join_types import ExclusionReason
from rivus.adapters.polymarket.game_markets.identities import sports_game_identities
from rivus.adapters.polymarket.game_markets.read_polymarket_only_game import venue_only_game_window
from rivus.adapters.polymarket.game_markets.resolve_game_market_filter import (
    resolve_game_market_filter,
)
from rivus.adapters.polymarket.game_markets.spec_resolver import resolve_venue_only_game_market_spec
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
    CLIENT_VENUE_SPORTS_BARS,
    SPORTS_BARS_SOURCE,
)
from rivus.core.market_data.bars.ensure.deadline import EnsureDeadline
from rivus.core.market_data.bars.ensure.types import Outcomes
from rivus.core.market_data.bars.timestamp_convention import ensure_data_convention
from rivus.core.market_data.client import Bar
from rivus.core.market_data.closure.object import (
    declared_object_path,
    sports_object_requirements,
    stage_closure_objects,
)
from rivus.core.market_data.closure.types import ClosureObjectKind
from rivus.core.market_data.fields.ingestion.errors import SportsBarIngestFailedError
from rivus.core.market_data.fields.ingestion.source_manifest import IngestionRequest
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.discovery.types import BarExtent
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.filter import GameMarketFilter
from rivus.core.prediction_markets.game_market.game_slug_league import league_of_slug, slug_date
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_table import (
    UnknownLeagueError,
    any_league_spec,
    venue_only_league_spec,
)
from rivus.core.prediction_markets.game_market.types import FetchFailureKind
from rivus.core.prediction_markets.stored_coverage_gate import StoredCoverageEnsure

_UTC = timezone.utc

_SPORTS_ROWS: list[JsonValue] = [
    {"sport": "atp", "series": "10365", "primaryTagId": 101232},
    {"sport": "wta", "series": "10366", "primaryTagId": 102123},
]

_ATP_SLUG = "atp-alder-birch-2026-06-12"
_WTA_SLUG = "wta-cedar-doyle-2026-06-06"
_ATP_FALL_SLUG = "atp-sinner-alcaraz-2026-10-15"


@dataclass(frozen=True)
class _TennisEventSpec:
    slug: str
    event_id: str = "9001"
    home: str = "Adam Alder"
    away: str = "Boris Birch"
    kickoff: str = "2026-06-12 11:40:00+00"
    closed_time: str = "2026-06-12 15:00:00+00"
    end_date: str = "2026-06-19T09:00:00Z"
    closed: bool = True
    condition_id: str = "0x" + "1a" * 32
    yes_token: str = "1111111111111111111111111111111111111111111111111111111111111111111111111101"
    no_token: str = "1111111111111111111111111111111111111111111111111111111111111111111111111102"
    include_home_alias: bool = True


def _tennis_event(spec: _TennisEventSpec) -> dict[str, JsonValue]:
    home_team: dict[str, JsonValue] = {"name": spec.home, "ordering": "home"}
    if spec.include_home_alias:
        home_team["alias"] = f"{spec.home[0]}. {spec.home.split()[-1]}"
    away_team: dict[str, JsonValue] = {
        "name": spec.away,
        "alias": f"{spec.away[0]}. {spec.away.split()[-1]}",
        "ordering": "away",
    }
    return {
        "id": spec.event_id,
        "slug": spec.slug,
        "endDate": spec.end_date,
        "closed": spec.closed,
        "teams": [home_team, away_team],
        "markets": [
            {
                "sportsMarketType": "moneyline",
                "question": f"Match: {spec.home} vs {spec.away}",
                "outcomes": json.dumps([spec.home, spec.away]),
                "clobTokenIds": json.dumps([spec.yes_token, spec.no_token]),
                "conditionId": spec.condition_id,
                "gameStartTime": spec.kickoff,
                "closedTime": spec.closed_time,
                "closed": spec.closed,
                "negRisk": False,
                "orderPriceMinTickSize": 0.001,
            }
        ],
    }


def _sample_bars(instrument_id: str, start: datetime) -> list[Bar]:
    return [
        Bar(
            instrument_id=instrument_id,
            timestamp=start,
            open=0.55,
            high=0.58,
            low=0.54,
            close=0.57,
            volume=120.5,
        ),
        Bar(
            instrument_id=instrument_id,
            timestamp=start + timedelta(minutes=1),
            open=0.57,
            high=0.61,
            low=0.56,
            close=0.60,
            volume=240.0,
        ),
    ]


def _gamma_router(
    events_by_series: Mapping[str, list[dict[str, JsonValue]]],
) -> tuple[JsonGet, list[tuple[str, dict[str, str]]]]:
    calls: list[tuple[str, dict[str, str]]] = []
    by_slug = {
        str(ev["slug"]): ev
        for rows in events_by_series.values()
        for ev in rows
        if isinstance(ev.get("slug"), str)
    }

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        assert "espn" not in url.lower(), f"unexpected ESPN call: {url}"
        calls.append((url, dict(params)))
        if url.endswith("/sports"):
            return list(_SPORTS_ROWS)
        assert url.endswith("/events")
        if "slug" in params:
            ev = by_slug.get(params["slug"])
            return [ev] if ev is not None else []
        series_id = params.get("series_id")
        if series_id is None or series_id not in events_by_series:
            return []
        end_min = params["end_date_min"]
        end_max = params["end_date_max"]
        matched: list[JsonValue] = [
            ev for ev in events_by_series[series_id] if end_min <= str(ev["endDate"]) <= end_max
        ]
        matched.sort(key=lambda ev: str(ev["endDate"]) if isinstance(ev, dict) else "")
        offset, limit = int(params["offset"]), int(params["limit"])
        return matched[offset : offset + limit]

    return get_json, calls


def test_atp_and_wta_venue_only_registration_and_closure_requirements() -> None:
    for code, slug in (("atp", _ATP_SLUG), ("wta", _WTA_SLUG)):
        spec = venue_only_league_spec(code)
        assert spec.bar_frequency is Frequency.M_1
        assert any_league_spec(code) == spec
        assert league_of_slug(slug) == spec
        assert slug_date(slug) == date.fromisoformat(slug[-10:])
        parsed = GameMarketFilter.from_dict(
            {"league": code, "start_date": "2026-06-01", "end_date": "2026-12-01"}
        )
        assert parsed.league == spec
        reqs = sports_object_requirements(f"polymarket_sports:{slug}", "1m")
        assert [r.kind for r in reqs] == [ClosureObjectKind.SPORTS_GAME_BARS]

    nba_reqs = sports_object_requirements("polymarket_sports:nba-bos-nyk-2025-11-03", "15s")
    assert [r.kind for r in nba_reqs] == [
        ClosureObjectKind.SPORTS_GAME_BARS,
        ClosureObjectKind.SPORTS_GAME_GAMESTATE,
    ]
    with pytest.raises(UnknownLeagueError):
        any_league_spec("unknownleague")


def test_resolve_venue_only_game_market_spec_parses_live_atp_and_wta_wire_schemas() -> None:
    atp_ev = _tennis_event(_TennisEventSpec(_ATP_SLUG))
    # A WTA event whose home player has no `alias` field.
    wta_ev = _tennis_event(
        _TennisEventSpec(
            _WTA_SLUG,
            event_id="9002",
            home="Clara Cedar",
            away="Dana Doyle",
            kickoff="2026-06-06 14:20:00+00",
            closed_time="2026-06-06 18:00:00+00",
            end_date="2026-06-13T14:00:00Z",
            condition_id="0x" + "2b" * 32,
            yes_token=(
                "2222222222222222222222222222222222222222222222222222222222222222222222222201"
            ),
            no_token=(
                "2222222222222222222222222222222222222222222222222222222222222222222222222202"
            ),
            include_home_alias=False,
        )
    )
    get_json, _ = _gamma_router({"10365": [atp_ev], "10366": [wta_ev]})

    atp_spec = resolve_venue_only_game_market_spec(
        venue_only_league_spec("atp"), _ATP_SLUG, get_json
    )
    assert atp_spec.instrument_id == f"polymarket_sports:{_ATP_SLUG}"
    assert atp_spec.underlying == "ATP"
    assert atp_spec.outcome_labels == ("Adam Alder", "Boris Birch")
    assert atp_spec.market_start == datetime(2026, 6, 12, 8, 40, tzinfo=_UTC)
    assert atp_spec.expiry == datetime(2026, 6, 12, 15, 0, tzinfo=_UTC)
    assert atp_spec.tick_size == Decimal("0.001")
    assert atp_spec.neg_risk is False

    wta_spec = resolve_venue_only_game_market_spec(
        venue_only_league_spec("wta"), _WTA_SLUG, get_json
    )
    assert wta_spec.instrument_id == f"polymarket_sports:{_WTA_SLUG}"
    assert wta_spec.underlying == "WTA"
    assert wta_spec.outcome_labels == ("Clara Cedar", "Dana Doyle")
    assert wta_spec.condition_id == "0x" + "2b" * 32
    assert wta_spec.market_start == datetime(2026, 6, 6, 11, 20, tzinfo=_UTC)


def test_resolve_venue_only_game_market_spec_refuses_open_or_bad_lag_markets() -> None:
    open_ev = _tennis_event(_TennisEventSpec(_ATP_SLUG, closed=False))
    bad_lag_ev = _tennis_event(
        _TennisEventSpec(
            _ATP_FALL_SLUG,
            kickoff="2026-10-15 12:00:00+00",
            closed_time="2026-10-19 12:00:00+00",
            end_date="2026-10-22T12:00:00Z",
        )
    )
    get_json, _ = _gamma_router({"10365": [open_ev, bad_lag_ev]})
    atp = venue_only_league_spec("atp")

    with pytest.raises(GameMarketFetchError, match="not closed"):
        resolve_venue_only_game_market_spec(atp, _ATP_SLUG, get_json)
    with pytest.raises(GameMarketFetchError, match="closedTime"):
        resolve_venue_only_game_market_spec(atp, _ATP_FALL_SLUG, get_json)


def test_series_window_chunks_six_months_dedupes_boundaries_and_drops_non_games() -> None:
    # Exact 30-day slice boundary is 2026-07-01T00:00:00Z when first_day=2026-06-01.
    boundary_ev = _tennis_event(
        _TennisEventSpec(
            "atp-fritz-paul-2026-06-24",
            event_id="7001",
            end_date="2026-07-01T00:00:00Z",
        )
    )
    late_ev = _tennis_event(
        _TennisEventSpec(_ATP_FALL_SLUG, event_id="7002", end_date="2026-10-22T12:00:00Z")
    )
    # Non-game slugs: tournament future and legacy -vs- slug format.
    future_ev: dict[str, JsonValue] = {
        "id": "7003",
        "slug": "atp-tournament-winner-2026-135031",
        "endDate": "2026-08-15T00:00:00Z",
    }
    legacy_vs_ev: dict[str, JsonValue] = {
        "id": "7004",
        "slug": "atp-augeraliassime-vs-musetti-2026-08-10",
        "endDate": "2026-08-17T00:00:00Z",
    }
    # Genuine duplicate slug within the same slice (two distinct events sharing a slug).
    dup_slug = "atp-dup-match-2026-09-05"
    dup_a = _tennis_event(
        _TennisEventSpec(dup_slug, event_id="7010", end_date="2026-09-12T10:00:00Z")
    )
    dup_b = _tennis_event(
        _TennisEventSpec(dup_slug, event_id="7011", end_date="2026-09-12T11:00:00Z")
    )
    # Extra valid events so duplicate skip stays below the 20% universe skip threshold.
    extra = [
        _tennis_event(
            _TennisEventSpec(
                f"atp-p{i}-q{i}-2026-09-0{i + 1}",
                event_id=f"710{i}",
                end_date=f"2026-09-1{i}T00:00:00Z",
            )
        )
        for i in range(1, 9)
    ]

    get_json, calls = _gamma_router(
        {"10365": [boundary_ev, late_ev, future_ev, legacy_vs_ev, dup_a, dup_b, *extra]}
    )
    atp = venue_only_league_spec("atp")

    slugs, excluded = venue_only_game_window(atp, date(2026, 6, 1), date(2026, 11, 30), get_json)

    assert "atp-fritz-paul-2026-06-24" in slugs
    assert _ATP_FALL_SLUG in slugs
    assert dup_slug not in slugs
    excluded_map = {e.slug: e.reason for e in excluded}
    assert excluded_map["atp-tournament-winner-2026-135031"] is ExclusionReason.NOT_GAME_SLUG
    assert excluded_map["atp-augeraliassime-vs-musetti-2026-08-10"] is ExclusionReason.NOT_GAME_SLUG
    assert excluded_map[dup_slug] is ExclusionReason.GAMMA_DUPLICATE_SLUG

    event_calls = [p for url, p in calls if url.endswith("/events")]
    assert len(event_calls) >= 6  # 183d + 9d pad sliced into 30-day chunks
    assert all(p["series_id"] == "10365" for p in event_calls)

    direct = gamma_series_events_games("10365", date(2026, 6, 1), date(2026, 7, 10), get_json)
    assert [g.slug for g in direct.games] == ["atp-fritz-paul-2026-06-24"]


def test_sports_bar_ingest_and_idempotent_league_backfill_job(tmp_path: Path) -> None:
    atp_ev = _tennis_event(
        _TennisEventSpec(_ATP_SLUG, event_id="8001", end_date="2026-06-19T09:00:00Z")
    )
    open_slug = "atp-unclosed-match-2026-06-14"
    open_ev = _tennis_event(
        _TennisEventSpec(open_slug, event_id="8002", end_date="2026-06-21T09:00:00Z", closed=False)
    )
    zero_slug = "atp-notrades-match-2026-06-15"
    zero_ev = _tennis_event(
        _TennisEventSpec(
            zero_slug,
            event_id="8003",
            kickoff="2026-06-15 11:00:00+00",
            closed_time="2026-06-15 14:00:00+00",
            end_date="2026-06-22T09:00:00Z",
        )
    )
    get_json, _ = _gamma_router({"10365": [atp_ev, open_ev, zero_ev]})
    backend = LocalStorageBackend(tmp_path)
    bar_fetches: list[tuple[str, str]] = []

    def fetch_bars(spec: PredictionContractSpec, frequency: str) -> list[Bar]:
        bar_fetches.append((spec.instrument_id, frequency))
        if spec.slug == zero_slug:
            return []
        return _sample_bars(spec.instrument_id, datetime(2026, 6, 12, 10, 0, tzinfo=_UTC))

    ports = SportsGameBarsPorts(
        get_json=get_json,
        backend=lambda: backend,
        fetch_bars=fetch_bars,
        sleep=lambda _s: None,
    )
    req = IngestionRequest(
        instruments=("atp",),
        window=(date(2026, 6, 1), date(2026, 12, 1)),
        as_of=None,
    )

    dry_events: list[dict[str, object]] = []
    dry_outcome = run_sports_game_bars(req, dry_run=True, events=dry_events, ports=ports)
    assert dry_outcome.instruments_ingested == ()
    assert dry_outcome.observations_written == 0
    assert dry_events == [
        {
            "event": "sports_game_bars_league_plan",
            "league": "atp",
            "frequency": "1m",
            "discovered": 3,
            "already_stored": 0,
            "to_write": 3,
            "excluded_discovery": 0,
            "writes": 0,
        }
    ]
    assert bar_fetches == []
    assert backend.list_keys("bar/") == []

    exec_events: list[dict[str, object]] = []
    exec_outcome = run_sports_game_bars(req, dry_run=False, events=exec_events, ports=ports)
    assert exec_outcome.instruments_ingested == (_ATP_SLUG,)
    assert exec_outcome.observations_written == 2
    assert exec_events[0]["event"] == "sports_game_bars_ingest"
    assert exec_events[0]["produced"] == 1
    assert exec_events[0]["excluded_not_closed"] == 1
    assert exec_events[0]["excluded_zero_bars"] == 1

    stored_keys = backend.list_keys("bar/polymarket_sports_atp-")
    assert stored_keys == [f"bar/polymarket_sports_{_ATP_SLUG}_1m_20260612_20260612.parquet"]
    raw = backend.read_bytes(stored_keys[0])
    ensure_data_convention(raw, ".parquet", stored_keys[0])
    frame = pd.read_parquet(tmp_path / stored_keys[0])
    assert list(frame["close"]) == pytest.approx([0.57, 0.60])

    # Idempotent re-run on the already-stored match only: skips fetching bars completely.
    bar_fetches.clear()
    stored_only_req = IngestionRequest(
        instruments=("atp",),
        window=(date(2026, 6, 12), date(2026, 6, 12)),
        as_of=None,
    )
    rerun_events: list[dict[str, object]] = []
    rerun_outcome = run_sports_game_bars(
        stored_only_req, dry_run=False, events=rerun_events, ports=ports
    )
    assert rerun_outcome.instruments_ingested == ()
    assert bar_fetches == []
    assert rerun_events[0]["already_stored"] == 1
    assert rerun_events[0]["to_write"] == 0


def test_league_backfill_retries_transient_gamma_429_and_rejects_mixed_or_all_failed(
    tmp_path: Path,
) -> None:
    atp_ev = _tennis_event(
        _TennisEventSpec(_ATP_SLUG, event_id="8101", end_date="2026-06-19T09:00:00Z")
    )
    base_get, _ = _gamma_router({"10365": [atp_ev]})
    attempts = {"count": 0}
    sleeps: list[float] = []

    def flaky_get(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/events") and params.get("slug") == _ATP_SLUG and attempts["count"] == 0:
            attempts["count"] += 1
            raise GameMarketFetchError("throttled", status=429, kind=FetchFailureKind.UNAVAILABLE)
        return base_get(url, params)

    backend = LocalStorageBackend(tmp_path)
    ports = SportsGameBarsPorts(
        get_json=flaky_get,
        backend=lambda: backend,
        fetch_bars=lambda spec, _freq: _sample_bars(
            spec.instrument_id, datetime(2026, 6, 12, 10, 0, tzinfo=_UTC)
        ),
        sleep=sleeps.append,
    )
    req = IngestionRequest(
        instruments=("atp",), window=(date(2026, 6, 12), date(2026, 6, 12)), as_of=None
    )
    outcome = run_sports_game_bars(req, dry_run=False, events=[], ports=ports)
    assert outcome.instruments_ingested == (_ATP_SLUG,)
    assert sleeps == [1.0]

    # Mixed league code + explicit slug is refused.
    mixed = IngestionRequest(
        instruments=("atp", _ATP_SLUG),
        window=(date(2026, 6, 12), date(2026, 6, 12)),
        as_of=None,
    )
    with pytest.raises(ValueError, match="not both"):
        run_sports_game_bars(mixed, dry_run=True, events=[], ports=ports)

    # All-failed pending batch raises SportsBarIngestFailedError.
    empty_backend = LocalStorageBackend(tmp_path / "empty")
    failing_ports = SportsGameBarsPorts(
        get_json=base_get,
        backend=lambda: empty_backend,
        fetch_bars=lambda _spec, _freq: [],
        sleep=lambda _s: None,
    )
    with pytest.raises(SportsBarIngestFailedError, match="0 of 1 pending games"):
        run_sports_game_bars(req, dry_run=False, events=[], ports=failing_ports)


def test_end_to_end_backtest_resolution_ensure_identities_staging_and_extent_without_espn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atp_ev = _tennis_event(
        _TennisEventSpec(_ATP_SLUG, event_id="8201", end_date="2026-06-19T09:00:00Z")
    )
    missing_slug = "atp-missing-bars-2026-06-13"
    missing_ev = _tennis_event(
        _TennisEventSpec(
            missing_slug,
            event_id="8202",
            kickoff="2026-06-13 11:00:00+00",
            closed_time="2026-06-13 14:00:00+00",
            end_date="2026-06-20T09:00:00Z",
        )
    )
    get_json, _ = _gamma_router({"10365": [atp_ev, missing_ev]})
    backend = LocalStorageBackend(tmp_path / "store")

    def produce_bars(slug: str):
        day = slug_day(slug)
        return run_sports_bar_ingest(
            plan_sports_bars([slug], (day, day)),
            get_json=get_json,
            fetch_bars=lambda spec, _freq: (
                []
                if spec.slug == missing_slug
                else _sample_bars(spec.instrument_id, datetime(2026, 6, 12, 10, 0, tzinfo=_UTC))
            ),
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
    ensure_step = StoredCoverageEnsure(
        ensure_nba_games=lambda *_a, **_k: Outcomes(()),
        nba_bar_key_prefix="bar/polymarket_nba_",
        sports_fetchers=lambda _store: {CLIENT_VENUE_SPORTS_BARS: bars_fetcher},
        slug_day=slug_day,
    )
    filt = GameMarketFilter.from_dict(
        {"league": "atp", "start_date": "2026-06-10", "end_date": "2026-06-15"}
    )

    resolution = resolve_game_market_filter(filt, get_json, ensure_step, bar_backend=backend)
    expected_iid = f"polymarket_sports:{_ATP_SLUG}"
    assert resolution.instrument_ids == (expected_iid,)
    assert resolution.matches == ()
    assert {e.slug: e.reason for e in resolution.excluded} == {
        missing_slug: ExclusionReason.NO_BARS
    }

    # Settlement identity resolves directly from Gamma without ESPN.
    specs, excluded = sports_game_identities([expected_iid], get_json)
    assert excluded == {}
    assert specs[expected_iid].condition_id == "0x" + "1a" * 32
    assert specs[expected_iid].outcome_labels == ("Adam Alder", "Boris Birch")

    # Closure staging stages SPORTS_GAME_BARS only (no gamestate file needed).
    scratch = tmp_path / "scratch"
    config = RivusConfig(instruments=[expected_iid])
    reqs = sports_object_requirements(expected_iid, "1m")
    skipped = stage_closure_objects(reqs, backend, scratch, config=config)
    assert skipped == {}
    staged = declared_object_path(scratch, reqs[0])
    assert staged.is_file()
    assert list(pd.read_parquet(staged)["close"]) == pytest.approx([0.57, 0.60])

    # Stored bar extent and universe bar reader see the stored 1m ATP match.
    raw_filter: dict[str, JsonValue] = {
        "asset_class": "game_market",
        "league": "atp",
        "start_date": "2026-06-01",
        "end_date": "2026-06-30",
    }
    assert stored_bar_extent([raw_filter], worldview_frequency="1m", backend=backend) == BarExtent(
        date(2026, 6, 12), date(2026, 6, 12)
    )
    monkeypatch.setattr(stored_universe_bars, "get_storage_backend", lambda: backend)
    stored = stored_universe_bars.nba_stored_bars([raw_filter], "1m", "2026-06-01", "2026-07-01")
    assert stored is not None
    assert [g.instrument_id for g in stored.scheduled] == [expected_iid]


def test_sports_gamestate_ingest_refuses_venue_only_league(tmp_path: Path) -> None:
    plans = plan_sports_objects(
        [_ATP_SLUG],
        (date(2026, 6, 12), date(2026, 6, 12)),
        ClosureObjectKind.SPORTS_GAME_GAMESTATE,
    )
    with pytest.raises(TypeError, match="venue-only"):
        run_sports_gamestate_ingest(
            plans,
            get_json=MagicMock(),
            fetch_summary=MagicMock(),
            backend=LocalStorageBackend(tmp_path),
        )
