"""Behavioral tests for durable-cached, batched, 429-resilient game resolution materialization."""

from __future__ import annotations

import io
import json
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import requests
from azure.core.exceptions import HttpResponseError

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.descriptor import POLYMARKET_BUCKET, POLYMARKET_VENUE_ID
from rivus.adapters.polymarket.game_markets import bounded_json_get as bounded_module
from rivus.adapters.polymarket.game_markets import nba_game_resolution_materialize as mod
from rivus.adapters.polymarket.game_markets.fetch_gamma_event import fetch_gamma_events_batch
from rivus.adapters.polymarket.game_markets.nba_slate_venue import NbaSlateVenue
from rivus.adapters.polymarket.game_markets.spec_resolver import parse_game_market_spec
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import (
    plan_sports_bars,
    run_sports_bar_ingest,
)
from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.adapters.polymarket.resolution_stage import (
    VenueResolutionMaterializeIncompleteError,
    materialize_venue_resolutions,
)
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.infra.storage.base import StorageWriteConflictError
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.client import Bar
from rivus.core.market_data.fetch.governor import JobRequestGovernor
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.types import (
    PredictionContractSubtype,
    ResolutionLeg,
    ResolutionOutcome,
)
from rivus.core.prediction_markets.contracts.venue_resolution import VenueResolution
from rivus.core.prediction_markets.contracts.venue_resolution_lookup import VenueResolutionLookup
from rivus.core.prediction_markets.data.venue_resolution_store import VenueResolutionStore
from rivus.core.prediction_markets.discovery.game_spec_store import (
    GAME_SPEC_CAS_BACKOFF_MAX_SECONDS,
    GAME_SPEC_MERGE_MAX_ATTEMPTS,
    GameSpecStore,
)
from rivus.core.prediction_markets.discovery.prediction_contract_serialization import (
    row_to_spec,
    spec_to_row,
)
from rivus.core.prediction_markets.game_market.constant import (
    FETCH_MAX_BODY_BYTES,
    GAME_MARKET_MAX_RANGE_DAYS,
    GAMMA_EVENTS_SLUG_BATCH_SIZE,
)
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.json_get import JsonGetPairs
from rivus.core.prediction_markets.game_market.league_table import league_spec
from rivus.core.prediction_markets.game_market.types import FetchFailureKind

_UTC = timezone.utc


def _wta_slug(index: int, day: str = "2026-04-25") -> str:
    return f"wta-p{index:03d}a-p{index:03d}b-{day}"


def _condition_id(index: int) -> str:
    return f"0x{index + 1:064x}"


def _yes_token(index: int) -> str:
    return str(10_000 + index * 2)


def _no_token(index: int) -> str:
    return str(10_001 + index * 2)


def _wta_event(index: int, *, closed: bool = True, day: str = "2026-04-25") -> dict[str, JsonValue]:
    slug = _wta_slug(index, day=day)
    home = f"PlayerA{index}"
    away = f"PlayerB{index}"
    return {
        "id": str(50_000 + index),
        "slug": slug,
        "endDate": f"{day}T23:00:00Z",
        "closed": closed,
        "teams": [
            {"name": home, "ordering": "home"},
            {"name": away, "ordering": "away"},
        ],
        "markets": [
            {
                "sportsMarketType": "moneyline",
                "question": f"{home} vs {away}",
                "outcomes": json.dumps([home, away]),
                "clobTokenIds": json.dumps([_yes_token(index), _no_token(index)]),
                "conditionId": _condition_id(index),
                "gameStartTime": f"{day} 12:00:00+00",
                "closedTime": f"{day} 14:30:00+00",
                "closed": closed,
                "negRisk": False,
                "orderPriceMinTickSize": 0.001,
            }
        ],
    }


def _wta_spec(index: int, day: str = "2026-04-25") -> PredictionContractSpec:
    slug = _wta_slug(index, day=day)
    day_dt = datetime.fromisoformat(f"{day}T12:00:00+00:00")
    return PredictionContractSpec(
        instrument_id=f"polymarket_sports:{slug}",
        venue=POLYMARKET_VENUE_ID,
        condition_id=_condition_id(index),
        yes_token_id=_yes_token(index),
        no_token_id=_no_token(index),
        underlying="WTA",
        strike_usd=None,
        expiry=day_dt + timedelta(hours=2, minutes=30),
        contract_subtype=PredictionContractSubtype.GAME_MARKET,
        market_start=day_dt - timedelta(hours=3),
        question=f"PlayerA{index} vs PlayerB{index}",
        slug=slug,
        outcome_labels=(f"PlayerA{index}", f"PlayerB{index}"),
        tick_size=Decimal("0.001"),
        neg_risk=False,
    )


def _resolution(index: int, day: str = "2026-04-25") -> VenueResolution:
    resolved_at = datetime.fromisoformat(f"{day}T14:30:00+00:00")
    return VenueResolution(
        venue=POLYMARKET_VENUE_ID,
        condition_id=_condition_id(index),
        resolved_at=resolved_at,
        outcome=ResolutionOutcome.DECIDED,
        winner=ResolutionLeg(token_id=_yes_token(index), payout=Decimal("1")),
        loser=ResolutionLeg(token_id=_no_token(index), payout=Decimal("0")),
    )


def _resolved_lookups(count: int, day: str = "2026-04-25") -> dict[str, VenueResolutionLookup]:
    return {
        _condition_id(i): VenueResolutionLookup.resolved(_resolution(i, day=day))
        for i in range(count)
    }


class _RecordingGovernor(JobRequestGovernor):
    def __init__(self) -> None:
        super().__init__(
            rates=lambda: {POLYMARKET_BUCKET: 1_000.0},
            clock=lambda: 0.0,
            sleep=lambda _s: None,
        )
        self.charges: list[str] = []

    def charge(self, bucket: object) -> None:
        self.charges.append(str(bucket))


class _FakeResolutionClient:
    def __init__(self, resolutions_by_cid: Mapping[str, VenueResolutionLookup]) -> None:
        self._resolutions = dict(resolutions_by_cid)
        self.batch_calls: list[list[str]] = []
        self.connected = False

    async def connect(self) -> None:
        self.connected = True

    async def disconnect(self) -> None:
        self.connected = False

    async def lookup_venue_resolutions(
        self, condition_ids: Sequence[str]
    ) -> dict[str, VenueResolutionLookup]:
        batch = [cid.lower() for cid in condition_ids]
        self.batch_calls.append(batch)
        return {cid: self._resolutions.get(cid, VenueResolutionLookup.absent()) for cid in batch}


def _make_config(instruments: Sequence[str], *, min_share: float = 0.8) -> RivusConfig:
    return RivusConfig(
        instruments=list(instruments),
        nba_venue_coverage_min_share=min_share,
    )


def _venue(
    scratch_dir: Path,
    *,
    durable_backend: LocalStorageBackend | None = None,
    governor: JobRequestGovernor | None = None,
    client: object = None,
    get_json_pairs: JsonGetPairs | None = None,
) -> NbaSlateVenue:
    durable_store = (
        VenueResolutionStore(backend=durable_backend) if durable_backend is not None else None
    )
    return NbaSlateVenue(
        scratch_store=VenueResolutionStore(
            backend=LocalStorageBackend(root_dir=scratch_dir / "artifacts")
        ),
        durable_store=durable_store,
        governor=governor if governor is not None else _RecordingGovernor(),
        client=cast(PolymarketDataClient | None, client),
        spec_store=GameSpecStore(durable_backend) if durable_backend is not None else None,
        get_json_pairs=get_json_pairs,
    )


def test_durable_cache_hit_resolves_slate_with_zero_http_calls(tmp_path: Path) -> None:
    durable_backend = LocalStorageBackend(root_dir=tmp_path / "durable")
    durable_res_store = VenueResolutionStore(backend=durable_backend)
    spec_store = GameSpecStore(durable_backend)

    specs = [_wta_spec(i) for i in range(12)]
    spec_store.insert_new(specs)
    for i in range(12):
        durable_res_store.write(_resolution(i))

    def _forbid_get(*_args: object, **_kwargs: object) -> list[JsonValue]:
        raise AssertionError("warm durable cache must not make any live Gamma HTTP call")

    class _ForbidClient:
        async def connect(self) -> None:
            raise AssertionError("warm durable cache must not connect PolymarketDataClient")

        async def disconnect(self) -> None:
            raise AssertionError("warm durable cache must not disconnect PolymarketDataClient")

        async def lookup_venue_resolutions(
            self, _condition_ids: Sequence[str]
        ) -> dict[str, VenueResolutionLookup]:
            raise AssertionError("warm durable cache must not fetch resolutions from Gamma")

    config = _make_config([s.instrument_id for s in specs])
    governor = _RecordingGovernor()
    scratch_dir = tmp_path / "scratch"
    mod.materialize_nba_game_resolutions(
        config,
        scratch_dir,
        venue=NbaSlateVenue(
            scratch_store=VenueResolutionStore(
                backend=LocalStorageBackend(root_dir=scratch_dir / "artifacts")
            ),
            durable_store=durable_res_store,
            governor=governor,
            client=cast(PolymarketDataClient, _ForbidClient()),
            spec_store=spec_store,
            get_json=_forbid_get,
            get_json_pairs=_forbid_get,
        ),
    )

    assert len(config.resolved_nba_game_specs) == 12
    assert config.excluded_nba_games == []
    assert governor.charges == []
    scratch_store = VenueResolutionStore(
        backend=LocalStorageBackend(root_dir=scratch_dir / "artifacts")
    )
    for i in range(12):
        staged = scratch_store.read(POLYMARKET_VENUE_ID, _condition_id(i))
        assert staged == _resolution(i)


def test_cold_cache_batches_gamma_fetches_and_warms_durable_stores(tmp_path: Path) -> None:
    durable_backend = LocalStorageBackend(root_dir=tmp_path / "durable")

    count = 45
    events_by_slug = {_wta_slug(i): _wta_event(i) for i in range(count)}
    lookups = _resolved_lookups(count)
    instruments = [f"polymarket_sports:{_wta_slug(i)}" for i in range(count)]

    batch_slug_sizes: list[int] = []

    def get_pairs(url: str, params: Sequence[tuple[str, str]]) -> list[JsonValue]:
        assert url.endswith("/events")
        slugs = [val for key, val in params if key == "slug"]
        assert len(slugs) <= GAMMA_EVENTS_SLUG_BATCH_SIZE
        assert ("limit", str(len(slugs))) in params
        batch_slug_sizes.append(len(slugs))
        return [events_by_slug[s] for s in slugs if s in events_by_slug]

    client = _FakeResolutionClient(lookups)
    governor = _RecordingGovernor()
    config_run1 = _make_config(instruments)
    scratch1 = tmp_path / "scratch1"

    mod.materialize_nba_game_resolutions(
        config_run1,
        scratch1,
        venue=_venue(
            scratch1,
            durable_backend=durable_backend,
            governor=governor,
            client=client,
            get_json_pairs=get_pairs,
        ),
    )

    assert batch_slug_sizes == [20, 20, 5]
    assert [len(b) for b in client.batch_calls] == [45]
    assert len(governor.charges) == 4  # 3 event batches + 1 resolution batch
    assert len(config_run1.resolved_nba_game_specs) == count
    assert config_run1.excluded_nba_games == []

    # Durable stores are warmed: a second run makes 0 Gamma HTTP calls and produces identical specs.
    def _forbid(*_args: object, **_kwargs: object) -> list[JsonValue]:
        raise AssertionError("second run must hit durable cache with 0 Gamma HTTP calls")

    client2 = _FakeResolutionClient({})
    governor2 = _RecordingGovernor()
    config_run2 = _make_config(instruments)
    scratch2 = tmp_path / "scratch2"

    mod.materialize_nba_game_resolutions(
        config_run2,
        scratch2,
        venue=NbaSlateVenue(
            scratch_store=VenueResolutionStore(
                backend=LocalStorageBackend(root_dir=scratch2 / "artifacts")
            ),
            durable_store=VenueResolutionStore(backend=durable_backend),
            governor=governor2,
            client=cast(PolymarketDataClient, client2),
            spec_store=GameSpecStore(durable_backend),
            get_json=_forbid,
            get_json_pairs=_forbid,
        ),
    )

    assert client2.batch_calls == []
    assert governor2.charges == []
    assert config_run2.resolved_nba_game_specs == config_run1.resolved_nba_game_specs


def test_transient_http_429_retries_with_retry_after_and_does_not_trip_circuit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(mod, "_sleep", sleeps.append)

    count = 25
    events_by_slug = {_wta_slug(i): _wta_event(i) for i in range(count)}
    lookups = _resolved_lookups(count)
    instruments = [f"polymarket_sports:{_wta_slug(i)}" for i in range(count)]

    attempts = {"batch1": 0}

    def flaky_get_pairs(_url: str, params: Sequence[tuple[str, str]]) -> list[JsonValue]:
        slugs = [val for key, val in params if key == "slug"]
        if slugs[0] == _wta_slug(0):
            attempts["batch1"] += 1
            if attempts["batch1"] == 1:
                raise GameMarketFetchError("HTTP 429", status=429, retry_after_seconds=17.0)
            if attempts["batch1"] == 2:
                raise GameMarketFetchError("HTTP 429", status=429)
        return [events_by_slug[s] for s in slugs]

    governor = _RecordingGovernor()
    client = _FakeResolutionClient(lookups)
    config = _make_config(instruments)
    scratch = tmp_path / "scratch"

    mod.materialize_nba_game_resolutions(
        config,
        scratch,
        venue=_venue(scratch, governor=governor, client=client, get_json_pairs=flaky_get_pairs),
    )

    assert len(config.resolved_nba_game_specs) == count
    assert config.excluded_nba_games == []
    # Attempt 1 honored Retry-After (max(10.0, 17.0) = 17.0); attempt 2 used 30.0s rate-limit step.
    assert sleeps == [17.0, 30.0]
    # 3 attempts for batch 1 + 1 attempt for batch 2 + 1 resolution batch.
    assert len(governor.charges) == 5


def test_sustained_outage_trips_circuit_breaker_and_preserves_fail_closed_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    durable_backend = LocalStorageBackend(root_dir=tmp_path / "durable")
    monkeypatch.setattr(mod, "_sleep", lambda _delay: None)

    count = 140  # 7 batches of 20: batch 1 ok, batches 2..6 fail (trips circuit), batch 7 skipped
    events_by_slug = {_wta_slug(i): _wta_event(i) for i in range(count)}
    lookups = _resolved_lookups(count)
    instruments = [f"polymarket_sports:{_wta_slug(i)}" for i in range(count)]

    seen_batches: list[str] = []

    def outage_get_pairs(_url: str, params: Sequence[tuple[str, str]]) -> list[JsonValue]:
        slugs = [val for key, val in params if key == "slug"]
        seen_batches.append(slugs[0])
        if slugs[0] == _wta_slug(0):
            return [events_by_slug[s] for s in slugs]
        raise GameMarketFetchError("HTTP 429", status=429)

    config = _make_config(instruments)
    scratch = tmp_path / "scratch"
    with pytest.raises(VenueResolutionMaterializeIncompleteError, match="below the 80% minimum"):
        mod.materialize_nba_game_resolutions(
            config,
            scratch,
            venue=_venue(
                scratch,
                durable_backend=durable_backend,
                client=_FakeResolutionClient(lookups),
                get_json_pairs=outage_get_pairs,
            ),
        )

    # Batch 7 (_wta_slug(120)) was never attempted once the circuit opened after 5 failed batches.
    assert _wta_slug(120) not in seen_batches
    assert len(seen_batches) == 1 + 5 * 5  # 1 ok + 5 batches x 5 retry attempts
    excluded_by_id = {row["instrument_id"]: row["reason"] for row in config.excluded_nba_games}
    assert excluded_by_id[f"polymarket_sports:{_wta_slug(120)}"].startswith(
        "not attempted: venue circuit open after 5 consecutive failures"
    )
    # Batch 1's 20 resolved specs were persisted durably despite the downstream coverage failure.
    persisted = GameSpecStore(durable_backend).load_by_ids(instruments)
    assert len(persisted) == 20


def test_fail_closed_coverage_floor_boundary_and_normal_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mod, "_sleep", lambda _delay: None)

    # 12 games: 8 resolved, 2 unreachable at resolution, 1 not_closed + 1 dup slug (normal skips).
    # Reachable/(Reachable+Unreachable) = 8/10 = 80% -> passes.
    events_by_slug = {_wta_slug(i): _wta_event(i) for i in range(10)}
    events_by_slug[_wta_slug(10)] = _wta_event(10, closed=False)
    dup_event = _wta_event(11)
    instruments = [f"polymarket_sports:{_wta_slug(i)}" for i in range(12)]

    def get_pairs(_url: str, params: Sequence[tuple[str, str]]) -> list[JsonValue]:
        slugs = [val for key, val in params if key == "slug"]
        rows: list[JsonValue] = []
        for s in slugs:
            if s == _wta_slug(11):
                rows.extend([dup_event, dup_event])  # duplicate slug -> event_not_one normal skip
            elif s in events_by_slug:
                rows.append(events_by_slug[s])
        return rows

    lookups_80 = {
        **_resolved_lookups(8),
        _condition_id(8): VenueResolutionLookup.unreachable("HTTP 503"),
        _condition_id(9): VenueResolutionLookup.unreachable("HTTP 503"),
    }
    config_ok = _make_config(instruments)
    scratch_ok = tmp_path / "scratch_ok"
    mod.materialize_nba_game_resolutions(
        config_ok,
        scratch_ok,
        venue=_venue(
            scratch_ok, client=_FakeResolutionClient(lookups_80), get_json_pairs=get_pairs
        ),
    )
    assert len(config_ok.resolved_nba_game_specs) == 8
    excluded_ok = {row["instrument_id"]: row["reason"] for row in config_ok.excluded_nba_games}
    assert "not_closed" in excluded_ok[f"polymarket_sports:{_wta_slug(10)}"]
    assert "event_not_one" in excluded_ok[f"polymarket_sports:{_wta_slug(11)}"]

    # Now 7 reachable, 3 unreachable -> 7/10 = 70% < 80% -> fails closed.
    lookups_70 = {
        **lookups_80,
        _condition_id(7): VenueResolutionLookup.unreachable("HTTP 503"),
    }
    config_fail = _make_config(instruments)
    scratch_fail = tmp_path / "scratch_fail"
    with pytest.raises(VenueResolutionMaterializeIncompleteError, match="7/10"):
        mod.materialize_nba_game_resolutions(
            config_fail,
            scratch_fail,
            venue=_venue(
                scratch_fail, client=_FakeResolutionClient(lookups_70), get_json_pairs=get_pairs
            ),
        )


def test_fetch_gamma_events_batch_rejects_duplicates_and_oversized_batches() -> None:
    ev0: JsonValue = _wta_event(0)
    ev1: JsonValue = _wta_event(1)

    def _dup_get(_url: str, _params: Sequence[tuple[str, str]]) -> list[JsonValue]:
        return [ev0, ev1, ev1]

    def _empty_get(_url: str, _params: Sequence[tuple[str, str]]) -> list[JsonValue]:
        return []

    found = fetch_gamma_events_batch([_wta_slug(0), _wta_slug(1), _wta_slug(2)], _dup_get)
    assert set(found) == {_wta_slug(0)}

    too_many = [_wta_slug(i) for i in range(GAMMA_EVENTS_SLUG_BATCH_SIZE + 1)]
    with pytest.raises(ValueError, match="exceed Gamma event batch size"):
        fetch_gamma_events_batch(too_many, _empty_get)


def test_bounded_json_get_pairs_sends_repeated_slugs_and_parses_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class _Fake429Response:
        status_code = 429
        headers = {"Retry-After": "42.5"}

        def close(self) -> None:
            pass

    def fake_requests_get(url: str, **kwargs: object) -> _Fake429Response:
        captured["url"] = url
        captured["params"] = kwargs["params"]
        return _Fake429Response()

    monkeypatch.setattr(requests, "get", fake_requests_get)
    with pytest.raises(GameMarketFetchError) as exc_info:
        bounded_module.bounded_json_get_pairs(
            "https://gamma-api.polymarket.com/events",
            [("slug", "wta-a-b-2026-04-25"), ("slug", "wta-c-d-2026-04-25"), ("limit", "2")],
        )

    assert captured["params"] == [
        ("slug", "wta-a-b-2026-04-25"),
        ("slug", "wta-c-d-2026-04-25"),
        ("limit", "2"),
    ]
    assert exc_info.value.status == 429
    assert exc_info.value.kind is FetchFailureKind.UNAVAILABLE
    assert exc_info.value.retry_after_seconds == 42.5


def test_sports_bar_ingest_warms_game_spec_store_for_backtest_materialization(
    tmp_path: Path,
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path / "durable")
    slug = _wta_slug(0)
    event = _wta_event(0)

    def get_json(url: str, params: Mapping[str, str]) -> list[JsonValue]:
        assert url.endswith("/events") and params == {"slug": slug}
        return [event]

    def fetch_bars(spec: PredictionContractSpec, _freq: str) -> list[Bar]:
        start = datetime(2026, 4, 25, 11, 0, tzinfo=_UTC)
        return [
            Bar(
                instrument_id=spec.instrument_id,
                timestamp=start,
                open=0.5,
                high=0.6,
                low=0.4,
                close=0.55,
                volume=100.0,
            )
        ]

    plans = plan_sports_bars([slug], (date(2026, 4, 25), date(2026, 4, 25)))
    result = run_sports_bar_ingest(plans, get_json=get_json, fetch_bars=fetch_bars, backend=backend)
    assert result.produced_slugs == (slug,)

    # Backtest resolution now hits GameSpecStore directly with 0 Gamma /events HTTP calls.
    VenueResolutionStore(backend=backend).write(_resolution(0))

    def _forbid_pairs(_url: str, _params: Sequence[tuple[str, str]]) -> list[JsonValue]:
        raise AssertionError("should hit GameSpecStore")

    config = _make_config([f"polymarket_sports:{slug}"])
    scratch = tmp_path / "scratch"
    mod.materialize_nba_game_resolutions(
        config,
        scratch,
        venue=_venue(
            scratch,
            durable_backend=backend,
            client=_FakeResolutionClient({}),
            get_json_pairs=_forbid_pairs,
        ),
    )
    assert len(config.resolved_nba_game_specs) == 1
    assert row_to_spec(config.resolved_nba_game_specs[0]).condition_id == _condition_id(0)


def test_espn_joined_sports_batches_window_and_splits_wide_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wide = [
        ("polymarket_sports:nfl-a-b-2025-01-01", "nfl-a-b-2025-01-01", date(2025, 1, 1)),
        (
            "polymarket_sports:nfl-c-d-2026-06-01",
            "nfl-c-d-2026-06-01",
            date(2025, 1, 1) + timedelta(days=GAME_MARKET_MAX_RANGE_DAYS + 10),
        ),
    ]
    windows = mod._split_day_windows(wide)
    assert len(windows) == 2

    nfl_slugs = ["nfl-buf-kc-2026-11-01", "nfl-phi-dal-2026-11-02"]
    join_calls: list[tuple[date, date]] = []

    def fake_join(
        _league: object, first_day: date, last_day: date, _get_json: object
    ) -> tuple[SimpleNamespace, dict[str, str]]:
        join_calls.append((first_day, last_day))
        return SimpleNamespace(excluded=()), {
            nfl_slugs[0]: "Kansas City Chiefs",
            nfl_slugs[1]: "Dallas Cowboys",
        }

    monkeypatch.setattr(mod, "join_league_window", fake_join)

    def _nfl_event(
        idx: int, slug: str, home: str, aliases: tuple[str, str]
    ) -> dict[str, JsonValue]:
        home_alias, away_alias = aliases
        day = slug[-10:]
        return {
            "id": str(80_000 + idx),
            "slug": slug,
            "closed": True,
            "teams": [
                {"name": home, "alias": home_alias},
                {"name": "Away Team", "alias": away_alias},
            ],
            "markets": [
                {
                    "sportsMarketType": "moneyline",
                    "question": f"{away_alias} vs {home_alias}",
                    "outcomes": json.dumps([away_alias, home_alias]),
                    "clobTokenIds": json.dumps([_no_token(idx), _yes_token(idx)]),
                    "conditionId": _condition_id(idx),
                    "gameStartTime": f"{day} 18:00:00+00",
                    "closedTime": f"{day} 22:00:00+00",
                    "closed": True,
                    "negRisk": False,
                    "orderPriceMinTickSize": 0.01,
                }
            ],
        }

    nfl_events = {
        nfl_slugs[0]: _nfl_event(0, nfl_slugs[0], "Kansas City Chiefs", ("KC", "BUF")),
        nfl_slugs[1]: _nfl_event(1, nfl_slugs[1], "Dallas Cowboys", ("DAL", "PHI")),
    }
    batch_calls: list[list[str]] = []

    def get_pairs(_url: str, params: Sequence[tuple[str, str]]) -> list[JsonValue]:
        slugs = [val for key, val in params if key == "slug"]
        batch_calls.append(slugs)
        return [nfl_events[s] for s in slugs]

    lookups = {
        _condition_id(0): VenueResolutionLookup.resolved(_resolution(0, day="2026-11-01")),
        _condition_id(1): VenueResolutionLookup.resolved(_resolution(1, day="2026-11-02")),
    }
    config = _make_config([f"polymarket_sports:{s}" for s in nfl_slugs])
    scratch = tmp_path / "scratch"
    mod.materialize_nba_game_resolutions(
        config,
        scratch,
        venue=_venue(scratch, client=_FakeResolutionClient(lookups), get_json_pairs=get_pairs),
    )

    assert join_calls == [(date(2026, 11, 1), date(2026, 11, 2))]
    assert batch_calls == [nfl_slugs]
    assert len(config.resolved_nba_game_specs) == 2


def test_game_spec_store_cas_retries_conflict_and_preserves_both_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path / "store")
    store = GameSpecStore(backend)
    spec_a = _wta_spec(0)
    spec_b = _wta_spec(1)

    original_write = backend.write_bytes_if_match
    injected = {"done": False}

    def racing_write(key: str, data: bytes, expected_version: str) -> str:
        if not injected["done"]:
            injected["done"] = True
            # Simulate a concurrent worker landing spec_b before our CAS write commits.
            GameSpecStore(LocalStorageBackend(root_dir=tmp_path / "store")).insert_new([spec_b])
            raise StorageWriteConflictError("concurrent write")
        return original_write(key, data, expected_version)

    monkeypatch.setattr(backend, "write_bytes_if_match", racing_write)
    added = store.insert_new([spec_a])
    assert added == 1

    loaded = store.load_by_ids([spec_a.instrument_id, spec_b.instrument_id])
    assert loaded == {spec_a.instrument_id: spec_a, spec_b.instrument_id: spec_b}
    # Insert-only: re-inserting existing ids writes nothing.
    assert store.insert_new([spec_a, spec_b]) == 0


class JobBlobRouteError(RuntimeError):
    """Test double matching Product's JobBlobRouteError class name and RuntimeError base."""


class _AzureStoragePermissionError(HttpResponseError):
    error_code: str = "AuthorizationPermissionMismatch"


def _azure_403_permission_mismatch() -> HttpResponseError:
    err = _AzureStoragePermissionError(
        message=(
            "This request is not authorized to perform this operation using this permission.\n"
            "ErrorCode:AuthorizationPermissionMismatch"
        )
    )
    err.status_code = 403
    return err


@pytest.mark.parametrize(
    "make_error",
    [
        pytest.param(
            lambda: JobBlobRouteError("blob route refused 'url' (HTTP 403)"),
            id="job_blob_route_403",
        ),
        pytest.param(_azure_403_permission_mismatch, id="azure_http_403_permission_mismatch"),
        pytest.param(lambda: PermissionError("read-only durable storage"), id="permission_error"),
    ],
)
def test_readonly_durable_blob_403_degrades_with_warning_and_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    make_error: object,
) -> None:
    durable_backend = LocalStorageBackend(root_dir=tmp_path / "durable")
    res_write_attempts = 0
    spec_write_attempts = 0

    def deny_write_bytes(_key: str, _data: bytes) -> None:
        nonlocal res_write_attempts
        res_write_attempts += 1
        assert callable(make_error)
        raise make_error()

    def deny_write_if_match(_key: str, _data: bytes, _expected_version: str) -> str:
        nonlocal spec_write_attempts
        spec_write_attempts += 1
        assert callable(make_error)
        raise make_error()

    monkeypatch.setattr(durable_backend, "write_bytes", deny_write_bytes)
    monkeypatch.setattr(durable_backend, "write_bytes_if_match", deny_write_if_match)

    count = 4
    events_by_slug = {_wta_slug(i): _wta_event(i) for i in range(count)}
    lookups = _resolved_lookups(count)
    instruments = [f"polymarket_sports:{_wta_slug(i)}" for i in range(count)]

    def get_pairs(_url: str, params: Sequence[tuple[str, str]]) -> list[JsonValue]:
        slugs = [val for key, val in params if key == "slug"]
        return [events_by_slug[s] for s in slugs]

    config = _make_config(instruments)
    scratch = tmp_path / "scratch"
    with caplog.at_level("WARNING"):
        mod.materialize_nba_game_resolutions(
            config,
            scratch,
            venue=_venue(
                scratch,
                durable_backend=durable_backend,
                client=_FakeResolutionClient(lookups),
                get_json_pairs=get_pairs,
            ),
        )

    assert len(config.resolved_nba_game_specs) == count
    assert config.excluded_nba_games == []
    scratch_store = VenueResolutionStore(
        backend=LocalStorageBackend(root_dir=scratch / "artifacts")
    )
    for i in range(count):
        assert scratch_store.read(POLYMARKET_VENUE_ID, _condition_id(i)) == _resolution(i)
    # Resolution durable warm-write stops after the first 403 instead of spamming per game.
    assert res_write_attempts == 1
    assert spec_write_attempts == 1
    messages = [rec.getMessage() for rec in caplog.records if rec.levelname == "WARNING"]
    assert "venue_resolutions_durable_cache_write_skipped" in messages
    assert "game_specs_durable_cache_write_skipped" in messages


def test_cas_conflict_exhaustion_uses_bounded_jittered_backoff_and_degrades_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    durable_backend = LocalStorageBackend(root_dir=tmp_path / "durable")
    attempts = 0
    sleeps: list[float] = []

    def always_conflict(_key: str, _data: bytes, _expected_version: str) -> str:
        nonlocal attempts
        attempts += 1
        raise StorageWriteConflictError("concurrent batch writer")

    monkeypatch.setattr(durable_backend, "write_bytes_if_match", always_conflict)

    count = 3
    events_by_slug = {_wta_slug(i): _wta_event(i) for i in range(count)}
    lookups = _resolved_lookups(count)
    instruments = [f"polymarket_sports:{_wta_slug(i)}" for i in range(count)]

    def get_pairs(_url: str, params: Sequence[tuple[str, str]]) -> list[JsonValue]:
        slugs = [val for key, val in params if key == "slug"]
        return [events_by_slug[s] for s in slugs]

    config = _make_config(instruments)
    scratch = tmp_path / "scratch"
    venue = NbaSlateVenue(
        scratch_store=VenueResolutionStore(
            backend=LocalStorageBackend(root_dir=scratch / "artifacts")
        ),
        durable_store=VenueResolutionStore(backend=durable_backend),
        governor=_RecordingGovernor(),
        client=cast(PolymarketDataClient, _FakeResolutionClient(lookups)),
        spec_store=GameSpecStore(durable_backend, sleep=sleeps.append),
        get_json_pairs=get_pairs,
    )

    with caplog.at_level("WARNING"):
        mod.materialize_nba_game_resolutions(config, scratch, venue=venue)

    assert len(config.resolved_nba_game_specs) == count
    assert config.excluded_nba_games == []
    assert attempts == GAME_SPEC_MERGE_MAX_ATTEMPTS
    assert len(sleeps) == GAME_SPEC_MERGE_MAX_ATTEMPTS - 1
    assert all(0.0 < delay <= GAME_SPEC_CAS_BACKOFF_MAX_SECONDS for delay in sleeps)
    assert max(sleeps) > min(sleeps)
    warning_records = [
        rec
        for rec in caplog.records
        if rec.levelname == "WARNING"
        and rec.getMessage() == "game_specs_durable_cache_write_skipped"
    ]
    assert len(warning_records) == 1


def test_unexpected_durable_write_error_still_fails_loudly_and_ingest_stays_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    durable_backend = LocalStorageBackend(root_dir=tmp_path / "durable")
    server_500 = HttpResponseError(message="InternalServerError")
    server_500.status_code = 500

    def raise_500(_key: str, _data: bytes, _expected_version: str) -> str:
        raise server_500

    monkeypatch.setattr(durable_backend, "write_bytes_if_match", raise_500)

    slug = _wta_slug(0)
    event: JsonValue = _wta_event(0)

    def get_one_pairs(url: str, params: Sequence[tuple[str, str]]) -> list[JsonValue]:
        del url, params
        return [event]

    def get_one_json(url: str, params: Mapping[str, str]) -> list[JsonValue]:
        del url, params
        return [event]

    config = _make_config([f"polymarket_sports:{slug}"])
    scratch = tmp_path / "scratch"
    with pytest.raises(HttpResponseError):
        mod.materialize_nba_game_resolutions(
            config,
            scratch,
            venue=_venue(
                scratch,
                durable_backend=durable_backend,
                client=_FakeResolutionClient(_resolved_lookups(1)),
                get_json_pairs=get_one_pairs,
            ),
        )

    # sports-game-bars ingest remains strict even on read-only 403 / PermissionError.
    ingest_backend = LocalStorageBackend(root_dir=tmp_path / "ingest")

    def deny_ingest_spec_write(_key: str, _data: bytes, _expected_version: str) -> str:
        raise PermissionError("ingest must fail loudly on read-only store")

    monkeypatch.setattr(ingest_backend, "write_bytes_if_match", deny_ingest_spec_write)

    def fetch_bars(spec: PredictionContractSpec, _freq: str) -> list[Bar]:
        return [
            Bar(
                instrument_id=spec.instrument_id,
                timestamp=datetime(2026, 4, 25, 11, 0, tzinfo=_UTC),
                open=0.5,
                high=0.6,
                low=0.4,
                close=0.55,
                volume=100.0,
            )
        ]

    plans = plan_sports_bars([slug], (date(2026, 4, 25), date(2026, 4, 25)))
    with pytest.raises(PermissionError):
        run_sports_bar_ingest(
            plans,
            get_json=get_one_json,
            fetch_bars=fetch_bars,
            backend=ingest_backend,
        )


def test_materialize_venue_resolutions_degrades_on_readonly_durable_403(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    durable_backend = LocalStorageBackend(root_dir=tmp_path / "durable")

    def deny_write(_key: str, _data: bytes) -> None:
        raise _azure_403_permission_mismatch()

    monkeypatch.setattr(durable_backend, "write_bytes", deny_write)
    durable_store = VenueResolutionStore(backend=durable_backend)
    monkeypatch.setattr(
        "rivus.adapters.polymarket.resolution_stage._durable_store_or_none",
        lambda: durable_store,
    )

    spec = PredictionContractSpec(
        instrument_id="polymarket:btc-up-2026-04-25",
        venue=POLYMARKET_VENUE_ID,
        condition_id=_condition_id(0),
        yes_token_id=_yes_token(0),
        no_token_id=_no_token(0),
        underlying="BTC",
        strike_usd=Decimal("90000"),
        expiry=datetime(2026, 4, 25, 14, 0, tzinfo=_UTC),
        contract_subtype=PredictionContractSubtype.DIRECTION,
        duration_minutes=60,
        market_start=datetime(2026, 4, 25, 10, 0, tzinfo=_UTC),
        slug="btc-up-2026-04-25",
    )
    config = RivusConfig(
        instruments=[spec.instrument_id],
        backtest_start="2026-04-25",
        backtest_end="2026-04-26",
        resolved_contract_specs=[spec_to_row(spec)],
    )
    scratch = tmp_path / "scratch"
    client = _FakeResolutionClient(_resolved_lookups(1))
    with caplog.at_level("WARNING"):
        excluded = materialize_venue_resolutions(
            config,
            scratch,
            governor=_RecordingGovernor(),
            client=cast(PolymarketDataClient, client),
        )

    assert excluded == []
    scratch_store = VenueResolutionStore(
        backend=LocalStorageBackend(root_dir=scratch / "artifacts")
    )
    assert scratch_store.read(POLYMARKET_VENUE_ID, _condition_id(0)) == _resolution(0)
    assert any(
        rec.levelname == "WARNING"
        and rec.getMessage() == "venue_resolutions_durable_cache_write_skipped"
        for rec in caplog.records
    )


def test_bounded_json_get_accepts_large_multi_prop_payload_and_rejects_above_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy_cap = 16 * 1024 * 1024
    assert FETCH_MAX_BODY_BYTES > legacy_cap

    slug = "nfl-ari-la-2026-10-18"
    prop_padding = "p" * 56_000
    prop_markets: list[dict[str, JsonValue]] = [
        {
            "sportsMarketType": "totals",
            "question": f"Prop market {idx}",
            "description": prop_padding,
        }
        for idx in range(328)
    ]
    moneyline_entry: dict[str, JsonValue] = {
        "sportsMarketType": "moneyline",
        "question": "Cardinals vs. Rams",
        "outcomes": json.dumps(["Cardinals", "Rams"]),
        "clobTokenIds": json.dumps([_no_token(0), _yes_token(0)]),
        "conditionId": _condition_id(0),
        "gameStartTime": "2026-10-18 20:05:00+00",
        "closedTime": "2026-10-18 23:19:35+00",
        "closed": True,
        "negRisk": False,
        "orderPriceMinTickSize": 0.01,
    }
    large_payload = json.dumps(
        [
            {
                "id": "982304",
                "slug": slug,
                "closed": True,
                "teams": [
                    {"name": "Los Angeles Rams", "alias": "Rams"},
                    {"name": "Arizona Cardinals", "alias": "Cardinals"},
                ],
                "markets": [*prop_markets, moneyline_entry],
            }
        ],
        separators=(",", ":"),
    ).encode("utf-8")
    assert legacy_cap < len(large_payload) < FETCH_MAX_BODY_BYTES

    class _StreamResponse:
        status_code = 200
        headers: Mapping[str, str] = {}

        def __init__(self, fp: object) -> None:
            self.raw = SimpleNamespace(_fp=fp)

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        requests,
        "get",
        lambda _url, **_kwargs: _StreamResponse(io.BytesIO(large_payload)),
    )
    events = fetch_gamma_events_batch([slug], bounded_module.bounded_json_get_pairs)
    spec = parse_game_market_spec(league_spec("nfl"), slug, "Los Angeles Rams", events[slug])
    assert spec.instrument_id == f"polymarket_sports:{slug}"
    assert spec.condition_id == _condition_id(0)
    assert spec.yes_token_id == _yes_token(0)
    assert spec.no_token_id == _no_token(0)
    assert spec.outcome_labels == ("Rams", "Cardinals")

    class _OversizedStream:
        def __init__(self, total_bytes: int) -> None:
            self._remaining = total_bytes

        def read1(self, size: int) -> bytes:
            if self._remaining <= 0:
                return b""
            n = min(size, self._remaining)
            self._remaining -= n
            return b" " * n

    monkeypatch.setattr(
        requests,
        "get",
        lambda _url, **_kwargs: _StreamResponse(_OversizedStream(FETCH_MAX_BODY_BYTES + 1)),
    )
    with pytest.raises(GameMarketFetchError) as exc_info:
        bounded_module.bounded_json_get_pairs(
            "https://gamma-api.polymarket.com/events",
            [("slug", slug), ("limit", "1")],
        )
    assert exc_info.value.check == "body_size"
    assert exc_info.value.kind is FetchFailureKind.INVALID_PAYLOAD


def test_sports_event_batches_bisect_on_body_size_and_fail_loud_for_single_oversized_event(
    tmp_path: Path,
) -> None:
    oversized_slug = _wta_slug(3)
    instruments = [f"polymarket_sports:{_wta_slug(i)}" for i in range(4)]
    batch_sizes_seen: list[int] = []

    def get_pairs(_url: str, params: Sequence[tuple[str, str]]) -> list[JsonValue]:
        slugs = [val for key, val in params if key == "slug"]
        batch_sizes_seen.append(len(slugs))
        if len(slugs) > 2 or oversized_slug in slugs:
            raise GameMarketFetchError("body exceeds cap", check="body_size")
        return [_wta_event(int(slug.split("-")[1][1:4])) for slug in slugs]

    config = _make_config(instruments)
    scratch = tmp_path / "scratch"
    mod.materialize_nba_game_resolutions(
        config,
        scratch,
        venue=_venue(
            scratch,
            client=_FakeResolutionClient(_resolved_lookups(4)),
            get_json_pairs=get_pairs,
        ),
    )

    assert batch_sizes_seen == [4, 2, 2, 1, 1]
    assert [row_to_spec(r).slug for r in config.resolved_nba_game_specs] == [
        _wta_slug(0),
        _wta_slug(1),
        _wta_slug(2),
    ]
    assert config.excluded_nba_games == [
        {
            "instrument_id": f"polymarket_sports:{oversized_slug}",
            "reason": (
                "no resolvable moneyline spec: invalid_payload: GameMarketFetchError body_size"
            ),
        }
    ]
