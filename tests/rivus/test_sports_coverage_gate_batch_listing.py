"""Regression tests for batched closure-object listing and lazy sports ensure deadlines."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
from azure.core.exceptions import HttpResponseError

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.game_markets import resolve_game_market_filter as resolver_mod
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import (
    plan_sports_bars,
    run_sports_bar_ingest,
    slug_day,
)
from rivus.adapters.polymarket.game_markets.sports_bar_types import (
    SportsBarDrop,
    SportsBarDropReason,
    SportsBarIngestResult,
)
from rivus.adapters.polymarket.game_markets.sports_ensure_types import SportsObjectSpec
from rivus.adapters.polymarket.game_markets.sports_object_fetcher import SportsObjectFetcher
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.bar_stamp_store import write_empty_sentinel
from rivus.core.market_data.bars.ensure.constant import (
    CLIENT_VENUE_SPORTS_BARS,
    EMPTY_SENTINEL_PREFIX,
    SPORTS_BARS_SOURCE,
    SPORTS_ENSURE_DEADLINE_SECONDS,
)
from rivus.core.market_data.bars.ensure.deadline import EnsureDeadline
from rivus.core.market_data.bars.ensure.types import Outcomes
from rivus.core.market_data.bars.freshness import BAR_COMPLETENESS_LAG
from rivus.core.market_data.bars.timestamp_convention import stamped_parquet_bytes
from rivus.core.market_data.client import Bar
from rivus.core.market_data.closure.object import (
    nba_object_requirements,
    sports_object_requirements,
    stage_closure_objects,
    stored_object_keys,
    stored_object_keys_by_requirement,
)
from rivus.core.market_data.closure.object_ensure import ensure_closure_objects
from rivus.core.market_data.closure.types import (
    BarRequirement,
    ClosureObjectKind,
    ClosureObjectRequirement,
)
from rivus.core.market_data.hooks import live_fetch_hook
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.game_market.constant import (
    GAME_MARKET_INSTRUMENT_PREFIX,
    VENUE_WINDOW_PAD_DAYS,
)
from rivus.core.prediction_markets.game_market.filter import GameMarketFilter
from rivus.core.prediction_markets.game_market.game_slug_league import league_of_slug
from rivus.core.prediction_markets.game_market.nba_bar_file_convention import nba_parquet_bytes
from rivus.core.prediction_markets.game_market.types import GameMarketType
from rivus.core.prediction_markets.stored_coverage_gate import (
    StoredCoverage,
    StoredCoverageEnsure,
    sports_games_with_stored_objects,
    sports_line_slugs_with_stored_bars,
)

_UTC = timezone.utc
_CONDITION_ID = "0x" + "ab" * 32


def _http_403() -> HttpResponseError:
    err = HttpResponseError("AuthorizationPermissionMismatch")
    err.status_code = 403
    return err


class _BatchPolicyCountingBackend(LocalStorageBackend):
    """Local backend mirroring Batch blob policy: ``bar/`` FILL, ``prediction_markets/`` READ."""

    def __init__(self, root_dir: Path, *, list_tick_seconds: float = 0.0) -> None:
        super().__init__(root_dir=root_dir)
        self.list_calls: list[str] = []
        self.exists_calls: list[str] = []
        self.clock_seconds: float = 0.0
        self._list_tick_seconds = list_tick_seconds

    def list_keys(self, prefix: str = "") -> list[str]:
        self.list_calls.append(prefix)
        self.clock_seconds += self._list_tick_seconds
        return super().list_keys(prefix)

    def exists(self, key: str) -> bool:
        self.exists_calls.append(key)
        return super().exists(key)

    def write_bytes(self, key: str, data: bytes) -> None:
        if key.startswith("prediction_markets/"):
            raise _http_403()
        super().write_bytes(key, data)

    def write_bytes_if_match(self, key: str, data: bytes, expected_version: str) -> str:
        if key.startswith("prediction_markets/"):
            raise _http_403()
        return super().write_bytes_if_match(key, data, expected_version)


def _stamped_bars_bytes(instrument_id: str, ts: datetime) -> bytes:
    frame = pd.DataFrame(
        {
            "instrument_id": [instrument_id],
            "timestamp": [pd.Timestamp(ts)],
            "open": [0.5],
            "high": [0.55],
            "low": [0.45],
            "close": [0.52],
            "volume": [100.0],
        }
    )
    return stamped_parquet_bytes(frame)


def _write_atp_bars(
    backend: StorageBackend, slug: str, day_token: str = "20260501", end_token: str = ""
) -> str:
    end = end_token or day_token
    key = f"bar/polymarket_sports_{slug}_1m_{day_token}_{end}.parquet"
    ts = datetime(2026, 5, 1, 12, 0, tzinfo=_UTC)
    backend.write_bytes(key, _stamped_bars_bytes(f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}", ts))
    return key


def _write_nfl_game(backend: LocalStorageBackend, slug: str, day_token: str = "20260910") -> None:
    inst = f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}"
    ts = datetime(2026, 9, 10, 17, 0, tzinfo=_UTC)
    bars_key = f"bar/polymarket_sports_{slug}_1m_{day_token}_{day_token}.parquet"
    gs_key = f"bar/polymarket_sports_{slug}_1m_{day_token}_{day_token}_sg_gamestate.parquet"
    backend.write_bytes(bars_key, _stamped_bars_bytes(inst, ts))
    gs_frame = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp(ts)],
            "home_score": [7.0],
            "away_score": [3.0],
        }
    )
    backend.write_bytes(gs_key, gs_frame.to_parquet(index=False))


def test_atp_coverage_gate_batches_listings_and_starts_deadline_after_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Large ATP resolves batch ``list_keys`` and start the ensure deadline after listing."""
    monkeypatch.delenv(live_fetch_hook.BAR_NO_BACKFILL_ENV, raising=False)
    settled_day = (datetime.now(_UTC) - BAR_COMPLETENESS_LAG).date() - timedelta(days=1)
    game_day = settled_day - timedelta(days=30)
    day_str = game_day.isoformat()
    day_token = day_str.replace("-", "")

    # Each list_keys advances the clock by 15s: N=120 per-slug calls would consume 1800s > 600s.
    backend = _BatchPolicyCountingBackend(tmp_path / "store", list_tick_seconds=15.0)
    covered_slugs = [f"atp-cov{i:03d}-opp{i:03d}-{day_str}" for i in range(100)]
    ambiguous_slug = f"atp-amb000-opp000-{day_str}"
    sentineled_slugs = [f"atp-emp{i:02d}-opp{i:02d}-{day_str}" for i in range(10)]
    unresolved_slugs = [f"atp-unr{i:02d}-opp{i:02d}-{day_str}" for i in range(6)]
    fetchable_slugs = [f"atp-fet{i:02d}-opp{i:02d}-{day_str}" for i in range(3)]
    all_slugs = [
        *covered_slugs,
        ambiguous_slug,
        *sentineled_slugs,
        *unresolved_slugs,
        *fetchable_slugs,
    ]

    for slug in covered_slugs:
        _write_atp_bars(backend, slug, day_token)
    _write_atp_bars(backend, ambiguous_slug, day_token, day_token)
    _write_atp_bars(
        backend, ambiguous_slug, day_token, (game_day + timedelta(days=1)).strftime("%Y%m%d")
    )

    as_of = datetime.now(_UTC)
    window_start = datetime(game_day.year, game_day.month, game_day.day, tzinfo=_UTC)
    window_end = window_start + timedelta(days=1 + VENUE_WINDOW_PAD_DAYS)
    for slug in sentineled_slugs:
        req = BarEnsureRequest(
            CLIENT_VENUE_SPORTS_BARS,
            f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}",
            "1m",
            window_start,
            window_end,
        )
        write_empty_sentinel(backend, req, as_of, "zero_bars", 0)

    backend.list_calls.clear()
    backend.exists_calls.clear()
    backend.clock_seconds = 0.0

    fetcher_started_at: list[float] = []
    produced_calls: list[str] = []

    def build_fetchers(store: StorageBackend) -> Mapping[str, SportsObjectFetcher]:
        fetcher_started_at.append(backend.clock_seconds)
        deadline = EnsureDeadline.after(
            SPORTS_ENSURE_DEADLINE_SECONDS, clock=lambda: backend.clock_seconds
        )

        def produce(slug: str) -> SportsBarIngestResult:
            produced_calls.append(slug)
            if slug in fetchable_slugs:
                _write_atp_bars(store, slug, day_token)
                return SportsBarIngestResult((slug,), 1, ())
            return SportsBarIngestResult(
                (), 0, (SportsBarDrop(slug, SportsBarDropReason.SPEC_UNRESOLVED, "no home player"),)
            )

        bars_fetcher = SportsObjectFetcher(
            SportsObjectSpec(
                CLIENT_VENUE_SPORTS_BARS, ClosureObjectKind.SPORTS_GAME_BARS, SPORTS_BARS_SOURCE, 0
            ),
            store,
            produce,
            deadline,
        )
        return {CLIENT_VENUE_SPORTS_BARS: bars_fetcher}

    step = StoredCoverageEnsure(
        ensure_nba_games=lambda *_a: Outcomes(()),
        nba_bar_key_prefix="bar/polymarket_nba_",
        sports_fetchers=build_fetchers,
        slug_day=slug_day,
    )

    coverage = sports_games_with_stored_objects(
        league_of_slug(covered_slugs[0]), all_slugs, backend, step, frequency="1m"
    )

    assert coverage == StoredCoverage(
        covered=frozenset((*covered_slugs, *fetchable_slugs)),
        ambiguous=frozenset({ambiguous_slug}),
    )
    assert sorted(produced_calls) == sorted((*unresolved_slugs, *fetchable_slugs))
    # Fetchers were constructed only after the initial bulk list_stored() completed.
    assert fetcher_started_at == [15.0]
    # Bulk league listing ran (not 120 per-slug calls), plus 1 sentinel listing + 3 stamp listings.
    assert backend.list_calls.count("bar/polymarket_sports_atp-") == 3
    assert backend.list_calls.count(f"{EMPTY_SENTINEL_PREFIX}{CLIENT_VENUE_SPORTS_BARS}/") == 1
    assert len(backend.list_calls) <= 10
    # Absent sentinels (unresolved + fetchable) were skipped without per-key exists() probes.
    sentinel_exists = [k for k in backend.exists_calls if k.startswith(EMPTY_SENTINEL_PREFIX)]
    assert len(sentinel_exists) == len(sentineled_slugs)


@pytest.mark.parametrize("mode", ["all_covered", "live_fetch_disabled", "all_recent_deferred"])
def test_sports_coverage_gate_skips_fetcher_instantiation_when_no_ensure_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    backend = _BatchPolicyCountingBackend(tmp_path / "store")
    settled_day = (datetime.now(_UTC) - BAR_COMPLETENESS_LAG).date() - timedelta(days=1)
    old_day = (settled_day - timedelta(days=20)).isoformat()
    recent_day = settled_day.isoformat()

    if mode == "all_recent_deferred":
        monkeypatch.delenv(live_fetch_hook.BAR_NO_BACKFILL_ENV, raising=False)
        slugs = [f"atp-rec{i:02d}-opp{i:02d}-{recent_day}" for i in range(10)]
    else:
        slugs = [f"atp-cov{i:02d}-opp{i:02d}-{old_day}" for i in range(10)]
        if mode == "all_covered":
            monkeypatch.delenv(live_fetch_hook.BAR_NO_BACKFILL_ENV, raising=False)
            for slug in slugs:
                _write_atp_bars(backend, slug, old_day.replace("-", ""))
        else:
            monkeypatch.setenv(live_fetch_hook.BAR_NO_BACKFILL_ENV, "1")
            _write_atp_bars(backend, slugs[0], old_day.replace("-", ""))

    backend.list_calls.clear()

    def forbid_fetchers(_store: object) -> Mapping[str, SportsObjectFetcher]:
        pytest.fail("sports_fetchers must not be called when no game is ensured")

    step = StoredCoverageEnsure(
        ensure_nba_games=lambda *_a: Outcomes(()),
        nba_bar_key_prefix="bar/polymarket_nba_",
        sports_fetchers=forbid_fetchers,
        slug_day=slug_day,
    )

    coverage = sports_games_with_stored_objects(
        league_of_slug(slugs[0]), slugs, backend, step, frequency="1m"
    )

    expected_lists = 2 if mode == "all_recent_deferred" else 1
    assert backend.list_calls == ["bar/polymarket_sports_atp-"] * expected_lists
    if mode == "all_covered":
        assert coverage.covered == frozenset(slugs)
    elif mode == "live_fetch_disabled":
        assert coverage.covered == frozenset({slugs[0]})
    else:
        assert coverage.covered == frozenset()


def test_stored_object_keys_by_requirement_matches_single_lookup_across_atp_nfl_and_nba(
    tmp_path: Path,
) -> None:
    backend = _BatchPolicyCountingBackend(tmp_path / "store")
    atp_slugs = [f"atp-p{i}-q{i}-2026-05-01" for i in range(6)]
    nfl_slugs = [f"nfl-a{i}-b{i}-2026-09-10" for i in range(4)]
    nba_ids = [f"polymarket_nba:nba-t{i}-u{i}-2025-11-09" for i in range(4)]

    for slug in atp_slugs[:4]:
        key = _write_atp_bars(backend, slug, "20260501")
        backend.write_bytes(f"{key}.stamp.json", b"{}")
    # Ambiguous ATP slug with two date-span files.
    _write_atp_bars(backend, atp_slugs[4], "20260501", "20260501")
    _write_atp_bars(backend, atp_slugs[4], "20260501", "20260502")

    for slug in nfl_slugs[:3]:
        _write_nfl_game(backend, slug, "20260910")

    nba_ts = pd.Timestamp(datetime(2025, 11, 9, 15, 0, tzinfo=_UTC))
    nba_bars = nba_parquet_bytes(pd.DataFrame({"timestamp": [nba_ts], "close": [0.5]}))
    nba_gs = nba_parquet_bytes(
        pd.DataFrame({"timestamp": [nba_ts], "home_score": [10.0], "away_score": [8.0]})
    )
    # Mix canonical "15s" and legacy seconds token "15".
    for idx, inst in enumerate(nba_ids[:3]):
        tok = "15" if idx == 1 else "15s"
        stem = f"bar/{inst.replace(':', '_')}_{tok}_20251109_20251109"
        backend.write_bytes(f"{stem}.parquet", nba_bars)
        backend.write_bytes(f"{stem}_gamestate.parquet", nba_gs)

    reqs: list[ClosureObjectRequirement] = [
        *(
            req
            for slug in atp_slugs
            for req in sports_object_requirements(f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}", "1m")
        ),
        *(
            req
            for slug in nfl_slugs
            for req in sports_object_requirements(f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}", "1m")
        ),
        *(req for inst in nba_ids for req in nba_object_requirements(inst, "15s")),
    ]

    backend.list_calls.clear()
    batched = stored_object_keys_by_requirement(backend, reqs)

    assert sorted(backend.list_calls) == [
        "bar/polymarket_nba_",
        "bar/polymarket_sports_atp-",
        "bar/polymarket_sports_nfl-",
    ]
    for req in reqs:
        assert sorted(batched[req]) == sorted(stored_object_keys(backend, req))
    assert (
        len(
            batched[
                sports_object_requirements(f"{GAME_MARKET_INSTRUMENT_PREFIX}{atp_slugs[4]}", "1m")[
                    0
                ]
            ]
        )
        == 2
    )


def test_ensure_and_stage_closure_objects_batch_listings_for_atp_and_nfl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(live_fetch_hook.BAR_NO_BACKFILL_ENV, raising=False)
    backend = _BatchPolicyCountingBackend(tmp_path / "store")
    atp_slugs = [f"atp-s{i:02d}-t{i:02d}-2026-05-01" for i in range(40)]
    nfl_slugs = [f"nfl-h{i:02d}-a{i:02d}-2026-09-10" for i in range(15)]

    for slug in atp_slugs:
        _write_atp_bars(backend, slug, "20260501")
    for slug in nfl_slugs:
        _write_nfl_game(backend, slug, "20260910")

    all_ids = [f"{GAME_MARKET_INSTRUMENT_PREFIX}{s}" for s in (*atp_slugs, *nfl_slugs)]
    t0 = datetime(2026, 5, 1, tzinfo=_UTC)
    t1 = datetime(2026, 9, 12, tzinfo=_UTC)
    bar_reqs = [BarRequirement(inst, "1m", t0, t1, t0, t1) for inst in all_ids]
    obj_reqs = [req for inst in all_ids for req in sports_object_requirements(inst, "1m")]

    backend.list_calls.clear()
    report = ensure_closure_objects(bar_reqs, obj_reqs, backend, {}, datetime.now(_UTC))
    assert report.results == ()
    assert sorted(backend.list_calls) == [
        "bar/polymarket_sports_atp-",
        "bar/polymarket_sports_nfl-",
    ]

    backend.list_calls.clear()
    scratch = tmp_path / "bar_cache"
    config = RivusConfig(instruments=all_ids)
    skipped = stage_closure_objects(obj_reqs, backend, scratch, config=config)

    assert skipped == {}
    assert config.instruments == all_ids
    assert sorted(backend.list_calls) == [
        "bar/polymarket_sports_atp-",
        "bar/polymarket_sports_nfl-",
    ]
    assert len(list(scratch.glob("*.parquet"))) == len(atp_slugs) + 2 * len(nfl_slugs)


def test_resolve_game_market_filter_atp_readonly_spec_cache_completes_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end ATP resolve under Batch blob policy: bar/ FILL + prediction_markets/ READ 403."""
    monkeypatch.delenv(live_fetch_hook.BAR_NO_BACKFILL_ENV, raising=False)
    backend = _BatchPolicyCountingBackend(tmp_path / "store")
    settled_day = (datetime.now(_UTC) - BAR_COMPLETENESS_LAG).date() - timedelta(days=1)
    game_day = settled_day - timedelta(days=20)
    day_str = game_day.isoformat()
    day_token = day_str.replace("-", "")

    covered_slugs = [f"atp-cov{i:02d}-opp{i:02d}-{day_str}" for i in range(15)]
    missing_slug = f"atp-sinner-alcaraz-{day_str}"
    for slug in covered_slugs:
        _write_atp_bars(backend, slug, day_token)

    gamma_event: dict[str, JsonValue] = {
        "slug": missing_slug,
        "teams": [
            {"name": "Sinner", "ordering": "home"},
            {"name": "Alcaraz", "ordering": "away"},
        ],
        "markets": [
            {
                "sportsMarketType": "moneyline",
                "question": "Sinner vs Alcaraz",
                "conditionId": _CONDITION_ID,
                "clobTokenIds": '["100001", "100002"]',
                "outcomes": '["Sinner", "Alcaraz"]',
                "gameStartTime": f"{day_str} 12:00:00+00",
                "closedTime": f"{day_str} 14:30:00+00",
                "orderPriceMinTickSize": 0.01,
                "negRisk": False,
                "closed": True,
            }
        ],
    }

    def get_json(url: str, params: Mapping[str, str]) -> list[JsonValue]:
        del url, params
        return [gamma_event]

    def fetch_bars(spec: PredictionContractSpec, _freq: str) -> list[Bar]:
        return [
            Bar(
                instrument_id=spec.instrument_id,
                timestamp=datetime(game_day.year, game_day.month, game_day.day, 11, 0, tzinfo=_UTC),
                open=0.5,
                high=0.6,
                low=0.4,
                close=0.55,
                volume=100.0,
            )
        ]

    def build_fetchers(store: StorageBackend) -> Mapping[str, SportsObjectFetcher]:
        def produce(slug: str) -> SportsBarIngestResult:
            day = slug_day(slug)
            return run_sports_bar_ingest(
                plan_sports_bars([slug], (day, day)),
                get_json=get_json,
                fetch_bars=fetch_bars,
                backend=store,
                tolerate_readonly_spec_cache=True,
            )

        return {
            CLIENT_VENUE_SPORTS_BARS: SportsObjectFetcher(
                SportsObjectSpec(
                    CLIENT_VENUE_SPORTS_BARS,
                    ClosureObjectKind.SPORTS_GAME_BARS,
                    SPORTS_BARS_SOURCE,
                    0,
                ),
                store,
                produce,
                EnsureDeadline.after(SPORTS_ENSURE_DEADLINE_SECONDS),
            )
        }

    all_slugs = tuple(sorted((*covered_slugs, missing_slug)))
    monkeypatch.setattr(resolver_mod, "venue_only_game_window", lambda *_a: (all_slugs, ()))

    backend.list_calls.clear()
    filt = GameMarketFilter(league_of_slug(missing_slug), game_day, game_day, bar_frequency="1m")
    step = StoredCoverageEnsure(
        ensure_nba_games=lambda *_a: Outcomes(()),
        nba_bar_key_prefix="bar/polymarket_nba_",
        sports_fetchers=build_fetchers,
        slug_day=slug_day,
    )

    resolved = resolver_mod.resolve_game_market_filter(filt, get_json, step, bar_backend=backend)

    assert resolved.instrument_ids == tuple(
        f"{GAME_MARKET_INSTRUMENT_PREFIX}{s}" for s in all_slugs
    )
    assert resolved.excluded == ()
    assert backend.list_calls.count("bar/polymarket_sports_atp-") == 2


def test_sports_line_slugs_with_stored_bars_lists_league_prefix_only_once(tmp_path: Path) -> None:
    backend = _BatchPolicyCountingBackend(tmp_path / "store")
    base_slug = "nfl-buf-kc-2026-09-10"
    spread_slug = f"{base_slug}-spread-home-3pt5"
    ambiguous_total_slug = f"{base_slug}-total-47pt5"
    unmatched_spread_slug = "nfl-dal-phi-2026-09-10-spread-home-2pt5"

    ts = datetime(2026, 9, 10, 17, 0, tzinfo=_UTC)
    for slug, day_end in (
        (spread_slug, "20260910"),
        (ambiguous_total_slug, "20260910"),
        (ambiguous_total_slug, "20260911"),
        (unmatched_spread_slug, "20260910"),
    ):
        backend.write_bytes(
            f"bar/polymarket_sports_{slug}_1m_20260910_{day_end}.parquet",
            _stamped_bars_bytes(f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}", ts),
        )

    backend.list_calls.clear()
    filt = GameMarketFilter(
        league_of_slug(base_slug),
        datetime(2026, 9, 10, tzinfo=_UTC).date(),
        datetime(2026, 9, 10, tzinfo=_UTC).date(),
        bar_frequency="1m",
        market_types=(GameMarketType.SPREADS, GameMarketType.TOTALS),
    )
    coverage = sports_line_slugs_with_stored_bars(filt, frozenset({base_slug}), backend)

    assert coverage == StoredCoverage(
        covered=frozenset({spread_slug}),
        ambiguous=frozenset({ambiguous_total_slug}),
    )
    assert backend.list_calls == ["bar/polymarket_sports_nfl-"]
