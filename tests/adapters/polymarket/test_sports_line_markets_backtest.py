"""Tests for polymarket_sports spread/total line-market backtest support (B1, B3, B5)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from rivus.adapters.espn.nba_backtest_gamestate_seed import gamestate_field_seed
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.discovery.stored_universe_bars import _game_market_stored_bars
from rivus.adapters.polymarket.discovery.universe_bar_extent import stored_bar_extent
from rivus.adapters.polymarket.game_markets.game_join_types import ExclusionReason
from rivus.adapters.polymarket.game_markets.identities import sports_game_identities
from rivus.adapters.polymarket.game_markets.nba_game_resolution_materialize import (
    _malformed_slug_reason,
    materialize_nba_game_resolutions,
)
from rivus.adapters.polymarket.game_markets.nba_slate_venue import NbaSlateVenue
from rivus.adapters.polymarket.game_markets.resolve_game_market_filter import (
    resolve_game_market_filter,
)
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import bars_frame, slug_day
from rivus.adapters.polymarket.game_markets.sports_bar_types import SportsBarIngestResult
from rivus.adapters.polymarket.game_markets.sports_ensure_types import SportsObjectSpec
from rivus.adapters.polymarket.game_markets.sports_object_fetcher import SportsObjectFetcher
from rivus.core.contracts.backtest_result_metadata import BacktestResultMetadata
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.infra.config.errors import ConfigValidationError
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.deadline import EnsureDeadline
from rivus.core.market_data.bars.ensure.outcome import OutcomeStatus
from rivus.core.market_data.bars.ensure.types import Outcomes
from rivus.core.market_data.bars.timestamp_convention import stamped_parquet_bytes
from rivus.core.market_data.client import Bar
from rivus.core.market_data.closure.constant import CLOSURE_OBJECT_ROOT_ENV
from rivus.core.market_data.closure.nba_bar_coverage import NbaBarCoverageError
from rivus.core.market_data.closure.object import (
    MissingClosureObjectError,
    nba_object_requirements,
    sports_object_requirements,
    stage_closure_objects,
)
from rivus.core.market_data.closure.types import ClosureObjectKind
from rivus.core.market_data.fetch.governor import JobRequestGovernor
from rivus.core.market_data.fields.field.store import FieldStore, FieldStoreLocation
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.types import (
    PredictionContractSubtype,
    ResolutionLeg,
    ResolutionOutcome,
)
from rivus.core.prediction_markets.contracts.venue_resolution import VenueResolution
from rivus.core.prediction_markets.data.venue_resolution_store import VenueResolutionStore
from rivus.core.prediction_markets.discovery.game_spec_store import GameSpecStore
from rivus.core.prediction_markets.discovery.types import BarExtent
from rivus.core.prediction_markets.game_market.filter import GameMarketFilter
from rivus.core.prediction_markets.game_market.game_slug_league import (
    base_game_slug,
    slug_date,
    slug_market_type,
    validated_sports_league_code,
)
from rivus.core.prediction_markets.game_market.gamestate_fields import (
    SG_HOME_SCORE,
    sports_gamestate_field_definitions,
)
from rivus.core.prediction_markets.game_market.types import GameMarketType
from rivus.core.prediction_markets.stored_coverage_gate import StoredCoverageEnsure
from tests.adapters.polymarket.test_nfl_1m_game_market import _SLUG_NOV, _nfl_router

_GAME_DAY = date(2026, 11, 22)
_ML_ID = f"polymarket_sports:{_SLUG_NOV}"
_SPREAD_SLUG = f"{_SLUG_NOV}-spread-away-3pt5"
_TOTAL_SLUG = f"{_SLUG_NOV}-total-44pt5"
_ABSENT_SPREAD_SLUG = f"{_SLUG_NOV}-spread-home-6pt5"
_SPREAD_ID = f"polymarket_sports:{_SPREAD_SLUG}"
_TOTAL_ID = f"polymarket_sports:{_TOTAL_SLUG}"
_ABSENT_SPREAD_ID = f"polymarket_sports:{_ABSENT_SPREAD_SLUG}"


def _write_bar_object(
    backend: LocalStorageBackend,
    slug: str,
    *,
    frequency: str = "1m",
    first_day: str = "20261122",
    last_day: str = "20261122",
) -> str:
    instrument_id = f"polymarket_sports:{slug}"
    bar = Bar(
        instrument_id=instrument_id,
        timestamp=datetime(2026, 11, 22, 18, 0, tzinfo=timezone.utc),
        open=0.50,
        high=0.52,
        low=0.49,
        close=0.51,
        volume=100.0,
    )
    key = f"bar/polymarket_sports_{slug}_{frequency}_{first_day}_{last_day}.parquet"
    backend.write_bytes(key, stamped_parquet_bytes(bars_frame(instrument_id, [bar])))
    return key


def _write_gamestate_object(
    backend: LocalStorageBackend,
    slug: str,
    *,
    frequency: str = "1m",
    first_day: str = "20261122",
    last_day: str = "20261122",
) -> str:
    frame = pd.DataFrame(
        {
            "sequence": [1],
            "timestamp": [pd.Timestamp("2026-11-22T18:01:00Z")],
            "home_score": [7],
            "away_score": [3],
            "period": [1],
            "period_seconds_remaining": [600],
            "ended": [False],
        }
    )
    key = f"bar/polymarket_sports_{slug}_{frequency}_{first_day}_{last_day}_sg_gamestate.parquet"
    backend.write_bytes(key, stamped_parquet_bytes(frame))
    return key


def _noop_ensure_step() -> StoredCoverageEnsure:
    return StoredCoverageEnsure(
        ensure_nba_games=lambda *_args: Outcomes(()),
        nba_bar_key_prefix="bar/polymarket_nba_",
        sports_fetchers=lambda _backend: {},
        slug_day=slug_day,
    )


def test_b1_game_market_filter_defaults_and_opt_in_validation() -> None:
    default_filter = GameMarketFilter.from_dict(
        {"league": "nfl", "start_date": "2026-11-20", "end_date": "2026-11-25"}
    )
    assert default_filter.market_types == (GameMarketType.MONEYLINE,)
    assert default_filter.includes_line_markets is False

    opt_in = GameMarketFilter.from_dict(
        {
            "league": "nfl",
            "start_date": "2026-11-20",
            "end_date": "2026-11-25",
            "market_types": ["moneyline", "spreads", "totals", "spreads"],
        }
    )
    assert opt_in.market_types == (
        GameMarketType.MONEYLINE,
        GameMarketType.SPREADS,
        GameMarketType.TOTALS,
    )
    assert opt_in.includes_line_markets is True

    with pytest.raises(ValueError, match="non-empty"):
        GameMarketFilter.from_dict(
            {
                "league": "nfl",
                "start_date": "2026-11-20",
                "end_date": "2026-11-25",
                "market_types": [],
            }
        )
    with pytest.raises(ValueError, match="not supported"):
        GameMarketFilter.from_dict(
            {
                "league": "nfl",
                "start_date": "2026-11-20",
                "end_date": "2026-11-25",
                "market_types": ["props"],
            }
        )
    with pytest.raises(ValueError, match="ESPN-joined"):
        GameMarketFilter.from_dict(
            {
                "league": "atp",
                "start_date": "2026-11-20",
                "end_date": "2026-11-25",
                "market_types": ["spreads"],
            }
        )


def test_b1_rivus_config_refuses_line_markets_in_paper_and_live() -> None:
    paper = RivusConfig.from_dict(
        {
            "mode": "paper",
            "exchange": "polymarket",
            "strategy_name": "probe",
            "instruments": [],
            "prediction_universes": [
                {"asset_class": "game_market", "league": "nfl", "market_types": ["spreads"]}
            ],
            "primary_frequency": "1m",
            "bar_frequencies": ["1m"],
        }
    )
    with pytest.raises(ConfigValidationError, match="backtest-only"):
        paper.validate()


def test_b1_resolve_and_extent_keep_default_moneyline_and_opt_in_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    _write_bar_object(backend, _SLUG_NOV, first_day="20261121", last_day="20261122")
    _write_gamestate_object(backend, _SLUG_NOV, first_day="20261121", last_day="20261122")
    _write_bar_object(backend, _SPREAD_SLUG, first_day="20261120", last_day="20261122")
    _write_bar_object(backend, _TOTAL_SLUG, first_day="20261122", last_day="20261123")
    # Unmatched game's line file must not leak into resolved universe.
    _write_bar_object(backend, "nfl-buf-mia-2026-11-22-spread-home-3pt5")
    # Conflicting duplicate bar files for one line slug -> excluded as AMBIGUOUS_SOURCE.
    ambig_slug = f"{_SLUG_NOV}-total-48pt5"
    _write_bar_object(backend, ambig_slug, first_day="20261121", last_day="20261122")
    _write_bar_object(backend, ambig_slug, first_day="20261122", last_day="20261122")

    get_json, _ = _nfl_router()
    monkeypatch.setattr(
        "rivus.adapters.polymarket.discovery.stored_universe_bars.get_storage_backend",
        lambda: backend,
    )

    default_raw: dict[str, JsonValue] = {
        "asset_class": "game_market",
        "league": "nfl",
        "start_date": "2026-11-22",
        "end_date": "2026-11-22",
    }
    default_res = resolve_game_market_filter(
        GameMarketFilter.from_dict(default_raw), get_json, _noop_ensure_step(), backend
    )
    assert default_res.instrument_ids == (_ML_ID,)
    assert stored_bar_extent([default_raw], worldview_frequency="1m", backend=backend) == BarExtent(
        date(2026, 11, 21), date(2026, 11, 22)
    )
    default_stored = _game_market_stored_bars([default_raw], "1m", "2026-11-22", "2026-11-23")
    assert [g.instrument_id for g in default_stored.scheduled] == [_ML_ID]

    all_types_raw: dict[str, JsonValue] = {
        **default_raw,
        "market_types": ["moneyline", "spreads", "totals"],
    }
    all_res = resolve_game_market_filter(
        GameMarketFilter.from_dict(all_types_raw), get_json, _noop_ensure_step(), backend
    )
    assert all_res.instrument_ids == (_ML_ID, _SPREAD_ID, _TOTAL_ID)
    assert any(
        e.slug == ambig_slug and e.reason is ExclusionReason.AMBIGUOUS_SOURCE
        for e in all_res.excluded
    )
    assert stored_bar_extent(
        [all_types_raw], worldview_frequency="1m", backend=backend
    ) == BarExtent(date(2026, 11, 20), date(2026, 11, 23))
    spreads_only_raw: dict[str, JsonValue] = {**default_raw, "market_types": ["spreads"]}
    spreads_stored = _game_market_stored_bars([spreads_only_raw], "1m", "2026-11-22", "2026-11-23")
    assert [g.instrument_id for g in spreads_stored.scheduled] == [
        _SPREAD_ID,
        "polymarket_sports:nfl-buf-mia-2026-11-22-spread-home-3pt5",
    ]
    assert stored_bar_extent(
        [spreads_only_raw], worldview_frequency="1m", backend=backend
    ) == BarExtent(date(2026, 11, 20), date(2026, 11, 22))


def test_b1_line_only_filter_excludes_game_without_stored_lines(tmp_path: Path) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    _write_bar_object(backend, _SLUG_NOV)
    _write_gamestate_object(backend, _SLUG_NOV)
    get_json, _ = _nfl_router()

    filt = GameMarketFilter.from_dict(
        {
            "league": "nfl",
            "start_date": "2026-11-22",
            "end_date": "2026-11-22",
            "market_types": ["spreads"],
        }
    )
    res = resolve_game_market_filter(filt, get_json, _noop_ensure_step(), backend)
    assert res.instrument_ids == ()
    assert any(e.slug == _SLUG_NOV and e.reason is ExclusionReason.NO_BARS for e in res.excluded)


def test_b3_slug_date_and_slug_day_strip_line_suffix() -> None:
    assert base_game_slug(_SPREAD_SLUG) == _SLUG_NOV
    assert slug_market_type(_SLUG_NOV) is GameMarketType.MONEYLINE
    assert slug_market_type(_SPREAD_SLUG) is GameMarketType.SPREADS
    assert slug_market_type(_TOTAL_SLUG) is GameMarketType.TOTALS
    assert slug_day(_SPREAD_SLUG) == _GAME_DAY
    assert slug_day(_TOTAL_SLUG) == _GAME_DAY
    assert slug_date(_SPREAD_SLUG) == _GAME_DAY
    assert slug_date(_TOTAL_SLUG) == _GAME_DAY
    assert _malformed_slug_reason(_SPREAD_ID) is None
    assert _malformed_slug_reason(_TOTAL_ID) is None
    # Negative controls: malformed slugs still fail.
    assert slug_date("nfl-ari-no-2025-02-29-spread-home-3pt5") is None
    assert slug_date("nfl-bad-slug-spread-home-3pt5") is None
    with pytest.raises(ValueError):
        slug_day("nfl-bad-slug")


def test_b3_sports_object_fetcher_returns_empty_for_absent_line_slug_without_crash(
    tmp_path: Path,
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    produced: list[str] = []

    def _produce(slug: str) -> SportsBarIngestResult:
        produced.append(slug)
        raise AssertionError("line market must not invoke moneyline producer")

    fetcher = SportsObjectFetcher(
        spec=SportsObjectSpec(
            client="polymarket_sports_bars",
            kind=ClosureObjectKind.SPORTS_GAME_BARS,
            source="sports-game-bars",
            empty_version=1,
        ),
        backend=backend,
        produce=_produce,
        deadline=EnsureDeadline(60.0, clock=lambda: 0.0),
    )
    req = BarEnsureRequest(
        client="polymarket_sports_bars",
        instrument_id=_ABSENT_SPREAD_ID,
        frequency="1m",
        window_start=datetime(2026, 11, 21, tzinfo=timezone.utc),
        window_end=datetime(2026, 11, 24, tzinfo=timezone.utc),
    )
    (outcome,) = list(fetcher.fetch_and_store([req], datetime(2026, 11, 25, tzinfo=timezone.utc)))
    assert outcome.status is OutcomeStatus.EMPTY
    assert "sports-line-bars" in outcome.detail
    assert produced == []


def test_b3_stage_closure_objects_drops_absent_optional_line_ref_and_fails_required_ref(
    tmp_path: Path,
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path / "store")
    _write_bar_object(backend, _SLUG_NOV)
    _write_gamestate_object(backend, _SLUG_NOV)
    _write_bar_object(backend, _SPREAD_SLUG)

    reqs = (
        *sports_object_requirements(_ML_ID, "1m"),
        *sports_object_requirements(_SPREAD_ID, "1m"),
        *sports_object_requirements(_ABSENT_SPREAD_ID, "1m"),
    )
    config = RivusConfig.from_dict(
        {
            "mode": "backtest",
            "exchange": "polymarket",
            "instruments": [_ML_ID],
            "reference_instruments": [
                {"instrument_id": _SPREAD_ID, "frequencies": ["1m"], "optional": True},
                {"instrument_id": _ABSENT_SPREAD_ID, "frequencies": ["1m"], "optional": True},
            ],
            "primary_frequency": "1m",
            "bar_frequencies": ["1m"],
        }
    )
    config.backtest_result_metadata = BacktestResultMetadata(
        job_id="job-1",
        strategy_runtime_id="rt-1",
        strategy_id="test",
        strategy_name="test",
        user_id="user-1",
        worldview_id="wv-1",
        backtest_start="2026-11-22",
        backtest_end="2026-11-23",
        backtest_results_subdir="job-1",
    )
    skipped = stage_closure_objects(reqs, backend, tmp_path / "stage", config=config)

    assert set(skipped) == {_ABSENT_SPREAD_ID}
    assert config.instruments == [_ML_ID]
    assert config.reference_instrument_ids() == [_SPREAD_ID]
    assert config.excluded_nba_games == []
    assert config.backtest_result_metadata.absent_optional_references == (_ABSENT_SPREAD_ID,)

    # Negative control: a REQUIRED (non-optional) absent line ref must fail loud.
    strict_config = RivusConfig.from_dict(
        {
            "mode": "backtest",
            "exchange": "polymarket",
            "instruments": [_ML_ID],
            "reference_instruments": [
                {"instrument_id": _ABSENT_SPREAD_ID, "frequencies": ["1m"], "optional": False},
            ],
            "primary_frequency": "1m",
            "bar_frequencies": ["1m"],
        }
    )
    with pytest.raises(MissingClosureObjectError, match="required reference"):
        stage_closure_objects(reqs, backend, tmp_path / "stage_strict", config=strict_config)


def test_b3_materialize_resolutions_handles_cached_and_uncached_line_slugs(tmp_path: Path) -> None:
    durable_backend = LocalStorageBackend(root_dir=tmp_path / "durable")
    scratch_backend = LocalStorageBackend(root_dir=tmp_path / "scratch")
    spec_store = GameSpecStore(durable_backend)
    durable_res = VenueResolutionStore(durable_backend)
    scratch_res = VenueResolutionStore(scratch_backend)

    spread_cond = "0x" + "5" * 64
    total_cond = "0x" + "6" * 64
    cached_spec = PredictionContractSpec(
        instrument_id=_SPREAD_ID,
        venue="polymarket",
        condition_id=spread_cond,
        yes_token_id="5" * 20,
        no_token_id="5" * 21,
        underlying="NFL",
        strike_usd=None,
        expiry=datetime(2026, 11, 22, 21, 5, tzinfo=timezone.utc),
        contract_subtype=PredictionContractSubtype.GAME_MARKET,
        market_start=datetime(2026, 11, 22, 16, 0, tzinfo=timezone.utc),
        slug=_SPREAD_SLUG,
    )
    spec_store.insert_new([cached_spec])
    for cond, yes_tok, no_tok in (
        (spread_cond, "5" * 20, "5" * 21),
        (total_cond, "6" * 20, "6" * 21),
    ):
        durable_res.write(
            VenueResolution(
                venue=VenueId("polymarket"),
                condition_id=cond,
                resolved_at=datetime(2026, 11, 22, 21, 10, tzinfo=timezone.utc),
                outcome=ResolutionOutcome.DECIDED,
                winner=ResolutionLeg(token_id=yes_tok, payout=Decimal("1")),
                loser=ResolutionLeg(token_id=no_tok, payout=Decimal("0")),
            )
        )

    base_get, _ = _nfl_router()
    total_market: dict[str, JsonValue] = {
        "slug": _TOTAL_SLUG,
        "sportsMarketType": "totals",
        "question": _TOTAL_SLUG,
        "outcomes": json.dumps(["Over", "Under"]),
        "clobTokenIds": json.dumps(["6" * 20, "6" * 21]),
        "conditionId": total_cond,
        "gameStartTime": "2026-11-22 18:00:00+00",
        "closedTime": "2026-11-22 21:05:00+00",
        "closed": True,
        "negRisk": False,
        "orderPriceMinTickSize": 0.01,
    }

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        return base_get(url, params)

    def get_json_pairs(
        url: str, params: Sequence[tuple[str, str]]
    ) -> dict[str, JsonValue] | list[JsonValue]:
        payload = base_get(url, dict(params))
        event = cast(list[dict[str, JsonValue]], payload)[0]
        markets = cast(list[JsonValue], event["markets"])
        return [{**event, "markets": [*markets, total_market]}]

    venue = NbaSlateVenue(
        scratch_store=scratch_res,
        durable_store=durable_res,
        governor=JobRequestGovernor(),
        client=None,
        spec_store=spec_store,
        get_json=get_json,
        get_json_pairs=get_json_pairs,
    )
    config = RivusConfig.from_dict(
        {
            "mode": "backtest",
            "exchange": "polymarket",
            "instruments": [_SPREAD_ID, _TOTAL_ID],
            "primary_frequency": "1m",
            "bar_frequencies": ["1m"],
        }
    )
    materialize_nba_game_resolutions(config, tmp_path / "run_scratch", venue=venue)
    assert sorted(config.instruments) == sorted([_SPREAD_ID, _TOTAL_ID])
    assert {r["instrument_id"] for r in config.resolved_nba_game_specs} == {_SPREAD_ID, _TOTAL_ID}


def test_b5_gamestate_field_seed_skips_line_slugs_and_fails_on_line_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path / "store")
    _write_bar_object(backend, _SLUG_NOV)
    _write_gamestate_object(backend, _SLUG_NOV)
    _write_bar_object(backend, _SPREAD_SLUG)

    stage_root = tmp_path / "stage"
    config = RivusConfig.from_dict(
        {
            "mode": "backtest",
            "exchange": "polymarket",
            "instruments": [_ML_ID, _SPREAD_ID],
            "primary_frequency": "1m",
            "bar_frequencies": ["1m"],
        }
    )
    reqs = (
        *sports_object_requirements(_ML_ID, "1m"),
        *sports_object_requirements(_SPREAD_ID, "1m"),
    )
    stage_closure_objects(reqs, backend, stage_root, config=config)
    monkeypatch.setenv(CLOSURE_OBJECT_ROOT_ENV, str(stage_root))

    seed = gamestate_field_seed([SG_HOME_SCORE], [_ML_ID, _SPREAD_ID], "1m")
    assert seed is not None
    store = FieldStore(
        {d.name: d for d in sports_gamestate_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "field_cache"),
    )
    seed(store)
    obs = store.read_stored(_ML_ID, SG_HOME_SCORE)
    assert len(obs) == 1 and obs[0].value == pytest.approx(7.0)
    assert not store.series_exists(SG_HOME_SCORE, _SPREAD_ID)

    # Negative control: declaring sg_* with ONLY line slugs raises ValueError.
    with pytest.raises(ValueError, match="no polymarket_sports:"):
        gamestate_field_seed([SG_HOME_SCORE], [_SPREAD_ID, _TOTAL_ID], "1m")


def test_validated_sports_league_code_strictly_rejects_malformed_and_venue_only_lines() -> None:
    assert validated_sports_league_code(_SLUG_NOV) == "nfl"
    assert validated_sports_league_code(_SPREAD_SLUG) == "nfl"
    assert validated_sports_league_code(_TOTAL_SLUG) == "nfl"
    assert validated_sports_league_code("atp-sinner-alcaraz-2026-11-22") == "atp"
    assert validated_sports_league_code("atp-sinner-alcaraz-2026-11-22-spread-home-3pt5") is None
    assert validated_sports_league_code("../etc/passwd-2026-11-22-spread-home-3pt5") is None
    assert validated_sports_league_code("nfl-../etc/passwd-2026-11-22-spread-home-3pt5") is None
    assert validated_sports_league_code("nfl-ari-no-2026-02-30-spread-home-3pt5") is None
    assert validated_sports_league_code("bogus-a-b-2026-11-22-total-45pt5") is None


@pytest.mark.parametrize("mode", ("paper", "live"))
@pytest.mark.parametrize(
    ("exchange", "instruments", "references"),
    (
        ("coinbase", ["coinbase:BTC-USD"], [_SPREAD_ID]),
        (
            "coinbase",
            ["coinbase:BTC-USD"],
            [{"instrument_id": _TOTAL_ID, "frequencies": ["1m"], "optional": True}],
        ),
        (
            "robinhood",
            ["us_equity:AAPL"],
            [{"instrument_id": _SPREAD_ID, "frequencies": ["1m"], "optional": True}],
        ),
        ("polymarket", [_SPREAD_ID], []),
    ),
)
def test_b1_non_polymarket_and_explicit_line_slugs_refused_in_paper_and_live(
    mode: str,
    exchange: str,
    instruments: list[str],
    references: list[object],
) -> None:
    cfg = RivusConfig.from_dict(
        {
            "mode": mode,
            "exchange": exchange,
            "instruments": instruments,
            "reference_instruments": references,
            "primary_frequency": "1m",
            "bar_frequencies": ["1m"],
        }
    )
    with pytest.raises(ConfigValidationError, match="backtest-only"):
        cfg.validate()


def test_b3_stage_closure_objects_enforces_reference_invariants(tmp_path: Path) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path / "store")
    _write_bar_object(backend, _SLUG_NOV)
    _write_gamestate_object(backend, _SLUG_NOV)

    def _metadata() -> BacktestResultMetadata:
        return BacktestResultMetadata(
            job_id="job-inv",
            strategy_runtime_id="rt-1",
            strategy_id="test",
            strategy_name="test",
            user_id="user-1",
            worldview_id="wv-1",
            backtest_start="2026-11-22",
            backtest_end="2026-11-23",
            backtest_results_subdir="job-inv",
        )

    no_meta_cfg = RivusConfig.from_dict(
        {
            "mode": "backtest",
            "exchange": "polymarket",
            "instruments": [_ML_ID],
            "reference_instruments": [
                {"instrument_id": _ABSENT_SPREAD_ID, "frequencies": ["1m"], "optional": True}
            ],
            "primary_frequency": "1m",
            "bar_frequencies": ["1m"],
        }
    )
    reqs_opt = (
        *sports_object_requirements(_ABSENT_SPREAD_ID, "1m"),
        *sports_object_requirements(_ML_ID, "1m"),
    )
    with pytest.raises(RuntimeError, match="backtest_result_metadata"):
        stage_closure_objects(reqs_opt, backend, tmp_path / "s_nometa", config=no_meta_cfg)

    req_fail_cfg = RivusConfig.from_dict(
        {
            "mode": "backtest",
            "exchange": "polymarket",
            "instruments": [_ML_ID],
            "reference_instruments": [
                {"instrument_id": _ABSENT_SPREAD_ID, "frequencies": ["1m"], "optional": True},
                {"instrument_id": _TOTAL_ID, "frequencies": ["1m"], "optional": False},
            ],
            "primary_frequency": "1m",
            "bar_frequencies": ["1m"],
        }
    )
    req_fail_cfg.backtest_result_metadata = _metadata()
    reqs_both = (
        *sports_object_requirements(_ABSENT_SPREAD_ID, "1m"),
        *sports_object_requirements(_TOTAL_ID, "1m"),
        *sports_object_requirements(_ML_ID, "1m"),
    )
    with pytest.raises(MissingClosureObjectError) as exc_req:
        stage_closure_objects(reqs_both, backend, tmp_path / "s_reqkey", config=req_fail_cfg)
    assert _TOTAL_ID in exc_req.value.requirement_key
    assert _ABSENT_SPREAD_ID not in exc_req.value.requirement_key

    traded_fail_cfg = RivusConfig.from_dict(
        {
            "mode": "backtest",
            "exchange": "polymarket",
            "instruments": [_TOTAL_ID],
            "reference_instruments": [
                {"instrument_id": _ABSENT_SPREAD_ID, "frequencies": ["1m"], "optional": True}
            ],
            "primary_frequency": "1m",
            "bar_frequencies": ["1m"],
        }
    )
    traded_fail_cfg.backtest_result_metadata = _metadata()
    reqs_traded_fail = (
        *sports_object_requirements(_ABSENT_SPREAD_ID, "1m"),
        *sports_object_requirements(_TOTAL_ID, "1m"),
    )
    with pytest.raises(MissingClosureObjectError) as exc_traded:
        stage_closure_objects(
            reqs_traded_fail, backend, tmp_path / "s_tradedkey", config=traded_fail_cfg
        )
    assert _TOTAL_ID in exc_traded.value.requirement_key
    assert _ABSENT_SPREAD_ID not in exc_traded.value.requirement_key

    dual_opt_cfg = RivusConfig.from_dict(
        {
            "mode": "backtest",
            "exchange": "polymarket",
            "instruments": [_ML_ID, _ABSENT_SPREAD_ID],
            "reference_instruments": [
                {"instrument_id": _ABSENT_SPREAD_ID, "frequencies": ["1m"], "optional": True}
            ],
            "primary_frequency": "1m",
            "bar_frequencies": ["1m"],
        }
    )
    dual_opt_cfg.backtest_result_metadata = _metadata()
    stage_closure_objects(reqs_opt, backend, tmp_path / "s_dual_opt", config=dual_opt_cfg)
    assert dual_opt_cfg.instruments == [_ML_ID]
    assert dual_opt_cfg.reference_instrument_ids() == []

    dual_req_cfg = RivusConfig.from_dict(
        {
            "mode": "backtest",
            "exchange": "polymarket",
            "instruments": [_ML_ID, _ABSENT_SPREAD_ID],
            "reference_instruments": [
                {"instrument_id": _ABSENT_SPREAD_ID, "frequencies": ["1m"], "optional": False}
            ],
            "primary_frequency": "1m",
            "bar_frequencies": ["1m"],
        }
    )
    with pytest.raises(MissingClosureObjectError, match="required reference"):
        stage_closure_objects(reqs_opt, backend, tmp_path / "s_dual_req", config=dual_req_cfg)

    undeclared_cfg = RivusConfig.from_dict(
        {
            "mode": "backtest",
            "exchange": "polymarket",
            "instruments": [],
            "reference_instruments": [],
            "primary_frequency": "1m",
            "bar_frequencies": ["1m"],
        }
    )
    with pytest.raises(MissingClosureObjectError):
        stage_closure_objects(
            sports_object_requirements(_ABSENT_SPREAD_ID, "1m"),
            backend,
            tmp_path / "s_undecl",
            config=undeclared_cfg,
        )

    stale_nba_id = "polymarket_nba:nba-bos-nyk-2026-11-22"
    raw_df = pd.DataFrame(
        {
            "timestamp": [datetime(2026, 11, 22, 18, 0, tzinfo=timezone.utc)],
            "open": [0.5],
            "high": [0.5],
            "low": [0.5],
            "close": [0.5],
            "volume": [1.0],
        }
    )
    stale_bytes = raw_df.to_parquet(index=False)
    backend.write_bytes(
        "bar/polymarket_nba_nba-bos-nyk-2026-11-22_1m_20261122_20261122.parquet", stale_bytes
    )
    backend.write_bytes(
        "bar/polymarket_nba_nba-bos-nyk-2026-11-22_1m_20261122_20261122_gamestate.parquet",
        stale_bytes,
    )
    stale_ref_cfg = RivusConfig.from_dict(
        {
            "mode": "backtest",
            "exchange": "polymarket",
            "instruments": [_TOTAL_ID],
            "reference_instruments": [
                {"instrument_id": stale_nba_id, "frequencies": ["1m"], "optional": True}
            ],
            "primary_frequency": "1m",
            "bar_frequencies": ["1m"],
        }
    )
    stale_ref_cfg.backtest_result_metadata = _metadata()
    reqs_stale_ref = (
        *nba_object_requirements(stale_nba_id, "1m"),
        *sports_object_requirements(_TOTAL_ID, "1m"),
    )
    with pytest.raises(MissingClosureObjectError) as exc_non_stale:
        stage_closure_objects(
            reqs_stale_ref, backend, tmp_path / "s_staleref", config=stale_ref_cfg
        )
    assert not isinstance(exc_non_stale.value, NbaBarCoverageError)
    assert _TOTAL_ID in exc_non_stale.value.requirement_key


def test_b3_sports_game_identities_resolves_line_slug_and_rejects_venue_only_line() -> None:
    base_get, _ = _nfl_router()
    total_cond = "0x" + "7" * 64
    total_market: dict[str, JsonValue] = {
        "slug": _TOTAL_SLUG,
        "sportsMarketType": "totals",
        "question": _TOTAL_SLUG,
        "outcomes": json.dumps(["Over", "Under"]),
        "clobTokenIds": json.dumps(["7" * 20, "7" * 21]),
        "conditionId": total_cond,
        "gameStartTime": "2026-11-22 18:00:00+00",
        "closedTime": "2026-11-22 21:05:00+00",
        "closed": True,
        "negRisk": False,
        "orderPriceMinTickSize": 0.01,
    }

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        payload = base_get(url, params)
        if "events" in url and isinstance(payload, list) and payload:
            event = cast(dict[str, JsonValue], payload[0])
            markets = cast(list[JsonValue], event["markets"])
            return [{**event, "markets": [*markets, total_market]}]
        return payload

    atp_line = "polymarket_sports:atp-sinner-alcaraz-2026-11-22-spread-home-3pt5"
    specs, excluded = sports_game_identities([_TOTAL_ID, atp_line], get_json)
    assert _TOTAL_ID in specs
    assert specs[_TOTAL_ID].condition_id == total_cond
    assert atp_line in excluded
    assert "venue-only" in excluded[atp_line]
