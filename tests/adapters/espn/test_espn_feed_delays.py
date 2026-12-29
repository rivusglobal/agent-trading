"""Regression and anti-lookahead tests for ESPN FieldStore feed_delay_seconds registration."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NBA_PBP_FEATURES,
    CLIENT_ESPN_NFL_PBP_FEATURES,
    CLIENT_ESPN_TENNIS_GAMESTATE,
    ESPN_NBA_HOME_EFG_PCT,
    ESPN_NBA_HOME_POSSESSION,
    ESPN_NBA_PBP_FEATURES_FIELD_NAMES,
    ESPN_NFL_HOME_NET_PASS_YARDS,
    ESPN_NFL_HOME_TIMEOUTS_REMAINING,
    ESPN_NFL_PBP_FEATURES_FIELD_NAMES,
    ESPN_TENNIS_GAMESTATE_FIELD_NAMES,
)
from rivus.adapters.espn.descriptor import (
    ESPN_DESCRIPTOR,
    ESPN_NBA_PBP_FEATURES_FEED,
    ESPN_NBA_PBP_FEED,
    ESPN_NFL_PBP_FEATURES_FEED,
    ESPN_SPORTS_PBP_FEED,
    ESPN_TENNIS_GAMESTATE_FEED,
)
from rivus.adapters.espn.nba_pbp_features_source import nba_pbp_features_field_definitions
from rivus.core.backtesting.reproducibility.stamp import ReproducibilityStamp
from rivus.core.contracts.constant import MAX_FEED_DELAY_SECONDS, FeedId
from rivus.core.contracts.execution_mode import ExecutionMode
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import (
    SourceFeedSpec,
    UnknownFeedIdError,
    VenueDescriptor,
    VenueDescriptorRegistry,
    require_venue_descriptors,
)
from rivus.core.infra.config.errors import ConfigValidationError
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.closure.staged_data_manifest import StagedDataManifest
from rivus.core.market_data.closure.types import (
    ClosureObjectKind,
    DataManifestStatus,
    StagedDataReason,
)
from rivus.core.market_data.fields.field.series_writer import stage_series_file_with_delay
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.field.writer import delay_shifted_observations
from rivus.core.market_data.fields.types import CarryRoute
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid


def _minimal_descriptor(
    venue_id: str,
    *,
    closure_kind_feeds: tuple[tuple[str, FeedId], ...] = (),
    source_feeds: tuple[SourceFeedSpec, ...] = (),
) -> VenueDescriptor:
    return replace(
        ESPN_DESCRIPTOR,
        venue_id=VenueId(venue_id),
        instrument_prefixes=frozenset(),
        instrument_conventions=(),
        request_buckets=(),
        closure_kind_feeds=closure_kind_feeds,
        source_feeds=source_feeds,
    )


def test_espn_descriptor_registers_pbp_features_and_sibling_feeds() -> None:
    registry = require_venue_descriptors()
    assert ESPN_NBA_PBP_FEATURES_FEED == FeedId(CLIENT_ESPN_NBA_PBP_FEATURES)
    assert ESPN_NFL_PBP_FEATURES_FEED == FeedId(CLIENT_ESPN_NFL_PBP_FEATURES)
    assert ESPN_TENNIS_GAMESTATE_FEED == FeedId(CLIENT_ESPN_TENNIS_GAMESTATE)
    assert registry.feed_id("espn_nba_pbp") == ESPN_NBA_PBP_FEED
    assert registry.feed_id("espn_sports_pbp") == ESPN_SPORTS_PBP_FEED
    assert registry.feed_id("espn_nba_pbp_features") == ESPN_NBA_PBP_FEATURES_FEED
    assert registry.feed_id("espn_nfl_pbp_features") == ESPN_NFL_PBP_FEATURES_FEED
    assert registry.feed_id("espn_tennis_gamestate") == ESPN_TENNIS_GAMESTATE_FEED
    assert {
        ESPN_NBA_PBP_FEED,
        ESPN_SPORTS_PBP_FEED,
        ESPN_NBA_PBP_FEATURES_FEED,
        ESPN_NFL_PBP_FEATURES_FEED,
        ESPN_TENNIS_GAMESTATE_FEED,
    } <= registry.registered_feeds()

    pbp_spec = registry.source_feed(CLIENT_ESPN_NBA_PBP_FEATURES)
    assert pbp_spec is not None
    assert pbp_spec.feed_id == ESPN_NBA_PBP_FEATURES_FEED
    assert pbp_spec.unlagged_event_time is True
    assert pbp_spec.field_names == frozenset(ESPN_NBA_PBP_FEATURES_FIELD_NAMES)

    nfl_pbp_spec = registry.source_feed(CLIENT_ESPN_NFL_PBP_FEATURES)
    assert nfl_pbp_spec is not None
    assert nfl_pbp_spec.feed_id == ESPN_NFL_PBP_FEATURES_FEED
    assert nfl_pbp_spec.unlagged_event_time is True
    assert nfl_pbp_spec.field_names == frozenset(ESPN_NFL_PBP_FEATURES_FIELD_NAMES)

    tennis_spec = registry.source_feed(CLIENT_ESPN_TENNIS_GAMESTATE)
    assert tennis_spec is not None
    assert tennis_spec.feed_id == ESPN_TENNIS_GAMESTATE_FEED
    assert tennis_spec.unlagged_event_time is False
    assert tennis_spec.field_names == frozenset(ESPN_TENNIS_GAMESTATE_FIELD_NAMES)

    assert registry.field_feed(ESPN_NBA_HOME_EFG_PCT) == pbp_spec
    assert registry.field_feed(ESPN_NFL_HOME_NET_PASS_YARDS) == nfl_pbp_spec
    assert registry.field_feed(ESPN_NFL_HOME_TIMEOUTS_REMAINING) == nfl_pbp_spec
    assert registry.field_feed("tennis_status") == tennis_spec
    assert registry.field_feed("unregistered_field") is None
    assert pbp_spec in registry.source_feeds()
    assert nfl_pbp_spec in registry.source_feeds()
    assert tennis_spec in registry.source_feeds()
    assert pbp_spec in registry.event_time_source_feeds()
    assert nfl_pbp_spec in registry.event_time_source_feeds()
    assert tennis_spec not in registry.event_time_source_feeds()
    assert ESPN_DESCRIPTOR in registry.descriptors


@pytest.mark.parametrize(
    "unregistered_feed",
    [
        "espn_nba_schedule_fatigue",
        "espn_nfl_schedule_fatigue",
        "espn_tennis_prematch",
        "espn_core_odds",
        "kalshi_nba_odds",
        "kalshi_nfl_odds",
        "kalshi_tennis_odds",
        "polymarket_smart_money",
        "nba_game_bars",
        "sports_game_bars",
        "unknown_feed",
    ],
)
def test_non_live_pbp_and_unknown_feeds_rejected(unregistered_feed: str) -> None:
    registry = require_venue_descriptors()
    with pytest.raises(UnknownFeedIdError):
        registry.feed_id(unregistered_feed)
    with pytest.raises(ConfigValidationError, match="feed_delay_seconds"):
        RivusConfig.from_dict(
            {
                "mode": "backtest",
                "instruments": ["polymarket_sports:nba-bos-lal-2025-11-15"],
                "backtest_start": "2025-11-15",
                "backtest_end": "2025-11-16",
                "feed_delay_seconds": {unregistered_feed: 75},
            }
        )


def test_rivus_config_accepts_item_583_espn_nba_pbp_features_delay() -> None:
    cfg = RivusConfig.from_dict(
        {
            "mode": "backtest",
            "instruments": ["polymarket_sports:nba-bos-lal-2025-11-15"],
            "backtest_start": "2025-11-15",
            "backtest_end": "2025-11-16",
            "feed_delay_seconds": {
                "espn_nba_pbp_features": 75,
                "espn_nfl_pbp_features": 45,
                "espn_tennis_gamestate": 30,
                "espn_nba_pbp": 60,
                "espn_sports_pbp": 45,
            },
        }
    )
    assert cfg.feed_delay(ESPN_NBA_PBP_FEATURES_FEED) == 75
    assert cfg.feed_delay(ESPN_NFL_PBP_FEATURES_FEED) == 45
    assert cfg.feed_delay(ESPN_TENNIS_GAMESTATE_FEED) == 30
    assert cfg.feed_delay(ESPN_NBA_PBP_FEED) == 60
    assert cfg.feed_delay(ESPN_SPORTS_PBP_FEED) == 45
    assert cfg.feed_delay_seconds[ESPN_NBA_PBP_FEATURES_FEED] == 75

    default_cfg = RivusConfig.from_dict(
        {
            "mode": "backtest",
            "instruments": ["polymarket_sports:nba-bos-lal-2025-11-15"],
            "backtest_start": "2025-11-15",
            "backtest_end": "2025-11-16",
        }
    )
    assert default_cfg.feed_delay(ESPN_NBA_PBP_FEATURES_FEED) == 0


@pytest.mark.parametrize(
    "bad_value",
    [-1, True, False, MAX_FEED_DELAY_SECONDS + 1, 1.5, "75"],
)
def test_rivus_config_rejects_invalid_pbp_features_delay_values(bad_value: object) -> None:
    with pytest.raises(ConfigValidationError, match="feed_delay_seconds"):
        RivusConfig.from_dict(
            {
                "mode": "backtest",
                "instruments": ["polymarket_sports:nba-bos-lal-2025-11-15"],
                "backtest_start": "2025-11-15",
                "backtest_end": "2025-11-16",
                "feed_delay_seconds": {"espn_nba_pbp_features": bad_value},
            }
        )


@pytest.mark.parametrize("mode", [ExecutionMode.PAPER, ExecutionMode.LIVE])
def test_paper_and_live_reject_nonzero_espn_nba_pbp_features_delay(mode: ExecutionMode) -> None:
    cfg = RivusConfig(
        mode=mode,
        exchange="okx",
        instruments=["BTC-USDT"],
        feed_delay_seconds={ESPN_NBA_PBP_FEATURES_FEED: 75},
    )
    with pytest.raises(ConfigValidationError, match="feed_delay_seconds"):
        cfg.validate()


def test_registry_rejects_duplicate_closure_or_source_feeds() -> None:
    base = _minimal_descriptor(
        "v1",
        closure_kind_feeds=((ClosureObjectKind.NBA_GAME_GAMESTATE, ESPN_NBA_PBP_FEED),),
        source_feeds=(
            SourceFeedSpec(
                client="c1",
                feed_id=FeedId("f1"),
                field_names=frozenset({"field_a"}),
            ),
        ),
    )
    dup_closure = _minimal_descriptor(
        "v2",
        closure_kind_feeds=((ClosureObjectKind.NBA_GAME_GAMESTATE, FeedId("other")),),
    )
    with pytest.raises(ValueError, match="closure kind"):
        VenueDescriptorRegistry(descriptors=(base, dup_closure), config_exchanges=("backtest",))

    dup_client = _minimal_descriptor(
        "v2",
        source_feeds=(
            SourceFeedSpec(
                client="c1",
                feed_id=FeedId("f2"),
                field_names=frozenset({"field_b"}),
            ),
        ),
    )
    with pytest.raises(ValueError, match="source feed client"):
        VenueDescriptorRegistry(descriptors=(base, dup_client), config_exchanges=("backtest",))

    dup_field = _minimal_descriptor(
        "v2",
        source_feeds=(
            SourceFeedSpec(
                client="c2",
                feed_id=FeedId("f2"),
                field_names=frozenset({"field_a"}),
            ),
        ),
    )
    with pytest.raises(ValueError, match="source feed field"):
        VenueDescriptorRegistry(descriptors=(base, dup_field), config_exchanges=("backtest",))


def test_stamp_roundtrip_preserves_espn_nba_pbp_features_delay() -> None:
    stamp = ReproducibilityStamp(
        engine_build_hash="a" * 64,
        strategy_source_code_hash=None,
        strategy_closure_hash=None,
        fees_bps=0.0,
        fees_maker_bps=0.0,
        fee_model=None,
        slippage_bps=0.0,
        universe_count=1,
        universe_sha256="b" * 64,
        window_start="2025-11-15",
        window_end="2025-11-16",
        bar_frequencies=("15s",),
        primary_frequency="15s",
        cloud_backend=None,
        store_backend="postgres",
        agent_backend=None,
        data_manifest_status=DataManifestStatus.NOT_STAGED,
        data_manifest=StagedDataManifest.pre_fingerprint_path(
            StagedDataReason.IN_PROCESS_NO_STAGING
        ),
        fee_schedules_assumed=None,
        feed_delay_seconds={ESPN_NBA_PBP_FEATURES_FEED: 75},
    )
    payload = stamp.to_dict()
    assert payload["feed_delay_seconds"] == {"espn_nba_pbp_features": 75}
    reloaded = ReproducibilityStamp.from_dict(payload)
    assert reloaded == stamp
    assert reloaded.feed_delay_seconds == {ESPN_NBA_PBP_FEATURES_FEED: 75}


def test_stage_series_file_with_delay_prevents_15s_bar_lookahead(tmp_path: Path) -> None:
    defs = {d.name: d for d in nba_pbp_features_field_definitions()}
    canonical = FieldStore(
        defs,
        location=FieldStoreLocation(root=tmp_path / "canonical"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    inst = "polymarket_sports:nba-bos-lal-2025-11-15"
    t_play_1 = datetime(2025, 11, 16, 0, 10, 0, tzinfo=timezone.utc)
    t_play_2 = t_play_1 + timedelta(seconds=90)
    canonical.append_many(
        inst,
        ESPN_NBA_HOME_EFG_PCT,
        [
            FieldObservation(timestamp=t_play_1, value=0.60),
            FieldObservation(timestamp=t_play_2, value=0.70),
        ],
    )
    canonical.append_many(
        inst,
        ESPN_NBA_HOME_POSSESSION,
        [
            FieldObservation(timestamp=t_play_1, value=1.0),
            FieldObservation(timestamp=t_play_2, value=0.0),
        ],
    )

    delayed_root = tmp_path / "scratch_delayed"
    delayed_store = FieldStore(
        defs,
        location=FieldStoreLocation(root=delayed_root),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    for field_name in (ESPN_NBA_HOME_EFG_PCT, ESPN_NBA_HOME_POSSESSION):
        stage_series_file_with_delay(
            canonical.series_path(field_name, inst),
            delayed_store.series_path(field_name, inst),
            75,
        )

    grid = BarGrid(Frequency.S_15, MarketCalendar.CONTINUOUS)
    asof = t_play_1 + timedelta(seconds=180)
    efg_delayed = delayed_store.read_aligned(inst, ESPN_NBA_HOME_EFG_PCT, 13, grid, asof)
    poss_delayed = delayed_store.read_aligned(inst, ESPN_NBA_HOME_POSSESSION, 13, grid, asof)

    # Play 1 at 00:10:00 shifted by +75s -> visible starting at 00:11:15 (index 5).
    for idx in range(5):
        assert math.isnan(efg_delayed[idx]), f"lookahead at idx={idx}"
        assert math.isnan(poss_delayed[idx]), f"lookahead at idx={idx}"
    # Indices 5..10 (00:11:15 .. 00:12:30) carry Play 1; Play 2 (+75s = 00:12:45) starts at idx 11.
    for idx in range(5, 11):
        assert efg_delayed[idx] == pytest.approx(0.60)
        assert poss_delayed[idx] == pytest.approx(1.0)
    for idx in range(11, 13):
        assert efg_delayed[idx] == pytest.approx(0.70)
        assert poss_delayed[idx] == pytest.approx(0.0)

    # Control: delay=0 copies canonical timestamps without shifting.
    zero_store = FieldStore(
        defs,
        location=FieldStoreLocation(root=tmp_path / "scratch_zero"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    stage_series_file_with_delay(
        canonical.series_path(ESPN_NBA_HOME_EFG_PCT, inst),
        zero_store.series_path(ESPN_NBA_HOME_EFG_PCT, inst),
        0,
    )
    efg_zero = zero_store.read_aligned(inst, ESPN_NBA_HOME_EFG_PCT, 13, grid, asof)
    assert efg_zero[0] == pytest.approx(0.60)


def test_delay_shifted_observations_contract(tmp_path: Path) -> None:
    t0 = datetime(2025, 11, 16, 0, 10, 0, tzinfo=timezone.utc)
    obs = [
        FieldObservation(timestamp=t0, value=1.0),
        FieldObservation(timestamp=t0 + timedelta(seconds=15), value=2.0),
    ]
    shifted = delay_shifted_observations(obs, 75)
    assert [o.timestamp for o in shifted] == [o.timestamp + timedelta(seconds=75) for o in obs]
    assert [o.value for o in shifted] == [1.0, 2.0]
    assert delay_shifted_observations(obs, 0) == [replace(o) for o in obs]

    with pytest.raises(ValueError, match=r"\[0, 86400\]"):
        delay_shifted_observations(obs, -1)
    with pytest.raises(FileNotFoundError):
        stage_series_file_with_delay(tmp_path / "missing.parquet", tmp_path / "out.parquet", 75)
