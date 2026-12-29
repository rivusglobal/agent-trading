"""FeedId & VenueDescriptorRegistry extra_source_feeds tests for nflverse weekly injuries."""

from __future__ import annotations

import pytest

from rivus.adapters.espn.descriptor import ESPN_DESCRIPTOR, ESPN_VENUE_ID
from rivus.adapters.nflverse.constant import (
    CLIENT_NFLVERSE_INJURIES,
    NFL_HOME_QB_OUT,
    NFLVERSE_INJURIES_FIELD_NAMES,
)
from rivus.adapters.nflverse.descriptor import (
    NFLVERSE_INJURIES_FEED,
    NFLVERSE_INJURIES_SOURCE_FEED,
)
from rivus.core.contracts.constant import FeedId
from rivus.core.contracts.venue.descriptor import (
    SourceFeedSpec,
    UnknownFeedIdError,
    UnknownVenueIdError,
    VenueDescriptorRegistry,
    require_venue_descriptors,
    set_venue_descriptors,
)
from rivus.core.infra.config.errors import ConfigValidationError
from rivus.core.infra.config.rivus_config import RivusConfig


def test_nflverse_extra_source_feed_registers_without_adding_venue() -> None:
    assert NFLVERSE_INJURIES_FEED == FeedId(CLIENT_NFLVERSE_INJURIES)
    registry = VenueDescriptorRegistry(
        (ESPN_DESCRIPTOR,),
        (ESPN_VENUE_ID,),
        extra_source_feeds=(NFLVERSE_INJURIES_SOURCE_FEED,),
    )
    assert "nflverse" not in registry.ids()
    assert "nflverse" not in registry.config_exchanges
    with pytest.raises(UnknownVenueIdError):
        registry.require("nflverse")

    assert registry.feed_id(CLIENT_NFLVERSE_INJURIES) == NFLVERSE_INJURIES_FEED
    assert NFLVERSE_INJURIES_FEED in registry.registered_feeds()
    spec = registry.source_feed(CLIENT_NFLVERSE_INJURIES)
    assert spec == NFLVERSE_INJURIES_SOURCE_FEED
    assert spec is not None
    assert spec.feed_id == NFLVERSE_INJURIES_FEED
    assert spec.unlagged_event_time is False
    assert registry.field_feed(NFL_HOME_QB_OUT) == spec
    assert spec in registry.source_feeds()
    assert spec not in registry.event_time_source_feeds()
    assert NFLVERSE_INJURIES_FIELD_NAMES == tuple(
        sorted(NFLVERSE_INJURIES_FIELD_NAMES, key=NFLVERSE_INJURIES_FIELD_NAMES.index)
    )
    assert NFL_HOME_QB_OUT in spec.field_names

    prior = require_venue_descriptors()
    set_venue_descriptors(registry)
    try:
        cfg = RivusConfig.from_dict(
            {
                "mode": "backtest",
                "instruments": ["polymarket_sports:nfl-buf-kc-2025-11-09"],
                "backtest_start": "2025-11-09",
                "backtest_end": "2025-11-10",
                "feed_delay_seconds": {NFLVERSE_INJURIES_FEED: 60},
            }
        )
        assert cfg.feed_delay(NFLVERSE_INJURIES_FEED) == 60

        with pytest.raises(UnknownFeedIdError):
            registry.feed_id("espn_nfl_schedule_fatigue")
        with pytest.raises(ConfigValidationError, match="feed_delay_seconds"):
            RivusConfig.from_dict(
                {
                    "mode": "backtest",
                    "instruments": ["polymarket_sports:nfl-buf-kc-2025-11-09"],
                    "backtest_start": "2025-11-09",
                    "backtest_end": "2025-11-10",
                    "feed_delay_seconds": {"espn_nfl_schedule_fatigue": 30},
                }
            )
    finally:
        set_venue_descriptors(prior)


def test_extra_source_feeds_rejects_duplicate_client_feed_id_and_field() -> None:
    with pytest.raises(ValueError, match="source feed client"):
        VenueDescriptorRegistry(
            (ESPN_DESCRIPTOR,),
            (ESPN_VENUE_ID,),
            extra_source_feeds=(
                SourceFeedSpec(
                    client="espn_tennis_gamestate",
                    feed_id=FeedId("unique_feed"),
                    field_names=frozenset({"unique_field"}),
                ),
            ),
        )
    with pytest.raises(ValueError, match="source feed id"):
        VenueDescriptorRegistry(
            (ESPN_DESCRIPTOR,),
            (ESPN_VENUE_ID,),
            extra_source_feeds=(
                SourceFeedSpec(
                    client="unique_client",
                    feed_id=FeedId("espn_tennis_gamestate"),
                    field_names=frozenset({"unique_field"}),
                ),
            ),
        )
    with pytest.raises(ValueError, match="source feed field"):
        VenueDescriptorRegistry(
            (ESPN_DESCRIPTOR,),
            (ESPN_VENUE_ID,),
            extra_source_feeds=(
                SourceFeedSpec(
                    client="unique_client",
                    feed_id=FeedId("unique_feed"),
                    field_names=frozenset({NFL_HOME_QB_OUT}),
                ),
                NFLVERSE_INJURIES_SOURCE_FEED,
            ),
        )
