"""FeedId & VenueDescriptorRegistry extra_source_feeds tests for Open-Meteo NFL forecasts."""

from __future__ import annotations

import pytest

from rivus.adapters.espn.descriptor import ESPN_DESCRIPTOR, ESPN_VENUE_ID
from rivus.adapters.open_meteo.constant import (
    CLIENT_OPEN_METEO_NFL_FORECAST,
    NFL_FORECAST_TEMP_F,
    OPEN_METEO_NFL_FORECAST_FIELD_NAMES,
)
from rivus.adapters.open_meteo.descriptor import (
    OPEN_METEO_NFL_FORECAST_FEED,
    OPEN_METEO_NFL_FORECAST_SOURCE_FEED,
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


def test_open_meteo_extra_source_feed_registers_without_adding_venue() -> None:
    assert OPEN_METEO_NFL_FORECAST_FEED == FeedId(CLIENT_OPEN_METEO_NFL_FORECAST)
    registry = VenueDescriptorRegistry(
        (ESPN_DESCRIPTOR,),
        (ESPN_VENUE_ID,),
        extra_source_feeds=(OPEN_METEO_NFL_FORECAST_SOURCE_FEED,),
    )
    assert "open_meteo" not in registry.ids()
    assert "open_meteo" not in registry.config_exchanges
    with pytest.raises(UnknownVenueIdError):
        registry.require("open_meteo")

    assert registry.feed_id(CLIENT_OPEN_METEO_NFL_FORECAST) == OPEN_METEO_NFL_FORECAST_FEED
    assert OPEN_METEO_NFL_FORECAST_FEED in registry.registered_feeds()
    spec = registry.source_feed(CLIENT_OPEN_METEO_NFL_FORECAST)
    assert spec == OPEN_METEO_NFL_FORECAST_SOURCE_FEED
    assert spec is not None
    assert spec.feed_id == OPEN_METEO_NFL_FORECAST_FEED
    assert spec.unlagged_event_time is False
    assert registry.field_feed(NFL_FORECAST_TEMP_F) == spec
    assert spec in registry.source_feeds()
    assert spec not in registry.event_time_source_feeds()
    assert spec.field_names == frozenset(OPEN_METEO_NFL_FORECAST_FIELD_NAMES)

    prior = require_venue_descriptors()
    set_venue_descriptors(registry)
    try:
        cfg = RivusConfig.from_dict(
            {
                "mode": "backtest",
                "instruments": ["polymarket_sports:nfl-chi-gb-2025-10-12"],
                "backtest_start": "2025-10-12",
                "backtest_end": "2025-10-13",
                "feed_delay_seconds": {OPEN_METEO_NFL_FORECAST_FEED: 60},
            }
        )
        assert cfg.feed_delay(OPEN_METEO_NFL_FORECAST_FEED) == 60

        with pytest.raises(UnknownFeedIdError):
            registry.feed_id("open_meteo_unregistered")
        with pytest.raises(ConfigValidationError, match="feed_delay_seconds"):
            RivusConfig.from_dict(
                {
                    "mode": "backtest",
                    "instruments": ["polymarket_sports:nfl-chi-gb-2025-10-12"],
                    "backtest_start": "2025-10-12",
                    "backtest_end": "2025-10-13",
                    "feed_delay_seconds": {"open_meteo_unregistered": 30},
                }
            )
    finally:
        set_venue_descriptors(prior)


def test_open_meteo_extra_source_feeds_rejects_duplicate_field() -> None:
    with pytest.raises(ValueError, match="source feed field"):
        VenueDescriptorRegistry(
            (ESPN_DESCRIPTOR,),
            (ESPN_VENUE_ID,),
            extra_source_feeds=(
                SourceFeedSpec(
                    client="unique_client",
                    feed_id=FeedId("unique_feed"),
                    field_names=frozenset({NFL_FORECAST_TEMP_F}),
                ),
                OPEN_METEO_NFL_FORECAST_SOURCE_FEED,
            ),
        )
