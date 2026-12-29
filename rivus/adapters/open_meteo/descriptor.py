"""Open-Meteo non-venue FieldStore feed spec for ``feed_delay_seconds`` compatibility."""

from __future__ import annotations

from typing import Final

from rivus.adapters.open_meteo.constant import (
    CLIENT_OPEN_METEO_NFL_FORECAST,
    OPEN_METEO_NFL_FORECAST_FIELD_NAMES,
)
from rivus.core.contracts.constant import FeedId
from rivus.core.contracts.venue.descriptor import SourceFeedSpec

OPEN_METEO_NFL_FORECAST_FEED: Final[FeedId] = FeedId(CLIENT_OPEN_METEO_NFL_FORECAST)

OPEN_METEO_NFL_FORECAST_SOURCE_FEED: Final[SourceFeedSpec] = SourceFeedSpec(
    client=CLIENT_OPEN_METEO_NFL_FORECAST,
    feed_id=OPEN_METEO_NFL_FORECAST_FEED,
    field_names=frozenset(OPEN_METEO_NFL_FORECAST_FIELD_NAMES),
    unlagged_event_time=False,
)
