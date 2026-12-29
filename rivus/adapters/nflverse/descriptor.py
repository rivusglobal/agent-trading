"""nflverse non-venue FieldStore feed spec for ``feed_delay_seconds`` compatibility."""

from __future__ import annotations

from typing import Final

from rivus.adapters.nflverse.constant import (
    CLIENT_NFLVERSE_INJURIES,
    NFLVERSE_INJURIES_FIELD_NAMES,
)
from rivus.core.contracts.constant import FeedId
from rivus.core.contracts.venue.descriptor import SourceFeedSpec

NFLVERSE_INJURIES_FEED: Final[FeedId] = FeedId(CLIENT_NFLVERSE_INJURIES)

NFLVERSE_INJURIES_SOURCE_FEED: Final[SourceFeedSpec] = SourceFeedSpec(
    client=CLIENT_NFLVERSE_INJURIES,
    feed_id=NFLVERSE_INJURIES_FEED,
    field_names=frozenset(NFLVERSE_INJURIES_FIELD_NAMES),
    unlagged_event_time=False,
)
