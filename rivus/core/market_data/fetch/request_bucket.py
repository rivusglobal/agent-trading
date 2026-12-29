"""Outbound request buckets: the pacing, retry and bar-prewarm facts a data source declares."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final, NewType

from rivus.core.market_data.fetch.retry import VenueRetryPolicy

RequestBucket = NewType("RequestBucket", str)

# Default schedule: 10s/30s/60s/120s between 5 rate-limit attempts (220s worst case).
DEFAULT_RETRY_POLICY: Final[VenueRetryPolicy] = VenueRetryPolicy(
    max_attempts=5,
    rate_limit_backoff_seconds=(10.0, 30.0, 60.0, 120.0),
    transient_backoff_seconds=(0.5, 1.0, 2.0, 4.0),
    retry_after_cap_seconds=300.0,
)


class BarListing(StrEnum):
    """Where the listing lifecycle (delisting date) of a bar-prewarm bucket's instruments lives."""

    CATALOG_ROW = "catalog_row"
    CATALOG_ROW_WHEN_CANONICAL = "catalog_row_when_canonical"
    NO_LISTING_LIFECYCLE = "no_listing_lifecycle"


@dataclass(frozen=True)
class RequestBucketPolicy:
    """One bucket's steady-state pacing (requests/second, at or below the source's documented
    limit) and bounded-retry schedule. ``bar_listing`` is set for a bar-prewarm bucket (one
    ``<bucket>_bars`` ensurer client each) and ``None`` otherwise. ``resolution_lookups``: the
    bucket that paces venue-resolution lookups; exactly one bucket sets it."""

    bucket: RequestBucket
    requests_per_second: float
    retry_policy: VenueRetryPolicy
    bar_listing: BarListing | None
    resolution_lookups: bool
