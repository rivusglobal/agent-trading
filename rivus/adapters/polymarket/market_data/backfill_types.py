"""Small value types and enums of ``rivus.adapters.polymarket.market_data``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.adapters.polymarket.market_data.durable_bar_cache import TieredDurableCache
from rivus.core.infra.storage.base import StorageBackend


@dataclass(frozen=True)
class BackfillRuntime:
    """The durable cache, trade client, coverage skip flag and clock one backfill run uses."""

    durable_cache: TieredDurableCache
    client: PolymarketDataClient
    skip_covered: bool
    now: datetime


class BackfillStatus(StrEnum):
    """Per-contract outcome of a trade-bar backfill attempt."""

    WRITTEN = "written"
    SKIPPED_COVERED = "skipped_covered"
    ZERO_BARS = "zero_bars"
    FETCHED_NOT_DURABLE = "fetched_not_durable"
    OUTSIDE_FEED_HORIZON = "outside_feed_horizon"
    FAILED = "failed"


@dataclass(frozen=True)
class CatalogDiscovery:
    """Whether a catalog backfill first discovers specs, and where it reads the seed and
    persists them."""

    discover_specs: bool
    seed_path: Path
    storage_backend: StorageBackend
    rediscover: Rediscover | None = None


@dataclass(frozen=True)
class Rediscover:
    """Drop cached per-date discovery before discovering: every date, or only dates caching
    fewer than ``below_spec_count`` specs when set."""

    below_spec_count: int | None


@dataclass(frozen=True)
class SpecSelection:
    """Which catalog specs a backfill covers: direction contracts of one underlying and duration
    that overlap ``[start, end)``, optionally narrowed to one ``slug`` or ``instrument_id``."""

    underlying: str
    duration_minutes: int
    start: datetime
    end: datetime
    slug: str | None
    instrument_id: str | None
