"""The runtime services a prediction-market bar prewarm runs against."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend
    from rivus.core.market_data.client import Bar
    from rivus.core.market_data.fetch.governor import JobRequestGovernor


class DurableBarCache(Protocol):
    """A cross-run bar cache over durable ``tiers`` in preference order: read from the first
    tier whose coverage contains the window, write to every tier."""

    @property
    def tiers(self) -> "tuple[StorageBackend, ...]": ...

    def read_covering(
        self, instrument_id: str, frequency: str, start: datetime, end: datetime
    ) -> "tuple[int, list[Bar]] | None": ...

    def write_all(
        self, instrument_id: str, frequency: str, start: datetime, end: datetime, bars: "list[Bar]"
    ) -> None: ...


@dataclass(frozen=True)
class PrewarmServices:
    """The request governor, durable cache, clock and fetch concurrency of one prewarm.

    ``durable_cache`` is the cross-run bar cache. ``governor`` paces the Data API fetches
    (``None``: the prewarm builds its own). ``now`` is the clock the provably-final coverage
    horizon is taken from (``None``: the current UTC time); ``max_workers`` bounds the Phase-B
    fetch pool (``None``: the module default). The last three are injectable for deterministic
    tests.
    """

    durable_cache: DurableBarCache
    governor: "JobRequestGovernor | None" = None
    now: datetime | None = None
    max_workers: int | None = None
