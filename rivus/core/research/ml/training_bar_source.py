"""Where the ML trainer reads (and, when allowed, hydrates) its training bars."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol


class TrainingBarSource(Protocol):
    """The bar cache a training run reads, plus the governed fetch that fills its gaps.

    The production implementation is built by the launching entry point and handed to
    ``MLTrainer``; the trainer never constructs a bar fetcher itself.
    """

    def available_range(self, instrument: str, frequency: str) -> tuple[datetime, datetime] | None:
        """First and last cached bar timestamps, or None when nothing is cached."""
        ...

    def fetch_bars_from_cache(
        self, instrument: str, frequency: str, start: datetime, end: datetime
    ) -> list:
        """Cached bars of ``instrument`` over ``[start, end]``; never fetches from a vendor."""
        ...

    def hydrate(self, instrument: str, frequency: str, start: datetime, end: datetime) -> None:
        """Fill the cache for ``instrument`` over ``[start, end]`` from its source."""
        ...
