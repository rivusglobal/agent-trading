"""Per-call switches of the historical bar fetcher."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class FetchOptions:
    """Per-call switches of ``fetch_bars``: read/write the cache, use the venue's history
    endpoint, and densify prediction-market bars (``None`` = the fetcher's own setting).

    ``tiered_cache=False`` is for a live backfill: stored shards inside its window must not
    stand in for history the vendor was never asked for. The exact-window cache still applies.
    ``split_adjusted=False`` returns the stored (vendor) share basis, for a caller that persists."""

    use_cache: bool = True
    use_history_endpoint: bool = True
    densify: Optional[bool] = None
    tiered_cache: bool = True
    split_adjusted: bool = True


DEFAULT_FETCH_OPTIONS = FetchOptions()
