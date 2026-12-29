"""BarFetchSource — Protocol for any source that returns OHLCV bars.

The ``HistoricalDataFetcher`` depends on this Protocol rather than a concrete
venue client, so the same cache pipeline can serve any venue.
"""

from __future__ import annotations

from datetime import datetime
from typing import List, Protocol, runtime_checkable

from rivus.core.market_data.client import Bar


@runtime_checkable
class BarFetchSource(Protocol):
    """Anything that produces a list of bars for an instrument over a window.

    ``**kwargs`` is a sink for venue-specific knobs (e.g.
    ``use_history_endpoint``). Sources MUST accept arbitrary kwargs
    so they can be substituted freely behind the historical-fetcher API.
    """

    def fetch_window(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        **kwargs,
    ) -> List[Bar]: ...
