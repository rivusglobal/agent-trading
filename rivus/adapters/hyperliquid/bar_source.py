"""``HyperliquidBarFetchSource`` — adapt ``HyperliquidClient`` to ``BarFetchSource``."""

from __future__ import annotations

from datetime import datetime
from typing import List

from rivus.adapters.hyperliquid.client import HyperliquidClient
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.client import Bar


class HyperliquidBarFetchSource(BarFetchSource):
    """Source-backed bar fetcher for ``hyperliquid_perp:`` instruments."""

    def __init__(self, client: HyperliquidClient | None = None) -> None:
        self._client = client or HyperliquidClient()

    def fetch_window(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        **kwargs: object,
    ) -> List[Bar]:
        del kwargs
        return self._client.get_historical_bars(
            instrument_id=instrument_id,
            start=start,
            end=end,
            frequency=frequency,
        )
