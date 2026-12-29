"""``LighterBarFetchSource`` — adapt ``LighterClient`` to ``BarFetchSource``."""

from __future__ import annotations

from datetime import datetime
from typing import List

from rivus.adapters.lighter.client import LighterClient
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.client import Bar


class LighterBarFetchSource(BarFetchSource):
    """Source-backed bar fetcher for ``lighter_perp:`` instruments."""

    def __init__(self, client: LighterClient | None = None) -> None:
        self._client = client or LighterClient()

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
