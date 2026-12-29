"""``GateBarFetchSource`` — adapt ``GateClient`` to ``BarFetchSource``."""

from __future__ import annotations

from datetime import datetime
from typing import List

from rivus.adapters.gate.client import GateClient
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.client import Bar


class GateBarFetchSource(BarFetchSource):
    """Source-backed bar fetcher for ``gate_perp:`` instruments."""

    def __init__(self, client: GateClient | None = None) -> None:
        self._client = client or GateClient()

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
