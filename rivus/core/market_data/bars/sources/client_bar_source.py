"""ClientBarSource — adapt a MarketDataClient to the BarFetchSource protocol."""

from __future__ import annotations

from datetime import datetime
from typing import List

from rivus.core.market_data.client import Bar
from rivus.core.market_data.exchange_client_base import ExchangeBarClient


class ClientBarSource:
    """Wrap an exchange client so it satisfies ``BarFetchSource``.

    This generic adapter intentionally forwards only the shared
    ``ExchangeBarClient.get_historical_bars`` signature. Venue-specific
    keyword arguments belong in the venue's own bar source.
    """

    def __init__(self, client: ExchangeBarClient) -> None:
        self._client = client

    def fetch_window(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        **kwargs,
    ) -> List[Bar]:
        return self._client.get_historical_bars(
            instrument_id=instrument_id,
            start=start,
            end=end,
            frequency=frequency,
        )
