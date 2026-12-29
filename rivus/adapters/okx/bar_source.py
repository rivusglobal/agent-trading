"""_OKXBarSource — adapt OKXClient.get_historical_bars to the BarFetchSource protocol."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, List

from rivus.core.market_data.client import Bar

if TYPE_CHECKING:
    from rivus.adapters.okx.client import OKXClient


class _OKXBarSource:
    """Wrap an OKXClient so it satisfies the ``BarFetchSource`` Protocol.

    Underscore-prefixed: not intended for direct use outside
    :mod:`rivus.application.market_data.historical_data_fetcher` and the OKX venue.
    """

    def __init__(self, client: "OKXClient") -> None:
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
            use_history_endpoint=kwargs.get("use_history_endpoint", True),
        )
