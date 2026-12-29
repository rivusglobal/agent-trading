"""``ExchangeBarClient`` protocol: the cross-exchange surface (historical bars, live
events, lifecycle). ``connect`` is excluded because its signature differs per client.
"""

from __future__ import annotations

from datetime import datetime
from typing import Iterator, List, Protocol, runtime_checkable

from rivus.core.contracts.market_event import MarketEvent
from rivus.core.market_data.client import Bar


@runtime_checkable
class ExchangeBarClient(Protocol):
    """Structural contract shared by all exchange bar/event clients."""

    @property
    def is_connected(self) -> bool:
        """True iff the underlying transport (WebSocket / cache) is live."""
        ...

    def disconnect(self) -> None:
        """Release transports, threads, and any cached connections."""
        ...

    def stream_events(self) -> Iterator[MarketEvent]:
        """Yield normalized market events from the live feed or replay."""
        ...

    def get_historical_bars(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> List[Bar]:
        """Fetch historical OHLCV bars in `[start, end)` at `frequency`."""
        ...
