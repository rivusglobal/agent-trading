"""
Abstract Market Data Client Interface

This interface defines the contract that all market data clients must implement,
whether they're mock clients for testing or real exchange connectors.
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Callable, Iterator, List, Optional

from rivus.core.contracts.market_event import MarketEvent

if TYPE_CHECKING:
    from rivus.core.market_data.types import GapRecoveryPolicy
    from rivus.core.prediction_markets.contracts.types import DiscoveredMarket


class MarketDataClient(ABC):
    """Abstract market data client interface."""

    @property
    def aux_field_names(self) -> frozenset[str]:
        """Flat auxiliary field names this client emits in ``MarketEvent.metadata``.

        Default is an empty frozenset — price-only clients (crypto exchanges,
        order-book feeds) carry no aux fields and need not override this.
        """
        return frozenset()

    @property
    def gap_recovery_policy(self) -> Optional["GapRecoveryPolicy"]:
        """Return the client's continuity capability, or ``None`` if unsupported."""
        return None

    def configure_gap_recovery(
        self,
        *,
        on_gap: Callable[[], None],
        on_transport_restored: Callable[[datetime], None],
    ) -> None:
        """Install general-layer recovery hooks on a reconnecting client."""
        del on_gap, on_transport_restored
        raise NotImplementedError(
            f"{type(self).__name__} declares no configurable gap-recovery hooks"
        )

    def recovery_bindings(
        self, instruments: List[str]
    ) -> List[tuple["MarketDataClient", List[str]]]:
        """Expose leaf-client ownership without leaking venue names to the runner."""
        return [(self, list(instruments))]

    def complete_gap_recovery(self, cutoff: datetime) -> None:
        """Synchronize any legacy client-local state after general recovery."""
        del cutoff
        return

    def discovers(self, instrument_id: str) -> bool:
        """Whether ``instrument_id`` names a market this client finds mid-run.

        True even before the client has loaded it: another feed's event can arrive first,
        and such an instrument must wait for its market, never pass as a reference feed.
        """
        return False

    def discovered_market(self, instrument_id: str) -> Optional["DiscoveredMarket"]:
        """The market this client discovered mid-run as ``instrument_id``, else ``None``."""
        return None

    def add_market_retire_listener(self, listener: Callable[[str], None]) -> None:
        """Call ``listener(instrument_id)`` when a discovered market completes."""
        del listener

    @abstractmethod
    def connect(self, instruments: List[str]) -> None:
        """Establish connection and subscribe to instruments.

        Raises:
            ConnectionError: If connection fails
            ValueError: If instrument format is invalid
        Instrument format is ``market:feedcode``.
        """
        pass

    @abstractmethod
    def stream_events(self) -> Iterator[MarketEvent]:
        """Stream market events in real-time.

        Raises:
            ConnectionError: If connection is lost (client should reconnect)
            StopIteration: When stream is intentionally closed
        """
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """
        Close connection gracefully.

        Should clean up resources, close sockets, and stop background threads.
        After disconnect, client cannot be reused (create new instance).
        """
        pass

    @abstractmethod
    def get_historical_bars(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> List["Bar"]:
        """Fetch historical OHLCV data.

        Raises:
            ValueError: If parameters are invalid
            ConnectionError: If API call fails
        ``start`` inclusive, ``end`` exclusive; bars are returned ascending by timestamp.
        """
        pass

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Check if client is currently connected."""
        pass


# eq/repr off: a plain mutable holder compared by identity, with its own __repr__.
@dataclass(eq=False, repr=False)
class Bar:
    """OHLCV bar for historical data.

    Carries no frequency or end time: consumers add the frequency delta for the actionable instant.
    """

    instrument_id: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    # Quote-currency turnover of the bar. ``None`` means
    # the source did not carry it -- never 0 -- so it persists as NaN.
    quote_volume: Optional[float] = None
    # Base-currency volume, independent of the ``volume`` unit
    # convention; the denominator of VWAP. ``None`` = not carried.
    base_volume: Optional[float] = None
    # Taker-direction split of ``volume`` (NBA bars from the combined tape); ``None`` =
    # not carried, never 0.
    buy_volume: Optional[float] = None
    sell_volume: Optional[float] = None
    # What a split-adjusted daily vendor bar's prices were divided by (1.0: no later split);
    # ``None`` = the source did not say.
    split_factor: Optional[float] = None
    # Native volume-weighted average price reported by the bar source (e.g. Polygon/Massive/Alpaca
    # ``vw``). ``None`` = not carried, never 0 or a price proxy; persists as NaN.
    vwap: Optional[float] = None
    # Price-adjustment multiplier applied to OHLC while ``volume`` remains in raw shares
    # (``price_adj = price_raw * price_scale_factor``). ``None`` = prices and volume share a basis.
    price_scale_factor: Optional[float] = None

    def __repr__(self) -> str:
        return (
            f"Bar(instrument={self.instrument_id}, ts={self.timestamp}, "
            f"O={self.open}, H={self.high}, L={self.low}, C={self.close}, V={self.volume})"
        )


_STEADY_STATE_PROBE_COUNT = 32


def _measure_bar_instance_bytes() -> int:
    """Measure a real ``Bar``'s in-process footprint (instance, ``__dict__``, field values).

    PEP 412 key sharing means the first instances of a class carry larger dicts, so
    ``_STEADY_STATE_PROBE_COUNT`` probes are built and only the LAST measured, matching bulk
    decode. Lives next to ``Bar`` so the constant cannot go stale; it bounds the bar-content
    decode cache.
    """
    now = datetime.now(timezone.utc)
    probes = [
        Bar(
            instrument_id="probe",
            timestamp=now,
            open=0.0,
            high=0.0,
            low=0.0,
            close=0.0,
            volume=0.0,
        )
        for _ in range(_STEADY_STATE_PROBE_COUNT)
    ]
    probe = probes[-1]
    size = sys.getsizeof(probe) + sys.getsizeof(probe.__dict__)
    for value in vars(probe).values():
        size += sys.getsizeof(value)
    return size


# Actual in-process bytes retained per decoded Bar instance, measured once at
# import time rather than hardcoded.
BAR_INSTANCE_BYTES = _measure_bar_instance_bytes()
