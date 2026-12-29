"""Read-only status/health inspection of the tick archive (``make
tick-capture-status``, deploy healthcheck): no WebSocket, no writes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from rivus.core.market_data.ticks.archive_store import TickArchiveStore

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend

# Bounded lookback when hunting for the newest archived trade per instrument.
_LATEST_LOOKBACK_DAYS = 30


@dataclass(frozen=True)
class InstrumentStatus:
    """Per-instrument capture freshness snapshot."""

    instrument_id: str
    latest_trade_ts: datetime | None  # None => no trades ever archived
    age_seconds: float | None  # None => no trades ever archived

    def is_stale(self, threshold_seconds: int) -> bool:
        """True if there is no data or the newest print is older than the threshold."""
        if self.age_seconds is None:
            return True
        return self.age_seconds > threshold_seconds


class TickCaptureMonitor:
    """Inspects the tick archive for status and health reporting."""

    def __init__(self, store: TickArchiveStore, backend: "StorageBackend") -> None:
        # ``backend`` is the same StorageBackend the store wraps; the monitor uses
        # it directly for gap-key existence checks the store does not expose.
        self._store = store
        self._backend = backend

    def instrument_status(self, instrument_id: str, now: datetime) -> InstrumentStatus:
        """Newest archived trade timestamp and its age for one instrument."""
        latest = self._latest_trade_ts(instrument_id, now)
        if latest is None:
            return InstrumentStatus(
                instrument_id=instrument_id, latest_trade_ts=None, age_seconds=None
            )
        age = (now - latest).total_seconds()
        return InstrumentStatus(
            instrument_id=instrument_id, latest_trade_ts=latest, age_seconds=age
        )

    def _latest_trade_ts(self, instrument_id: str, now: datetime) -> datetime | None:
        """Most recent archived trade timestamp within the bounded lookback."""
        today = now.astimezone(timezone.utc).date()
        for back in range(_LATEST_LOOKBACK_DAYS + 1):
            day = (today - timedelta(days=back)).isoformat()
            if not self._store.has_trades(instrument_id, day):
                continue
            trades = self._store.load_trades(instrument_id, day)
            if trades:
                return max(t.timestamp for t in trades)
        return None

    def gap_count_for_day(self, instrument_id: str, day: str) -> int:
        """Number of gap markers filed for ``instrument_id`` on UTC ``day``."""
        key = self._store.gap_key(instrument_id, day)
        if not self._backend.exists(key):
            return 0
        return len(self._store.load_gaps(instrument_id, day))

    def total_gap_count_for_day(self, instruments: tuple[str, ...], day: str) -> int:
        """Total gap markers across all configured instruments for UTC ``day``."""
        return sum(self.gap_count_for_day(i, day) for i in instruments)
