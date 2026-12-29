"""RoutingBarSource — dispatch fetch_window calls to per-instrument BarFetchSource.

The runner uses this to support multi-venue configs (e.g. a crypto spot
id and a prediction-market id in one universe)
without leaking venue knowledge into ``HistoricalDataFetcher``.

A ``RoutingBarSource`` is itself a ``BarFetchSource`` (satisfies the Protocol),
so it can be passed straight to ``HistoricalDataFetcher(source=...)``.
"""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Dict, List

from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.client import Bar


class RoutingBarSource:
    """Dispatch ``fetch_window`` to the source registered for an instrument_id.

    Routes are matched by exact ``instrument_id`` — no prefix logic, no glob,
    no defaults. Unknown ids raise ``KeyError`` immediately so configuration
    bugs surface at fetch time instead of producing silent empty bars.
    """

    def __init__(self, routes: Dict[str, BarFetchSource]) -> None:
        """Build a router from a ``{instrument_id: source}`` map.

        The mapping is shallow-copied at construction so subsequent mutations
        by the caller cannot change routing behaviour. Source instances
        themselves are still shared by reference.
        """
        self._routes = dict(routes)
        self._lock = threading.RLock()

    def fetch_window(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        **kwargs,
    ) -> List[Bar]:
        """Delegate to the registered source for ``instrument_id``.

        Raises:
            KeyError: if no route is registered for ``instrument_id``.
        """
        with self._lock:
            if instrument_id not in self._routes:
                raise KeyError(
                    f"No BarFetchSource route registered for instrument_id={instrument_id!r}. "
                    f"Known routes: {sorted(self._routes.keys())}"
                )
            source = self._routes[instrument_id]
        return source.fetch_window(
            instrument_id=instrument_id,
            start=start,
            end=end,
            frequency=frequency,
            **kwargs,
        )

    def register_route(self, instrument_id: str, source: BarFetchSource) -> None:
        """Register a newly discovered rolling instrument on the existing source."""
        with self._lock:
            existing = self._routes.get(instrument_id)
            if existing is not None and existing is not source:
                raise ValueError(f"Conflicting BarFetchSource route for {instrument_id!r}")
            self._routes[instrument_id] = source
