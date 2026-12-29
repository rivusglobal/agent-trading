"""Durable-first HISTORICAL read adapter for generic Polymarket.

Selected when ``RivusConfig.polymarket_data_source == "rivus"``; constructed only by
``RealtimeRunner.build_historical_data_fetcher``. Streaming/live paths are identical for
``live`` and ``rivus`` and never touch it.

1. ``durable_cache.read_covering`` (disk then S3). A covering entry is returned as is, even
   with zero bars in the sub-window: authoritative "covered but empty", not a miss.
2. No covering tier: delegate to ``PolymarketBarSource.fetch_window`` (trade aggregation)
   with identical arguments.

Never writes ``durable_cache`` (the backfill scripts are the only writers). ``**kwargs`` are
forwarded unvalidated: the delegate owns that validation, so a rivus-only kwarg must be
intercepted here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import List

from rivus.adapters.polymarket.market_data.bar_source import PolymarketBarSource
from rivus.adapters.polymarket.market_data.durable_bar_cache import TieredDurableCache
from rivus.core.market_data.client import Bar

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PolymarketRivusBarSource:
    """Durable-cache-first bar source, falling back to trade aggregation.

    Composition, not branching: wraps a :class:`TieredDurableCache` (the durable
    in-house dataset) and the common :class:`PolymarketBarSource` (the
    aggregation delegate used on a durable miss).
    """

    durable_cache: TieredDurableCache
    delegate: PolymarketBarSource

    def fetch_window(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        **kwargs: object,
    ) -> List[Bar]:
        """Return bars for ``[start, end)``, durable cache first, then aggregation."""
        hit = self.durable_cache.read_covering(instrument_id, frequency, start, end)
        if hit is not None:
            tier_index, bars = hit
            logger.info(
                "polymarket_rivus_durable_hit",
                extra={
                    "instrument_id": instrument_id,
                    "frequency": frequency,
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                    "tier_index": tier_index,
                    "bar_count": len(bars),
                },
            )
            return bars

        logger.info(
            "polymarket_rivus_durable_miss",
            extra={
                "instrument_id": instrument_id,
                "frequency": frequency,
                "start": start.isoformat(),
                "end": end.isoformat(),
            },
        )
        return self.delegate.fetch_window(
            instrument_id=instrument_id,
            start=start,
            end=end,
            frequency=frequency,
            **kwargs,
        )
