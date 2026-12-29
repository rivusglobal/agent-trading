"""Polygon US equity bar fetch source, over :class:`MassiveEquityBarFetchSource`.

``adjusted=true`` adjusts splits only, satisfying the split-only daily-bar contract.
"""

from __future__ import annotations

from datetime import datetime
from typing import List

import requests

from rivus.adapters.local.http import symbol_from_instrument_id
from rivus.adapters.massive.bars import MASSIVE_AGG_FREQUENCY, MassiveEquityBarFetchSource
from rivus.adapters.polygon.constant import POLYGON_API_BASE_URL
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.clients.models.bar import Bar

POLYGON_EQUITY_PROVIDER_NAME = "polygon_equity"


class PolygonEquityBarFetchSource(BarFetchSource):
    """Polygon aggregate-bar API-backed US equity bar source."""

    def __init__(self, api_key: str, session: requests.Session | None = None) -> None:
        self._source = MassiveEquityBarFetchSource(
            api_key=api_key,
            session=session,
            api_base_url=POLYGON_API_BASE_URL,
        )

    def fetch_window(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        **kwargs,
    ) -> List[Bar]:
        del kwargs
        if frequency not in MASSIVE_AGG_FREQUENCY:
            raise ValueError(f"Unsupported Polygon bar frequency {frequency!r}")
        symbol = symbol_from_instrument_id(instrument_id, POLYGON_EQUITY_PROVIDER_NAME)
        raw_bars = self._source.fetch_window(
            instrument_id=f"massive_equity:{symbol}",
            start=start,
            end=end,
            frequency=frequency,
        )
        return [
            Bar(
                instrument_id=instrument_id,
                timestamp=bar.timestamp,
                open=bar.open,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
                vwap=bar.vwap,
            )
            for bar in raw_bars
        ]
