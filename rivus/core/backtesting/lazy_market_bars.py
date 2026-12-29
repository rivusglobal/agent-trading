"""Lazy, slice-on-access bar views for ``MarketContext``.

``LazyMarketBars`` is a read-only ``Mapping`` that slices only the requested
``(instrument, frequency)`` (an eager snapshot per tick is
``O(ticks x accumulated_instruments)`` on long prediction-market runs). It applies the
``ts <= timestamp`` bisect on bar END instants (no lookahead) and the
``max_historical_bars`` cap, exposes the same instrument/frequency universe as a dict
snapshot and raises ``KeyError`` in the same places. A slice equals the eager output element
for element.
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping
from datetime import datetime
from typing import Dict, Iterator, List, Optional
from typing import Mapping as TMapping

from rivus.core.market_data.bars.bar_builder import Bar


class LazyInstrumentBars(Mapping):
    """Per-instrument ``frequency -> as-of-filtered bar window`` lazy view."""

    __slots__ = (
        "_freq_bars",
        "_freq_timestamps",
        "_timestamp",
        "_max_bars",
        "_max_bars_by_frequency",
        "_cache",
    )

    def __init__(
        self,
        freq_bars: TMapping[str, List[Bar]],
        freq_timestamps: TMapping[str, List[datetime]],
        timestamp: datetime,
        max_bars: int,
        max_bars_by_frequency: Optional[TMapping[str, int]] = None,
    ) -> None:
        self._freq_bars = freq_bars
        self._freq_timestamps = freq_timestamps
        self._timestamp = timestamp
        self._max_bars = max_bars
        self._max_bars_by_frequency = max_bars_by_frequency
        self._cache: Dict[str, List[Bar]] = {}

    def __getitem__(self, frequency: str) -> List[Bar]:
        if frequency not in self._freq_bars:
            raise KeyError(frequency)
        cached = self._cache.get(frequency)
        if cached is not None:
            return cached
        bars = self._freq_bars[frequency]
        # A per-frequency override (raised to cover a strategy's own
        # declared warmup) takes precedence over the plain scalar; absent an
        # override for this frequency, or absent the mapping entirely, the
        # scalar applies exactly as it always has.
        if self._max_bars_by_frequency is not None:
            max_bars = self._max_bars_by_frequency.get(frequency, self._max_bars)
        else:
            max_bars = self._max_bars
        # Mirrors ``TradingEngine._build_market_context`` exactly: bisect on the
        # parallel end-instant index (the normal engine path, always present
        # because ``_store_bar_at_frequency`` / ``set_historical_bars`` maintain
        # the index in lockstep with the bars), else the same linear
        # ``end_ts <= timestamp`` filter the eager path kept as its no-index
        # safety net.
        timestamps = self._freq_timestamps.get(frequency)
        if timestamps is not None:
            end_idx = bisect.bisect_right(timestamps, self._timestamp)
            start_idx = max(0, end_idx - max_bars)
            sliced = bars[start_idx:end_idx]
        else:
            valid_bars = [b for b in bars if b.end_ts <= self._timestamp]
            sliced = valid_bars[-max_bars:]
        self._cache[frequency] = sliced
        return sliced

    def __contains__(self, frequency: object) -> bool:
        return frequency in self._freq_bars

    def __iter__(self) -> Iterator[str]:
        return iter(self._freq_bars)

    def __len__(self) -> int:
        return len(self._freq_bars)


class LazyMarketBars(Mapping):
    """``instrument_id -> LazyInstrumentBars`` lazy view over engine bar history."""

    __slots__ = (
        "_historical_bars",
        "_bar_timestamps",
        "_timestamp",
        "_max_bars",
        "_max_bars_by_frequency",
        "_cache",
    )

    def __init__(
        self,
        historical_bars: TMapping[str, TMapping[str, List[Bar]]],
        bar_timestamps: TMapping[str, TMapping[str, List[datetime]]],
        timestamp: datetime,
        max_bars: int,
        max_bars_by_frequency: Optional[TMapping[str, int]] = None,
    ) -> None:
        self._historical_bars = historical_bars
        self._bar_timestamps = bar_timestamps
        self._timestamp = timestamp
        self._max_bars = max_bars
        self._max_bars_by_frequency = max_bars_by_frequency
        self._cache: Dict[str, LazyInstrumentBars] = {}

    def __getitem__(self, instrument_id: str) -> LazyInstrumentBars:
        if instrument_id not in self._historical_bars:
            raise KeyError(instrument_id)
        view = self._cache.get(instrument_id)
        if view is None:
            # An instrument present in ``_historical_bars`` but absent from the
            # parallel ``_bar_timestamps`` falls back to an empty index, which
            # routes ``LazyInstrumentBars`` through its linear ``ts <= timestamp``
            # filter — byte-identical to the eager path's ``ts_index.get(inst, {})``.
            if instrument_id in self._bar_timestamps:
                freq_timestamps = self._bar_timestamps[instrument_id]
            else:
                freq_timestamps = {}
            view = LazyInstrumentBars(
                self._historical_bars[instrument_id],
                freq_timestamps,
                self._timestamp,
                self._max_bars,
                self._max_bars_by_frequency,
            )
            self._cache[instrument_id] = view
        return view

    def __contains__(self, instrument_id: object) -> bool:
        return instrument_id in self._historical_bars

    def __iter__(self) -> Iterator[str]:
        return iter(self._historical_bars)

    def __len__(self) -> int:
        return len(self._historical_bars)


__all__: List[str] = ["LazyInstrumentBars", "LazyMarketBars"]
