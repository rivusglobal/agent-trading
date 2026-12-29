"""Market-data context protocol for Rivus local alpha authoring."""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from rivus.core.market_data.bars.bar_builder import Bar


@runtime_checkable
class MarketDataContext(Protocol):
    @property
    def active_instruments(self) -> Sequence[str]: ...

    def get_bars(
        self, instrument_id: str, *, lookback: int, frequency: str = "1h"
    ) -> Sequence[Bar]: ...

    def bars(self, instrument_id: str, *, lookback: int, frequency: str) -> Sequence[Bar]: ...
