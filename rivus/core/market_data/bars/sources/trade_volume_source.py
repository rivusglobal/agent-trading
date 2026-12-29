"""The three trade-tape lookups ``produce_bars`` makes on a trade loader."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import List, Protocol


class TradeVolumeSource(Protocol):
    def trade_times(self, game_id: str) -> List[datetime]: ...

    def volume_in_window(self, game_id: str, start: datetime, end: datetime) -> Decimal: ...

    def taker_split_in_window(
        self, game_id: str, start: datetime, end: datetime
    ) -> tuple[Decimal, Decimal]: ...
