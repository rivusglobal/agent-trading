"""What the forward collector needs from ESPN (the live client implements it)."""

from __future__ import annotations

from typing import List, Protocol

from rivus.adapters.espn.market_data.types import EspnScheduledGame
from rivus.adapters.espn.types import EspnPlay


class EspnPlaySource(Protocol):
    def scoreboard(self, et_date: str) -> List[EspnScheduledGame]: ...

    def plays(self, event_id: str) -> List[EspnPlay]: ...
