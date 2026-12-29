"""Small value types and enums of ``rivus.adapters.polymarket``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.client import Bar

# Hands the bars of one served window to the job (scratch parquet + prewarm manifest).
Deliver = Callable[[BarEnsureRequest, List[Bar]], None]


@dataclass(frozen=True)
class PolymarketJobHandoff:
    deliver: Deliver
    max_workers: int
    on_done: Callable[[], None]
