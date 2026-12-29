"""One of the worst position lifecycles stored in a backtest's trade breakdown."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal


@dataclass(frozen=True)
class WorstTrade:
    """A losing position lifecycle. ``net_pnl`` is a FRACTION of initial capital
    (``-0.01`` is a 1% loss), after fees. ``side`` is ``"long"`` or ``"short"``."""

    instrument_id: str
    side: str
    entry: datetime
    exit: datetime
    net_pnl: Decimal
