"""One position lifecycle left out of the outcome metrics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from rivus.core.research.analysis.constant import PositionSkipCause


@dataclass(frozen=True)
class SkippedPosition:
    instrument_id: str
    entry_timestamp: datetime
    cause: PositionSkipCause
    net_pnl: Decimal
