"""Small value types and enums of ``rivus.core.market_data.intraday``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class IntradayProbeWindow:
    """One ``duration_minutes`` rolling series probed around ``reference_time`` (default: now)."""

    duration_minutes: int
    reference_time: datetime | None = None
    lookback_minutes: int | None = None
    lookahead_minutes: int = 120
