"""``EvaluatedBar`` -- the bar a protective exit is evaluated against."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from rivus.core.market_data.bars.bar_builder import Bar


@dataclass(frozen=True)
class EvaluatedBar:
    """``bar`` stamped ``timestamp`` with its OHLC prices as ``Decimal``."""

    bar: Bar
    high: Decimal
    low: Decimal
    close: Decimal
    timestamp: datetime
