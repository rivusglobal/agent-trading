"""Small value types and enums of ``rivus.core.research.analysis.warmup``."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.research.analysis.signal_row_key import SignalRowKey


@dataclass(frozen=True)
class WarmupDeclaration:
    """The alpha's declared lookback, its bar grid and row key, and the window under summary."""

    lookback_bars: int
    bar_frequency: Frequency
    row_key: SignalRowKey
    window_start: pd.Timestamp
    window_end: pd.Timestamp
