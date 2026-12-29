"""Small value types and enums of ``rivus.core.research.analysis``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import pandas as pd

from rivus.core.research.analysis.signal_warmup import WarmupInputs


@dataclass(frozen=True)
class ExtentWindow:
    """``[start, end]`` plus the context a coverage verdict needs to judge a frame against it."""

    start: pd.Timestamp
    end: pd.Timestamp
    instruments: Optional[Sequence[str]]
    warmup: Optional[WarmupInputs]
