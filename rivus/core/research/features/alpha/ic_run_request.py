"""What one IC evaluation run is asked to measure: the single argument of every runner ``run``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Mapping, Optional, Sequence

if TYPE_CHECKING:
    import pandas as pd

    from rivus.core.research.features.alpha.ic_runner import SignalTransform


@dataclass(frozen=True)
class AlphaIcRunRequest:
    """The window, horizons and orientation of one run."""

    start: datetime
    end: datetime
    horizon_bars_list: Sequence[int]
    gate_horizon_bars: int
    signal_transform: SignalTransform
    return_data: bool = False
    target_by_horizon: Optional[Mapping[int, pd.DataFrame]] = None
    scores_only: bool = False
    prefer_chunked: bool = False
