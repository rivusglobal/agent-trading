"""The loaded, coverage-filtered panel a walk-forward training run folds over."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class TrainingPanel:
    """Features, closes and (for fill-proportion weighting) bar OHLC per qualifying instrument."""

    feature_names: List[str]
    feature_dfs: Dict[str, pd.DataFrame]
    close_prices: Dict[str, pd.Series]
    bar_ohlc: Optional[Dict[str, pd.DataFrame]]
    training_timestamps: pd.DatetimeIndex
    full_common_ts: pd.DatetimeIndex
    fold_indices: List[int]
