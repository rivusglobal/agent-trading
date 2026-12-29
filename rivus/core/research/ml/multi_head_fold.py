"""One multi-head walk-forward fold's window, matrix and model version."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd


@dataclass(frozen=True)
class MultiHeadFold:
    """``x_scaled`` is ``x_full`` after sample scaling; ``scaler`` is the fitted preprocessor
    (``None`` when scaling is disabled)."""

    fold_i: int
    fold_end_idx: int
    fold_timestamps: pd.DatetimeIndex
    fold_end_ts: pd.Timestamp
    version_hash: str
    model_version_tag: str
    x_full: np.ndarray
    x_scaled: np.ndarray
    row_ts: List[pd.Timestamp]
    row_inst: List[str]
    scaler: Optional[object]
    sample_weights: Optional[np.ndarray]
