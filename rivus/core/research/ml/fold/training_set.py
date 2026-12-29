"""The matrices one fold trains its global, per-seed and per-instrument models on."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd


@dataclass(frozen=True)
class FoldTrainingSet:
    """``x_full`` is the unmasked matrix; ``x_train_global`` has the feature-selection mask and
    sample scaling applied. ``fitted_pp`` is the scaling preprocessor (``None`` when disabled)."""

    x_full: np.ndarray
    y_full: np.ndarray
    row_ts: List[pd.Timestamp]
    row_inst: List[str]
    x_train_global: np.ndarray
    fitted_pp: Optional[object]
    sample_weights: Optional[np.ndarray]
    num_threads: int
