"""One walk-forward fold's inputs and identity, shared by the steps of ``train_fold``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

    from rivus.core.research.ml.models.protocol import PredictionModel


@dataclass(frozen=True)
class FoldWindow:
    """The fold's position in the walk-forward schedule and the panel it slices."""

    fold_i: int
    fold_indices: List[int]
    fold_end_idx: int
    feature_dfs: Dict[str, pd.DataFrame]
    close_prices: Dict[str, pd.Series]
    full_common_ts: pd.DatetimeIndex
    training_timestamps: pd.DatetimeIndex
    feature_names: List[str]


@dataclass(frozen=True)
class FoldFit:
    """A fold's already-trained booster and the matrix it was fit on."""

    booster: Optional[PredictionModel]
    x_train: np.ndarray
    y_train: np.ndarray
    row_ts_train: Sequence[pd.Timestamp]
    row_inst_train: List[str]
    selected_indices: Optional[List[int]] = None
    preprocessor: Optional[object] = None


@dataclass(frozen=True)
class FoldTrainRecord:
    """What training reported about the fold; every field is absent when not known."""

    train_info: Optional[dict] = None
    elapsed_s: Optional[float] = None
    n_seeds: Optional[int] = None
    seed_boosters: Optional[Sequence[PredictionModel]] = None
    skipped_instruments: Tuple[Tuple[str, str], ...] = ()


@dataclass(frozen=True)
class FoldRun:
    """The read-only arguments of one fold plus its window and model version."""

    fold_i: int
    fold_end_idx: int
    fold_indices: List[int]
    feature_dfs: Dict[str, pd.DataFrame]
    close_prices: Dict[str, pd.Series]
    full_common_ts: pd.DatetimeIndex
    training_timestamps: pd.DatetimeIndex
    feature_names: List[str]
    objective: str
    capture_diagnostics: bool
    n_workers: int
    bar_ohlc: Optional[Dict[str, pd.DataFrame]]
    fold_timestamps: pd.DatetimeIndex
    fold_end_ts: pd.Timestamp
    version_hash: str
    model_version_tag: str
    fold_start_ts: float

    @property
    def window(self) -> FoldWindow:
        return FoldWindow(
            fold_i=self.fold_i,
            fold_indices=self.fold_indices,
            fold_end_idx=self.fold_end_idx,
            feature_dfs=self.feature_dfs,
            close_prices=self.close_prices,
            full_common_ts=self.full_common_ts,
            training_timestamps=self.training_timestamps,
            feature_names=self.feature_names,
        )
