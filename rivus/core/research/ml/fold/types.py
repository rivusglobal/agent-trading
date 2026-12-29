"""Small value types and enums of ``rivus.core.research.ml.fold``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from rivus.core.research.ml.training_panel import TrainingPanel


@dataclass(frozen=True)
class FoldInputs:
    """The shared panel plus this fold's index, end position and training settings."""

    panel: TrainingPanel
    fold_i: int
    fold_end_idx: int
    objective: str
    capture_diagnostics: bool
    n_workers: int


@dataclass(frozen=True)
class FoldValScores:
    """Defaults are the "no validation scored" values recorded for an empty or too-short window."""

    val_loss: float = float("nan")
    val_ic: float = float("nan")
    val_ic_n_timestamps: Optional[int] = None
    val_ic_t_stat: float = float("nan")
    val_pred_rank_autocorr: Optional[float] = None
