"""Per-call options of one booster fit (``FoldTrainer.train_booster``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class BoosterFit:
    """Objective, row weights, seed and thread count of one booster fit."""

    objective: str = "regression"
    sample_weight: Optional[np.ndarray] = None
    seed: Optional[int] = None
    num_threads: int = 0


DEFAULT_BOOSTER_FIT = BoosterFit()
