"""The one call the per-instrument IC diagnostic makes on a fitted model."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class RowPredictor(Protocol):
    """A fitted model that scores a feature matrix (an XGBoost / LightGBM booster)."""

    def predict(self, x: np.ndarray) -> np.ndarray: ...
