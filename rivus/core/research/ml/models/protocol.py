"""PredictionModel — runtime-checkable protocol for all ML model wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class ModelArtifacts:
    """Serialized model: backend weights blob plus the wrapper ``config.json`` text bytes."""

    weights: bytes
    config: bytes


@runtime_checkable
class PredictionModel(Protocol):
    """Protocol that all model wrappers must satisfy."""

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        eval_set: Optional[list[tuple[np.ndarray, np.ndarray]]] = None,
    ) -> dict:
        """Train model. Returns training metrics dict."""
        ...

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return predictions."""
        ...

    def feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        """Return per-feature importance scores, ordered to match training X columns.

        Raises:
            NotImplementedError: if this backend has no native importance measure
                for ``importance_type``. Never returns zeros/empty as a silent
                stand-in for "unsupported."
        """
        ...

    def to_artifacts(self) -> ModelArtifacts:
        """Serialize the trained model to in-memory weights + config bytes."""
        ...

    @classmethod
    def from_artifacts(cls, weights: bytes, config: bytes) -> PredictionModel:
        """Rebuild a model from the bytes ``to_artifacts`` produced."""
        ...

    @property
    def model_type(self) -> str:
        """Return model type string: 'lightgbm', 'mlp', etc."""
        ...
