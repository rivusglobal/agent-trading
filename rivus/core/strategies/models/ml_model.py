"""MLModel — ABC for ML-based models that convert scores to signals."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from rivus.core.contracts.signal import Signal
from rivus.core.contracts.types import Alpha


class MLModel(ABC):
    """Abstract base for ML-backed models."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Unique identifier for this model instance."""
        ...

    @abstractmethod
    def predict(self, alpha: Alpha) -> List[Signal]:
        """Convert an Alpha into trading signals via ML inference."""
        ...
