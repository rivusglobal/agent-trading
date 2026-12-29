"""HeuristicModel — ABC for rule-based models that convert scores to signals."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from rivus.core.contracts.signal import Signal
from rivus.core.contracts.types import Alpha


class HeuristicModel(ABC):
    """Abstract base for heuristic (non-ML) models."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Unique identifier for this model instance."""
        ...

    @abstractmethod
    def _score_to_signals(self, alpha: Alpha) -> List[Signal]:
        """Convert an Alpha into trading signals using heuristic rules."""
        ...

    def predict(self, alpha: Alpha) -> List[Signal]:
        """Satisfy the Oracle protocol by delegating to _score_to_signals."""
        return self._score_to_signals(alpha)
