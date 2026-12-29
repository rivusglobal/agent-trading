"""Oracle protocol — trading-level interface."""

from __future__ import annotations

from typing import List, Protocol, runtime_checkable

from rivus.core.contracts.signal import Signal
from rivus.core.contracts.types import Alpha


@runtime_checkable
class Oracle(Protocol):
    """Protocol for trading-level models: Alpha -> List[Signal]."""

    @property
    def model_id(self) -> str:
        """Unique identifier for this model instance."""
        ...

    def predict(self, alpha: Alpha) -> List[Signal]:
        """Given a cross-sectional score snapshot, produce trading signals."""
        ...


Model = Oracle
