"""The boosters one fold produced or reused."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Tuple

if TYPE_CHECKING:
    from rivus.core.research.ml.models.protocol import PredictionModel


@dataclass(frozen=True)
class FoldModels:
    """``global_booster`` is ``None`` (and ``global_train_info`` empty) when the global model
    already existed in the store and was not retrained by this fold."""

    global_booster: Optional[PredictionModel]
    global_train_info: dict
    seed_boosters: Tuple[PredictionModel, ...]
    skipped_instruments: Tuple[Tuple[str, str], ...]
