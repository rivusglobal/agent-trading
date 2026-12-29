"""BatchAlphaFamily — optional whole-run hook on top of the AlphaFamily protocol."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from rivus.core.research.features.alpha.replay_panel import AlphaReplayPanel


@dataclass(frozen=True)
class BatchPanelScores:
    """Dense 2D score matrix produced by a batch panel evaluation."""

    feature_name: str
    instruments: Tuple[str, ...]
    scores: np.ndarray  # (n_scored, n_req_ts) float64, NaN where ineligible/non-finite
    live_mask: np.ndarray  # (n_scored, n_req_ts) bool, True where instrument was scored


@runtime_checkable
class BatchAlphaFamily(Protocol):
    """A family that scores many timestamps from one panel; ``AlphaIcRunner`` prefers
    ``compute_batch``.

    Each result must equal ``compute(context)`` for that timestamp, use only bars at or
    before it, and there is exactly one entry per requested timestamp (else
    ``ValueError``).
    """

    def compute_batch(
        self, panel: AlphaReplayPanel, timestamp_indices: Sequence[int]
    ) -> Dict[datetime, Dict[str, Dict[str, float]]]: ...


@runtime_checkable
class PanelBatchAlphaFamily(Protocol):
    """Optional array-native batch hook returning :class:`BatchPanelScores` directly.

    Returns ``None`` when the family must fall back to :meth:`BatchAlphaFamily.compute_batch`.
    """

    def compute_batch_scores(
        self, panel: AlphaReplayPanel, timestamp_indices: Sequence[int]
    ) -> Optional[BatchPanelScores]: ...
