"""TargetResult — immutable container for computed target arrays."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class TargetResult:
    """
    Holds computed target values, validity mask, and sample weights.

    All array fields use ``hash=False`` because numpy arrays are not hashable.
    """

    target: np.ndarray = field(hash=False)
    valid: np.ndarray = field(hash=False)
    sample_weight: np.ndarray = field(hash=False)
    timestamps: np.ndarray = field(hash=False)
    instrument_ids: np.ndarray = field(hash=False)
