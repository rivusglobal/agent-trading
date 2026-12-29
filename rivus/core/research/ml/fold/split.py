"""One side of a walk-forward fold: its feature matrix, labels and the row identities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class FoldSplit:
    """``x`` and ``y`` are the features and labels of the rows stamped ``row_ts`` /
    ``row_inst`` (one timestamp and one instrument id per row)."""

    x: np.ndarray
    y: np.ndarray
    row_ts: Sequence[object]
    row_inst: Sequence[str]
