"""What a coverage check needs of a persisted signal-score frame, without the score values."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SignalScoreCoverageView:
    """A score frame reduced to what coverage needs: UTC row index, instrument columns and
    which requested instruments have a non-NaN score in the window. Values are not kept.
    """

    index: pd.DatetimeIndex
    columns: pd.Index
    scored_in_window: frozenset[str]
