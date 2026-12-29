"""``CloseMatrixRequest`` -- the instruments, frequency, span and column of one wide bar panel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import pandas as pd


@dataclass(frozen=True)
class CloseMatrixRequest:
    """What ``_build_close_matrix_from_backend`` builds from the backend's consolidated bars."""

    instruments: List[str]
    freq_token: str = "1h"
    start_hint: Optional[pd.Timestamp] = None
    end_hint: Optional[pd.Timestamp] = None
    column: str = "close"
