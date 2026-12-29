"""What replaying a family over the evaluation timestamps produced."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Optional

if TYPE_CHECKING:
    from datetime import datetime

    import pandas as pd


@dataclass(frozen=True)
class AlphaIcReplayOutcome:
    """Score rows plus the counters the run's gates and diagnostics read."""

    signal_rows: Dict[datetime, Dict[str, float]]
    stale_drop_counts: Dict[str, int]
    n_ts_below_min_instruments: int
    n_compute_calls: int
    skipped_timestamp_causes: Dict[str, int]
    first_compute_error: Optional[BaseException]
    signal_df: Optional[pd.DataFrame] = None
