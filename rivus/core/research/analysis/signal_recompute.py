"""``SignalRecompute`` -- what one alpha-timeseries recompute from the saved signal is for."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from rivus.core.infra.storage.alpha_identity import OwnerSegment


@dataclass(frozen=True)
class SignalRecompute:
    """One alpha's identity, signal marker and horizon for ``recompute_from_signal_store``."""

    owner: OwnerSegment
    alpha_id: str
    worldview_id: str
    signal_store_path: str
    horizon: str
    start_hint: Optional[pd.Timestamp] = None
    end_hint: Optional[pd.Timestamp] = None
