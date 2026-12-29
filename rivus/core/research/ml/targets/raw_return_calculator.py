"""RawReturnCalculator — computes forward raw returns with validity gating."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from rivus.core.research.ml.target.result import TargetResult
from rivus.core.research.ml.target.spec import TargetSpec


class RawReturnCalculator:
    """Calculates (close[t+h] - close[t]) / close[t] with validity checks."""

    def calculate(
        self,
        close_prices: Dict[str, pd.Series],
        volumes: Dict[str, pd.Series],
        instruments: List[str],
        spec: TargetSpec,
    ) -> Dict[str, TargetResult]:
        h = spec.horizon_bars
        results: Dict[str, TargetResult] = {}

        for inst in instruments:
            if inst not in close_prices:
                continue
            cp = close_prices[inst].values.astype(np.float64)
            n = len(cp)
            if n <= h:
                continue

            usable = n - h
            timestamps = close_prices[inst].index[:usable].values

            # Raw return
            returns = (cp[h:] - cp[:usable]) / cp[:usable]

            # Log return variant
            if spec.base_type == "log_return":
                returns = np.log1p(returns)

            # Build validity mask
            valid = np.ones(usable, dtype=bool)

            # Volume threshold
            if spec.validity_min_volume_usd > 0 and inst in volumes:
                vol = volumes[inst].values[:usable].astype(np.float64)
                valid &= vol >= spec.validity_min_volume_usd

            # Stale price detection: N consecutive unchanged bars
            if spec.validity_stale_bars > 0:
                stale = _detect_stale(cp[:usable], spec.validity_stale_bars)
                valid &= ~stale

            # Outlier rejection: |return| > max_return
            valid &= np.abs(returns) <= spec.validity_max_return

            # Sample weights (equal for raw calculator; transforms may override)
            weights = np.ones(usable, dtype=np.float64)

            inst_ids = np.full(usable, inst, dtype=object)

            results[inst] = TargetResult(
                target=returns,
                valid=valid,
                sample_weight=weights,
                timestamps=timestamps,
                instrument_ids=inst_ids,
            )

        return results


def _detect_stale(prices: np.ndarray, stale_bars: int) -> np.ndarray:
    """Return boolean mask where True = stale (N consecutive unchanged bars)."""
    n = len(prices)
    stale = np.zeros(n, dtype=bool)
    if stale_bars < 2 or n < 2:
        return stale

    # Count consecutive unchanged bars ending at each position
    consecutive = np.zeros(n, dtype=int)
    for i in range(1, n):
        if prices[i] == prices[i - 1]:
            consecutive[i] = consecutive[i - 1] + 1
        else:
            consecutive[i] = 0

    return consecutive >= stale_bars
