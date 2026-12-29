"""VwapReturnCalculator — computes VWAP-based forward returns."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from rivus.core.research.ml.target.result import TargetResult
from rivus.core.research.ml.target.spec import TargetSpec
from rivus.core.research.ml.targets.raw_return_calculator import _detect_stale


class VwapReturnCalculator:
    """
    VWAP return: (vwap_future - close_t) / close_t

    vwap = sum(close * volume) / sum(volume) over [t+1, t+h]
    """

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
            if inst not in close_prices or inst not in volumes:
                continue

            cp = close_prices[inst].values.astype(np.float64)
            vol = volumes[inst].values.astype(np.float64)
            n = len(cp)
            if n <= h:
                continue

            usable = n - h
            timestamps = close_prices[inst].index[:usable].values

            # Compute VWAP over forward horizon [t+1, t+h]
            vwap = np.empty(usable, dtype=np.float64)
            for i in range(usable):
                future_close = cp[i + 1 : i + 1 + h]
                future_vol = vol[i + 1 : i + 1 + h]
                total_vol = np.sum(future_vol)
                if total_vol > 0:
                    vwap[i] = np.sum(future_close * future_vol) / total_vol
                else:
                    vwap[i] = np.nan

            returns = (vwap - cp[:usable]) / cp[:usable]

            # Validity
            valid = np.ones(usable, dtype=bool)
            valid &= ~np.isnan(returns)

            if spec.validity_min_volume_usd > 0:
                valid &= vol[:usable] >= spec.validity_min_volume_usd

            if spec.validity_stale_bars > 0:
                stale = _detect_stale(cp[:usable], spec.validity_stale_bars)
                valid &= ~stale

            valid &= (
                np.abs(np.where(np.isnan(returns), np.inf, returns)) <= spec.validity_max_return
            )

            weights = np.ones(usable, dtype=np.float64)
            inst_ids = np.full(usable, inst, dtype=object)

            results[inst] = TargetResult(
                target=np.where(np.isnan(returns), 0.0, returns),
                valid=valid,
                sample_weight=weights,
                timestamps=timestamps,
                instrument_ids=inst_ids,
            )

        return results
