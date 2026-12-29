"""Target design module for MFS feature engine."""

from __future__ import annotations

from typing import List, Optional

import numpy as np


class ReturnCalculator:
    """Target design calculator for MFS alpha signals."""

    # 0 = close-to-close. A user calculator must set this; 1 is next-open.
    entry_lag_bars = 0

    def __init__(
        self,
        default_horizon: int = 5,
        default_decay: float = 0.9,
    ) -> None:
        """Initialize calculator."""
        self.default_horizon = default_horizon
        self.default_decay = default_decay
        self._configs: dict = {}

    def compute_forward_return(
        self,
        prices: np.ndarray,
        horizon: Optional[int] = None,
    ) -> np.ndarray:
        """Compute n-bar forward return."""
        n = len(prices)
        horizon = horizon or self.default_horizon

        if horizon >= n or horizon <= 0:
            return np.full(n, np.nan, dtype=np.float64)

        # Simple forward return: (P_{t+horizon} - P_t) / P_t
        out = np.full(n, np.nan, dtype=np.float64)
        out[: n - horizon] = (prices[horizon:n] - prices[: n - horizon]) / np.where(
            prices[: n - horizon] == 0, 1, prices[: n - horizon]
        )

        return out

    def compute_residual_return(
        self,
        returns: np.ndarray,
        lags: Optional[List[int]] = None,
    ) -> np.ndarray:
        """Compute residual return after removing autoregression."""
        if lags is None:
            lags = [1, 5, 20]

        n = len(returns)
        accum = np.zeros(n, dtype=np.float64)
        count = np.zeros(n, dtype=np.float64)

        if len(returns.shape) > 1:
            returns = np.diff(np.log(returns), axis=0)

        for lag in lags:
            if n > lag + 1:
                lagged = returns[: n - lag]
                current = returns[lag:]
                lag_mean = np.nanmean(lagged)
                residual = current - lag_mean
                valid_len = min(len(lagged), len(current))
                accum[:valid_len] += residual
                count[:valid_len] += 1

        out = np.full(n, np.nan, dtype=np.float64)
        valid = count > 0
        out[valid] = accum[valid] / count[valid]
        return out

    def compute_target(
        self,
        prices: np.ndarray,
        horizon: Optional[int] = None,
    ) -> np.ndarray:
        """Compute target from prices."""
        return self.compute_forward_return(prices, horizon=horizon)

    def compute_targets_multi_h(
        self,
        prices: np.ndarray,
        horizons: Optional[List[int]] = None,
    ) -> List[np.ndarray]:
        """Compute targets for multiple horizons."""
        horizons = horizons or [5, 10, 20]
        return [self.compute_forward_return(prices, horizon=h) for h in horizons]

    def compute_zscore_target(
        self,
        prices: np.ndarray,
        horizon: Optional[int] = None,
        clip: float = 3.0,
    ) -> np.ndarray:
        """Compute z-scored forward return target."""
        horizon = horizon or self.default_horizon
        n = len(prices)

        if horizon >= n or horizon <= 0:
            return np.full(n, np.nan, dtype=np.float64)

        # Compute raw forward return
        out = np.full(n, np.nan, dtype=np.float64)
        valid_len = n - horizon
        out[:valid_len] = (prices[horizon:n] - prices[:valid_len]) / np.where(
            prices[:valid_len] == 0, 1, prices[:valid_len]
        )
        raw_return = out[:valid_len]

        # Compute cross-sectional stats
        valid = ~np.isnan(raw_return)
        if valid.sum() < 2:
            return np.full(n, np.nan, dtype=np.float64)

        valid_return = raw_return[valid]
        mean = np.mean(valid_return)
        std = np.std(valid_return)

        if std < 1e-10:
            return np.full(n - horizon, 0.0, dtype=np.float64)

        # Z-score and clip
        zscore = (raw_return - mean) / std
        return np.clip(zscore, -clip, clip)

    def compute_rank_target(
        self,
        prices: np.ndarray,
        horizon: Optional[int] = None,
    ) -> np.ndarray:
        """Compute percentile rank target."""
        horizon = horizon or self.default_horizon
        n = len(prices)

        if horizon >= n or horizon <= 0:
            return np.full(n, np.nan, dtype=np.float64)

        # Compute forward return
        out = np.full(n, np.nan, dtype=np.float64)
        valid_len = n - horizon
        out[:valid_len] = (prices[horizon:n] - prices[:valid_len]) / np.where(
            prices[:valid_len] == 0, 1, prices[:valid_len]
        )
        raw_return = out[:valid_len]

        # Compute ranks
        valid = ~np.isnan(raw_return)
        if valid.sum() < 2:
            return np.full(n, np.nan, dtype=np.float64)

        valid_return = raw_return[valid]
        ranks = np.argsort(np.argsort(valid_return))
        n_valid = valid_return.size
        rank_target = ranks / (n_valid - 1) if n_valid > 1 else np.zeros_like(raw_return)

        return rank_target

    def compute_weighted_target(
        self,
        prices: np.ndarray,
        horizon: Optional[int] = None,
        weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute weighted target."""
        if weights is None:
            weights = np.array([1.0])

        # Use provided horizon as base; fall back to [5, 10, 20] if not given
        h = horizon or self.default_horizon
        candidate_horizons = [h, h * 2, h * 4]
        horizons = [x for x in candidate_horizons if x < len(prices)]
        if not horizons:
            return np.full(len(prices), np.nan, dtype=np.float64)
        targets = [self.compute_forward_return(prices, x) for x in horizons]

        max_len = max(len(t) for t in targets)
        accum = np.zeros(max_len, dtype=np.float64)
        weight_sum = np.zeros(max_len, dtype=np.float64)

        for target, w in zip(targets, weights, strict=False):
            valid = ~np.isnan(target)
            accum[: len(target)][valid] += w * target[valid]
            weight_sum[: len(target)][valid] += w

        out = np.full(max_len, np.nan, dtype=np.float64)
        has_data = weight_sum > 0
        out[has_data] = accum[has_data] / weight_sum[has_data]
        return out
