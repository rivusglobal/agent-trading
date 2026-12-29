"""The recorded null distribution ``residual_ic``'s admission threshold derives from.

:func:`current_estimator_config` is compared with the measured configuration, so
changing the benchmark, beta window, factors or floor fails a test until
``scripts/calibrate_residual_ic_null.py`` is re-run. Never a function of calendar age.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from rivus.core.research.features.alpha import metric_session as session


@dataclass(frozen=True, kw_only=True)
class NullCalibration:
    """One measured null distribution and its control score."""

    null_mean: float
    null_sd: float
    control_mean: float
    n_seeds: int
    dgp: str
    measured_on: str

    # One-sided coverage the admission bar must give against the measured null.
    # 0.975 means: a NEW null draw should fall inside the bar ~97.5% of the time.
    coverage: float = 0.975

    # A bar this low would mean the calibration itself had gone degenerate — a
    # near-zero or negative null_mean must never silently produce a threshold
    # that admits everything, which a signed `gte` rule otherwise would.
    minimum_threshold: float = 0.01

    @property
    def admission_threshold(self) -> float:
        """Smallest defensible bar for the measured estimator: a Student-t multiplier (few
        seeds), rounded up to two decimals, floored at :attr:`minimum_threshold`. For
        ``abs_lte`` ceilings the rounding loosens by under 0.01, preserving coverage.
        """
        from scipy.stats import t as student_t

        quantile = float(student_t.ppf(self.coverage, df=max(self.n_seeds - 1, 1)))
        spread = quantile * self.null_sd * math.sqrt(1.0 + 1.0 / max(self.n_seeds, 1))
        raw = self.null_mean + spread
        return max(math.ceil(raw * 100.0) / 100.0, self.minimum_threshold)


@dataclass(frozen=True, kw_only=True)
class ResidualIcCalibration(NullCalibration):
    """One measured null distribution, plus the estimator it was measured under."""

    benchmark: str
    beta_lookback_bars: int
    momentum_lookback_bars: int
    size_lookback_bars: int
    names_per_parameter: int
    factors: tuple[str, ...]

    @property
    def estimator_config(self) -> dict[str, object]:
        """The fingerprint this calibration is only valid for."""
        return {
            "benchmark": self.benchmark,
            "beta_lookback_bars": self.beta_lookback_bars,
            "momentum_lookback_bars": self.momentum_lookback_bars,
            "size_lookback_bars": self.size_lookback_bars,
            "names_per_parameter": self.names_per_parameter,
            "factors": self.factors,
        }


def current_estimator_config() -> dict[str, object]:
    """Fingerprint of the estimator as SHIPPED, read from its own constants."""

    return {
        "benchmark": session.RESIDUAL_BENCHMARK,
        "beta_lookback_bars": session._BETA_LOOKBACK_BARS,
        "momentum_lookback_bars": session._MOMENTUM_LOOKBACK_BARS,
        "size_lookback_bars": session._SIZE_LOOKBACK_BARS,
        "names_per_parameter": session._RESIDUAL_NAMES_PER_PARAMETER,
        "factors": session.RESIDUAL_FACTORS,
    }
