"""Small value types and enums of ``rivus.core.research.ml.feature``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import numpy as np

FEATURE_RANK_TIES_FIELD: Final[str] = "feature_rank_ties"

_MEDMAD_CONSISTENCY_FACTOR = 1.4826


class FeatureRankTies(StrEnum):
    """How rank-normalised features rank equal values.

    ``LIST_ORDER`` is needed until no stored model without ``FEATURE_RANK_TIES_FIELD`` is scored.
    """

    AVERAGE = "average"
    LIST_ORDER = "list_order"


def trained_rank_ties(stored: str | None) -> FeatureRankTies:
    """The tie rule of a stored model from its ``FEATURE_RANK_TIES_FIELD``; a model saved before
    the field used list order."""
    return FeatureRankTies.LIST_ORDER if stored is None else FeatureRankTies(stored)


@dataclass(frozen=True)
class FeatureScalePolicy:
    """Choose a per-column scaler from empirical moments (no leaked defaults).

    Near-Gaussian columns get mean/std z-score. Fat-tailed financial columns
    get MedMAD. Degenerate columns are dropped rather than silently scaled.
    """

    abs_skew_zscore_max: float = 1.0
    excess_kurtosis_zscore_max: float = 1.0
    outlier_frac_zscore_max: float = 0.01
    constant_std: float = 1e-12
    min_finite: int = 3

    def choose(self, values: np.ndarray) -> str:
        """Return ``drop``, ``zscore``, or ``medmad`` for one feature column."""
        kind, _, _, _, _ = self.describe(values)
        return kind

    def describe(self, values: np.ndarray) -> tuple[str, float, float, float, int]:
        """Return ``(kind, skew, excess_kurtosis, outlier_frac, n_unique)``."""
        col = np.asarray(values, dtype=np.float64).reshape(-1)
        finite = col[np.isfinite(col)]
        n_unique = int(np.unique(finite).size) if finite.size else 0
        if finite.size < self.min_finite or n_unique <= 1:
            return ("drop", 0.0, 0.0, 0.0, n_unique)

        mean = float(np.mean(finite))
        std = float(np.std(finite, ddof=0))
        median = float(np.median(finite))
        mad = float(np.median(np.abs(finite - median)))
        smad = _MEDMAD_CONSISTENCY_FACTOR * mad
        if std < self.constant_std and smad < self.constant_std:
            return ("drop", 0.0, 0.0, 0.0, n_unique)

        z = (finite - mean) / (std + 1e-20)
        skew = float(np.mean(z**3))
        kurtosis = float(np.mean(z**4) - 3.0)
        if not np.isfinite(skew):
            skew = 0.0
        if not np.isfinite(kurtosis):
            kurtosis = 0.0
        if smad < 1e-12:
            outlier_frac = 0.0
        else:
            outlier_frac = float(np.mean(np.abs(finite - median) > 3.0 * smad))

        if (
            abs(skew) < self.abs_skew_zscore_max
            and kurtosis < self.excess_kurtosis_zscore_max
            and outlier_frac <= self.outlier_frac_zscore_max
        ):
            return ("zscore", skew, kurtosis, outlier_frac, n_unique)
        return ("medmad", skew, kurtosis, outlier_frac, n_unique)
