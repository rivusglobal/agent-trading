"""The estimator fingerprint ``book_factor_exposure_ic``'s calibration was measured
under.

No threshold ships: the calibration did not separate a pure-beta book well enough for a gate. Any
future threshold is a CEILING read with ``abs_lte``. Re-run
``scripts/calibrate_book_factor_exposure_null.py`` after changing the estimator.
"""

from __future__ import annotations

from rivus.core.research.features.alpha import metric_session as session
from rivus.core.research.features.alpha.brain_sim import SimMode


def current_book_factor_exposure_config() -> dict[str, object]:
    """Fingerprint of the estimator as SHIPPED, read from its own constants."""

    return {
        "sim_mode": SimMode.BRAIN_WEIGHTED.value,
        "gross_exposure": session.DEFAULT_SIM_GROSS_EXPOSURE,
        "statistic": "spearman",
        "benchmark": "leave_one_out_equal_weight_row_mean",
        "min_observations": session._BOOK_FACTOR_EXPOSURE_MIN_OBSERVATIONS,
    }
