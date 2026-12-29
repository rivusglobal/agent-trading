"""Small value types and enums of ``rivus.core.research.features.alpha``."""

from __future__ import annotations

from enum import StrEnum


class MetricGeneration(StrEnum):
    """Which metric contract produced a row; only equal generations compare. An absent field
    is :data:`PEAK_OVER_HORIZONS` and rows are never backfilled.
    """

    PEAK_OVER_HORIZONS = "peak_over_horizons"
    WORLDVIEW_HORIZON = "worldview_horizon"
