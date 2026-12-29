"""Small value types and enums of ``rivus.core.strategies.pipeline.books``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class OptimizedBookProblem:
    longs: list[str]
    shorts: list[str]
    z: Mapping[str, float]
    closes: Mapping[str, np.ndarray]
    current: Mapping[str, float]
    gross: float
    max_weight: float | None
    net_ceiling: float | None
    risk_aversion: float
    expected_ic: float
    trade_cost_bps: float
