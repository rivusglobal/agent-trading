"""The construction options ``check_optimizer_options`` validates for ``weighting='optimized'``."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class OptimizerOptionsInput:
    weighting: str
    mode: str
    selection: str
    neutrality: str
    n_long: int
    n_short: int
    risk_aversion: Decimal | None
    expected_ic: Decimal | None
    covariance_lookback_bars: int | None
    trade_cost_bps: Decimal | None
