"""Forecaster: the second pipeline stage, raw :class:`AlphaScores` into a
:class:`ReturnForecast`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.strategies.pipeline.alpha.scores import AlphaScores
from rivus.core.strategies.pipeline.return_forecast import ReturnForecast

_IDENTITY_HORIZON = 1


@runtime_checkable
class Forecaster(Protocol):
    """Maps cross-sectional alpha scores to expected returns."""

    def predict(self, scores: AlphaScores, ctx: DataContext) -> ReturnForecast:
        """Return per-instrument expected returns from ``scores``."""
        ...


class IdentityForecaster:
    """Pass raw scores straight through as expected returns over a single-step horizon: no
    scaling, no default substitution. Only their cross-sectional ordering matters to the
    constructor.
    """

    def predict(self, scores: AlphaScores, ctx: DataContext) -> ReturnForecast:
        """Return a forecast whose expected returns equal the input scores."""
        return ReturnForecast(
            horizon=_IDENTITY_HORIZON,
            expected_returns=dict(scores.scores),
        )
