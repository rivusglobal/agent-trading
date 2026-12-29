"""Decomposed strategy pipeline: typed artifacts + composition.

The engine-facing strategy contract is exactly one interface, :class:`Strategy`
(``target_intents(ctx, portfolio) -> list[TradingIntent]``). A cross-sectional
strategy flows through three typed seams::

    AlphaFamily.compute(ctx) -> AlphaScores
        -> Forecaster.predict(scores, ctx) -> ReturnForecast
        -> PortfolioConstructor.build(forecasts, portfolio) -> list[TradingIntent]
"""

from __future__ import annotations

__path__ = __import__("pkgutil").extend_path(__path__, __name__)
