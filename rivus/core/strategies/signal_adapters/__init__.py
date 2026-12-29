"""Signal adapters bridging crypto and prediction-market systems."""

from rivus.core.strategies.signal_adapters.crypto_signal_adapter import CryptoSignalAdapter
from rivus.core.strategies.signal_adapters.prediction_signal_adapter import PredictionSignalAdapter
from rivus.core.strategies.signal_adapters.types import SupervisorAction, TradeRecommendation

__all__ = [
    "CryptoSignalAdapter",
    "PredictionSignalAdapter",
    "SupervisorAction",
    "TradeRecommendation",
]
