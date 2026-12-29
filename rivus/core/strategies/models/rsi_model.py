"""RSIModel — rule-based RSI model."""

from __future__ import annotations

from decimal import Decimal
from typing import List

from rivus.core.contracts.signal import Signal, SignalType
from rivus.core.contracts.types import Alpha
from rivus.core.strategies.models.heuristic_model import HeuristicModel

# Default fractional position size (10% of capital).
DEFAULT_FRACTIONAL_POSITION_SIZE = Decimal("0.10")


class RSIModel(HeuristicModel):
    """
    Rule-based model that generates signals from RSI-14 scores.

    - RSI < oversold  -> TARGET_WEIGHT = position_size (long)
    - RSI > overbought -> TARGET_WEIGHT = 0 (flat)
    - Otherwise -> no signal
    """

    def __init__(
        self,
        oversold: float = 30.0,
        overbought: float = 70.0,
        position_size: Decimal = DEFAULT_FRACTIONAL_POSITION_SIZE,
    ) -> None:
        self._oversold = oversold
        self._overbought = overbought
        self._position_size = position_size

    @property
    def model_id(self) -> str:
        return "rsi_heuristic"

    def _score_to_signals(self, alpha: Alpha) -> List[Signal]:
        signals: List[Signal] = []
        ts_iso = alpha.timestamp.isoformat()

        for instrument_id in alpha.instruments():
            inst_scores = alpha.get(instrument_id)
            rsi = inst_scores.get("rsi_14")
            if rsi is None:
                continue

            if rsi < self._oversold:
                confidence = (self._oversold - rsi) / self._oversold
                signals.append(
                    Signal(
                        signal_id=f"rsi_heuristic_{instrument_id}_{ts_iso}",
                        strategy_id="rsi_heuristic",
                        instrument_id=instrument_id,
                        timestamp=alpha.timestamp,
                        signal_type=SignalType.TARGET_WEIGHT,
                        value=self._position_size,
                        confidence=confidence,
                    )
                )
            elif rsi > self._overbought:
                confidence = (rsi - self._overbought) / (100.0 - self._overbought)
                signals.append(
                    Signal(
                        signal_id=f"rsi_heuristic_{instrument_id}_{ts_iso}",
                        strategy_id="rsi_heuristic",
                        instrument_id=instrument_id,
                        timestamp=alpha.timestamp,
                        signal_type=SignalType.TARGET_WEIGHT,
                        value=Decimal("0"),
                        confidence=confidence,
                    )
                )

        return signals


RSIHeuristicModel = RSIModel
