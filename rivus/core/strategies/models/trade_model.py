"""TradeModel — rank-based trade hydration."""

from __future__ import annotations

from decimal import Decimal
from typing import List

from rivus.core.contracts.signal import Signal, SignalType
from rivus.core.contracts.types import Alpha

_DEFAULT_WEIGHT_PER_INSTRUMENT = Decimal("0.10")


class TradeModel:
    """Rank-based trade hydration model.

    The top-N by the target score get the weight; the rest get zero weight.
    """

    def __init__(
        self,
        top_n: int = 3,
        weight_per_instrument: Decimal = _DEFAULT_WEIGHT_PER_INSTRUMENT,
        score_name: str = "alpha_score",
    ) -> None:
        self._top_n = top_n
        self._weight_per_instrument = weight_per_instrument
        self._score_name = score_name

    @property
    def model_id(self) -> str:
        return f"trade_hydration_rank_{self._top_n}"

    def predict(self, alpha: Alpha) -> List[Signal]:
        ts_iso = alpha.timestamp.isoformat()
        strategy_id = f"trade_hydration_rank_{self._top_n}"

        # Collect instruments that have the target score
        scored: List[tuple] = []  # (instrument_id, score_value)
        for instrument_id in alpha.instruments():
            inst_scores = alpha.get(instrument_id)
            score_val = inst_scores.get(self._score_name)
            if score_val is not None:
                scored.append((instrument_id, score_val))

        # Highest score first; equal scores by instrument id
        scored.sort(key=lambda x: (-x[1], x[0]))

        n_instruments = len(scored)
        top_count = min(self._top_n, n_instruments)

        signals: List[Signal] = []
        for rank, (instrument_id, _score_val) in enumerate(scored):
            is_top = rank < top_count
            value = self._weight_per_instrument if is_top else Decimal("0")
            confidence = (n_instruments - rank) / n_instruments if n_instruments > 0 else 0.0

            signals.append(
                Signal(
                    signal_id=f"thr_{instrument_id}_{ts_iso}",
                    strategy_id=strategy_id,
                    instrument_id=instrument_id,
                    timestamp=alpha.timestamp,
                    signal_type=SignalType.TARGET_WEIGHT,
                    value=value,
                    confidence=confidence,
                )
            )

        return signals


TradeHydrationModel = TradeModel
