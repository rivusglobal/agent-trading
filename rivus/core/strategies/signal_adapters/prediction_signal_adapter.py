"""Adapter: prediction-market SupervisorAction -> v3 Signal."""

import uuid
from decimal import Decimal

from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.prediction_markets.contracts.prediction_contract import (
    ContractSide,
    PredictionContract,
)
from rivus.core.strategies.signal_adapters.types import SupervisorAction

# Map action verbs to a stable reason label that downstream consumers can
# tag exit attribution by.
_ACTION_REASON: dict[str, str] = {
    "ENTER": "enter",
    "TRIM": "trim",
    "EXIT": "exit",
    "HOLD": "hold",
}


class PredictionSignalAdapter:
    """Translate a prediction-market ``SupervisorAction`` into a v3 ``Signal``.

    The supervisor emits ENTER / TRIM / EXIT / HOLD verbs against a contract
    side; the v3 Signal contract is unsigned-value-with-side. We map:
      - YES side  -> positive value (long)
      - NO side   -> negative value (short)
      - HOLD/EXIT -> zero value, with ``reason`` set so downstream attribution
        can distinguish flat-from-no-signal vs flat-from-explicit-exit.
    """

    def __init__(self, strategy_id: str = "prediction_supervisor") -> None:
        self._strategy_id = strategy_id

    def action_to_signal(self, action: SupervisorAction, contract: PredictionContract) -> Signal:
        """Convert a ``SupervisorAction`` into a v3 ``Signal``; ``ValueError`` on a bad verb."""
        if action.action_type not in _ACTION_REASON:
            raise ValueError(
                f"Unknown action_type: {action.action_type!r} "
                f"(expected one of {sorted(_ACTION_REASON)})"
            )

        signed_value = self._signed_quantity(action)
        reason = _ACTION_REASON[action.action_type]
        confidence = self._confidence_for_action(action)

        return Signal(
            signal_id=str(uuid.uuid4()),
            strategy_id=self._strategy_id,
            instrument_id=contract.instrument_id,
            timestamp=action.timestamp,
            signal_type=SignalType.TARGET_QUANTITY,
            value=signed_value,
            confidence=confidence,
            order_type=SignalOrderType.MARKET,
            reason=reason,
        )

    @staticmethod
    def _signed_quantity(action: SupervisorAction) -> Decimal:
        """Apply the YES/NO sign convention to ``action.quantity``."""
        if action.action_type in ("EXIT", "HOLD"):
            return Decimal(0)
        qty = Decimal(action.quantity)
        if action.side == ContractSide.NO:
            return -qty
        return qty

    @staticmethod
    def _confidence_for_action(action: SupervisorAction) -> float:
        """Pass through the supervisor's confidence unchanged."""
        return action.confidence
