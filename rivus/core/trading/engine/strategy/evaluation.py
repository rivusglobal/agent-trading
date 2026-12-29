"""Typed engine-owned strategy evaluation values shared by logs and ledgers."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Mapping, Optional

from rivus.core.trading.engine.structured_logger import StrategyEvaluationState


def _decimal_record(value: Optional[Decimal]) -> Optional[str]:
    return str(value) if value is not None else None


@dataclass(frozen=True)
class StrategyDecisionDetail:
    """One engine-derived pre-risk decision against the current portfolio."""

    signal_instrument_id: str
    signal_type: str
    effective_direction: StrategyEvaluationState
    target_value: Decimal
    current_position_quantity: Decimal
    effective_order_quantity: Optional[Decimal]
    target_position_quantity: Decimal
    order_type: str
    reason: Optional[str]

    def to_record(self) -> dict[str, object]:
        state = self.effective_direction.value
        return {
            "evaluation_state": state,
            "signal_instrument_id": self.signal_instrument_id,
            "signal_type": self.signal_type,
            "effective_direction": state,
            "target_value": str(self.target_value),
            "current_position_quantity": str(self.current_position_quantity),
            "effective_order_quantity": _decimal_record(self.effective_order_quantity),
            "target_position_quantity": str(self.target_position_quantity),
            "order_type": self.order_type,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class StrategyEvaluationDetail:
    """Canonical engine result for one completed strategy dispatch."""

    decisions: tuple[StrategyDecisionDetail, ...]
    strategy_detail: Optional[Mapping[str, Any]] = None

    def to_ledger_fields(self) -> dict[str, object]:
        decision_records = [decision.to_record() for decision in self.decisions]
        fields: dict[str, object] = {"decisions": decision_records}
        if not self.decisions:
            fields["evaluation_state"] = StrategyEvaluationState.HOLD.value
        elif len(self.decisions) == 1:
            fields["evaluation_state"] = self.decisions[0].effective_direction.value
        # Multi-decision dispatches intentionally have no misleading scalar;
        # every member carries its own hold/buy/sell evaluation_state.
        if self.strategy_detail is not None:
            fields["detail"] = dict(self.strategy_detail)
        return fields
