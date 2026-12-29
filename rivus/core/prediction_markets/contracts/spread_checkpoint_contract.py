"""Spread Checkpoint Contract"""

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Dict

from rivus.core.prediction_markets.contracts.prediction_contract import (
    ContractStatus,
    ContractType,
)


class Checkpoint(Enum):
    """Game time checkpoints for spread contracts."""

    END_Q1 = "end_q1"
    END_Q2 = "end_q2"
    END_Q3 = "end_q3"
    MIN_5 = "min_5"
    MIN_3 = "min_3"
    MIN_1 = "min_1"
    FINAL = "final"


@dataclass(frozen=True)
class SpreadCheckpointContract:
    """Spread contract at a specific game checkpoint."""

    contract_id: str
    game_id: str
    checkpoint: Checkpoint
    spread_line: Decimal
    over_price: Decimal
    under_price: Decimal
    timestamp: datetime
    contract_type: ContractType = ContractType.SPREAD_CHECKPOINT
    status: ContractStatus = ContractStatus.ACTIVE
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not (Decimal("0") <= self.over_price <= Decimal("1")):
            raise ValueError(f"over_price must be in [0, 1], got: {self.over_price}")
        if not (Decimal("0") <= self.under_price <= Decimal("1")):
            raise ValueError(f"under_price must be in [0, 1], got: {self.under_price}")
