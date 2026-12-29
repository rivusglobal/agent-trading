"""Player Prop Contract"""

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Dict

from rivus.core.prediction_markets.contracts.prediction_contract import (
    ContractStatus,
    ContractType,
)


class StatType(Enum):
    """Player stat types for prop contracts."""

    POINTS = "points"
    ASSISTS = "assists"
    REBOUNDS = "rebounds"
    THREE_POINTERS = "three_pointers"


@dataclass(frozen=True)
class PlayerPropContract:
    """A player prop over/under contract."""

    contract_id: str
    game_id: str
    player_id: str
    player_name: str
    stat_type: StatType
    line: Decimal
    over_price: Decimal
    under_price: Decimal
    timestamp: datetime
    contract_type: ContractType = ContractType.PLAYER_POINTS
    status: ContractStatus = ContractStatus.ACTIVE
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not (Decimal("0") <= self.over_price <= Decimal("1")):
            raise ValueError(f"over_price must be in [0, 1], got: {self.over_price}")
        if not (Decimal("0") <= self.under_price <= Decimal("1")):
            raise ValueError(f"under_price must be in [0, 1], got: {self.under_price}")
