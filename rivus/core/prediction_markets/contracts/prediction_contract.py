"""Prediction Contract Types"""

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, Optional


class ContractType(Enum):
    """Type of prediction contract."""

    GAME_WINNER = "game_winner"
    QUARTER_LEADER = "quarter_leader"
    PLAYER_POINTS = "player_points"
    PLAYER_ASSISTS = "player_assists"
    PLAYER_REBOUNDS = "player_rebounds"
    PLAYER_THREE_POINTERS = "player_three_pointers"
    SPREAD_CHECKPOINT = "spread_checkpoint"


class ContractSide(Enum):
    """Which side of a binary contract."""

    YES = "yes"
    NO = "no"


class ContractStatus(Enum):
    """Lifecycle status of a prediction contract."""

    ACTIVE = "active"
    HALTED = "halted"
    SETTLED_YES = "settled_yes"
    SETTLED_NO = "settled_no"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class PredictionContract:
    """A Kalshi binary contract."""

    contract_id: str  # Kalshi market ticker (e.g., "KXNBA-25FEB21-LAL-BOS-Q")
    event_id: str  # Kalshi event ID
    game_id: str  # NBA game ID (cross-reference)
    title: str  # Human-readable description
    category: str  # "game_outcome" | "spread" | "total" | "player_prop"
    status: ContractStatus
    yes_price: Decimal  # Current YES price (0.00 - 1.00)
    no_price: Decimal  # Current NO price (0.00 - 1.00)
    yes_bid: Decimal  # Best bid for YES
    yes_ask: Decimal  # Best ask for YES
    volume: int  # Contracts traded
    open_interest: int
    timestamp: datetime
    contract_type: ContractType = field(default=ContractType.GAME_WINNER)
    settlement_time: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def spread(self) -> Decimal:
        """Bid-ask spread for YES side."""
        return self.yes_ask - self.yes_bid

    @property
    def instrument_id(self) -> str:
        """V3-compatible instrument ID."""
        return f"kalshi:{self.contract_id}"

    def __post_init__(self):
        if not (Decimal("0") <= self.yes_price <= Decimal("1")):
            raise ValueError(f"yes_price must be in [0, 1], got: {self.yes_price}")
        if not (Decimal("0") <= self.no_price <= Decimal("1")):
            raise ValueError(f"no_price must be in [0, 1], got: {self.no_price}")
