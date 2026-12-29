"""Shared bridging types for crypto/prediction-market adapters.

These types are the lingua-franca between the crypto Signal contract and the
prediction-market supervisor layer. They live with the adapters because they
do not belong to either system on their own — they are the glue.
"""

from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal
from typing import Dict, Optional

from rivus.core.prediction_markets.contracts.prediction_contract import ContractSide


@dataclass(frozen=True)
class SupervisorAction:
    """A high-level action emitted by the prediction-market supervisor."""

    action_type: str  # "ENTER" | "TRIM" | "EXIT" | "HOLD"
    contract_id: str
    side: ContractSide
    quantity: int
    confidence: float
    timestamp: datetime

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got: {self.confidence}")
        if self.quantity < 0:
            raise ValueError(f"quantity must be >= 0, got: {self.quantity}")


@dataclass(frozen=True)
class TradeRecommendation:
    """Trade recommendation produced by ``CryptoSignalAdapter``."""

    action: str  # "ENTER" | "EXIT" | "HOLD"
    side: str  # "BUY" | "SELL" | "FLAT"
    order_type: str  # "MARKET" | "LIMIT" | "STOP" | "CANCEL" | "TRAIL"
    instrument_id: str
    size: Decimal
    notional: Decimal
    price: Optional[Decimal]
    confidence: float

    def as_dict(self) -> Dict[str, object]:
        """Return a plain ``dict`` view of the recommendation."""
        return asdict(self)
