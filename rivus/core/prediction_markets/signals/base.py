"""Game Signal Detector ABC"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, List, Optional

from rivus.core.prediction_markets.contracts.game_context import PredictionMarketContext


class SignalDirection(Enum):
    """Direction of a prediction market signal."""

    BUY_YES = "buy_yes"
    BUY_NO = "buy_no"
    SELL_YES = "sell_yes"
    SELL_NO = "sell_no"


@dataclass(frozen=True)
class PredictionSignal:
    """A trading signal for a prediction market contract."""

    signal_id: str
    timestamp: datetime
    contract_id: str  # Target venue contract
    direction: SignalDirection
    confidence: float  # [0.0, 1.0]
    quantity: int  # Number of contracts
    limit_price: Optional[Decimal] = None  # None = market order
    reason: str = ""
    detector_name: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    model_probability: float = 0.0  # model's home win prob estimate
    market_probability: float = 0.0  # market implied (contract.yes_price)
    edge: float = 0.0  # model_prob - market_prob

    def __post_init__(self):
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got: {self.confidence}")
        if self.quantity < 0:
            raise ValueError(f"quantity must be >= 0, got: {self.quantity}")


class GameSignalDetector(ABC):
    """Abstract base class for NBA game signal detectors."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique name of this detector."""
        ...

    @abstractmethod
    def detect(self, context: PredictionMarketContext) -> List[PredictionSignal]:
        """Analyze the game context and return signals.

        Contract: pure, never modifies ``context``, returns in under 10ms.
        """
        ...

    def reset(self) -> None:
        """Reset internal state. Called between games. Stateless detectors keep this default."""
        return None
