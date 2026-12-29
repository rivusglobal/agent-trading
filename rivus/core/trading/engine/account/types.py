"""Small value types and enums of ``rivus.core.trading.engine.account``."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class AccountSnapshot:
    """``equity``: the account's total value in quote currency (cash plus positions).
    ``gross_exposure``: the summed absolute value of every position the account holds,
    including positions this engine did not open. Both are read from the venue at send time,
    never taken from the engine's own book."""

    equity: Decimal
    gross_exposure: Decimal

    def __post_init__(self) -> None:
        if not self.equity.is_finite():
            raise ValueError(f"account equity must be finite, got {self.equity}")
        if not self.gross_exposure.is_finite() or self.gross_exposure < 0:
            raise ValueError(
                f"account gross exposure must be finite and >= 0, got {self.gross_exposure}"
            )
