"""Portfolio value source contract."""

from decimal import Decimal
from typing import Protocol, runtime_checkable


@runtime_checkable
class PortfolioValueSource(Protocol):
    """Read-only source for the current total portfolio value."""

    @property
    def current_value(self) -> Decimal:
        """Return the current marked-to-market total portfolio value."""
        ...


__all__ = ["PortfolioValueSource"]
