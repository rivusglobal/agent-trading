"""Engine-owned portfolio value source implementations."""

from decimal import Decimal

from rivus.core.trading.engine.portfolio.tracker import PortfolioTracker


class InMemoryPortfolioValueSource:
    """Read-only adapter over the engine's in-memory PortfolioTracker."""

    def __init__(self, tracker: PortfolioTracker) -> None:
        self._tracker = tracker

    @property
    def current_value(self) -> Decimal:
        return self._tracker.equity


__all__ = ["InMemoryPortfolioValueSource"]
