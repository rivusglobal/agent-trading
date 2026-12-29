"""The startup reconcile an exchange adapter offers for the instruments an engine trades."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from rivus.core.trading.engine.trading_engine import TradingEngine


@runtime_checkable
class StartupInstrumentReconciler(Protocol):
    def reconcile_at_startup(self, engine: TradingEngine, instrument_ids: list[str]) -> None:
        """Seed ``engine`` with the venue holdings and resting orders of these instruments."""
        ...
