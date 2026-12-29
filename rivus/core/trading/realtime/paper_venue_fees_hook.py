"""The builder of a paper engine's venue-schedule fee source, installed by the entry point."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rivus.core.prediction_markets.discovery.catalog_fee_rate_source import (
    RefreshableCatalogFeeRateSource,
)
from rivus.core.trading.realtime.instrument_activation import InstrumentActivation

if TYPE_CHECKING:
    from rivus.core.trading.realtime.live_runner import LiveRunner


@dataclass(frozen=True)
class PaperVenueScheduleFees:
    """The source the paper ``SimulatedAdapter`` prices from and the hook that feeds it."""

    fee_rates: RefreshableCatalogFeeRateSource
    registration_hook: Callable[[str], InstrumentActivation]


_builder: Callable[[LiveRunner], PaperVenueScheduleFees] | None = None


def set_paper_venue_fees_builder(builder: Callable[[LiveRunner], PaperVenueScheduleFees]) -> None:
    """Install the builder of the paper venue-schedule fee source."""
    global _builder
    _builder = builder


def require_paper_venue_fees_builder() -> Callable[[LiveRunner], PaperVenueScheduleFees]:
    """The installed builder; raises when none was installed."""
    if _builder is None:
        raise RuntimeError(
            "paper venue-schedule fee builder is not installed; "
            "the program's start-up code must install it "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _builder
