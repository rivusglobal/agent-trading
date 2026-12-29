"""What the entry point hands a run besides its config (design: private-library-return)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from rivus.core.trading.engine.venue.registry import VenueRegistry

if TYPE_CHECKING:
    from rivus.core.backtesting.run.services import BacktestServices
    from rivus.core.infra.storage.backend_factory import StorageBackendFactory
    from rivus.core.market_data.bar_stream.bar.stream_subscriber import BarStreamSubscriber
    from rivus.core.prediction_markets.contracts.prediction_venue_services import (
        PredictionVenueServices,
    )
    from rivus.core.trading.realtime.live_venue_builders import LiveComponentsBuilder
    from rivus.core.trading.realtime.trade_intent_outbox import TradeIntentOutboxFactory


@dataclass(frozen=True)
class RunWiring:
    """The run's venues and its shared bar-stream subscriber.

    The trusted launcher decides which venues a run may reach. ``bar_stream_subscriber`` is required
    exactly when ``config.bar_source`` is ``SHARED_STREAM``; ``trade_intent_outbox`` exactly when
    the strategy params route to ``execution_owner=user_agent``. Realtime prediction runs need
    ``prediction_services``; a backtest that reads funding or warmup needs ``backtest_services``,
    and persisting one needs ``storage``. A live prediction-venue engine needs ``live_components``,
    the venue's order-placing builder, which only the engine child entry wires. Each missing one
    refuses the run.
    """

    venues: VenueRegistry
    bar_stream_subscriber: Optional[BarStreamSubscriber] = None
    trade_intent_outbox: Optional[TradeIntentOutboxFactory] = None
    prediction_services: Optional[PredictionVenueServices] = None
    live_components: Optional[LiveComponentsBuilder] = None
    backtest_services: Optional[BacktestServices] = None
    storage: Optional[StorageBackendFactory] = None
