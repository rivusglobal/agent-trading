"""What a venue's live and paper wiring reads from the realtime runner that builds it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
        PredictionContractSpec,
    )
    from rivus.core.prediction_markets.contracts.prediction_venue_services import (
        PredictionVenueServices,
    )
    from rivus.core.trading.engine.venue.registry import VenueRegistry
    from rivus.core.trading.live.execution_engine import ExchangeAdapter
    from rivus.core.trading.realtime.live_venue_builders import LiveComponentsBuilder


class LiveRunner(Protocol):
    """``_data_client`` is the runner's market-data client, assigned after the components are
    built; its type is the venue's own."""

    venues: VenueRegistry
    _data_client: Any
    _resolved_contract_specs: dict[str, PredictionContractSpec]
    _prediction_services: PredictionVenueServices | None
    _live_components: LiveComponentsBuilder | None

    def _create_exchange_adapter(self) -> ExchangeAdapter: ...
