"""The production ``fetch_bars`` of the sports game-bar ingest: the combined YES+NO trade tape."""

from __future__ import annotations

from rivus.adapters.polymarket.discovery.fixed_spec_loader import FixedSpecLoader
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import FetchBars
from rivus.adapters.polymarket.market_data.bar_source import PolymarketBarSource
from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.core.market_data.client import Bar
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.spec_registry import PredictionContractSpecRegistry


def tape_bar_fetcher(client: PolymarketDataClient) -> FetchBars:
    """A ``FetchBars`` that aggregates ``client``'s trade tape of the spec's market window."""

    def fetch_bars(spec: PredictionContractSpec, frequency: str) -> list[Bar]:
        registry = PredictionContractSpecRegistry(FixedSpecLoader([spec]))
        source = PolymarketBarSource(client=client, registry=registry, combined_tape=True)
        return source.fetch_window(spec.instrument_id, spec.market_start, spec.expiry, frequency)

    return fetch_bars
