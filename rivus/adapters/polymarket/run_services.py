"""The launcher's Polymarket construction for a run: ``RunWiring.prediction_services``."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TypeGuard

from rivus.adapters.espn.nba_backtest_gamestate_seed import gamestate_field_seed
from rivus.adapters.polymarket.discovery.alpha_eval_universe import resolve_alpha_eval_universe
from rivus.adapters.polymarket.discovery.explicit_spec_resolver import (
    resolve_and_persist_missing_specs,
)
from rivus.adapters.polymarket.discovery.spec_discovery import (
    PolymarketSpecDiscovery,
    end_named_by_id,
)
from rivus.adapters.polymarket.discovery.universe_resolver import (
    resolve_prediction_universe_filters,
)
from rivus.adapters.polymarket.discovery.venue_schedule_fee_source import venue_schedule_fee_source
from rivus.adapters.polymarket.game_markets.nba_game_denylist import load_system_denylist
from rivus.adapters.polymarket.game_markets.nba_game_resolution_materialize import (
    open_nba_game_spec,
)
from rivus.adapters.polymarket.game_markets.nba_price_client import PolymarketNbaPriceClient
from rivus.adapters.polymarket.game_markets.open_game_market_spec import open_game_market_spec
from rivus.adapters.polymarket.game_markets.stored_coverage_ensure import (
    PRODUCTION_STORED_COVERAGE_ENSURE,
)
from rivus.adapters.polymarket.market_data.bar_source import PolymarketBarSource
from rivus.adapters.polymarket.market_data.baseline_bar_source import (
    PolymarketClobBaselineBarSource,
)
from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.adapters.polymarket.market_data.durable_bar_cache import default_durable_cache
from rivus.adapters.polymarket.market_data.midpoint_probe import PolymarketClobMidpointProbe
from rivus.adapters.polymarket.market_data.rivus_bar_source import PolymarketRivusBarSource
from rivus.adapters.polymarket.market_data.streaming import PolymarketStreamingClient
from rivus.adapters.polymarket.market_data.venue_resolution_ingest import (
    ingest_polymarket_resolution,
)
from rivus.adapters.polymarket.trading.venue_resolver import RotatingPolymarketVenueResolver
from rivus.core.market_data.paths import get_storage_backend, get_trading_bot_root
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.prediction_venue_services import (
    PredictionVenueServices,
)
from rivus.core.prediction_markets.data.nba_denylist_guard import refuse_denylisted_nba_games
from rivus.core.prediction_markets.discovery.historical_spec_catalog import HistoricalSpecCatalog
from rivus.core.prediction_markets.discovery.types import SpecDiscoveryConfig
from rivus.core.prediction_markets.instrument_convention import (
    is_game_state_instrument,
    is_per_game_bar_instrument,
    is_trade_bar_instrument,
)
from rivus.core.prediction_markets.scoring_token_budget import ScoringTokenBudget


def is_held_game(instrument_id: str) -> bool:
    """A market whose contract can be looked up while it is held without a spec: a game
    (``polymarket_nba:``, ``polymarket_sports:``) or a ``polymarket:`` market that ended or left
    the strategy before a restart."""
    return (
        is_per_game_bar_instrument(instrument_id)
        or is_game_state_instrument(instrument_id)
        or is_trade_bar_instrument(instrument_id)
    )


def open_game_spec(instrument_id: str) -> PredictionContractSpec:
    """The held market's identity: ``polymarket_sports:`` via the league table, ``polymarket:``
    from Gamma, else NBA."""
    if is_game_state_instrument(instrument_id):
        return open_game_market_spec(instrument_id)
    if is_trade_bar_instrument(instrument_id):
        return market_spec(instrument_id)
    return open_nba_game_spec(instrument_id)


def market_spec(instrument_id: str) -> PredictionContractSpec:
    """The contract of one ``polymarket:`` market, running or ended (network lookup)."""
    with _market_lookup() as discovery:
        return discovery.market_spec(instrument_id)


def market_has_ended(instrument_id: str, now: datetime) -> bool:
    """Whether a ``polymarket:`` market is over. Only an event id does not name its end; the
    venue is asked for that one."""
    end = end_named_by_id(instrument_id)
    if end is not None:
        return end <= now
    with _market_lookup() as discovery:
        return discovery.event_is_closed(instrument_id)


@contextmanager
def _market_lookup() -> Iterator[PolymarketSpecDiscovery]:
    client = PolymarketDataClient()
    asyncio.run(client.connect())
    try:
        yield PolymarketSpecDiscovery(
            client=client,
            storage_backend=get_storage_backend(),
            config=SpecDiscoveryConfig(include_closed=True),
            seed_path=get_trading_bot_root() / "prediction_markets" / "spec_seed.json",
        )
    finally:
        asyncio.run(client.disconnect())


def refuse_denylisted_games(instrument_ids: Iterable[str]) -> None:
    """Refuse a game of the shipped NBA denylist among ``instrument_ids``."""
    refuse_denylisted_nba_games(instrument_ids, load_system_denylist())


def is_streaming_client(client: object) -> TypeGuard[PolymarketStreamingClient]:
    """Whether ``client`` is the Polymarket stream."""
    return isinstance(client, PolymarketStreamingClient)


def spec_discovery(client: PolymarketDataClient, seed_path: Path) -> PolymarketSpecDiscovery:
    """A spec discovery over a connected ``client``, seeded from ``seed_path``."""
    return PolymarketSpecDiscovery(
        client=client,
        storage_backend=get_storage_backend(),
        config=SpecDiscoveryConfig(),
        seed_path=seed_path,
    )


def rivus_bar_source(delegate: PolymarketBarSource) -> PolymarketRivusBarSource:
    """The durable-cache-first bar route over the trade-aggregating ``delegate``."""
    return PolymarketRivusBarSource(durable_cache=default_durable_cache(), delegate=delegate)


def load_historical_spec_catalog() -> list[PredictionContractSpec]:
    """The persisted historical spec catalog (a storage read, no API)."""
    return HistoricalSpecCatalog(storage_backend=get_storage_backend()).load_all()


def load_historical_specs(instrument_ids: tuple[str, ...]) -> list[PredictionContractSpec]:
    """The persisted specs of ``instrument_ids`` (a storage read, no API)."""
    return HistoricalSpecCatalog(storage_backend=get_storage_backend()).load_ids(instrument_ids)


def build_prediction_venue_services(
    scoring_token_budget: ScoringTokenBudget,
) -> PredictionVenueServices:
    """``scoring_token_budget`` is the owner's LLM token budget of described-events filters."""
    return PredictionVenueServices(
        market_client=PolymarketDataClient,
        is_held_game=is_held_game,
        open_game_spec=open_game_spec,
        market_has_ended=market_has_ended,
        refuse_denylisted_nba_games=refuse_denylisted_games,
        venue_schedule_fee_source=venue_schedule_fee_source,
        gamestate_field_seed=gamestate_field_seed,
        streaming_client=PolymarketStreamingClient,
        streaming_client_from_specs=PolymarketStreamingClient.from_contract_specs,
        is_streaming_client=is_streaming_client,
        nba_price_client=PolymarketNbaPriceClient.for_bar_fetch,
        spec_discovery=spec_discovery,
        bar_source=lambda client, registry: PolymarketBarSource(client=client, registry=registry),
        rivus_bar_source=rivus_bar_source,
        clob_baseline_bar_source=lambda client, registry: PolymarketClobBaselineBarSource(
            client=client, registry=registry
        ),
        midpoint_probe=PolymarketClobMidpointProbe,
        load_historical_spec_catalog=load_historical_spec_catalog,
        load_historical_specs=load_historical_specs,
        resolve_missing_specs=resolve_and_persist_missing_specs,
        resolve_universe_filters=resolve_prediction_universe_filters,
        resolve_alpha_eval_universe=partial(
            resolve_alpha_eval_universe, scoring_token_budget=scoring_token_budget
        ),
        stored_coverage_ensure=PRODUCTION_STORED_COVERAGE_ENSURE,
        scoring_token_budget=scoring_token_budget,
        ingest_venue_resolution=ingest_polymarket_resolution,
        rotating_venue_resolver=RotatingPolymarketVenueResolver,
    )
