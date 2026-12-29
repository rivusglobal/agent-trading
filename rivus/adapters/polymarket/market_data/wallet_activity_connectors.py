"""Connected Polymarket Data API reads of a wallet's activity and its markets' specs."""

from __future__ import annotations

import asyncio
from typing import Callable

from rivus.adapters.polymarket.discovery.spec_discovery import PolymarketSpecDiscovery
from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.core.market_data.fields.ingestion.wallet.flow_fetch import client_fill_fetcher
from rivus.core.market_data.paths import get_rivus_database_dir, get_storage_backend
from rivus.core.prediction_markets.data.wallet_trade import WalletTrade
from rivus.core.prediction_markets.discovery.types import ConditionSpecs, SpecDiscoveryConfig


def connected_polymarket_data_client() -> PolymarketDataClient:
    """A Data API client with its own HTTP session, connected."""
    client = PolymarketDataClient()
    asyncio.run(client.connect())
    return client


def connected_wallet_fill_fetcher(
    wallet: str,
) -> tuple[Callable[[int, int], list[WalletTrade]], Callable[[], None]]:
    """``(fetch, close)`` over a NEW connected client (its own HTTP session); ``close`` ends it."""
    client = connected_polymarket_data_client()
    return client_fill_fetcher(client, wallet), lambda: asyncio.run(client.disconnect())


def connected_wallet_spec_resolver() -> tuple[
    Callable[[frozenset[str]], ConditionSpecs], Callable[[], None]
]:
    """``(resolve, close)`` over a NEW connected client (its own HTTP session); ``close`` ends
    it."""
    client, discovery = connected_polymarket_spec_io()
    return discovery.fetch_specs_for_conditions, lambda: asyncio.run(client.disconnect())


def connected_polymarket_spec_io() -> tuple[PolymarketDataClient, PolymarketSpecDiscovery]:
    """A connected Data API client and the spec discovery over it, from ambient config."""
    client = connected_polymarket_data_client()
    discovery = PolymarketSpecDiscovery(
        client=client,
        storage_backend=get_storage_backend(),
        config=SpecDiscoveryConfig(),
        seed_path=get_rivus_database_dir() / "prediction_markets" / "spec_seed.json",
    )
    return client, discovery
