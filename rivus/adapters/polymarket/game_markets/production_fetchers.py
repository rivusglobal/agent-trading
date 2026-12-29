"""The fetcher for each client family a production run fetches through."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Mapping

from rivus.adapters.espn.market_data.nba_gamestate_fetcher import EspnNbaGamestateFetcher
from rivus.adapters.polymarket.game_markets.nba_bar_fetcher import IngestRun, NbaBarFetcher
from rivus.adapters.polymarket.game_markets.nba_bar_ingest import run_nba_bar_ingest
from rivus.adapters.polymarket.game_markets.sports_fetchers import production_sports_fetchers
from rivus.adapters.sec.basket_fetcher import production_nport_basket_fetcher
from rivus.core.market_data.bars.ensure.fetcher import Fetcher

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend


def production_fetchers(backend: "StorageBackend", nba_ingest: IngestRun) -> Mapping[str, Fetcher]:
    """Fetchers keyed by client. A client with no fetcher here has no historical source."""
    effective_nba_ingest: IngestRun = (
        partial(run_nba_bar_ingest, tolerate_readonly_fee_cache=True)
        if nba_ingest is run_nba_bar_ingest
        else nba_ingest
    )
    fetchers: list[Fetcher] = [
        NbaBarFetcher(backend, effective_nba_ingest),
        *production_sports_fetchers(backend),
        EspnNbaGamestateFetcher(),
        production_nport_basket_fetcher(backend),
    ]
    return {fetcher.dataset.client: fetcher for fetcher in fetchers}
