"""The production fetch side of the stored-coverage gate: the NBA and sports clients it ensures
through."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Mapping, Sequence

from rivus.adapters.polymarket.discovery.nba_universe_filter import (
    NBA_BAR_KEY_PREFIX,
    instrument_id_for_game,
)
from rivus.adapters.polymarket.game_markets.nba_bar_ingest import run_nba_bar_ingest
from rivus.adapters.polymarket.game_markets.nba_game_bars import ensure_nba_game_bars
from rivus.adapters.polymarket.game_markets.production_fetchers import production_fetchers
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import slug_day
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.bars.ensure.fetcher import Fetcher
from rivus.core.market_data.bars.ensure.types import NbaGameBarsRequest, Outcomes
from rivus.core.prediction_markets.stored_coverage_gate import StoredCoverageEnsure


def _ensure_nba_games(
    backend: StorageBackend,
    game_ids: Sequence[str],
    frequency: str,
    window_start: datetime,
    window_end: datetime,
) -> Outcomes:
    return ensure_nba_game_bars(
        NbaGameBarsRequest(
            instrument_ids=[instrument_id_for_game(game_id) for game_id in game_ids],
            frequency=frequency,
            window_start=window_start,
            window_end=window_end,
        ),
        production_fetchers(backend, run_nba_bar_ingest),
        backend,
        datetime.now(timezone.utc),
    )


def _sports_fetchers(store: StorageBackend) -> Mapping[str, Fetcher]:
    return production_fetchers(store, run_nba_bar_ingest)


PRODUCTION_STORED_COVERAGE_ENSURE = StoredCoverageEnsure(
    ensure_nba_games=_ensure_nba_games,
    nba_bar_key_prefix=NBA_BAR_KEY_PREFIX,
    sports_fetchers=_sports_fetchers,
    slug_day=slug_day,
)
