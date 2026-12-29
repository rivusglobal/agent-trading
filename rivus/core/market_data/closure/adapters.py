"""The prediction-market and venue construction closure materialization runs against.

The closure executor (``materialize``) never builds a venue client, durable cache,
receipt store or vendor fetcher itself. The entry point builds one :class:`ClosureAdapters`
(``production_ingestion_ports``) and the executor reads it from ``IngestionPorts.closure``;
a run that needs one of these and has no ports installed refuses to start.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from rivus.core.infra.config.rivus_config import RivusConfig
    from rivus.core.market_data.bars.ensure.types import Outcomes
    from rivus.core.market_data.closure.prewarm_services import DurableBarCache, PrewarmServices
    from rivus.core.market_data.closure.types import BarRequirement, ClosureObjectRequirement
    from rivus.core.market_data.fetch.governor import JobRequestGovernor
    from rivus.core.prediction_markets.contracts.prediction_venue_services import (
        PredictionVenueServices,
    )
    from rivus.core.prediction_markets.game_market.nba_types import NbaDenylistEntry


class FundingCachePrewarm(Protocol):
    def __call__(
        self,
        instrument_ids: list[str],
        start: datetime,
        end: datetime,
        *,
        funding_root: str,
        governor: "JobRequestGovernor | None" = None,
    ) -> None: ...


class TradeBarsMaterializer(Protocol):
    def __call__(
        self,
        config: "RivusConfig",
        requirements: "Sequence[BarRequirement]",
        bar_cache_root: Path,
        *,
        requested_instruments: int,
        services: "PrewarmServices",
    ) -> set[str]: ...


@dataclass(frozen=True)
class ClosureAdapters:
    """Each field is one trusted-parent fetch the closure executor calls by name.

    ``ensure_declared_closure_objects`` fetches the declared closure objects the store lacks;
    ``screen_nba_gamestate_seeds`` drops games whose declared gamestate cannot be seeded;
    ``materialize_nba_game_resolutions`` stages every NBA game's resolution;
    ``prewarm_funding_cache`` stages the funding-rate cache of ``(instrument_ids, start, end,
    funding_root, governor)`` from the shared charged-funding store; ``materialize_trade_bars`` and
    ``materialize_clob_baseline_bars`` prewarm the two prediction-market bar baselines;
    ``wallet_flow_run_window`` and ``stage_wallet_positions`` size and stage the followed
    wallets' positions into the run-private field root;
    ``prediction_services`` builds the prediction-venue services the parent-side catalog
    resolution runs with; ``materialize_venue_resolutions`` stages the venue resolutions of the
    settlement-eligible contracts and returns the instrument ids the venue has not resolved;
    ``durable_bar_cache`` opens the prediction-market cross-run bar cache;
    ``load_nba_game_denylist`` reads the shipped NBA game denylist.
    """

    ensure_declared_closure_objects: Callable[
        ["Sequence[BarRequirement]", "Iterable[ClosureObjectRequirement]"], "Outcomes"
    ]
    screen_nba_gamestate_seeds: Callable[
        ["RivusConfig", "Iterable[BarRequirement]", "Iterable[ClosureObjectRequirement]", Path],
        dict[str, str],
    ]
    materialize_nba_game_resolutions: Callable[["RivusConfig", Path], None]
    prewarm_funding_cache: FundingCachePrewarm
    materialize_trade_bars: TradeBarsMaterializer
    materialize_clob_baseline_bars: Callable[
        ["RivusConfig", "Sequence[BarRequirement]", Path], None
    ]
    wallet_flow_run_window: Callable[
        ["RivusConfig", list[str], tuple[datetime, datetime]], tuple[date, date]
    ]
    stage_wallet_positions: Callable[
        [tuple[str, ...], tuple[date, date], frozenset[str], Path, str], None
    ]
    prediction_services: Callable[[], "PredictionVenueServices"]
    materialize_venue_resolutions: Callable[["RivusConfig", Path], list[str]]
    durable_bar_cache: Callable[[], "DurableBarCache"]
    load_nba_game_denylist: Callable[[], tuple["NbaDenylistEntry", ...]]
