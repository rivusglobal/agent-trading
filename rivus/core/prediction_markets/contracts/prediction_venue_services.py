"""The venue construction a prediction run receives from its launcher (design:
private-library-return).

The framework never builds a venue client or opens a held game's spec over the network itself.
The launcher builds one
:class:`PredictionVenueServices` (``rivus.adapters.polymarket.run_services``)
and passes it in
``RunWiring.prediction_services``; a run that needs it and was not given it refuses to start.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Generic, Optional, Protocol, Sequence, TypeGuard, TypeVar

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig
    from rivus.core.infra.storage.base import StorageBackend
    from rivus.core.market_data.bars.fetch_source import BarFetchSource
    from rivus.core.market_data.client import MarketDataClient
    from rivus.core.market_data.fields.field.store import FieldStore
    from rivus.core.market_data.intraday.types import IntradayProbeWindow
    from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
        PredictionContractSpec,
    )
    from rivus.core.prediction_markets.contracts.spec_registry import PredictionContractSpecRegistry
    from rivus.core.prediction_markets.contracts.venue_resolution_lookup import (
        VenueResolutionLookup,
    )
    from rivus.core.prediction_markets.data.venue_resolution_store import VenueResolutionStore
    from rivus.core.prediction_markets.discovery.types import (
        IntradayBackfillRange,
        SkippedIntradayDate,
        UniverseResolveBatchResult,
        UnresolvedExplicitIdReason,
    )
    from rivus.core.prediction_markets.scoring_token_budget import ScoringTokenBudget
    from rivus.core.prediction_markets.stored_coverage_gate import StoredCoverageEnsure
    from rivus.core.trading.engine.fee.rate_source import FeeRateSource
    from rivus.core.trading.execution.venue_resolver import VenueResolver


class MarketNotLookedUpError(RuntimeError):
    """The venue has no lookup for a market of this id, so asking again changes nothing."""

    def __init__(self, instrument_id: str) -> None:
        super().__init__(f"a market of this kind cannot be looked up: {instrument_id}")


class VenueQuoteProbe(Protocol):
    """The CLOB REST cross-check of a silent primary feed. ``None`` means "the venue has no
    priceable book for this token"; a raise means "cannot tell"."""

    def midpoint(self, token_id: str) -> Optional[float]: ...


class PredictionSpecDiscovery(Protocol):
    """What the application reads from the spec discovery ``spec_discovery`` builds."""

    def load(self) -> list[PredictionContractSpec]: ...

    def load_catalog(self, include_closed: bool = True) -> list[PredictionContractSpec]: ...

    def load_intraday_direction_specs(
        self, *, underlying: str, window: IntradayProbeWindow, best_effort: bool = True
    ) -> list[PredictionContractSpec]: ...

    def backfill_intraday_direction_specs(
        self,
        *,
        span: IntradayBackfillRange,
        best_effort: bool = True,
        skipped: Optional[list[SkippedIntradayDate]] = None,
    ) -> list[PredictionContractSpec]: ...


class AlphaEvalUniverseResolver(Protocol):
    """Resolves declared ``prediction_universes`` to instrument ids over an alpha-eval IS window."""

    def __call__(
        self,
        *,
        prediction_universes: Sequence[Mapping[str, object]],
        window_start: str,
        window_end: str,
        bar_frequency: str,
    ) -> list[str]: ...


VenueDataClient = TypeVar("VenueDataClient")
VenueStreamingClient = TypeVar("VenueStreamingClient")
VenueSpecDiscovery = TypeVar("VenueSpecDiscovery")
VenueBarSource = TypeVar("VenueBarSource")


@dataclass(frozen=True)
class PredictionVenueServices(
    Generic[VenueDataClient, VenueStreamingClient, VenueSpecDiscovery, VenueBarSource]
):
    """The type parameters are the venue's own client, stream, spec discovery and bar source
    handles: the framework only passes them back into the venue's functions here.
    ``open_game_spec`` is a network lookup of the identity of a market held without a spec;
    ``market_has_ended`` says whether a held market is over at the given time and raises when the
    venue does not answer;
    ``rivus_bar_source`` wraps a ``bar_source`` in the durable cache; ``ingest_venue_resolution``
    fetches one condition's resolution and writes it through the store (the resolution poller's sole
    writer); ``scoring_token_budget`` is the owner's LLM token budget the described-events filter
    checks and charges; ``rotating_venue_resolver`` takes a zero-arg snapshot of the engine's
    published contract specs.
    """

    market_client: Callable[[], VenueDataClient]
    is_held_game: Callable[[str], bool]
    open_game_spec: Callable[[str], PredictionContractSpec]
    market_has_ended: Callable[[str, datetime], bool]
    # Backtest construction (``BacktestExecutor``): the launcher builds what a backtest reads.
    # ``refuse_denylisted_nba_games`` refuses a denylisted NBA game among the instrument ids;
    # ``venue_schedule_fee_source`` builds the per-market fee source of a VENUE_SCHEDULE run from
    # the config, the resolved contract specs and the run's artifact store;
    # ``gamestate_field_seed`` serves the declared ``gs_*`` / ``sg_*`` fields (required fields,
    # instruments, primary frequency; ``None`` when none is declared).
    refuse_denylisted_nba_games: Callable[[Iterable[str]], None]
    venue_schedule_fee_source: Callable[
        [RivusConfig, Mapping[str, PredictionContractSpec], StorageBackend], FeeRateSource
    ]
    gamestate_field_seed: Callable[
        [Iterable[str], Iterable[str], str], Optional[Callable[[FieldStore], None]]
    ]
    streaming_client: Callable[[], VenueStreamingClient]
    streaming_client_from_specs: Callable[
        [Mapping[str, PredictionContractSpec]], VenueStreamingClient
    ]
    is_streaming_client: Callable[[object], TypeGuard[VenueStreamingClient]]
    nba_price_client: Callable[[], MarketDataClient]
    spec_discovery: Callable[[VenueDataClient, Path], VenueSpecDiscovery]
    bar_source: Callable[[VenueDataClient, PredictionContractSpecRegistry], VenueBarSource]
    rivus_bar_source: Callable[[VenueBarSource], BarFetchSource]
    clob_baseline_bar_source: Callable[
        [VenueDataClient, PredictionContractSpecRegistry], BarFetchSource
    ]
    midpoint_probe: Callable[[], VenueQuoteProbe]
    load_historical_spec_catalog: Callable[[], list[PredictionContractSpec]]
    load_historical_specs: Callable[[tuple[str, ...]], list[PredictionContractSpec]]
    resolve_missing_specs: Callable[
        [VenueSpecDiscovery, tuple[str, ...]],
        tuple[
            tuple[PredictionContractSpec, ...],
            tuple[tuple[str, UnresolvedExplicitIdReason], ...],
        ],
    ]
    resolve_universe_filters: Callable[..., UniverseResolveBatchResult]
    resolve_alpha_eval_universe: AlphaEvalUniverseResolver
    stored_coverage_ensure: StoredCoverageEnsure
    scoring_token_budget: ScoringTokenBudget
    ingest_venue_resolution: Callable[
        [VenueDataClient, VenueResolutionStore, str], Awaitable[VenueResolutionLookup]
    ]
    rotating_venue_resolver: Callable[
        [Callable[[], Mapping[str, PredictionContractSpec]]], VenueResolver
    ]


def require_prediction_services(
    services: Optional[PredictionVenueServices], needed_by: str
) -> PredictionVenueServices:
    """``services``, or a refusal naming what needed them."""
    if services is None:
        raise RuntimeError(
            f"{needed_by} needs the launcher to wire prediction venue services "
            "(RunWiring.prediction_services)"
        )
    return services
