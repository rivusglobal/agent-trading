"""The inputs of one run that are known before its ``TradingEngine`` is built.

A run's runner or executor resolves these (prediction-contract specs, declared fields, the
settlement reader, reference instruments) and hands them over in ``EngineAttachments.run_spec``,
so the engine is complete when its constructor returns. An empty field means the run declares none
of that input (a crypto-only run has no contract specs, a bars-only run no external field).

Inputs that exist only once the engine does (the basket client hydrated from the strategy, the
wallet-position readers and the book-quote reader, which close over the built engine) are not
here: they are the named post-build installs on ``TradingEngine`` under "Inputs that need the
built engine".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Callable, Final, Mapping, Optional

if TYPE_CHECKING:
    from rivus.core.market_data.catalog.field_definition import FieldDefinition
    from rivus.core.market_data.fields.field.store import FieldStore
    from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
        PredictionContractSpec,
    )
    from rivus.core.prediction_markets.data.venue_resolution_store import VenueResolutionStore


@dataclass(frozen=True)
class RunSpec:
    """``independent_batch_settlement_end`` is the exclusive window end an independent
    backtest child settles to (timezone-aware). ``field_store_seed`` writes a backtest's staged
    gamestate series when the field store is first built."""

    contract_specs: Mapping[str, PredictionContractSpec] = field(default_factory=dict)
    nba_game_specs: Mapping[str, PredictionContractSpec] = field(default_factory=dict)
    effective_fields: Mapping[str, FieldDefinition] = field(default_factory=dict)
    inline_live_field_names: frozenset[str] = frozenset()
    field_health_instruments: tuple[str, ...] = ()
    field_store_seed: Optional[Callable[[FieldStore], None]] = None
    reference_instrument_ids: frozenset[str] = frozenset()
    hedge_instrument_ids: frozenset[str] = frozenset()
    venue_resolution_store: Optional[VenueResolutionStore] = None
    independent_batch_settlement_end: Optional[datetime] = None

    def __post_init__(self) -> None:
        end = self.independent_batch_settlement_end
        if end is not None and end.tzinfo is None:
            raise ValueError("independent batch settlement end must be timezone-aware")


NO_RUN_SPEC: Final[RunSpec] = RunSpec()
