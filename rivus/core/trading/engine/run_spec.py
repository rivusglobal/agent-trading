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

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Final, Optional

if TYPE_CHECKING:
    from rivus.core.market_data.catalog.field_definition import FieldDefinition
    from rivus.core.market_data.fields.field.store import FieldStore
    from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
        PredictionContractSpec,
    )
    from rivus.core.prediction_markets.data.venue_resolution_store import VenueResolutionStore


def _validate_non_empty_token(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    if not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty stripped string")
    return value


def freeze_field_health_scopes(
    raw: Mapping[str, tuple[str, ...]] | tuple[tuple[str, tuple[str, ...]], ...],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Validate and detach per-field health scopes into an immutable sorted tuple of pairs."""
    entries: tuple[object, ...]
    if isinstance(raw, Mapping):
        entries = tuple(raw.items())
    elif isinstance(raw, tuple):
        entries = raw
    else:
        raise TypeError(
            "field_health_instruments_by_field must be a mapping or tuple of (field, tuple) pairs"
        )
    if not entries:
        return ()
    validated: dict[str, tuple[str, ...]] = {}
    for entry in entries:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError(
                "field_health_instruments_by_field entries must be (field_name, instruments) pairs"
            )
        field_name, instruments = entry
        name = _validate_non_empty_token(field_name, "field_health_instruments_by_field key")
        if name in validated:
            raise ValueError(f"duplicate field_health_instruments_by_field key: {name!r}")
        if not isinstance(instruments, tuple):
            raise TypeError(
                f"field_health_instruments_by_field[{name!r}] must be a tuple of strings"
            )
        if not instruments:
            raise ValueError(f"field_health_instruments_by_field[{name!r}] must be non-empty")
        checked = tuple(
            dict.fromkeys(
                _validate_non_empty_token(
                    inst, f"field_health_instruments_by_field[{name!r}] instrument"
                )
                for inst in instruments
            )
        )
        validated[name] = checked
    return tuple(sorted(validated.items()))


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
    field_health_instruments_by_field: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        end = self.independent_batch_settlement_end
        if end is not None and end.tzinfo is None:
            raise ValueError("independent batch settlement end must be timezone-aware")
        object.__setattr__(
            self,
            "field_health_instruments_by_field",
            freeze_field_health_scopes(self.field_health_instruments_by_field),
        )


NO_RUN_SPEC: Final[RunSpec] = RunSpec()
