"""Verify a running engine's declared external fields against the files it reads."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime

from rivus.core.infra.failures.closed import attempt
from rivus.core.market_data.catalog.field_client_availability import FieldPitExclusion
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.fields.field.store import FieldStore
from rivus.core.market_data.fields.ingestion.field.writer import latest_observation_timestamp
from rivus.core.market_data.fields.ingestion.source_registry import (
    broadcast_instruments_by_field,
)
from rivus.core.trading.engine.field.readiness import (
    evaluate_field_readiness,
    evaluate_scoped_field_readiness,
    resolve_pit_exclusions,
)
from rivus.core.trading.engine.field.types import FieldHealth, FieldReadinessFinding

logger = logging.getLogger(__name__)


def _validate_non_empty_str(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    if not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty stripped string")
    return value


def _validate_instrument_tuple(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{label} must be a tuple of strings")
    return tuple(dict.fromkeys(_validate_non_empty_str(item, f"{label} entry") for item in value))


def _freeze_scope_pairs(
    raw: Mapping[str, tuple[str, ...]] | tuple[tuple[str, tuple[str, ...]], ...],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    entries: tuple[object, ...]
    if isinstance(raw, Mapping):
        entries = tuple(raw.items())
    elif isinstance(raw, tuple):
        entries = raw
    else:
        raise TypeError("instruments_by_field must be a mapping or tuple of (field, tuple) pairs")
    validated: dict[str, tuple[str, ...]] = {}
    for entry in entries:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError("instruments_by_field entries must be (field_name, instruments) pairs")
        raw_name, raw_instruments = entry
        name = _validate_non_empty_str(raw_name, "instruments_by_field key")
        if name in validated:
            raise ValueError(f"duplicate instruments_by_field key: {name!r}")
        validated[name] = _validate_instrument_tuple(
            raw_instruments, f"instruments_by_field[{name!r}]"
        )
    return tuple(sorted(validated.items()))


@dataclass(frozen=True)
class FieldHealthScope:
    """Instrument scope for :func:`check_field_health`.

    ``instruments`` is the fallback universe for non-broadcast declared fields not
    listed in ``instruments_by_field``. When ``instruments_by_field`` is ``None``,
    every non-broadcast declared field is evaluated against ``instruments`` verbatim.
    When provided, each non-broadcast declared field is evaluated strictly against
    ``instruments_by_field`` (falling back to ``instruments`` when omitted).
    """

    instruments: tuple[str, ...] = ()
    instruments_by_field: tuple[tuple[str, tuple[str, ...]], ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "instruments", _validate_instrument_tuple(self.instruments, "instruments")
        )
        if self.instruments_by_field is not None:
            object.__setattr__(
                self,
                "instruments_by_field",
                _freeze_scope_pairs(self.instruments_by_field),
            )

    @classmethod
    def from_mapping(
        cls,
        instruments: tuple[str, ...],
        instruments_by_field: Mapping[str, tuple[str, ...]] | None = None,
    ) -> FieldHealthScope:
        if instruments_by_field is None:
            return cls(instruments=instruments, instruments_by_field=None)
        if not isinstance(instruments_by_field, Mapping):
            raise TypeError("instruments_by_field must be a mapping")
        return cls(
            instruments=instruments,
            instruments_by_field=_freeze_scope_pairs(instruments_by_field),
        )


@dataclass(frozen=True)
class _ResolvedHealthScopes:
    scoped: dict[str, tuple[str, ...]]
    covered_pairs: set[tuple[str, str]]
    unscoped_fields: tuple[str, ...]
    unknown_fields: tuple[str, ...]


def _resolve_health_scopes(
    store: FieldStore,
    declared: Mapping[str, FieldDefinition],
    instruments: tuple[str, ...],
    broadcast: Mapping[str, tuple[str, ...]],
    scoped_pairs: tuple[tuple[str, tuple[str, ...]], ...] | None,
) -> _ResolvedHealthScopes:
    """Build per-field instrument scopes, covered pairs, and scope anomalies."""
    scope_map = None if scoped_pairs is None else dict(scoped_pairs)
    unknown_fields = (
        ()
        if scope_map is None
        else tuple(sorted(name for name in scope_map if name not in declared))
    )
    scoped: dict[str, tuple[str, ...]] = {}
    covered_pairs: set[tuple[str, str]] = set()
    unscoped_fields: list[str] = []
    for name in sorted(declared):
        if name in broadcast:
            present = tuple(i for i in broadcast[name] if store.series_exists(name, i))
            checked = present if present else broadcast[name]
            scoped[name] = checked
            covered_pairs.update((name, i) for i in checked)
            continue
        if scope_map is None:
            if instruments:
                covered_pairs.update((name, i) for i in instruments)
            else:
                scoped[name] = ()
            continue
        field_instruments = scope_map.get(name, instruments)
        scoped[name] = field_instruments
        if field_instruments:
            covered_pairs.update((name, i) for i in field_instruments)
        else:
            unscoped_fields.append(name)
    return _ResolvedHealthScopes(
        scoped=scoped,
        covered_pairs=covered_pairs,
        unscoped_fields=tuple(unscoped_fields),
        unknown_fields=unknown_fields,
    )


def _combine_health(
    health: FieldHealth | None,
    unscoped_fields: tuple[str, ...],
    unknown_fields: tuple[str, ...],
) -> FieldHealth | None:
    parts: list[str] = []
    if health is not None:
        parts.append(health.summary)
    if unscoped_fields:
        parts.append(f"empty field health scope for: {', '.join(unscoped_fields)}")
    if unknown_fields:
        parts.append(f"unknown field health scope key(s): {', '.join(unknown_fields)}")
    if not parts:
        return None
    return FieldHealth("; ".join(parts))


def check_field_health(
    store: FieldStore,
    declared: Mapping[str, FieldDefinition],
    instruments: tuple[str, ...] | FieldHealthScope,
    today_utc: date,
    pit_exclusions: Mapping[tuple[str, str], FieldPitExclusion] | None = None,
) -> FieldHealth | None:
    """``None`` when every declared (field, instrument) cell is fresh, else the health.

    Files only (the engine child has no catalog and no credentials): every cell
    counts as covered, so an absent parquet reads MISSING. Broadcast ``SOURCE_OWNED``
    fields (e.g. ``macro_*``) are checked on their broadcast series keys rather than
    trading-universe instruments. Pass a :class:`FieldHealthScope` for ``instruments``
    to scope each non-broadcast declared field strictly against its own instrument
    tuple (falling back to ``scope.instruments`` when omitted); empty resolved scopes
    and unknown scope keys alert loudly rather than reporting healthy. Passing a plain
    ``tuple[str, ...]`` preserves full-Cartesian single-market checks verbatim.
    When ``pit_exclusions`` are supplied (resolved from the catalog by a trusted caller
    or parent), stale cells backed by a verified recent PIT exclusion are promoted to
    FRESH via :func:`resolve_pit_exclusions`; missing cells, read failures, and
    unverified or expired exclusions still report. It reads through the engine's own
    ``store``, so it sees exactly the file the next decision read sees (reads are
    uncached). A failed read is the finding, not a crash: the engine keeps running and
    the failure is published instead (non-deterministic filesystem / parquet I/O).
    """
    if isinstance(instruments, FieldHealthScope):
        fallback_instruments = instruments.instruments
        scoped_pairs = instruments.instruments_by_field
    else:
        fallback_instruments = _validate_instrument_tuple(instruments, "instruments")
        scoped_pairs = None
    if not declared:
        return None
    broadcast = broadcast_instruments_by_field(declared)
    if scoped_pairs is None and not broadcast and not fallback_instruments:
        return None
    resolved = _resolve_health_scopes(
        store, declared, fallback_instruments, broadcast, scoped_pairs
    )
    if not resolved.covered_pairs and not resolved.unscoped_fields and not resolved.unknown_fields:
        return None
    covered = frozenset(resolved.covered_pairs)

    def _latest_of(field_name: str, instrument_id: str) -> datetime | None:
        return latest_observation_timestamp(store, instrument_id, field_name)

    def _eval_findings() -> tuple[FieldReadinessFinding, ...]:
        if resolved.scoped:
            scoped = {
                name: (resolved.scoped[name] if name in resolved.scoped else fallback_instruments)
                for name in declared
            }
            return evaluate_scoped_field_readiness(declared, covered, scoped, _latest_of, today_utc)
        return evaluate_field_readiness(
            declared, covered, fallback_instruments, _latest_of, today_utc
        )

    health: FieldHealth | None = None
    eval_failed = False
    if resolved.covered_pairs:
        evaluated = attempt("field_health_check.evaluate", _eval_findings)
        if evaluated.failure is not None:
            eval_failed = True
            health = FieldHealth(f"field health check failed: {evaluated.failure.error_type}")
        else:
            findings = evaluated.unwrap()
            if pit_exclusions:
                findings = resolve_pit_exclusions(findings, pit_exclusions, today_utc)
            health = FieldHealth.from_findings(findings)
    health = _combine_health(health, resolved.unscoped_fields, resolved.unknown_fields)
    if health is not None and (
        not eval_failed or resolved.unscoped_fields or resolved.unknown_fields
    ):
        logger.error("engine_declared_fields_not_fresh", extra={"field_health": health.summary})
    return health
