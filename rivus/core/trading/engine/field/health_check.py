"""Verify a running engine's declared external fields against the files it reads."""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Mapping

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


def _resolve_health_scopes(
    store: FieldStore,
    declared: Mapping[str, FieldDefinition],
    instruments: tuple[str, ...],
    broadcast: Mapping[str, tuple[str, ...]],
    instruments_by_field: Mapping[str, tuple[str, ...]] | None,
) -> tuple[dict[str, tuple[str, ...]], set[tuple[str, str]], tuple[str, ...]]:
    """Build per-field instrument scopes, covered pairs, and any empty-scoped fields."""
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
        if instruments_by_field is None:
            if instruments:
                covered_pairs.update((name, i) for i in instruments)
            else:
                scoped[name] = ()
            continue
        field_instruments = tuple(dict.fromkeys(instruments_by_field.get(name, instruments)))
        scoped[name] = field_instruments
        if field_instruments:
            covered_pairs.update((name, i) for i in field_instruments)
        else:
            unscoped_fields.append(name)
    return scoped, covered_pairs, tuple(unscoped_fields)


def _combine_health(
    health: FieldHealth | None,
    unscoped_fields: tuple[str, ...],
) -> FieldHealth | None:
    if not unscoped_fields:
        return health
    unscoped_msg = f"empty field health scope for: {', '.join(unscoped_fields)}"
    if health is None:
        return FieldHealth(unscoped_msg)
    return FieldHealth(f"{health.summary}; {unscoped_msg}")


def check_field_health(  # noqa: PLR0913
    store: FieldStore,
    declared: Mapping[str, FieldDefinition],
    instruments: tuple[str, ...],
    today_utc: date,
    pit_exclusions: Mapping[tuple[str, str], FieldPitExclusion] | None = None,
    instruments_by_field: Mapping[str, tuple[str, ...]] | None = None,
) -> FieldHealth | None:
    """``None`` when every declared (field, instrument) cell is fresh, else the health.

    Files only (the engine child has no catalog and no credentials): every cell
    counts as covered, so an absent parquet reads MISSING. Broadcast ``SOURCE_OWNED``
    fields (e.g. ``macro_*``) are checked on their broadcast series keys rather than
    trading-universe instruments. When ``instruments_by_field`` is provided, each
    non-broadcast declared field is evaluated strictly against
    ``instruments_by_field.get(name, instruments)``; an empty resolved scope alerts
    loudly rather than reporting healthy. When ``instruments_by_field`` is ``None``,
    every non-broadcast declared field is evaluated against ``instruments`` verbatim.
    When ``pit_exclusions`` are supplied (resolved from the catalog by a trusted caller
    or parent), stale cells backed by a verified recent PIT exclusion are promoted to
    FRESH via :func:`resolve_pit_exclusions`; missing cells, read failures, and
    unverified or expired exclusions still report. It reads through the engine's own
    ``store``, so it sees exactly the file the next decision read sees (reads are
    uncached). A failed read is the finding, not a crash: the engine keeps running and
    the failure is published instead (non-deterministic filesystem / parquet I/O).
    """
    if not declared:
        return None
    broadcast = broadcast_instruments_by_field(declared)
    if instruments_by_field is None and not broadcast and not instruments:
        return None
    resolved_scopes, covered_pairs, unscoped_fields = _resolve_health_scopes(
        store, declared, instruments, broadcast, instruments_by_field
    )
    if not covered_pairs and not unscoped_fields:
        return None
    covered = frozenset(covered_pairs)

    def _latest_of(field_name: str, instrument_id: str) -> datetime | None:
        return latest_observation_timestamp(store, instrument_id, field_name)

    def _eval_findings() -> tuple[FieldReadinessFinding, ...]:
        if resolved_scopes:
            scoped = {
                name: (resolved_scopes[name] if name in resolved_scopes else instruments)
                for name in declared
            }
            return evaluate_scoped_field_readiness(declared, covered, scoped, _latest_of, today_utc)
        return evaluate_field_readiness(declared, covered, instruments, _latest_of, today_utc)

    health: FieldHealth | None = None
    if covered_pairs:
        evaluated = attempt("field_health_check.evaluate", _eval_findings)
        if evaluated.failure is not None:
            return FieldHealth(f"field health check failed: {evaluated.failure.error_type}")
        findings = evaluated.unwrap()
        if pit_exclusions:
            findings = resolve_pit_exclusions(findings, pit_exclusions, today_utc)
        health = FieldHealth.from_findings(findings)
    health = _combine_health(health, unscoped_fields)
    if health is not None:
        logger.error("engine_declared_fields_not_fresh", extra={"field_health": health.summary})
    return health
