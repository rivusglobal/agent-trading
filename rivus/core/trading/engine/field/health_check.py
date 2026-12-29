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


def check_field_health(
    store: FieldStore,
    declared: Mapping[str, FieldDefinition],
    instruments: tuple[str, ...],
    today_utc: date,
    pit_exclusions: Mapping[tuple[str, str], FieldPitExclusion] | None = None,
) -> FieldHealth | None:
    """``None`` when every declared (field, instrument) cell is fresh, else the health.

    Files only (the engine child has no catalog and no credentials): every cell
    counts as covered, so an absent parquet reads MISSING. Broadcast ``SOURCE_OWNED``
    fields (e.g. ``macro_*``) are checked on their broadcast series keys rather than
    trading-universe instruments. When ``pit_exclusions`` are supplied (resolved from
    the catalog by a trusted caller or parent), stale cells backed by a verified recent
    PIT exclusion are promoted to FRESH via :func:`resolve_pit_exclusions`; missing
    cells, read failures, and unverified or expired exclusions still report. It reads
    through the engine's own ``store``, so it sees exactly the file the next decision
    read sees (reads are uncached). A failed read is the finding, not a crash: the
    engine keeps running and the failure is published instead (non-deterministic
    filesystem / parquet I/O).
    """
    if not declared:
        return None
    broadcast = broadcast_instruments_by_field(declared)
    if not broadcast and not instruments:
        return None
    instruments_by_field: dict[str, tuple[str, ...]] = {}
    covered_pairs: set[tuple[str, str]] = set()
    for name in declared:
        if name in broadcast:
            present = tuple(i for i in broadcast[name] if store.series_exists(name, i))
            checked = present if present else broadcast[name]
            instruments_by_field[name] = checked
            covered_pairs.update((name, i) for i in checked)
        elif instruments:
            covered_pairs.update((name, i) for i in instruments)
        else:
            instruments_by_field[name] = ()
    if not covered_pairs:
        return None
    covered = frozenset(covered_pairs)

    def _latest_of(field_name: str, instrument_id: str) -> datetime | None:
        return latest_observation_timestamp(store, instrument_id, field_name)

    def _eval_findings() -> tuple[FieldReadinessFinding, ...]:
        if instruments_by_field:
            scoped = {
                name: (instruments_by_field[name] if name in instruments_by_field else instruments)
                for name in declared
            }
            return evaluate_scoped_field_readiness(declared, covered, scoped, _latest_of, today_utc)
        return evaluate_field_readiness(declared, covered, instruments, _latest_of, today_utc)

    evaluated = attempt("field_health_check.evaluate", _eval_findings)
    if evaluated.failure is not None:
        return FieldHealth(f"field health check failed: {evaluated.failure.error_type}")
    findings = evaluated.unwrap()
    if pit_exclusions:
        findings = resolve_pit_exclusions(findings, pit_exclusions, today_utc)
    health = FieldHealth.from_findings(findings)
    if health is not None:
        logger.error("engine_declared_fields_not_fresh", extra={"field_health": health.summary})
    return health
