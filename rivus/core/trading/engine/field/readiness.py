"""Pure readiness evaluation of declared external fields at engine start and runtime."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Callable, Collection, Iterable, Mapping

from rivus.core.market_data.catalog.canonical import canonical_field_instrument_id
from rivus.core.market_data.catalog.field_client_availability import (
    FieldClientAvailability,
    FieldPitExclusion,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.fields.field.freshness_policy import freshness_policy_for
from rivus.core.market_data.fields.field.load_plan import (
    FieldAvailabilityCatalog,
    list_read_availabilities_for_fields,
    select_best_availabilities_for_field,
)
from rivus.core.market_data.fields.ingestion.constant import public_field_name
from rivus.core.market_data.fields.ingestion.source_manifest import IngestionSource
from rivus.core.market_data.fields.ingestion.source_registry import ingestion_sources
from rivus.core.trading.engine.field.types import FieldReadinessFinding, FieldReadinessStatus


def _has_valid_pit_exclusion(
    exclusion: FieldPitExclusion | None,
    latest_obs: datetime,
    max_age_days: int | None,
    today_utc: date,
) -> bool:
    """Whether ``exclusion`` proves a clean recent filing parse deliberately withheld this cell."""
    if exclusion is None or max_age_days is None:
        return False
    checked_at = exclusion.latest_filing_checked_at
    if checked_at.tzinfo is None:
        return False
    filing_date = exclusion.latest_filing_date
    checked_date = checked_at.astimezone(timezone.utc).date()
    if filing_date > today_utc or checked_date > today_utc:
        return False
    if checked_date < filing_date or filing_date < latest_obs.date():
        return False
    return (today_utc - filing_date).days <= max_age_days and (
        today_utc - checked_date
    ).days <= max_age_days


def _has_verified_fetch_field_id(
    row: FieldClientAvailability,
    sources: Mapping[str, IngestionSource],
) -> bool:
    """Whether ``row`` belongs to a registered source with a current ``fetch_field_id``."""
    source = sources.get(row.client)
    if source is None:
        return False
    if not source.current_fetch_field_ids:
        return True
    current = dict(source.current_fetch_field_ids).get(public_field_name(row.field_name))
    return current is not None and row.fetch_field_id == current


def verified_pit_exclusions_from_catalog(
    catalog: FieldAvailabilityCatalog,
    field_names: Iterable[str],
    instrument_ids: Iterable[str],
    *,
    broadcast_instruments_by_field: Mapping[str, Collection[str]] | None = None,
    sources: Mapping[str, IngestionSource] | None = None,
) -> dict[tuple[str, str], FieldPitExclusion]:
    """Resolve active-series catalog PIT exclusions with verified ``fetch_field_id``.

    Queries the active read series via :func:`list_read_availabilities_for_fields`, picks the
    best non-``UNAVAILABLE`` row per ``(field, instrument)`` by ``preference_rank`` (matching
    :func:`resolve_field_load_plan`), and retains ``pit_exclusion`` only when the selected row's
    client is registered and its ``fetch_field_id`` matches the source's current methodology.
    """
    effective = sorted(dict.fromkeys(field_names))
    if not effective:
        return {}
    universe = {canonical_field_instrument_id(i) for i in instrument_ids}
    broadcast_universes: dict[str, set[str]] = {}
    if broadcast_instruments_by_field:
        for name, scoped_ids in broadcast_instruments_by_field.items():
            if name in effective:
                canonical_scoped = {canonical_field_instrument_id(i) for i in scoped_ids}
                if canonical_scoped:
                    broadcast_universes[name] = canonical_scoped
    query_instruments = set(universe)
    for scoped_universe in broadcast_universes.values():
        query_instruments.update(scoped_universe)
    if not query_instruments:
        return {}

    resolved_sources = ingestion_sources() if sources is None else sources
    rows_by_field = list_read_availabilities_for_fields(catalog, effective, query_instruments)
    exclusions: dict[tuple[str, str], FieldPitExclusion] = {}
    for field_name in effective:
        field_universe = (
            broadcast_universes[field_name] if field_name in broadcast_universes else universe
        )
        if not field_universe:
            continue
        best_by_instrument = select_best_availabilities_for_field(
            rows_by_field[field_name], field_universe
        )
        for instrument_id, row in best_by_instrument.items():
            if row.pit_exclusion is None:
                continue
            if not _has_verified_fetch_field_id(row, resolved_sources):
                continue
            exclusions[(field_name, instrument_id)] = row.pit_exclusion
    return exclusions


def resolve_pit_exclusions(
    findings: tuple[FieldReadinessFinding, ...],
    exclusions: Mapping[tuple[str, str], FieldPitExclusion],
    today_utc: date,
) -> tuple[FieldReadinessFinding, ...]:
    """Promote ``STALE`` findings backed by a verified recent PIT exclusion to ``FRESH``."""
    resolved: list[FieldReadinessFinding] = []
    for finding in findings:
        if finding.status is not FieldReadinessStatus.STALE or finding.latest_obs is None:
            resolved.append(finding)
            continue
        exclusion = exclusions.get((finding.field_name, finding.instrument_id))
        if exclusion is None and ":" in finding.instrument_id:
            canonical = canonical_field_instrument_id(finding.instrument_id)
            if canonical != finding.instrument_id:
                exclusion = exclusions.get((finding.field_name, canonical))
        if _has_valid_pit_exclusion(exclusion, finding.latest_obs, finding.max_age_days, today_utc):
            resolved.append(
                FieldReadinessFinding(
                    finding.field_name,
                    finding.instrument_id,
                    FieldReadinessStatus.FRESH,
                    finding.latest_obs,
                    finding.age_days,
                    finding.max_age_days,
                    pit_exclusion=exclusion,
                )
            )
            continue
        resolved.append(finding)
    return tuple(resolved)


def evaluate_scoped_field_readiness(
    definitions: Mapping[str, FieldDefinition],
    covered: frozenset[tuple[str, str]],
    instruments_by_field: Mapping[str, Iterable[str]],
    latest_obs_of: Callable[[str, str], datetime | None],
    today_utc: date,
) -> tuple[FieldReadinessFinding, ...]:
    """Return one finding per ``(field, instrument)`` using per-field instrument scopes."""
    findings: list[FieldReadinessFinding] = []
    for name in sorted(definitions):
        max_age_days = freshness_policy_for(definitions[name]).max_age_days
        scoped_instruments = instruments_by_field[name] if name in instruments_by_field else ()
        for instrument_id in scoped_instruments:
            latest = (
                latest_obs_of(name, instrument_id) if (name, instrument_id) in covered else None
            )
            if latest is None:
                findings.append(
                    FieldReadinessFinding(
                        name, instrument_id, FieldReadinessStatus.MISSING, None, None, max_age_days
                    )
                )
                continue
            age_days = (today_utc - latest.date()).days
            stale = max_age_days is not None and age_days > max_age_days
            status = FieldReadinessStatus.STALE if stale else FieldReadinessStatus.FRESH
            findings.append(
                FieldReadinessFinding(name, instrument_id, status, latest, age_days, max_age_days)
            )
    return tuple(findings)


def evaluate_field_readiness(
    definitions: Mapping[str, FieldDefinition],
    covered: frozenset[tuple[str, str]],
    instruments: Iterable[str],
    latest_obs_of: Callable[[str, str], datetime | None],
    today_utc: date,
) -> tuple[FieldReadinessFinding, ...]:
    """Return one finding per (field, instrument), fresh ones included.

    ``covered`` is the set of (field, instrument) cells the catalog selected; a
    cell outside it, or whose parquet holds no observation, is MISSING.
    ``latest_obs_of(field, instrument)`` reads the same file the engine will read.
    Age is whole UTC days from the last observation stamp to ``today_utc``;
    stale iff age is strictly greater than the bound (exactly the bound is fresh).
    """
    shared = tuple(instruments)
    return evaluate_scoped_field_readiness(
        definitions,
        covered,
        {name: shared for name in definitions},
        latest_obs_of,
        today_utc,
    )
