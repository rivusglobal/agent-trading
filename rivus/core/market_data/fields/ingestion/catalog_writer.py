"""Idempotent field-catalog writes shared by ingestion jobs.

Registering a :class:`~rivus.core.market_data.catalog.field_definition.FieldDefinition` and
writing a :class:`~rivus.core.market_data.catalog.field_client_availability.FieldClientAvailability`
row are both last-write-wins ``put`` operations on the
:class:`~rivus.core.market_data.catalog.field_store.FieldCatalogStore`; the days a series holds
go to the coverage ledger, which merges. Both are idempotent by construction, and this module is
the one call site for them.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime

from rivus.core.market_data.catalog.canonical import canonical_field_instrument_id
from rivus.core.market_data.catalog.field_client_availability import (
    FieldClientAvailability,
    FieldPitExclusion,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.coverage_ledger import field_check_key, field_series_key
from rivus.core.market_data.coverage_ledger_hook import require_coverage_ledger
from rivus.core.market_data.data_coverage_sync import (
    FieldCoverageWrite,
    _dual_write_caught_errors,
    active_batch_cadence_cache,
    batch_data_coverage_writes,
    data_coverage_pg_write_enabled,
    dual_write_field_availability,
)
from rivus.core.market_data.fields.constant import OPEN_INTEREST_USD
from rivus.core.market_data.fields.field.row_coverage import (
    read_row_coverage,
    record_field_days,
)
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import write_field_series
from rivus.core.market_data.fields.ingestion.source_registry import get_source
from rivus.core.market_data.fields.types import AlignmentPolicy

logger = logging.getLogger(__name__)


class ConflictingFieldDefinitionError(RuntimeError):
    """A field is already registered with an incompatible cadence/alignment.

    Two ingestion jobs may register the SAME field name (e.g. the Tiingo and
    Polygon fundamentals jobs both own ``roe``). That is fine as long as the
    field's *semantics* — its cadence and grid-alignment policy — agree; the
    human ``description`` is allowed to differ (each job documents its own
    source). A disagreement on cadence or alignment policy means the two jobs
    disagree on what the field IS, which must fail loudly rather than let a
    last-write-wins put silently flip a live field's read semantics.
    """

    def __init__(self, existing: FieldDefinition, incoming: FieldDefinition) -> None:
        self.existing = existing
        self.incoming = incoming
        super().__init__(
            f"Field {incoming.name!r} is already registered with cadence="
            f"{existing.cadence.value}/alignment={existing.alignment_policy.value}; "
            f"refusing to re-register it with cadence={incoming.cadence.value}/"
            f"alignment={incoming.alignment_policy.value}. Reconcile the two jobs' "
            "definitions before re-running."
        )


# The one stored alignment a definition may replace, by field name: (stored, new). Open interest
# was LAST_IN_GRID, which read NaN on every finer slot of its daily history (I77). Restoring the
# old alignment is a conflict again, by design.
_ALIGNMENT_REPLACEMENTS = {OPEN_INTEREST_USD: (AlignmentPolicy.LAST_IN_GRID, AlignmentPolicy.FFILL)}


def _conflicts(existing: FieldDefinition, definition: FieldDefinition) -> bool:
    if existing.cadence is not definition.cadence:
        return True
    if existing.alignment_policy is definition.alignment_policy:
        return False
    replacement = _ALIGNMENT_REPLACEMENTS.get(definition.name)
    return replacement != (existing.alignment_policy, definition.alignment_policy)


def register_definitions(catalog: FieldCatalogStore, definitions: list[FieldDefinition]) -> None:
    """Register every definition, tolerating identical existing ones, loud on conflict.

    For each incoming definition: if the catalog already holds one for that name
    with a DIFFERENT cadence or alignment policy, raise
    :class:`ConflictingFieldDefinitionError` (the two owners disagree on the
    field's semantics), except the replacement listed in ``_ALIGNMENT_REPLACEMENTS``.
    Otherwise write it (idempotent overwrite) — a matching
    or absent existing definition is fine, and re-registering with a refreshed
    ``description`` is intentional.
    """
    for definition in definitions:
        existing = catalog.get_definition(definition.name)
        if existing is not None and _conflicts(existing, definition):
            raise ConflictingFieldDefinitionError(existing, definition)
        catalog.put_definition(definition)
    logger.info(
        "field_ingestion_definitions_registered",
        extra={"field_names": [d.name for d in definitions]},
    )


@dataclass(frozen=True)
class AvailabilityWrite:
    """One series write to catalog: its identity, its status and the days its file holds."""

    field_name: str
    instrument_id: str
    client: str
    earliest_obs: date | None
    latest_obs: date | None
    status: AvailabilityStatus
    fetch_field_id: str
    preference_rank: int = 1
    pit_exclusion: FieldPitExclusion | None = None


def _resolve_field_cadence_guarded(catalog: FieldCatalogStore, field_name: str) -> str:
    cache = active_batch_cadence_cache()
    if cache is not None and field_name in cache:
        return cache[field_name]
    try:
        definition = catalog.get_definition(field_name)
    except _dual_write_caught_errors() as exc:
        logger.debug(
            "field_coverage_dual_write_definition_unavailable",
            extra={
                "field_name": field_name,
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        )
        return ""
    cadence = definition.cadence.value if definition is not None else ""
    if cache is not None:
        cache[field_name] = cadence
    return cadence


def write_availability(catalog: FieldCatalogStore, write: AvailabilityWrite) -> None:
    """Write one availability row and record the days its series holds in the coverage ledger.

    ``earliest_obs`` / ``latest_obs`` are the bounds of what the series file holds after the
    write, derived from the written observation timestamps, not the vendor's advertised
    coverage; both are ``None`` for a series with no observation, which records nothing. Call it
    after the series bytes landed. The series key is pinned to the writing source's ingestion
    family, because clients of one family share series files.

    ``instrument_id`` is canonicalized at this boundary via
    :func:`canonical_field_instrument_id`, so both legacy source-embedded ids
    (``<venue>_perp:BTC-USDT-SWAP``) and generic bar ids (``us_equity:ABBV``)
    record availability under the same bare canonical symbol (``BTC``, ``ABBV``)
    every other source uses — the ids ``compute_field_coverage`` intersects on.
    """
    instrument_id = canonical_field_instrument_id(write.instrument_id)
    catalog.put_availability(
        FieldClientAvailability(
            field_name=write.field_name,
            instrument_id=instrument_id,
            client=write.client,
            status=write.status,
            preference_rank=write.preference_rank,
            fetch_field_id=write.fetch_field_id,
            pit_exclusion=write.pit_exclusion,
        )
    )
    source_family: str | None = None
    if write.latest_obs is not None and catalog.records_series_days:
        if write.earliest_obs is None:
            raise ValueError(f"{write.field_name} has a latest observation and no earliest one")
        source_family = get_source(write.client).family.value
        record_field_days(
            field_series_key(write.field_name, instrument_id),
            source_family,
            write.earliest_obs,
            write.latest_obs,
        )
    if catalog.records_series_days and data_coverage_pg_write_enabled():
        if source_family is None:
            try:
                source_family = get_source(write.client).family.value
            except (KeyError, RuntimeError):
                logger.debug(
                    "field_coverage_dual_write_source_unregistered",
                    extra={"client": write.client, "field_name": write.field_name},
                )
                source_family = write.client
        freq = _resolve_field_cadence_guarded(catalog, write.field_name)
        pit_exc = write.pit_exclusion
        has_obs = write.earliest_obs is not None and write.latest_obs is not None
        dual_write_field_availability(
            FieldCoverageWrite(
                venue=source_family,
                instrument_id=instrument_id,
                freq=freq,
                field_name=write.field_name,
                earliest_obs=write.earliest_obs,
                latest_obs=write.latest_obs,
                live_capable=(
                    write.status is AvailabilityStatus.CACHED and has_obs and pit_exc is None
                ),
                pit_safe=(pit_exc is None),
                quarantine_reason=(None if pit_exc is None else pit_exc.latest_filing_reason.value),
                quarantine_detail=(
                    None
                    if pit_exc is None
                    else {
                        "client": write.client,
                        "latest_filing_date": pit_exc.latest_filing_date.isoformat(),
                        "latest_filing_checked_at": pit_exc.latest_filing_checked_at.isoformat(),
                    }
                ),
            )
        )
    logger.info(
        "field_ingestion_availability_written",
        extra={
            "field_name": write.field_name,
            "instrument_id": instrument_id,
            "client": write.client,
            "earliest_obs": write.earliest_obs.isoformat() if write.earliest_obs else None,
            "latest_obs": write.latest_obs.isoformat() if write.latest_obs else None,
        },
    )


@dataclass(frozen=True)
class FieldSeriesStampPolicy:
    """Catalog-stamping policy for :func:`stamp_field_availability` and
    :func:`write_and_stamp_field_series`.
    """

    client: str
    mark_empty_unavailable: bool = False
    skip_empty: bool = False
    fetch_field_id: str | None = None
    preference_rank: int = 1
    pit_exclusion: FieldPitExclusion | None = None


@dataclass(frozen=True)
class FieldSeriesStampResult:
    """Outcome of writing one or more field series and stamping catalog availability."""

    observations_written: int
    has_any_series: bool


def stamp_field_availability(
    catalog: FieldCatalogStore,
    *,
    field_name: str,
    instrument_id: str,
    bounds: tuple[datetime | None, datetime | None],
    policy: FieldSeriesStampPolicy,
) -> None:
    """Stamp one availability row from ``write_field_series`` ``(earliest_ts, latest_ts)`` bounds.

    When ``policy.mark_empty_unavailable`` is ``True``, a missing/empty stored series
    (``earliest_ts is None or latest_ts is None``) writes ``AvailabilityStatus.UNAVAILABLE``;
    when ``False``, it writes ``AvailabilityStatus.CACHED``. ``policy.fetch_field_id`` defaults
    to ``f"{policy.client}:{field_name}"``.
    """
    earliest_ts, latest_ts = bounds
    is_empty = earliest_ts is None or latest_ts is None
    status = (
        AvailabilityStatus.UNAVAILABLE
        if (policy.mark_empty_unavailable and is_empty)
        else AvailabilityStatus.CACHED
    )
    fetch_field_id = (
        f"{policy.client}:{field_name}" if policy.fetch_field_id is None else policy.fetch_field_id
    )
    write_availability(
        catalog,
        AvailabilityWrite(
            field_name=field_name,
            instrument_id=instrument_id,
            client=policy.client,
            earliest_obs=earliest_ts.date() if earliest_ts else None,
            latest_obs=latest_ts.date() if latest_ts else None,
            status=status,
            fetch_field_id=fetch_field_id,
            preference_rank=policy.preference_rank,
            pit_exclusion=policy.pit_exclusion,
        ),
    )


def write_and_stamp_field_series(
    scope: FieldJobScope,
    *,
    instrument_id: str,
    field_names: Sequence[str],
    observations_by_field: Mapping[str, Sequence[FieldObservation]],
    policy: FieldSeriesStampPolicy,
) -> FieldSeriesStampResult:
    """Write every field series in ``field_names`` and stamp its catalog availability row.

    - ``policy.skip_empty=True`` omits fields with an empty observation list without writing or
      stamping.
    - ``policy.mark_empty_unavailable=True`` stamps ``AvailabilityStatus.UNAVAILABLE`` when the
      stored series is empty after writing; otherwise stamps ``AvailabilityStatus.CACHED``.
    - ``policy.fetch_field_id`` overrides the default ``f"{policy.client}:{field_name}"`` when a
      source uses one shared fetch identifier across its fields.
    """
    written = 0
    has_any_series = False
    with batch_data_coverage_writes(source="catalog_writer.write_and_stamp_field_series"):
        for field_name in field_names:
            observations = list(observations_by_field[field_name])
            if not observations and policy.skip_empty:
                continue
            earliest_ts, latest_ts = write_field_series(
                scope.store,
                instrument_id,
                field_name,
                observations,
                mode=scope.write_mode,
            )
            if observations:
                written += len(observations)
            if earliest_ts is not None and latest_ts is not None:
                has_any_series = True
            stamp_field_availability(
                scope.catalog,
                field_name=field_name,
                instrument_id=instrument_id,
                bounds=(earliest_ts, latest_ts),
                policy=policy,
            )
    return FieldSeriesStampResult(
        observations_written=written,
        has_any_series=has_any_series,
    )


def orphan_field_days(series_key: str) -> None:
    """Open a new epoch, so the days recorded so far are never read again."""
    ledger = require_coverage_ledger()
    pin = ledger.series(series_key)
    if pin is not None:
        ledger.bump_epoch(series_key, pin.vendor, pin.convention)


def record_checked_through(
    catalog: FieldCatalogStore,
    *,
    field_names: Sequence[str],
    client: str,
    instrument_id: str,
    through: date,
) -> bool:
    """Record that ``client`` completed a check of ``instrument_id`` through ``through``.

    Prewarm and reach verification judge freshness per field via
    ``series_reach = max(latest_obs, checked_at)``, so every field in ``field_names`` that
    already holds a real observation (``latest_obs is not None``) gets its check day stamped.
    A completed check that found nothing new still advances the day, and the ledger never
    lowers it. Rows with no observation (including ``UNAVAILABLE`` rows) are never marked:
    the ``UNAVAILABLE`` terminator owns those, and the Tiingo canary counts observation-less
    instruments by their mark. Returns whether at least one row was marked.
    """
    if not catalog.records_series_days:
        return False
    instrument_id = canonical_field_instrument_id(instrument_id)
    rows: list[FieldClientAvailability] = []
    for field_name in dict.fromkeys(field_names):
        row = catalog.get_availability(field_name, instrument_id, client)
        if row is not None:
            rows.append(row)
    if not rows:
        return False
    marked = False
    for covered in read_row_coverage(rows, use_read_storage_names=False):
        if covered.latest_obs is not None:
            record_field_days(
                field_check_key(client, covered.row.field_name, instrument_id),
                client,
                through,
                through,
            )
            marked = True
    return marked
