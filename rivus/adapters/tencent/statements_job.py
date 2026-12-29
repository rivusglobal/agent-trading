"""``ashare_statements`` ingestion: quarterly A-share statement fields stamped at announcement.

``BACKFILL_AND_DAILY`` with a quarterly ``RefreshPolicy`` (14-day safety sweep, matching other
quarterly fundamentals sources while respecting Sina Finance's free HTTP pacing):
``write_field_series`` appends only newer observations, and ETFs have no statements so they are
skipped (no series, no availability row).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Final

from rivus.adapters.tencent.statements import (
    ASHARE_STATEMENT_FIELDS,
    AShareStatementRecord,
    SinaStatementClient,
    StatementSource,
    announcement_timestamp,
)
from rivus.core.market_data.catalog.canonical import canonicalize_source_id_if_needed
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AssetClass, AvailabilityStatus
from rivus.core.market_data.catalog.seed_data import AShareSecurityType, load_a_share_seed
from rivus.core.market_data.clients.constant import A_SHARE_SUFFIXES
from rivus.core.market_data.clients.symbology import CanonicalSymbol
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.row_coverage import read_row_coverage
from rivus.core.market_data.fields.field.types import FieldCadence, FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    record_checked_through,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_ASHARE_STATEMENTS,
    REFRESH_SWEEP_QUARTERLY_DAYS,
)
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.filing_observations import dedup_by_filing_date
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    FieldSeriesWriteMode,
    latest_observation_timestamp,
    write_field_series,
)
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
    build_ingestion_outcome,
    windowed_job_scope,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy
from rivus.core.market_data.fields.types import AlignmentPolicy

logger = logging.getLogger(__name__)

SEED_LOOKBACK_DAYS: Final = 365 * 16
DAILY_MAX_WINDOW_DAYS: Final = 400
_FIELD_NAMES: Final[tuple[str, ...]] = tuple(spec.field_name for spec in ASHARE_STATEMENT_FIELDS)


def ashare_statement_field_definitions() -> list[FieldDefinition]:
    return [
        FieldDefinition(
            name=spec.field_name,
            cadence=FieldCadence.QUARTERLY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=spec.description,
        )
        for spec in ASHARE_STATEMENT_FIELDS
    ]


def _canonical_ashare_symbol(instrument_id: str) -> str:
    canonical = canonicalize_source_id_if_needed(instrument_id)
    if canonical.upper().endswith(A_SHARE_SUFFIXES):
        return CanonicalSymbol.from_ashare_symbol(canonical).base
    return canonical


def _observations(
    field_name: str, records: list[AShareStatementRecord], instrument_id: str
) -> list[FieldObservation]:
    carrying = sorted(
        (r for r in records if any(name == field_name for name, _ in r.values)),
        key=lambda r: r.report_date,
    )
    announced = dedup_by_filing_date(
        instrument_id, carrying, logger=logger, event="ashare_statements_same_day_announcement"
    )
    monotonic: list[AShareStatementRecord] = []
    max_report_date: date | None = None
    for record in announced:
        if max_report_date is not None and record.report_date < max_report_date:
            logger.warning(
                "ashare_statements_stale_restatement_skipped",
                extra={
                    "instrument_id": instrument_id,
                    "field_name": field_name,
                    "report_date": record.report_date.isoformat(),
                    "filing_date": record.filing_date.isoformat(),
                    "latest_report_date": max_report_date.isoformat(),
                },
            )
            continue
        max_report_date = record.report_date
        monotonic.append(record)
    return [
        FieldObservation(
            timestamp=announcement_timestamp(record.filing_date),
            value=dict(record.values)[field_name],
        )
        for record in monotonic
    ]


def _checked_through_day(
    scope_start: date,
    scope_end: date,
    latest_fetched_day: date | None,
    *,
    now: datetime | None = None,
) -> date | None:
    if scope_end < scope_start:
        return None
    current = datetime.now(timezone.utc) if now is None else now
    today = current.date()
    completed_ceiling = (
        today if current >= announcement_timestamp(today) else today - timedelta(days=1)
    )
    bounded_end = min(scope_end, completed_ceiling)
    clamped_fetched = (
        min(latest_fetched_day, scope_end, today) if latest_fetched_day is not None else None
    )
    if bounded_end < scope_start:
        return clamped_fetched
    if clamped_fetched is None:
        return bounded_end
    return max(bounded_end, clamped_fetched)


def _prior_reach_by_field(catalog: FieldCatalogStore, canonical_id: str) -> dict[str, date]:
    if not catalog.records_series_days:
        return {}
    rows = []
    for field_name in _FIELD_NAMES:
        row = catalog.get_availability(field_name, canonical_id, CLIENT_ASHARE_STATEMENTS)
        if row is not None:
            rows.append(row)
    if not rows:
        return {}
    out: dict[str, date] = {}
    for covered in read_row_coverage(rows):
        if covered.latest_obs is None:
            continue
        out[covered.row.field_name] = (
            max(covered.latest_obs, covered.checked_at)
            if covered.checked_at is not None
            else covered.latest_obs
        )
    return out


def run_ashare_statements_job(
    *, client: StatementSource, scope: FieldJobScope, dry_run: bool = False
) -> None:
    if not dry_run:
        register_definitions(scope.catalog, ashare_statement_field_definitions())
    seed = {entry.symbol: entry for entry in load_a_share_seed()}

    for instrument_id in scope.instruments:
        canonical_id = _canonical_ashare_symbol(instrument_id)
        entry = seed.get(canonical_id)
        if entry is None:
            raise SourceCannotServeInstrumentError(
                CLIENT_ASHARE_STATEMENTS,
                instrument_id,
                f"canonical symbol {canonical_id!r} is not in the A-share catalog seed",
            )
        if entry.security_type != AShareSecurityType.STOCK:
            continue
        by_statement = client.fetch(entry.fetch_symbol)
        if dry_run:
            continue
        can_stamp = scope.write_mode is not FieldSeriesWriteMode.PREPEND_OLDER
        prior_reach = _prior_reach_by_field(scope.catalog, canonical_id) if can_stamp else {}
        stamp_by_day: dict[date, list[str]] = defaultdict(list)
        for spec in ASHARE_STATEMENT_FIELDS:
            all_observations = _observations(
                spec.field_name, by_statement[spec.source], canonical_id
            )
            observations = [
                o for o in all_observations if scope.start <= o.timestamp.date() <= scope.end
            ]
            existing_reach = prior_reach.get(spec.field_name) if can_stamp else None
            if can_stamp and existing_reach is None:
                prior_ts = latest_observation_timestamp(scope.store, canonical_id, spec.field_name)
                if prior_ts is not None:
                    existing_reach = prior_ts.date()
            earliest_ts, latest_ts = write_field_series(
                scope.store, canonical_id, spec.field_name, observations, scope.write_mode
            )
            if latest_ts is None and all_observations:
                # Sina returned observations for this field outside [scope.start, scope.end];
                # do not poison the catalog with UNAVAILABLE on a narrow window.
                continue
            write_availability(
                scope.catalog,
                AvailabilityWrite(
                    field_name=spec.field_name,
                    instrument_id=canonical_id,
                    client=CLIENT_ASHARE_STATEMENTS,
                    earliest_obs=earliest_ts.date() if earliest_ts else None,
                    latest_obs=latest_ts.date() if latest_ts else None,
                    status=(
                        AvailabilityStatus.UNAVAILABLE
                        if latest_ts is None
                        else AvailabilityStatus.CACHED
                    ),
                    fetch_field_id=spec.item_field,
                ),
            )
            if (
                can_stamp
                and latest_ts is not None
                and (existing_reach is None or scope.start <= existing_reach + timedelta(days=1))
            ):
                latest_in_window = observations[-1].timestamp.date() if observations else None
                checked_day = _checked_through_day(scope.start, scope.end, latest_in_window)
                if checked_day is not None:
                    stamp_by_day[checked_day].append(spec.field_name)
        for through, field_names in stamp_by_day.items():
            record_checked_through(
                scope.catalog,
                field_names=field_names,
                client=CLIENT_ASHARE_STATEMENTS,
                instrument_id=canonical_id,
                through=through,
            )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    scope = windowed_job_scope("ashare statements", request, ctx, write_mode=ctx.write_mode)
    client = SinaStatementClient()
    try:
        run_ashare_statements_job(client=client, scope=scope, dry_run=ctx.dry_run)
    finally:
        if client is not None:
            client.close()
    if ctx.dry_run:
        return IngestionOutcome(
            client=CLIENT_ASHARE_STATEMENTS,
            field_names=_FIELD_NAMES,
            instruments_ingested=(),
            observations_written=0,
        )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_ASHARE_STATEMENTS,
        field_names=_FIELD_NAMES,
        instruments=tuple(_canonical_ashare_symbol(i) for i in request.instruments),
    )


SOURCE = IngestionSource(
    client=CLIENT_ASHARE_STATEMENTS,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.FUNDAMENTALS_VENDORS,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.A_SHARE}), listed_only=True),
    field_definitions=tuple(ashare_statement_field_definitions()),
    credentials=(),
    shared_client=None,
    seed_lookback_days=SEED_LOOKBACK_DAYS,
    daily_max_window_days=DAILY_MAX_WINDOW_DAYS,
    cli_name="ashare-statements",
    description=(
        "A-share quarterly statement fields stamped at announcement "
        "(daily-maintained and BACKFILL)."
    ),
    measured_after=None,
    refresh=RefreshPolicy(
        cadence=FieldCadence.QUARTERLY,
        safety_sweep_days=REFRESH_SWEEP_QUARTERLY_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)
