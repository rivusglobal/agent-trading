"""Tiingo statement-field ingestion job (QUARTERLY / FFILL), ``MANUAL_ONLY``.

Why manual: ``write_field_series`` appends only newer observations, so a DAILY run
before the first BACKFILL would lock out older history. Move to
``BACKFILL_AND_DAILY`` only after a completed BACKFILL, together with a DAILY
S&P 500 scope in ``rivus/entry/jobs/market_data/field_ingestion/logic.py``
(else DAILY seeds every listed US equity). No automatic marker enforces this order.
A code that never appears gets an ``UNAVAILABLE`` row with ``checked_at=None``.
"""

from __future__ import annotations

import logging

from rivus.adapters.tiingo.client import HttpTiingoClient, TiingoStatementsClient
from rivus.adapters.tiingo.statement_fields import TIINGO_STATEMENT_FIELDS
from rivus.adapters.tiingo.statements_source import tiingo_statement_field_definitions
from rivus.adapters.tiingo.types import TiingoStatementRecord
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import CLIENT_TIINGO_STATEMENTS
from rivus.core.market_data.fields.ingestion.field.filing_observations import (
    dedup_by_filing_date,
    end_of_filing_day_timestamp,
)
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    write_field_series,
)
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
    windowed_job_scope,
)

logger = logging.getLogger(__name__)


def _observations_for_field(
    field_name: str, records: list[TiingoStatementRecord]
) -> list[FieldObservation]:
    """One observation per record carrying ``field_name``; an absent code yields none."""
    return [
        FieldObservation(timestamp=end_of_filing_day_timestamp(record.filing_date), value=value)
        for record in records
        for name, value in record.statement_values
        if name == field_name
    ]


def run_tiingo_statements_job(
    *,
    client: TiingoStatementsClient,
    scope: FieldJobScope,
) -> None:
    """Run Tiingo statement-field ingestion over ``scope``."""
    register_definitions(scope.catalog, tiingo_statement_field_definitions())

    for instrument_id in scope.instruments:
        fetched = client.fetch_statements(instrument_id, scope.start, scope.end)
        records = dedup_by_filing_date(
            instrument_id,
            fetched,
            logger=logger,
            event="tiingo_duplicate_filing_date_superseded",
        )
        logger.info(
            "tiingo_statements_job_fetched",
            extra={
                "instrument_id": instrument_id,
                "records": len(records),
                "deduped": len(fetched) - len(records),
                "start": scope.start.isoformat(),
                "end": scope.end.isoformat(),
            },
        )
        for spec in TIINGO_STATEMENT_FIELDS:
            observations = _observations_for_field(spec.field_name, records)
            earliest_ts, latest_ts = write_field_series(
                scope.store, instrument_id, spec.field_name, observations, scope.write_mode
            )
            # latest_ts is the store's bound after the write, not this run's: None
            # means the series holds no observation at all, so an UNAVAILABLE row
            # retracts no earlier coverage. No check mark is recorded: this is a
            # per-field code absence, not a whole-instrument measurement.
            write_availability(
                scope.catalog,
                AvailabilityWrite(
                    field_name=spec.field_name,
                    instrument_id=instrument_id,
                    client=CLIENT_TIINGO_STATEMENTS,
                    earliest_obs=earliest_ts.date() if earliest_ts else None,
                    latest_obs=latest_ts.date() if latest_ts else None,
                    status=(
                        AvailabilityStatus.UNAVAILABLE
                        if latest_ts is None
                        else AvailabilityStatus.CACHED
                    ),
                    fetch_field_id=spec.data_code,
                ),
            )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam."""
    scope = windowed_job_scope("tiingo statements", request, ctx, write_mode=ctx.write_mode)
    run_tiingo_statements_job(client=HttpTiingoClient(), scope=scope)
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_TIINGO_STATEMENTS,
        field_names=tuple(spec.field_name for spec in TIINGO_STATEMENT_FIELDS),
        instruments=request.instruments,
    )
