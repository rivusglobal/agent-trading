"""Tiingo fundamentals ingestion job (QUARTERLY / FFILL).

Point in time: observations are stamped with ``filing_date``, never
``fiscal_period_end``. Values are per-share raw fundamentals; price ratios are
composed from ``$close`` at compute time, never stored. Records sharing a
``filing_date`` collapse to the last (the amendment). Idempotent.
"""

from __future__ import annotations

import logging

from rivus.adapters.tiingo.client import HttpTiingoClient, TiingoClient
from rivus.adapters.tiingo.constant import TIINGO_FETCH_FIELD_ID
from rivus.adapters.tiingo.source import tiingo_field_definitions
from rivus.adapters.tiingo.types import TiingoFundamentalRecord
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import (
    BOOK_VALUE_PS,
    CFO_PS,
    CLIENT_TIINGO,
    DIV_TTM_PS,
    ROE,
    SALES_PS,
    TIINGO_FUNDAMENTAL_FIELD_NAMES,
)
from rivus.core.market_data.fields.ingestion.field.filing_observations import (
    dedup_by_filing_date,
    end_of_filing_day_timestamp,
    observations_for_field,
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

# Maps each field name to the TiingoFundamentalRecord attribute carrying its value.
_TIINGO_FIELD_TO_RECORD_ATTR: dict[str, str] = {
    ROE: "roe",
    BOOK_VALUE_PS: "book_value_ps",
    CFO_PS: "cfo_ps",
    SALES_PS: "sales_ps",
    DIV_TTM_PS: "div_ttm_ps",
}


def run_tiingo_job(
    *,
    client: TiingoClient,
    scope: FieldJobScope,
) -> None:
    """Run Tiingo fundamentals ingestion over ``scope``."""
    register_definitions(scope.catalog, tiingo_field_definitions())

    for instrument_id in scope.instruments:
        fetched = client.fetch_fundamentals(instrument_id, scope.start, scope.end)
        records = dedup_tiingo_records(instrument_id, fetched)
        logger.info(
            "tiingo_job_fetched",
            extra={
                "instrument_id": instrument_id,
                "records": len(records),
                "deduped": len(fetched) - len(records),
                "start": scope.start.isoformat(),
                "end": scope.end.isoformat(),
            },
        )
        for field_name in TIINGO_FUNDAMENTAL_FIELD_NAMES:
            observations = observations_for_field(
                records,
                attr=_TIINGO_FIELD_TO_RECORD_ATTR[field_name],
                timestamp_of=lambda record: end_of_filing_day_timestamp(record.filing_date),
            )
            earliest_ts, latest_ts = write_field_series(
                scope.store, instrument_id, field_name, observations, scope.write_mode
            )
            write_availability(
                scope.catalog,
                AvailabilityWrite(
                    field_name=field_name,
                    instrument_id=instrument_id,
                    client=CLIENT_TIINGO,
                    earliest_obs=earliest_ts.date() if earliest_ts else None,
                    latest_obs=latest_ts.date() if latest_ts else None,
                    # latest_ts is the store's bound after the write, not this run's:
                    # None means the series holds no observation at all (an empty
                    # vendor fetch), which must read as unavailable, never as a CACHED
                    # row with null dates that readers would count as covered.
                    status=(
                        AvailabilityStatus.UNAVAILABLE
                        if latest_ts is None
                        else AvailabilityStatus.CACHED
                    ),
                    fetch_field_id=TIINGO_FETCH_FIELD_ID[field_name],
                ),
            )


def dedup_tiingo_records(
    instrument_id: str, records: list[TiingoFundamentalRecord]
) -> list[TiingoFundamentalRecord]:
    return dedup_by_filing_date(
        instrument_id,
        records,
        logger=logger,
        event="tiingo_duplicate_filing_date_superseded",
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam."""
    scope = windowed_job_scope("tiingo", request, ctx, write_mode=ctx.write_mode)
    run_tiingo_job(client=HttpTiingoClient(), scope=scope)
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_TIINGO,
        field_names=TIINGO_FUNDAMENTAL_FIELD_NAMES,
        instruments=request.instruments,
    )
