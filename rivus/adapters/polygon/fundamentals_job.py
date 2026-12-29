"""Polygon fundamentals ingestion job (QUARTERLY / FFILL).

Point in time: each observation is stamped with the row's ``filing_date``, never
``fiscal_period_end``. Shares the five field definitions with the Tiingo job.
Idempotent. Rows sharing a ``filing_date`` (amendment, dual-quarter filing)
collapse to the LAST in fetch order, since appends need strictly increasing stamps.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from rivus.adapters.polygon.constant import POLYGON_FUNDAMENTAL_FETCH_FIELD_ID
from rivus.adapters.polygon.financials_client import (
    HttpPolygonFinancialsClient,
    PolygonFinancialsClient,
)
from rivus.adapters.polygon.fundamentals_source import polygon_field_definitions
from rivus.adapters.polygon.types import PolygonFundamentalRecord
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import (
    BOOK_VALUE_PS,
    CFO_PS,
    CLIENT_POLYGON_FUNDAMENTALS,
    DIV_TTM_PS,
    ROE,
    SALES_PS,
    TIINGO_FUNDAMENTAL_FIELD_NAMES,
)
from rivus.core.market_data.fields.ingestion.field.filing_observations import (
    dedup_by_filing_date,
    end_of_filing_day_timestamp,
)
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    write_field_series,
)
from rivus.core.market_data.fields.ingestion.source_manifest import (
    ClientKey,
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
    windowed_job_scope,
)

logger = logging.getLogger(__name__)


_POLYGON_FIELD_EXTRACTOR: dict[str, Callable[[PolygonFundamentalRecord], float | None]] = {
    ROE: lambda record: record.roe,
    BOOK_VALUE_PS: lambda record: record.book_value_ps,
    CFO_PS: lambda record: record.cfo_ps,
    SALES_PS: lambda record: record.sales_ps,
    DIV_TTM_PS: lambda record: record.div_ttm_ps,
}


def run_polygon_fundamentals_job(
    *,
    client: PolygonFinancialsClient,
    scope: FieldJobScope,
) -> None:
    """Run Polygon fundamentals ingestion over ``scope``."""
    register_definitions(scope.catalog, polygon_field_definitions())

    for instrument_id in scope.instruments:
        fetched = client.fetch_fundamentals(instrument_id, scope.start, scope.end)
        records = dedup_by_filing_date(
            instrument_id,
            fetched,
            logger=logger,
            event="polygon_fundamentals_duplicate_filing_date_superseded",
        )
        logger.info(
            "polygon_fundamentals_job_fetched",
            extra={
                "instrument_id": instrument_id,
                "records": len(records),
                "deduped": len(fetched) - len(records),
                "start": scope.start.isoformat(),
                "end": scope.end.isoformat(),
            },
        )
        for field_name in TIINGO_FUNDAMENTAL_FIELD_NAMES:
            extractor = _POLYGON_FIELD_EXTRACTOR[field_name]
            observations = [
                FieldObservation(
                    timestamp=end_of_filing_day_timestamp(record.filing_date),
                    value=float(value),
                )
                for record in records
                if (value := extractor(record)) is not None
            ]
            earliest_ts, latest_ts = write_field_series(
                scope.store, instrument_id, field_name, observations, scope.write_mode
            )
            write_availability(
                scope.catalog,
                AvailabilityWrite(
                    field_name=field_name,
                    instrument_id=instrument_id,
                    client=CLIENT_POLYGON_FUNDAMENTALS,
                    earliest_obs=earliest_ts.date() if earliest_ts else None,
                    latest_obs=latest_ts.date() if latest_ts else None,
                    status=(
                        AvailabilityStatus.UNAVAILABLE
                        if latest_ts is None
                        else AvailabilityStatus.CACHED
                    ),
                    fetch_field_id=POLYGON_FUNDAMENTAL_FETCH_FIELD_ID[field_name],
                ),
            )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam."""
    scope = windowed_job_scope("polygon_fundamentals", request, ctx, write_mode=ctx.write_mode)
    run_polygon_fundamentals_job(
        client=ctx.clients.get(ClientKey.POLYGON_FINANCIALS, HttpPolygonFinancialsClient),
        scope=scope,
    )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_POLYGON_FUNDAMENTALS,
        field_names=TIINGO_FUNDAMENTAL_FIELD_NAMES,
        instruments=request.instruments,
    )
