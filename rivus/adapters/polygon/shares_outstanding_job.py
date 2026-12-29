"""ETF fund-wide shares-outstanding ingestion job (DAILY / FFILL).

Scheduled runs remain ``AS_OF`` / ``DAILY_ONLY``: each run writes ONE point-in-time
observation at ``as_of`` via ``APPEND_NEWER``. Polygon's
``/v3/reference/tickers/{ticker}?date=YYYY-MM-DD`` endpoint also serves true
historical unadjusted ``share_class_shares_outstanding`` snapshots, so an explicit
operator ``--insert-missing`` backfill (``dry_run_backfill=True``, dry-run by default
until ``--execute``) can prepend historical calendar month-ends (matching every SEC
N-PORT ``period_end``) without overwriting accrued daily observations or triggering
prewarm auto-backfills. A ``None`` fetch writes nothing.
"""

from __future__ import annotations

import calendar
import logging
from collections.abc import Sequence
from datetime import date, datetime, time, timezone
from decimal import Decimal

from rivus.adapters.polygon.outstanding_source import shares_outstanding_field_definition
from rivus.adapters.polygon.reference_client import (
    HttpPolygonReferenceClient,
    SharesOutstandingClient,
)
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.store import FieldStore
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_SHARES_OUTSTANDING,
    SHARES_OUTSTANDING,
)
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    FieldSeriesWriteMode,
    read_full_series,
    write_field_series,
)
from rivus.core.market_data.fields.ingestion.source_manifest import (
    ClientKey,
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
)

logger = logging.getLogger(__name__)


# Availability instant on the fetch date (20:00 UTC ~= 16:00 US/Eastern close).
_CLOSE_TIME_UTC = time(20, 0)


def _availability_timestamp(as_of: date) -> datetime:
    return datetime.combine(as_of, _CLOSE_TIME_UTC, tzinfo=timezone.utc)


def _observation(shares: Decimal, as_of: date) -> FieldObservation:
    # Decimal shares; float boundary is only FieldObservation.value.
    return FieldObservation(timestamp=_availability_timestamp(as_of), value=float(shares))


def _stored_dates(store: FieldStore, etf_id: str) -> frozenset[date]:
    return frozenset(
        obs.timestamp.date() for obs in read_full_series(store, etf_id, SHARES_OUTSTANDING)
    )


def backfill_sample_dates(start: date, end: date) -> tuple[date, ...]:
    """Return ascending sample dates for ``[start, end]``: every calendar month-end in
    the inclusive range, plus ``end`` when ``end`` is not itself a month-end.

    Every SEC N-PORT reporting period ends on a calendar month-end, so sampling
    month-ends provides exact ``period_end`` denominators for historical ``etf_premium``
    baskets while staying well inside Polygon's 5 req/min rate limit.
    """
    if end < start:
        raise ValueError(
            f"shares_outstanding backfill end ({end.isoformat()}) precedes "
            f"start ({start.isoformat()})"
        )
    dates: list[date] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        month_end = date(year, month, calendar.monthrange(year, month)[1])
        if start <= month_end <= end:
            dates.append(month_end)
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    if not dates or dates[-1] < end:
        dates.append(end)
    return tuple(dates)


def _log_backfill_dry_run(
    store: FieldStore,
    etfs: Sequence[str],
    sample_dates: Sequence[date],
) -> None:
    ordered = tuple(sorted(set(sample_dates)))
    for etf_id in etfs:
        existing = _stored_dates(store, etf_id)
        missing = tuple(d for d in ordered if d not in existing)
        logger.info(
            "shares_outstanding_backfill_dry_run",
            extra={
                "etf_id": etf_id,
                "instrument_id": etf_id,
                "planned_dates": len(missing),
                "already_stored": len(ordered) - len(missing),
                "first_date": missing[0].isoformat() if missing else None,
                "last_date": missing[-1].isoformat() if missing else None,
            },
        )


def _write_observations(
    *,
    store: FieldStore,
    catalog: FieldCatalogStore,
    etf_id: str,
    observations: list[FieldObservation],
    write_mode: FieldSeriesWriteMode,
) -> tuple[datetime | None, datetime | None]:
    earliest_ts, latest_ts = write_field_series(
        store, etf_id, SHARES_OUTSTANDING, observations, mode=write_mode
    )
    if earliest_ts is not None and latest_ts is not None:
        write_availability(
            catalog,
            AvailabilityWrite(
                field_name=SHARES_OUTSTANDING,
                instrument_id=etf_id,
                client=CLIENT_SHARES_OUTSTANDING,
                earliest_obs=earliest_ts.date(),
                latest_obs=latest_ts.date(),
                status=AvailabilityStatus.CACHED,
                fetch_field_id=SHARES_OUTSTANDING,
            ),
        )
    return earliest_ts, latest_ts


def run_shares_outstanding_job(
    *,
    client: SharesOutstandingClient,
    store: FieldStore,
    catalog: FieldCatalogStore,
    etfs: list[str],
    as_of: date,
) -> None:
    """Fetch + write fund-wide shares outstanding for ``etfs`` as of ``as_of``.

    Idempotent on re-run; an uncovered ETF writes nothing, never a default.
    """
    register_definitions(catalog, [shares_outstanding_field_definition()])

    for etf_id in etfs:
        record = client.fetch_shares_outstanding(etf_id, as_of)
        if record is None:
            logger.warning(
                "shares_outstanding_uncovered",
                extra={"etf_id": etf_id, "instrument_id": etf_id, "as_of": as_of.isoformat()},
            )
            continue
        _write_observations(
            store=store,
            catalog=catalog,
            etf_id=etf_id,
            observations=[_observation(record.shares, as_of)],
            write_mode=FieldSeriesWriteMode.APPEND_NEWER,
        )
        logger.info(
            "shares_outstanding_written",
            extra={
                "etf_id": etf_id,
                "instrument_id": etf_id,
                "as_of": as_of.isoformat(),
                "shares": str(record.shares),
            },
        )


def run_shares_outstanding_backfill(
    *,
    client: SharesOutstandingClient,
    scope: FieldJobScope,
) -> None:
    """Backfill historical month-end shares outstanding across ``[scope.start, scope.end]``.

    Skips dates already stored in ``scope.store`` (resumable, zero redundant Polygon calls),
    inserts newly fetched dates via ``INSERT_MISSING`` (never overwriting stored rows),
    and leaves uncovered pre-IPO dates absent rather than fabricating values.
    """
    if scope.write_mode is not FieldSeriesWriteMode.INSERT_MISSING:
        raise ValueError(
            "shares_outstanding historical backfill requires FieldSeriesWriteMode.INSERT_MISSING, "
            f"got {scope.write_mode.value!r}"
        )
    sample_dates = backfill_sample_dates(scope.start, scope.end)
    register_definitions(scope.catalog, [shares_outstanding_field_definition()])

    for etf_id in scope.instruments:
        existing = _stored_dates(scope.store, etf_id)
        missing_dates = tuple(d for d in sample_dates if d not in existing)
        already_stored = len(sample_dates) - len(missing_dates)
        if not missing_dates:
            logger.info(
                "shares_outstanding_backfill_written",
                extra={
                    "etf_id": etf_id,
                    "instrument_id": etf_id,
                    "written_dates": 0,
                    "uncovered_dates": 0,
                    "already_stored": already_stored,
                    "first_date": None,
                    "last_date": None,
                },
            )
            continue

        observations: list[FieldObservation] = []
        uncovered = 0
        for sample_date in missing_dates:
            record = client.fetch_shares_outstanding(etf_id, sample_date)
            if record is None:
                uncovered += 1
                logger.warning(
                    "shares_outstanding_uncovered",
                    extra={
                        "etf_id": etf_id,
                        "instrument_id": etf_id,
                        "as_of": sample_date.isoformat(),
                    },
                )
                continue
            observations.append(_observation(record.shares, sample_date))

        if observations:
            _write_observations(
                store=scope.store,
                catalog=scope.catalog,
                etf_id=etf_id,
                observations=observations,
                write_mode=scope.write_mode,
            )
        logger.info(
            "shares_outstanding_backfill_written",
            extra={
                "etf_id": etf_id,
                "instrument_id": etf_id,
                "written_dates": len(observations),
                "uncovered_dates": uncovered,
                "already_stored": already_stored,
                "first_date": observations[0].timestamp.date().isoformat()
                if observations
                else None,
                "last_date": observations[-1].timestamp.date().isoformat()
                if observations
                else None,
            },
        )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam."""
    if request.window is not None and request.as_of is not None:
        raise ValueError("shares_outstanding ingestion cannot specify both window and as_of")
    if request.window is not None:
        if ctx.write_mode is not FieldSeriesWriteMode.INSERT_MISSING:
            raise ValueError(
                "shares_outstanding window backfill requires FieldSeriesWriteMode.INSERT_MISSING"
            )
        start, end = request.window
        sample_dates = backfill_sample_dates(start, end)
        if ctx.dry_run:
            _log_backfill_dry_run(ctx.store, list(request.instruments), sample_dates)
            return IngestionOutcome(
                client=CLIENT_SHARES_OUTSTANDING,
                field_names=(SHARES_OUTSTANDING,),
                instruments_ingested=(),
                observations_written=0,
            )
        run_shares_outstanding_backfill(
            client=ctx.clients.get(ClientKey.POLYGON_REFERENCE, HttpPolygonReferenceClient),
            scope=FieldJobScope(
                store=ctx.store,
                catalog=ctx.catalog,
                instruments=list(request.instruments),
                start=start,
                end=end,
                write_mode=ctx.write_mode,
            ),
        )
    elif request.as_of is not None:
        if ctx.dry_run:
            _log_backfill_dry_run(ctx.store, list(request.instruments), (request.as_of,))
            return IngestionOutcome(
                client=CLIENT_SHARES_OUTSTANDING,
                field_names=(SHARES_OUTSTANDING,),
                instruments_ingested=(),
                observations_written=0,
            )
        if ctx.write_mode is FieldSeriesWriteMode.INSERT_MISSING:
            run_shares_outstanding_backfill(
                client=ctx.clients.get(ClientKey.POLYGON_REFERENCE, HttpPolygonReferenceClient),
                scope=FieldJobScope(
                    store=ctx.store,
                    catalog=ctx.catalog,
                    instruments=list(request.instruments),
                    start=request.as_of,
                    end=request.as_of,
                    write_mode=ctx.write_mode,
                ),
            )
        else:
            run_shares_outstanding_job(
                client=ctx.clients.get(ClientKey.POLYGON_REFERENCE, HttpPolygonReferenceClient),
                store=ctx.store,
                catalog=ctx.catalog,
                etfs=list(request.instruments),
                as_of=request.as_of,
            )
    else:
        raise ValueError(
            "shares_outstanding ingestion requires an explicit as_of date or backfill window"
        )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_SHARES_OUTSTANDING,
        field_names=(SHARES_OUTSTANDING,),
        instruments=request.instruments,
    )
