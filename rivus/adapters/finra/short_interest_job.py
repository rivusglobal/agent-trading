"""FINRA bi-monthly settlement short interest ingestion job (EVENT / FFILL).

``short_interest_shares`` is a POSITION reported about twice a month, not the daily Reg SHO
short-sale volume; a daily short-volume field must use its own field name and ``CLIENT_*``
constant.

``settlement_dates_in_window`` rolls each nominal date BACKWARD to an NYSE session. If the
client has no data for that date, :func:`fetch_with_probe` tries a small window of real dates
around it.

FINRA keys rows by the ticker of the day, so each settlement date is read under the symbol
:func:`~.symbol_history.finra_symbol_on` names for the instrument's company. An instrument
absent from every fetched snapshot writes NOTHING, never a synthesized zero.
FINRA serves listed names from the 2017-12-29 settlement. The client owns the vendor HTTP boundary,
so this module has no try/except.

Lookahead guard: the data is not public on the settlement date, so observations are stamped
at 18:00 ET (in UTC) on the 7th NYSE session after it, which is FINRA's publication day.
The lag is always computed from the NOMINAL settlement date, not the probe date that matched.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date, datetime, time, timedelta, timezone
from typing import TypeVar
from zoneinfo import ZoneInfo

from rivus.adapters.finra.constant import FINRA_SHORT_INTEREST_FETCH_FIELD_ID, SHORT_INTEREST_SHARES
from rivus.adapters.finra.short_interest_client import (
    FinraMalformedRow,
    FinraShortInterestClient,
    FinraShortInterestRecord,
    FinraSnapshotRow,
    HttpFinraShortInterestClient,
)
from rivus.adapters.finra.source import finra_short_interest_field_definition
from rivus.adapters.finra.symbol_history import finra_symbol_on, has_symbol_history
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import CLIENT_FINRA_SHORT_INTEREST
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import write_field_series
from rivus.core.market_data.fields.ingestion.publication_calendar import (
    finra_publication_date,
    previous_session,
)
from rivus.core.market_data.fields.ingestion.source_manifest import (
    ClientKey,
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
    windowed_job_scope,
)
from rivus.core.market_data.fields.split_adjustment import write_finra_split_metadata

logger = logging.getLogger(__name__)


_EASTERN = ZoneInfo("America/New_York")
# FINRA releases consolidated short interest via its API by 16:40 ET on the
# publication date; 18:00 ET converts to 22:00 UTC (EDT) / 23:00 UTC (EST) --
# strictly after the 16:40 ET release and strictly before next-day 00:00 UTC.
_PUBLICATION_TIME_ET = time(18, 0)

# Small backward/forward probe window (in calendar days) tried when
# the backward-rolled nominal settlement date still returns no data --
# guards against FINRA's own settlement calendar disagreeing with the rolled
# guess, without asserting an unconfirmed rule as fact.
_PROBE_SESSION_OFFSETS: tuple[int, ...] = (0, -1, 1, -2, 2, -3)

_PREFIX = "us_equity:"

_Snapshot = TypeVar("_Snapshot")


def settlement_timestamp(settlement_date: date) -> datetime:
    """The instant ``settlement_date``'s short interest was public (18:00 ET in UTC)."""
    return datetime.combine(
        finra_publication_date(settlement_date), _PUBLICATION_TIME_ET, tzinfo=_EASTERN
    ).astimezone(timezone.utc)


def settlement_dates_in_window(start: date, end: date) -> list[date]:
    """Mid-month + end-of-month settlement dates in ``[start, end]``, rolled back to a session."""
    dates: set[date] = set()
    month_start = date(start.year, start.month, 1)
    while month_start <= end:
        next_month = (
            date(month_start.year + 1, 1, 1)
            if month_start.month == 12
            else date(month_start.year, month_start.month + 1, 1)
        )
        month_end = next_month - timedelta(days=1)
        for nominal in (date(month_start.year, month_start.month, 15), month_end):
            rolled = previous_session(nominal)
            if start <= rolled <= end:
                dates.add(rolled)
        month_start = next_month
    return sorted(dates)


def fetch_with_probe(
    fetch: Callable[[date], _Snapshot | None], settlement_date: date
) -> _Snapshot | None:
    """Fetch a settlement date's snapshot, probing nearby sessions if the rolled date has
    no data.

    The caller stores it under its NOMINAL ``settlement_date``, never the probe-matched
    one; the +7-business-day dissemination lag is already a conservative margin, so this
    does not weaken the lookahead guard.
    """
    for offset in _PROBE_SESSION_OFFSETS:
        candidate = settlement_date + timedelta(days=offset) if offset else settlement_date
        snapshot = fetch(candidate)
        if snapshot is not None:
            if offset != 0:
                logger.info(
                    "finra_short_interest_probe_matched",
                    extra={
                        "nominal_settlement_date": settlement_date.isoformat(),
                        "matched_settlement_date": candidate.isoformat(),
                    },
                )
            return snapshot
    logger.warning(
        "finra_short_interest_settlement_date_unresolved",
        extra={"nominal_settlement_date": settlement_date.isoformat()},
    )
    return None


def _records_for(
    instrument_id: str,
    raw_ticker: str,
    snapshots: dict[date, dict[str, FinraSnapshotRow]],
    *,
    literal_tickers: frozenset[str] = frozenset(),
) -> dict[date, FinraShortInterestRecord]:
    """The instrument's record per settlement date, in date order."""
    if not snapshots:
        return {}
    has_history = has_symbol_history(raw_ticker)
    records: dict[date, FinraShortInterestRecord] = {}
    for settlement_date, snapshot in sorted(snapshots.items()):
        if has_history:
            symbol = finra_symbol_on(raw_ticker, settlement_date)
            row = None if symbol is None else snapshot.get(symbol)
        elif raw_ticker in snapshot:
            row = snapshot[raw_ticker]
        else:
            symbol = finra_symbol_on(raw_ticker, settlement_date)
            if symbol is None or (symbol != raw_ticker and symbol in literal_tickers):
                row = None
            else:
                row = snapshot.get(symbol)
        if row is None:
            continue
        if isinstance(row, FinraMalformedRow):
            logger.error(
                "finra_short_interest_row_malformed",
                extra={
                    "instrument_id": instrument_id,
                    "settlement_date": settlement_date.isoformat(),
                    "field": row.error.field,
                    "reason": row.error.reason,
                },
            )
            raise row.error
        records[settlement_date] = row
    return records


def run_finra_short_interest_job(
    *,
    client: FinraShortInterestClient,
    scope: FieldJobScope,
) -> None:
    """Run FINRA short-interest ingestion over ``scope``."""
    register_definitions(scope.catalog, [finra_short_interest_field_definition()])

    settlement_dates = settlement_dates_in_window(scope.start, scope.end)
    snapshots: dict[date, dict[str, FinraSnapshotRow]] = {}
    for settlement_date in settlement_dates:
        snapshot = fetch_with_probe(client.fetch_settlement_snapshot, settlement_date)
        if snapshot is not None:
            snapshots[settlement_date] = snapshot

    literal_tickers = frozenset(
        instrument_id.removeprefix(_PREFIX) for instrument_id in scope.instruments
    )
    for instrument_id in scope.instruments:
        raw_ticker = instrument_id.removeprefix(_PREFIX)
        instrument_records = _records_for(
            instrument_id, raw_ticker, snapshots, literal_tickers=literal_tickers
        )
        observations = [
            FieldObservation(
                timestamp=settlement_timestamp(settlement_date),
                value=float(record.current_short_position),
            )
            for settlement_date, record in instrument_records.items()
        ]
        if not observations:
            logger.warning(
                "finra_short_interest_uncovered",
                extra={
                    "instrument_id": instrument_id,
                    "start": scope.start.isoformat(),
                    "end": scope.end.isoformat(),
                },
            )
            continue
        earliest_ts, latest_ts = write_field_series(
            scope.store, instrument_id, SHORT_INTEREST_SHARES, observations, scope.write_mode
        )
        write_finra_split_metadata(
            scope.store.root,
            instrument_id,
            instrument_records.keys(),
            (
                settlement_date
                for settlement_date, record in instrument_records.items()
                if record.stock_split
            ),
        )
        write_availability(
            scope.catalog,
            AvailabilityWrite(
                field_name=SHORT_INTEREST_SHARES,
                instrument_id=instrument_id,
                client=CLIENT_FINRA_SHORT_INTEREST,
                earliest_obs=earliest_ts.date() if earliest_ts else None,
                latest_obs=latest_ts.date() if latest_ts else None,
                status=AvailabilityStatus.CACHED,
                fetch_field_id=FINRA_SHORT_INTEREST_FETCH_FIELD_ID,
            ),
        )
        logger.info(
            "finra_short_interest_written",
            extra={"instrument_id": instrument_id, "observations": len(observations)},
        )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam."""
    scope = windowed_job_scope("finra_short_interest", request, ctx, write_mode=ctx.write_mode)
    run_finra_short_interest_job(
        client=ctx.clients.get(ClientKey.FINRA_SHORT_INTEREST, HttpFinraShortInterestClient),
        scope=scope,
    )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_FINRA_SHORT_INTEREST,
        field_names=(SHORT_INTEREST_SHARES,),
        instruments=request.instruments,
    )
