"""Deribit 30-day DVOL ingestion job (WINDOW / BACKFILL_AND_DAILY).

Fetches sealed hourly (``resolution=3600``) DVOL candles from Deribit's public
``get_volatility_index_data`` endpoint for BTC and ETH, converts annualized
percentage points to decimal volatility (``close_pct / 100.0``, matching
``deribit_options``), and stamps each observation at its bar-close instant
(``open_time + 1h``) for zero intrabar lookahead.

For an inclusive UTC date window ``[start, end]``, the job fetches hourly bars
whose bar-close instant falls in ``[start 00:00Z, end 23:00Z]`` (i.e. bar-open
timestamps in ``[start 00:00Z - 1h, end 22:00Z]``). That captures the prior
day's ``23:00..00:00Z`` bar closing at ``start 00:00Z`` (the exact UTC-midnight
daily close) while keeping every written timestamp's UTC date inside
``[start, end]`` with zero date bleed into ``end + 1``.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, time, timedelta, timezone

from rivus.adapters.deribit.constant import (
    CLIENT_DERIBIT_DVOL,
    DERIBIT_DVOL_30D,
    DERIBIT_DVOL_CLI_NAME,
    DERIBIT_DVOL_FETCH_FIELD_ID,
    DERIBIT_DVOL_SUPPORTED_CURRENCIES,
)
from rivus.adapters.deribit.dvol_client import (
    DeribitDvolBar,
    DeribitDvolClient,
    HttpDeribitDvolClient,
)
from rivus.adapters.deribit.dvol_source import deribit_dvol_field_definition
from rivus.core.market_data.catalog.canonical import canonical_field_instrument_id
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    read_full_series,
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

_BAR_DURATION = timedelta(hours=1)
_PERCENT_TO_DECIMAL = 100.0


def _observations_from_bars(
    bars: list[DeribitDvolBar],
    *,
    close_start: datetime,
    close_end: datetime,
    currency: str,
) -> list[FieldObservation]:
    by_close: dict[datetime, float] = {}
    for bar in bars:
        if bar.close_time < close_start or bar.close_time > close_end:
            continue
        value = float(bar.close_pct) / _PERCENT_TO_DECIMAL
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"Deribit DVOL decimal close for {currency} at {bar.close_time.isoformat()} "
                f"must be finite and strictly positive, got {value!r}"
            )
        existing = by_close.get(bar.close_time)
        if existing is not None and existing != value:
            raise ValueError(
                f"Conflicting duplicate Deribit DVOL observation for {currency} at "
                f"{bar.close_time.isoformat()}: {existing} vs {value}"
            )
        by_close[bar.close_time] = value
    return [FieldObservation(timestamp=ts, value=by_close[ts]) for ts in sorted(by_close)]


def run_deribit_dvol_job(
    *,
    client: DeribitDvolClient,
    scope: FieldJobScope,
    dry_run: bool = False,
) -> None:
    """Run Deribit DVOL ingestion over ``scope`` (BTC and ETH only).

    Validates all instruments up front so an unsupported symbol raises
    :class:`SourceCannotServeInstrumentError` before any network call. When
    ``dry_run`` is ``True``, fetches and logs the planned insert counts without
    writing to the field store or catalog.
    """
    if scope.end < scope.start:
        raise ValueError(
            f"deribit-dvol end ({scope.end.isoformat()}) precedes start ({scope.start.isoformat()})"
        )

    resolved: list[tuple[str, str]] = []
    for instrument_id in scope.instruments:
        currency = canonical_field_instrument_id(instrument_id)
        if currency not in DERIBIT_DVOL_SUPPORTED_CURRENCIES:
            raise SourceCannotServeInstrumentError(
                client=CLIENT_DERIBIT_DVOL,
                instrument_id=instrument_id,
                reason="Deribit DVOL ingestion only covers BTC and ETH",
            )
        resolved.append((instrument_id, currency))

    if not dry_run:
        register_definitions(scope.catalog, [deribit_dvol_field_definition()])

    close_start = datetime.combine(scope.start, time.min, tzinfo=timezone.utc)
    close_end = datetime.combine(scope.end, time(23, 0), tzinfo=timezone.utc)
    fetch_start = close_start - _BAR_DURATION
    fetch_end = close_end - _BAR_DURATION

    for instrument_id, currency in resolved:
        bars = client.fetch_bars(currency, fetch_start, fetch_end)
        observations = _observations_from_bars(
            bars, close_start=close_start, close_end=close_end, currency=currency
        )
        if dry_run:
            stored_timestamps = {
                obs.timestamp
                for obs in read_full_series(scope.store, instrument_id, DERIBIT_DVOL_30D)
            }
            to_insert = sum(1 for obs in observations if obs.timestamp not in stored_timestamps)
            already_stored = len(observations) - to_insert
            logger.info(
                "deribit_dvol_dry_run instrument=%s start=%s end=%s fetched=%d "
                "first=%s last=%s to_insert=%d already_stored=%d",
                currency,
                scope.start.isoformat(),
                scope.end.isoformat(),
                len(observations),
                observations[0].timestamp.isoformat() if observations else None,
                observations[-1].timestamp.isoformat() if observations else None,
                to_insert,
                already_stored,
                extra={
                    "client": CLIENT_DERIBIT_DVOL,
                    "instrument_id": currency,
                    "field_name": DERIBIT_DVOL_30D,
                    "start": scope.start.isoformat(),
                    "end": scope.end.isoformat(),
                },
            )
            continue

        earliest_ts, latest_ts = write_field_series(
            scope.store,
            instrument_id,
            DERIBIT_DVOL_30D,
            observations,
            mode=scope.write_mode,
        )
        write_availability(
            scope.catalog,
            AvailabilityWrite(
                field_name=DERIBIT_DVOL_30D,
                instrument_id=instrument_id,
                client=CLIENT_DERIBIT_DVOL,
                earliest_obs=earliest_ts.date() if earliest_ts else None,
                latest_obs=latest_ts.date() if latest_ts else None,
                status=(
                    AvailabilityStatus.UNAVAILABLE
                    if latest_ts is None
                    else AvailabilityStatus.CACHED
                ),
                fetch_field_id=DERIBIT_DVOL_FETCH_FIELD_ID,
            ),
        )
        logger.info(
            "deribit_dvol_instrument_done",
            extra={
                "client": CLIENT_DERIBIT_DVOL,
                "instrument_id": currency,
                "field_name": DERIBIT_DVOL_30D,
                "observations": len(observations),
                "start": scope.start.isoformat(),
                "end": scope.end.isoformat(),
            },
        )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam."""
    scope = windowed_job_scope(DERIBIT_DVOL_CLI_NAME, request, ctx, write_mode=ctx.write_mode)
    run_deribit_dvol_job(client=HttpDeribitDvolClient(), scope=scope, dry_run=ctx.dry_run)
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_DERIBIT_DVOL,
        field_names=(DERIBIT_DVOL_30D,),
        instruments=request.instruments,
    )
