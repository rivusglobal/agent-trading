"""OKX perp open-interest + liquidation-notional ingestion job (WINDOW / BACKFILL_AND_DAILY).

Open interest is BAR / ``FFILL`` (a level). Liquidations are BAR / ``LAST_IN_GRID``, NOT
``SUM_IN_GRID``: that alignment writes ``0.0`` into every empty bucket, erasing the
difference between a covered hour with nothing and an hour outside coverage (which must read
NaN). The job sums per bar and writes one observation per verified-covered hour (a real
``0.0`` included).

An unsupported bare symbol is skipped (logged, nothing written), not raised as
:class:`~.errors.SourceCannotServeInstrumentError`: all ``CRYPTO_PERP`` instruments share one
request on backfill and the executor would re-run the batch per drop. A mapped instrument that OKX
definitively reports as nonexistent/delisted (:class:`OkxInstrumentNotFoundError`, codes 51001 /
51014) IS reclassified as :class:`~.errors.SourceCannotServeInstrumentError` (raised immediately
for a single-instrument entry or when every attempted instrument is unservable, skipped without
failing in a mixed batch). A supported instrument whose fetch or write fails for any other reason
is skipped loudly (error class logged and returned in the run summary, standing order 13);
:class:`OkxDerivativesNothingUsableError` is raised when every supported instrument failed with at
least one real fault. Throttles and write contention/divergence (``NOT_A_UNIT_SKIP_ERRORS``) still
reach the executor.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from math import isclose

from rivus.adapters.okx.derivatives_client import (
    HttpOkxDerivativesClient,
    OkxDerivativesClient,
    OkxInstrumentNotFoundError,
    OkxRateLimitError,
    try_map_symbol,
)
from rivus.adapters.okx.market_data.derivatives_source import (
    CLIENT_OKX_DERIVATIVES,
    SOURCE,
    VENUE_LIQUIDATION_FETCH_FIELD_ID,
    VENUE_OI_FETCH_FIELD_ID,
    liquidation_notional_usd_field_definition,
    open_interest_usd_field_definition,
)
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fields.constant import LIQUIDATION_NOTIONAL_USD, OPEN_INTEREST_USD
from rivus.core.market_data.fields.field.store import FieldStore
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import (
    NOT_A_UNIT_SKIP_ERRORS,
    SOURCE_ISOLATED_ERRORS,
)
from rivus.core.market_data.fields.ingestion.errors import (
    SourceCannotServeInstrumentError,
    SourceLeftNamesOutError,
)
from rivus.core.market_data.fields.ingestion.field.writer import (
    FieldSeriesWriteMode,
    read_full_series,
    write_field_series,
)
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
)


@dataclass(frozen=True)
class OkxDerivativesWindow:
    instruments: tuple[str, ...]
    start: date
    end: date


logger = logging.getLogger(__name__)

_MAX_SKIPPED_IN_EVENT = 50


def _okx_symbol_for(instrument_id: str) -> str | None:
    """Map a bare canonical symbol to its OKX perp id, or ``None`` if unsupported.

    See this module's docstring for why an unsupported symbol is skipped
    rather than raised as :class:`SourceCannotServeInstrumentError`.
    """
    return try_map_symbol(instrument_id)


def _observations(pairs: list[tuple[datetime, float]]) -> list[FieldObservation]:
    by_ts: dict[datetime, float] = {}
    for ts, value in pairs:
        by_ts[ts] = value
    return [FieldObservation(timestamp=ts, value=float(by_ts[ts])) for ts in sorted(by_ts)]


class OkxDerivativesNothingUsableError(RuntimeError):
    """Every supported instrument failed -- there is nothing usable to report as ingested."""


class OkxOiBackfillIncompleteError(SourceLeftNamesOutError):
    """The open-interest backfill left out a requested name; the others were processed."""


@dataclass(frozen=True)
class OkxDerivativesRun:
    """Instruments written and instruments skipped (``instrument_id -> error class name``)."""

    ingested: tuple[str, ...]
    skipped: dict[str, str]


_FETCH_FIELD_ID_BY_FIELD: dict[str, str] = {
    OPEN_INTEREST_USD: VENUE_OI_FETCH_FIELD_ID,
    LIQUIDATION_NOTIONAL_USD: VENUE_LIQUIDATION_FETCH_FIELD_ID,
}


def _write_instrument_observations(
    store: FieldStore,
    catalog: FieldCatalogStore,
    instrument_id: str,
    oi_obs: list[FieldObservation],
    liq_obs: list[FieldObservation],
) -> None:
    bounds_by_field: dict[str, tuple[date | None, date | None]] = {}
    for field_name, obs in ((OPEN_INTEREST_USD, oi_obs), (LIQUIDATION_NOTIONAL_USD, liq_obs)):
        if not obs:
            continue
        earliest_ts, latest_ts = write_field_series(store, instrument_id, field_name, obs)
        bounds_by_field[field_name] = (
            earliest_ts.date() if earliest_ts else None,
            latest_ts.date() if latest_ts else None,
        )
    for field_name, (earliest_obs, latest_obs) in bounds_by_field.items():
        write_availability(
            catalog,
            AvailabilityWrite(
                field_name=field_name,
                instrument_id=instrument_id,
                client=CLIENT_OKX_DERIVATIVES,
                earliest_obs=earliest_obs,
                latest_obs=latest_obs,
                status=AvailabilityStatus.CACHED,
                fetch_field_id=_FETCH_FIELD_ID_BY_FIELD[field_name],
            ),
        )


def run_okx_derivatives_job(
    *,
    client: OkxDerivativesClient,
    store: FieldStore,
    catalog: FieldCatalogStore,
    window: OkxDerivativesWindow,
    events: list[dict[str, object]],
) -> OkxDerivativesRun:
    """Run the OKX derivatives ingestion over ``window`` (its instruments and inclusive dates).

    Registers both field definitions, then per instrument maps the bare symbol
    (an unmapped symbol is skipped -- logged, no write, no fabricated value;
    see this module's docstring for why it is not raised), fetches OI history
    and liquidation bars, and writes each field independently -- an instrument
    can have OI data and no liquidation data for a window, or vice versa.
    """
    register_definitions(
        catalog, [open_interest_usd_field_definition(), liquidation_notional_usd_field_definition()]
    )
    instruments = window.instruments
    start_dt = datetime.combine(window.start, time.min, tzinfo=timezone.utc)
    end_dt = datetime.combine(window.end, time.min, tzinfo=timezone.utc) + timedelta(days=1)

    ingested: list[str] = []
    skipped: dict[str, str] = {}
    unavailable: list[SourceCannotServeInstrumentError] = []
    attempted = 0
    for instrument_id in instruments:
        symbol = _okx_symbol_for(instrument_id)
        if symbol is None:
            logger.info(
                "okx_derivatives_skip_unsupported_symbol",
                extra={"instrument_id": instrument_id},
            )
            continue
        attempted += 1

        try:
            oi_records = client.fetch_open_interest_history(symbol, start_dt, end_dt)
            oi_obs = _observations(
                [(r.bar_open + timedelta(hours=1), float(r.open_interest_usd)) for r in oi_records]
            )
            liq_by_bar_open = client.fetch_liquidation_bars(symbol, start_dt, end_dt)
            liq_obs = _observations(
                [
                    (bar_open + timedelta(hours=1), float(notional))
                    for bar_open, notional in liq_by_bar_open.items()
                ]
            )
            _write_instrument_observations(store, catalog, instrument_id, oi_obs, liq_obs)
            logger.info(
                "okx_derivatives_instrument_done",
                extra={
                    "instrument_id": instrument_id,
                    "okx_symbol": symbol,
                    "n_oi_observations": len(oi_obs),
                    "n_liquidation_observations": len(liq_obs),
                    "start": window.start.isoformat(),
                    "end": window.end.isoformat(),
                },
            )
        # OKX's own 429 is a throttle, not a unit fault
        except NOT_A_UNIT_SKIP_ERRORS + (OkxRateLimitError,):
            raise
        except OkxInstrumentNotFoundError as exc:
            error = SourceCannotServeInstrumentError(
                client=CLIENT_OKX_DERIVATIVES,
                instrument_id=instrument_id,
                reason=f"OKX does not serve {symbol} (code {exc.code})",
            )
            error.__cause__ = exc
            if len(instruments) == 1:
                raise error from exc
            unavailable.append(error)
            logger.info(
                "okx_derivatives_instrument_unavailable",
                extra={"instrument_id": instrument_id, "okx_symbol": symbol, "code": exc.code},
            )
            continue
        except SOURCE_ISOLATED_ERRORS as exc:
            skipped[instrument_id] = stored_class_name(exc)  # class only: messages can carry URLs
            logger.warning(
                "okx_derivatives_instrument_skipped",
                extra={"instrument_id": instrument_id, "reason": skipped[instrument_id]},
            )
            continue
        ingested.append(instrument_id)

    if skipped:
        # Appended before the raise below: the error class per instrument is the point.
        events.append(
            {
                "event": "okx_derivatives_ingest",
                "ingested_count": len(ingested),
                "skipped_instruments": dict(list(skipped.items())[:_MAX_SKIPPED_IN_EVENT]),
                "skipped_instrument_count": len(skipped),
            }
        )
    if attempted and not ingested:
        if skipped:
            detail = ", ".join(f"{i}: {r}" for i, r in skipped.items())
            raise OkxDerivativesNothingUsableError(f"every supported instrument failed ({detail})")
        if unavailable:
            raise unavailable[0]
    return OkxDerivativesRun(ingested=tuple(ingested), skipped=skipped)


def backfill_open_interest(
    client: HttpOkxDerivativesClient, ctx: IngestionContext, window: OkxDerivativesWindow
) -> tuple[str, ...]:
    """Insert the open-interest rows each series lacks; return the instruments written.

    ``window`` is the inclusive range of UTC days. Rows are the daily ones plus the hourly
    ones OKX still serves (about two months), each stamped at its close; a day's row has the
    stamp of the hourly row it equals. A stored row is never overwritten. With ``ctx.dry_run``
    nothing is written. There is no liquidation history.

    Only rows older than the series' last stored row, or older than the scheduled run's reach
    (its daily window, which a stale tail never recovers), are inserted: a newer one would move
    the tail past hourly rows not yet fetched, which append-newer then drops. A name with no stored
    row, no venue symbol or no venue history raises after every other name was processed.
    """
    start_dt = datetime.combine(window.start, time.min, tzinfo=timezone.utc)
    end_dt = datetime.combine(window.end, time.min, tzinfo=timezone.utc)
    scheduled_reach = client.now - timedelta(days=SOURCE.daily_max_window_days + 1)
    if not ctx.dry_run:
        register_definitions(ctx.catalog, [open_interest_usd_field_definition()])
    written: list[str] = []
    left_out: dict[str, str] = {}
    for instrument_id in window.instruments:
        symbol = _okx_symbol_for(instrument_id)
        if symbol is None:
            left_out[instrument_id] = "unsupported symbol"
            continue
        try:
            daily = client.fetch_daily_open_interest(symbol, start_dt, end_dt)
            hourly = client.fetch_open_interest_history(
                symbol, start_dt, end_dt + timedelta(hours=23)
            )
        except OkxInstrumentNotFoundError as exc:
            left_out[instrument_id] = f"venue does not serve {symbol} (code {exc.code})"
            continue
        observations = _observations(
            [(r.bar_open + timedelta(days=1), float(r.open_interest_usd)) for r in daily]
            + [(r.bar_open + timedelta(hours=1), float(r.open_interest_usd)) for r in hourly]
        )
        stored = {
            o.timestamp: o.value
            for o in read_full_series(ctx.store, instrument_id, OPEN_INTEREST_USD)
        }
        tail = max(stored, default=None)
        insert_through = max(tail, scheduled_reach) if tail else None
        missing = [
            o
            for o in observations
            if o.timestamp not in stored and insert_through and o.timestamp <= insert_through
        ]
        already = sum(1 for o in observations if o.timestamp in stored)
        if not stored:
            left_out[instrument_id] = "no stored series (run after its first scheduled ingest)"
        elif not observations:
            left_out[instrument_id] = "no venue history in the window"
        differing = sum(
            1
            for o in observations
            if o.timestamp in stored and not isclose(o.value, stored[o.timestamp], rel_tol=1e-6)
        )
        # The message carries the numbers: the CLI drops unlisted ``extra`` keys.
        logger.info(
            "okx_oi_backfill instrument=%s dry_run=%s fetched=%d first=%s last=%s "
            "to_insert=%d already_stored=%d stored_differs=%d not_older_than_tail=%d",
            instrument_id,
            ctx.dry_run,
            len(observations),
            observations[0].timestamp.date() if observations else None,
            observations[-1].timestamp.date() if observations else None,
            len(missing),
            already,
            differing,
            len(observations) - len(missing) - already,
        )
        if ctx.dry_run or not missing:
            continue
        earliest, latest = write_field_series(
            ctx.store, instrument_id, OPEN_INTEREST_USD, missing, mode=ctx.write_mode
        )
        write_availability(
            ctx.catalog,
            AvailabilityWrite(
                field_name=OPEN_INTEREST_USD,
                instrument_id=instrument_id,
                client=CLIENT_OKX_DERIVATIVES,
                earliest_obs=earliest.date() if earliest else None,
                latest_obs=latest.date() if latest else None,
                status=AvailabilityStatus.CACHED,
                fetch_field_id=VENUE_OI_FETCH_FIELD_ID,
            ),
        )
        written.append(instrument_id)
    if left_out:
        detail = "; ".join(f"{i}: {reason}" for i, reason in left_out.items())
        logger.error("okx_oi_backfill left out %s", detail)
        raise OkxOiBackfillIncompleteError(detail)
    return tuple(written)


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam."""
    if request.window is None:
        raise ValueError("okx-derivatives ingestion requires an explicit window")
    window = OkxDerivativesWindow(tuple(request.instruments), *request.window)
    if ctx.write_mode is FieldSeriesWriteMode.INSERT_MISSING:
        ingested = backfill_open_interest(HttpOkxDerivativesClient(), ctx, window)
        field_names: tuple[str, ...] = (OPEN_INTEREST_USD,)
    else:
        ingested = run_okx_derivatives_job(
            client=HttpOkxDerivativesClient(),
            store=ctx.store,
            catalog=ctx.catalog,
            window=window,
            events=ctx.events,
        ).ingested
        field_names = (OPEN_INTEREST_USD, LIQUIDATION_NOTIONAL_USD)
    return build_ingestion_outcome(
        ctx.catalog, client=CLIENT_OKX_DERIVATIVES, field_names=field_names, instruments=ingested
    )
