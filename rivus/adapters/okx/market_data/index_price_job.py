"""OKX 24/7 1h ``index_price`` ingestion job (WINDOW / BACKFILL_AND_DAILY).

Covers OKX ``tokenized_equity`` and ``commodity_perp`` SWAPs using zero-spend public REST
``/api/v5/public/instruments?instType=SWAP`` (to resolve each instrument's ``uly``),
``/api/v5/market/index-candles`` (recent hours), and ``/api/v5/market/history-index-candles``
(historical depth).

For an inclusive UTC date window ``[start, end]``, the job fetches sealed 1h candles whose
bar-close availability timestamp ``bar_open + 1h`` lies in ``[start 00:00Z, end 23:00Z]`` (i.e.
bar-open instants in ``[start 00:00Z - 1h, end 22:00Z]``). That captures the prior day's
``23:00..00:00Z`` candle closing at ``start 00:00Z`` while keeping every stored observation's UTC
date inside ``[start, end]`` with zero bleed into ``end + 1`` and exact 1-to-1 slot alignment
against OKX 1h OHLCV bars in :class:`FieldStore`.

Unservable instruments (tokenized-equity SPOT rows, non-OKX venues, or OKX 51001/51014 delisted
indices) classify as :class:`SourceCannotServeInstrumentError` (raised immediately on a
single-instrument entry or when every instrument in a batch is unservable, skipped cleanly in a
mixed batch). Real per-instrument faults are isolated and surfaced in ``events``; if every
attempted instrument fails with a real fault, :class:`OkxIndexPriceNothingUsableError` is raised.
Throttles and write contention/divergence (``NOT_A_UNIT_SKIP_ERRORS`` + ``OkxRateLimitError``)
propagate directly to the executor.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone

from rivus.adapters.okx.derivatives_client import (
    OkxInstrumentNotFoundError,
    OkxRateLimitError,
)
from rivus.adapters.okx.index_price_client import (
    HttpOkxIndexPriceClient,
    OkxIndexCandle,
    OkxIndexPriceClient,
)
from rivus.adapters.okx.market_data.index_price_source import (
    CLIENT_OKX_INDEX_PRICE,
    OKX_INDEX_PRICE_CLI_NAME,
    VENUE_INDEX_PRICE_FETCH_FIELD_ID,
    index_price_field_definition,
)
from rivus.core.market_data.catalog.canonical import canonical_field_instrument_id
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fields.constant import INDEX_PRICE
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
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    read_full_series,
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

_BAR_DURATION = timedelta(hours=1)
_MAX_SKIPPED_IN_EVENT = 50


class OkxIndexPriceNothingUsableError(RuntimeError):
    """Every supported instrument failed -- there is nothing usable to report as ingested."""


@dataclass(frozen=True)
class OkxIndexPriceRun:
    """Instruments written (or dry-run inspected) and instruments skipped on real faults."""

    ingested: tuple[str, ...]
    skipped: dict[str, str]


def _observations_from_candles(
    candles: list[OkxIndexCandle],
    *,
    close_start: datetime,
    close_end: datetime,
    uly: str,
) -> list[FieldObservation]:
    by_close: dict[datetime, float] = {}
    for candle in candles:
        if candle.bar_close < close_start or candle.bar_close > close_end:
            continue
        value = float(candle.close)
        if not math.isfinite(value) or value <= 0.0:
            continue
        existing = by_close.get(candle.bar_close)
        if existing is not None and existing != value:
            raise ValueError(
                f"Conflicting duplicate OKX index_price observation for {uly} at "
                f"{candle.bar_close.isoformat()}: {existing} vs {value}"
            )
        by_close[candle.bar_close] = value
    return [FieldObservation(timestamp=ts, value=by_close[ts]) for ts in sorted(by_close)]


def _persist_or_log_observations(
    *,
    scope: FieldJobScope,
    canonical: str,
    uly: str,
    observations: list[FieldObservation],
    dry_run: bool,
) -> None:
    if dry_run:
        stored_timestamps = {
            obs.timestamp for obs in read_full_series(scope.store, canonical, INDEX_PRICE)
        }
        to_insert = sum(1 for obs in observations if obs.timestamp not in stored_timestamps)
        already_stored = len(observations) - to_insert
        logger.info(
            "okx_index_price_dry_run instrument=%s uly=%s start=%s end=%s fetched=%d "
            "first=%s last=%s to_insert=%d already_stored=%d",
            canonical,
            uly,
            scope.start.isoformat(),
            scope.end.isoformat(),
            len(observations),
            observations[0].timestamp.isoformat() if observations else None,
            observations[-1].timestamp.isoformat() if observations else None,
            to_insert,
            already_stored,
            extra={
                "client": CLIENT_OKX_INDEX_PRICE,
                "instrument_id": canonical,
                "field_name": INDEX_PRICE,
                "start": scope.start.isoformat(),
                "end": scope.end.isoformat(),
            },
        )
        return
    if not observations:
        logger.info(
            "okx_index_price_empty_window",
            extra={
                "client": CLIENT_OKX_INDEX_PRICE,
                "instrument_id": canonical,
                "field_name": INDEX_PRICE,
                "start": scope.start.isoformat(),
                "end": scope.end.isoformat(),
            },
        )
        return
    earliest_ts, latest_ts = write_field_series(
        scope.store,
        canonical,
        INDEX_PRICE,
        observations,
        mode=scope.write_mode,
    )
    write_availability(
        scope.catalog,
        AvailabilityWrite(
            field_name=INDEX_PRICE,
            instrument_id=canonical,
            client=CLIENT_OKX_INDEX_PRICE,
            earliest_obs=earliest_ts.date() if earliest_ts else None,
            latest_obs=latest_ts.date() if latest_ts else None,
            status=(
                AvailabilityStatus.UNAVAILABLE if latest_ts is None else AvailabilityStatus.CACHED
            ),
            fetch_field_id=VENUE_INDEX_PRICE_FETCH_FIELD_ID,
        ),
    )
    logger.info(
        "okx_index_price_instrument_done",
        extra={
            "client": CLIENT_OKX_INDEX_PRICE,
            "instrument_id": canonical,
            "field_name": INDEX_PRICE,
            "observations": len(observations),
            "start": scope.start.isoformat(),
            "end": scope.end.isoformat(),
        },
    )


def _finalize_run(
    *,
    ingested: list[str],
    skipped: dict[str, str],
    unavailable: list[SourceCannotServeInstrumentError],
    attempted: int,
    events: list[dict[str, object]],
) -> OkxIndexPriceRun:
    if skipped:
        events.append(
            {
                "event": "okx_index_price_ingest",
                "ingested_count": len(ingested),
                "skipped_instruments": dict(list(skipped.items())[:_MAX_SKIPPED_IN_EVENT]),
                "skipped_instrument_count": len(skipped),
            }
        )
    if not ingested:
        if attempted and skipped:
            detail = ", ".join(f"{i}: {r}" for i, r in skipped.items())
            raise OkxIndexPriceNothingUsableError(f"every supported instrument failed ({detail})")
        if unavailable:
            raise unavailable[0]
    return OkxIndexPriceRun(ingested=tuple(ingested), skipped=skipped)


def run_okx_index_price_job(
    *,
    client: OkxIndexPriceClient,
    scope: FieldJobScope,
    events: list[dict[str, object]],
    dry_run: bool = False,
) -> OkxIndexPriceRun:
    """Run OKX 1h ``index_price`` ingestion over ``scope``.

    Honours ``scope.write_mode`` (``APPEND_NEWER``, ``INSERT_MISSING``, ``PREPEND_OLDER``). When
    ``dry_run`` is ``True``, fetches and logs planned insert counts without writing to the field
    store or catalog.
    """
    if scope.end < scope.start:
        raise ValueError(
            f"{OKX_INDEX_PRICE_CLI_NAME} end ({scope.end.isoformat()}) precedes start "
            f"({scope.start.isoformat()})"
        )

    if not dry_run:
        register_definitions(scope.catalog, [index_price_field_definition()])

    close_start = datetime.combine(scope.start, time.min, tzinfo=timezone.utc)
    close_end = datetime.combine(scope.end, time(23, 0), tzinfo=timezone.utc)
    fetch_start = close_start - _BAR_DURATION
    fetch_end = close_end - _BAR_DURATION

    ingested: list[str] = []
    skipped: dict[str, str] = {}
    unavailable: list[SourceCannotServeInstrumentError] = []
    attempted = 0
    instruments = tuple(scope.instruments)

    for instrument_id in instruments:
        canonical = canonical_field_instrument_id(instrument_id)
        uly = client.resolve_uly(canonical)
        if uly is None:
            error = SourceCannotServeInstrumentError(
                client=CLIENT_OKX_INDEX_PRICE,
                instrument_id=instrument_id,
                reason=(
                    f"{canonical} is not a live OKX tokenized_equity or commodity_perp SWAP "
                    "(no index uly)"
                ),
            )
            if len(instruments) == 1:
                raise error
            unavailable.append(error)
            logger.info(
                "okx_index_price_instrument_unavailable",
                extra={"instrument_id": canonical, "reason": "unmapped_swap_uly"},
            )
            continue

        attempted += 1
        try:
            candles = client.fetch_index_candles(uly, fetch_start, fetch_end)
            observations = _observations_from_candles(
                candles, close_start=close_start, close_end=close_end, uly=uly
            )
            _persist_or_log_observations(
                scope=scope,
                canonical=canonical,
                uly=uly,
                observations=observations,
                dry_run=dry_run,
            )
        except NOT_A_UNIT_SKIP_ERRORS + (OkxRateLimitError,):
            raise
        except OkxInstrumentNotFoundError as exc:
            error = SourceCannotServeInstrumentError(
                client=CLIENT_OKX_INDEX_PRICE,
                instrument_id=instrument_id,
                reason=f"OKX does not serve index {uly} (code {exc.code})",
            )
            error.__cause__ = exc
            if len(instruments) == 1:
                raise error from exc
            unavailable.append(error)
            logger.info(
                "okx_index_price_instrument_unavailable",
                extra={"instrument_id": canonical, "reason": f"okx_code_{exc.code}"},
            )
            continue
        except SOURCE_ISOLATED_ERRORS as exc:
            skipped[canonical] = stored_class_name(exc)
            logger.warning(
                "okx_index_price_instrument_skipped",
                extra={"instrument_id": canonical, "reason": skipped[canonical]},
            )
            continue
        ingested.append(canonical)

    return _finalize_run(
        ingested=ingested,
        skipped=skipped,
        unavailable=unavailable,
        attempted=attempted,
        events=events,
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Adapter into the :class:`~.source_manifest.IngestionSource` runner seam."""
    scope = windowed_job_scope(OKX_INDEX_PRICE_CLI_NAME, request, ctx, write_mode=ctx.write_mode)
    client = ctx.clients.get(ClientKey.SWAP_INDEX_PRICE, HttpOkxIndexPriceClient)
    run = run_okx_index_price_job(
        client=client,
        scope=scope,
        events=ctx.events,
        dry_run=ctx.dry_run,
    )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_OKX_INDEX_PRICE,
        field_names=(INDEX_PRICE,),
        instruments=run.ingested,
    )
