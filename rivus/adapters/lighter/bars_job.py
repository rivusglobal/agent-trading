"""Lighter 1h + 15m tokenized-equity perpetual bar ingestion job."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone

from rivus.adapters.lighter.catalog_seed import lighter_fetch_id_for_symbol
from rivus.adapters.lighter.client import LighterClient
from rivus.adapters.lighter.constant import (
    CLIENT_LIGHTER_BARS,
    LIGHTER_INGEST_FREQUENCIES,
    LIGHTER_PERP_PREFIX,
)
from rivus.adapters.local.cold_bar_ingest import (
    ClaimFactory,
    ColdBarsRunContext,
    ColdBarWriteTarget,
    cold_store_backend,
    default_claim,
    immutable_end,
    write_cold_bars_insert_absent,
)
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LighterBarsPorts:
    client: LighterClient
    backend: StorageBackend
    claim: ClaimFactory = default_claim


def resolve_lighter_fetch_id(instrument_id: str) -> str | None:
    """Resolve a catalog symbol (``OPENAI-LIGHTER``) or prefixed id (``lighter_perp:OPENAI``)
    to its ``lighter_perp:`` fetch id; returns ``None`` for non-Lighter symbols."""
    if instrument_id.startswith(f"{LIGHTER_PERP_PREFIX}:"):
        return instrument_id
    return lighter_fetch_id_for_symbol(instrument_id)


def run_lighter_bars(
    request: IngestionRequest,
    *,
    ports: LighterBarsPorts,
    context: ColdBarsRunContext,
    frequencies: tuple[str, ...] = LIGHTER_INGEST_FREQUENCIES,
) -> IngestionOutcome:
    """Fetch and insert missing Lighter ``1h`` and ``15m`` bars into cold-store shards."""
    if request.window is None:
        raise ValueError("lighter bars ingestion requires an explicit window")
    now, dry_run, events = context.now, context.dry_run, context.events
    first_day, last_day = request.window
    start = datetime.combine(first_day, time.min, tzinfo=timezone.utc)
    end = immutable_end(
        datetime.combine(last_day, time.min, tzinfo=timezone.utc) + timedelta(days=1),
        now,
    )
    if start >= end:
        return IngestionOutcome(
            client=CLIENT_LIGHTER_BARS,
            field_names=(),
            instruments_ingested=(),
            observations_written=0,
        )

    ingested: list[str] = []
    skipped_other: list[str] = []
    total_added = 0
    for symbol in request.instruments:
        fetch_id = resolve_lighter_fetch_id(symbol)
        if fetch_id is None:
            skipped_other.append(symbol)
            continue
        symbol_added = 0
        for frequency in frequencies:
            records = ports.client.get_historical_candle_records(fetch_id, start, end, frequency)
            results = write_cold_bars_insert_absent(
                ColdBarWriteTarget(fetch_id, frequency, now=now),
                records,
                backend=ports.backend,
                claim=ports.claim,
                dry_run=dry_run,
            )
            added = sum(r.rows_added for r in results)
            symbol_added += added
            if added:
                events.append(
                    {
                        "event": "lighter_bars_ingested",
                        "instrument_id": fetch_id,
                        "frequency": frequency,
                        "bars_inserted": added,
                        "dry_run": dry_run,
                    }
                )
        ingested.append(symbol)
        total_added += symbol_added
    if skipped_other:
        logger.info(
            "lighter_bars_skip_other_venue",
            extra={"client": CLIENT_LIGHTER_BARS, "count": len(skipped_other)},
        )
    return IngestionOutcome(
        client=CLIENT_LIGHTER_BARS,
        field_names=(),
        instruments_ingested=tuple(ingested),
        observations_written=total_added,
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Production runner for the ``lighter_bars`` ingestion source."""
    return run_lighter_bars(
        request,
        ports=LighterBarsPorts(
            client=LighterClient(),
            backend=cold_store_backend(),
            claim=default_claim,
        ),
        context=ColdBarsRunContext(
            now=datetime.now(timezone.utc),
            dry_run=ctx.dry_run,
            events=ctx.events,
        ),
    )
