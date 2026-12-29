"""Hyperliquid crypto and tokenized-equity perpetual bar ingestion job."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone

from rivus.adapters.hyperliquid.catalog_seed import (
    hyperliquid_fetch_id_for_symbol,
    hyperliquid_listing_date,
    is_hyperliquid_crypto_perp,
)
from rivus.adapters.hyperliquid.client import HyperliquidClient
from rivus.adapters.hyperliquid.constant import (
    CLIENT_HYPERLIQUID_BARS,
    HYPERLIQUID_CRYPTO_PERP_INGEST_FREQUENCIES,
    HYPERLIQUID_INGEST_FREQUENCIES,
    HYPERLIQUID_PERP_PREFIX,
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
class HyperliquidBarsPorts:
    client: HyperliquidClient
    backend: StorageBackend
    claim: ClaimFactory = default_claim


def resolve_hyperliquid_fetch_id(instrument_id: str) -> str | None:
    """Resolve a catalog symbol (``BTC-HL``, ``OPENAI-HL``) or prefixed id
    (``hyperliquid_perp:BTC``, ``hyperliquid_perp:io:OAI``) to its ``hyperliquid_perp:`` fetch id;
    returns ``None`` for non-Hyperliquid symbols."""
    if instrument_id.startswith(f"{HYPERLIQUID_PERP_PREFIX}:"):
        return instrument_id
    return hyperliquid_fetch_id_for_symbol(instrument_id)


def _ingest_frequencies_for(fetch_id: str, override: tuple[str, ...] | None) -> tuple[str, ...]:
    if override is not None:
        return override
    if is_hyperliquid_crypto_perp(fetch_id):
        return HYPERLIQUID_CRYPTO_PERP_INGEST_FREQUENCIES
    return HYPERLIQUID_INGEST_FREQUENCIES


def run_hyperliquid_bars(
    request: IngestionRequest,
    *,
    ports: HyperliquidBarsPorts,
    context: ColdBarsRunContext,
    frequencies: tuple[str, ...] | None = None,
) -> IngestionOutcome:
    """Fetch and insert missing Hyperliquid perpetual bars into cold-store shards."""
    if request.window is None:
        raise ValueError("hyperliquid bars ingestion requires an explicit window")
    now, dry_run, events = context.now, context.dry_run, context.events
    first_day, last_day = request.window
    start = datetime.combine(first_day, time.min, tzinfo=timezone.utc)
    end = immutable_end(
        datetime.combine(last_day, time.min, tzinfo=timezone.utc) + timedelta(days=1),
        now,
    )
    if start >= end:
        return IngestionOutcome(
            client=CLIENT_HYPERLIQUID_BARS,
            field_names=(),
            instruments_ingested=(),
            observations_written=0,
        )

    ingested: list[str] = []
    skipped_other: list[str] = []
    total_added = 0
    for symbol in request.instruments:
        fetch_id = resolve_hyperliquid_fetch_id(symbol)
        if fetch_id is None:
            skipped_other.append(symbol)
            continue
        listing = hyperliquid_listing_date(fetch_id)
        effective_start = (
            max(start, datetime.combine(listing, time.min, tzinfo=timezone.utc))
            if listing is not None
            else start
        )
        if effective_start >= end:
            continue
        symbol_added = 0
        for frequency in _ingest_frequencies_for(fetch_id, frequencies):
            records = ports.client.get_historical_candle_records(
                fetch_id, effective_start, end, frequency
            )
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
                        "event": "hyperliquid_bars_ingested",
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
            "hyperliquid_bars_skip_other_venue",
            extra={"client": CLIENT_HYPERLIQUID_BARS, "count": len(skipped_other)},
        )
    return IngestionOutcome(
        client=CLIENT_HYPERLIQUID_BARS,
        field_names=(),
        instruments_ingested=tuple(ingested),
        observations_written=total_added,
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Production runner for the ``hyperliquid_bars`` ingestion source."""
    return run_hyperliquid_bars(
        request,
        ports=HyperliquidBarsPorts(
            client=HyperliquidClient(),
            backend=cold_store_backend(),
            claim=default_claim,
        ),
        context=ColdBarsRunContext(
            now=datetime.now(timezone.utc),
            dry_run=ctx.dry_run,
            events=ctx.events,
        ),
    )
