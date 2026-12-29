"""Gate.io 1h + 15m tokenized-equity perpetual bar ingestion job."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone

from rivus.adapters.gate.catalog_seed import gate_fetch_id_for_symbol
from rivus.adapters.gate.client import GateClient
from rivus.adapters.gate.constant import (
    CLIENT_GATE_BARS,
    GATE_INGEST_FREQUENCIES,
    GATE_PERP_PREFIX,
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
class GateBarsPorts:
    client: GateClient
    backend: StorageBackend
    claim: ClaimFactory = default_claim


def resolve_gate_fetch_id(instrument_id: str) -> str | None:
    """Resolve a catalog symbol (``OPENAI-GATE``) or prefixed id (``gate_perp:OPENAI_USDT``)
    to its ``gate_perp:`` fetch id; returns ``None`` for non-Gate symbols."""
    if instrument_id.startswith(f"{GATE_PERP_PREFIX}:"):
        return instrument_id
    return gate_fetch_id_for_symbol(instrument_id)


def run_gate_bars(
    request: IngestionRequest,
    *,
    ports: GateBarsPorts,
    context: ColdBarsRunContext,
    frequencies: tuple[str, ...] = GATE_INGEST_FREQUENCIES,
) -> IngestionOutcome:
    """Fetch and insert missing Gate.io ``1h`` and ``15m`` bars into cold-store shards."""
    if request.window is None:
        raise ValueError("gate bars ingestion requires an explicit window")
    now, dry_run, events = context.now, context.dry_run, context.events
    first_day, last_day = request.window
    start = datetime.combine(first_day, time.min, tzinfo=timezone.utc)
    end = immutable_end(
        datetime.combine(last_day, time.min, tzinfo=timezone.utc) + timedelta(days=1),
        now,
    )
    if start >= end:
        return IngestionOutcome(
            client=CLIENT_GATE_BARS,
            field_names=(),
            instruments_ingested=(),
            observations_written=0,
        )

    ingested: list[str] = []
    skipped_other: list[str] = []
    total_added = 0
    for symbol in request.instruments:
        fetch_id = resolve_gate_fetch_id(symbol)
        if fetch_id is None:
            skipped_other.append(symbol)
            continue
        symbol_added = 0
        for frequency in frequencies:
            records = ports.client.get_historical_candle_records(
                fetch_id, start, end, frequency, now=now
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
                        "event": "gate_bars_ingested",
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
            "gate_bars_skip_other_venue",
            extra={"client": CLIENT_GATE_BARS, "count": len(skipped_other)},
        )
    return IngestionOutcome(
        client=CLIENT_GATE_BARS,
        field_names=(),
        instruments_ingested=tuple(ingested),
        observations_written=total_added,
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Production runner for the ``gate_bars`` ingestion source."""
    return run_gate_bars(
        request,
        ports=GateBarsPorts(
            client=GateClient(),
            backend=cold_store_backend(),
            claim=default_claim,
        ),
        context=ColdBarsRunContext(
            now=datetime.now(timezone.utc),
            dry_run=ctx.dry_run,
            events=ctx.events,
        ),
    )
