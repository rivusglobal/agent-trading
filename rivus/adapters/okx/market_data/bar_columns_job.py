"""One-time enrichment source: fill ``quote_volume``/``base_volume`` of EXISTING OKX 1h bars.

Same engine as :mod:`.okx_bars_job` in ``join_columns`` mode: sets the two columns only where
null, after asserting stored OHLC equals the API exactly and volume to a relative 1e-12 in the
unit the month is stored in. ``IngestionRequest`` carries no mode, so this is its own source
rather than a flag on ``okx_bars``. Always ``MANUAL_ONLY``: once the forward ingestion writes the
columns on every new bar, a recurring join has nothing to do.
"""

from __future__ import annotations

from rivus.adapters.okx.bar_range_backfill.request import Mode
from rivus.adapters.okx.market_data.bars_job import run_production
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
)


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    return run_production(Mode.JOIN_COLUMNS, request, ctx)
