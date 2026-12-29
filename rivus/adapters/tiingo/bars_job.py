"""Keeps the stored 1h and 1d Tiingo bars of the marked US names complete.

Scope is the catalog's 1h ingest marks, one name at a time. Each run asks the bar window ensure
for the whole history (``TIINGO_IEX_HISTORY_START`` to now), whatever window was planned: it
fetches only what the coverage ledger does not hold, so a short series gets its older bars and a
complete one only its new day. Daily bars are ensured with the hourly ones so that a split
restates both in the same run.

The series is ``us_equity:SYM``, the one a bare name resolves to. It is pinned to Tiingo before
the fetch (an unpinned 1h series would ask yfinance first, which keeps two years); a series
another vendor already serves fails loudly.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from rivus.adapters.tiingo.bars_source import TIINGO_BARS_COVERAGE
from rivus.adapters.tiingo.constant import (
    CLIENT_TIINGO_BARS,
    TIINGO_BAR_FREQUENCIES,
    TIINGO_IEX_HISTORY_START,
)
from rivus.core.market_data.bars.coverage_holes import window_coverage
from rivus.core.market_data.bars.ensure.outcome import OutcomeStatus
from rivus.core.market_data.bars.provider import prewarm_bar_cache
from rivus.core.market_data.bars.provider_errors import _default_bar_root
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    GENERIC_US_EQUITY_PREFIX,
    TIINGO_IEX,
    TIINGO_PAID_PLAN_CONFIRMED,
)
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.catalog.seed_data import load_us_equity_seed
from rivus.core.market_data.fetch.governor import JobRequestGovernor
from rivus.core.market_data.fields.ingestion.coverage import (
    CatalogInstrumentSnapshot,
    resolve_marked_ids,
)
from rivus.core.market_data.fields.ingestion.errors import (
    BarBackfillError,
    UnmarkedInstrumentsError,
)
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
)
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.market_data.series.vendor_pin import pin_series_vendor
from rivus.core.research.features.bar.types import BarPrewarmRequest

logger = logging.getLogger(__name__)


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """Production runner for the ``tiingo_bars`` ingestion source."""
    if not TIINGO_PAID_PLAN_CONFIRMED:
        logger.warning("tiingo_bars_off_paid_plan_unconfirmed")
        return IngestionOutcome(
            client=CLIENT_TIINGO_BARS,
            field_names=(),
            instruments_ingested=(),
            observations_written=0,
        )
    now = datetime.now(timezone.utc)
    snapshot = CatalogInstrumentSnapshot(
        lister=ctx.ports.instrument_lister, mark_lister=ctx.ports.mark_lister
    )
    marked = resolve_marked_ids(
        CLIENT_TIINGO_BARS, TIINGO_BARS_COVERAGE, snapshot, now.date()
    ).admitted
    allowed = tuple(i for i in request.instruments if i in marked)
    skipped = [i for i in request.instruments if i not in marked]
    if request.instruments and not allowed:
        raise UnmarkedInstrumentsError(
            f"{CLIENT_TIINGO_BARS}: none of {skipped} carries a 1h ingest mark"
        )
    if skipped:
        logger.info("tiingo_bars_skip_unmarked_symbols", extra={"instrument_ids": skipped})
    listing_dates = {
        i.instrument_id: i.listing_date for i in snapshot.instruments_for(AssetClass.US_EQUITY)
    }
    fetch_symbols = {entry.symbol: entry.fetch_symbol for entry in load_us_equity_seed()}
    window = (TIINGO_IEX_HISTORY_START, now)
    ensured = 0
    for symbol in allowed:
        fetch_id = f"{GENERIC_US_EQUITY_PREFIX}:{fetch_symbols[symbol]}"
        for frequency in TIINGO_BAR_FREQUENCIES:
            if ctx.dry_run:
                holes = window_coverage(
                    fetch_id, frequency, window, now, listing_date=listing_dates[symbol]
                ).holes
                found = {
                    "instrument_id": fetch_id,
                    "frequency": frequency,
                    "holes": [[str(h.start), str(h.end)] for h in holes],
                }
                logger.info("tiingo_bars_dry_run", extra=found)
                ctx.events.append({"event": "tiingo_bars_dry_run", **found})
                continue
            pin_series_vendor(SeriesId(fetch_id, frequency), str(TIINGO_IEX))
            status = prewarm_bar_cache(
                BarPrewarmRequest(
                    [fetch_id],
                    frequency,
                    window,
                    {fetch_id: None},
                    {fetch_id: listing_dates[symbol]},
                ),
                bar_root=_default_bar_root(),
                governor=JobRequestGovernor(),
            )[fetch_id]
            if status is OutcomeStatus.FAILED:
                raise BarBackfillError(f"{fetch_id} {frequency}: the vendor's history has a hole")
            ensured += 1
    return IngestionOutcome(
        client=CLIENT_TIINGO_BARS,
        field_names=(),
        instruments_ingested=allowed,
        observations_written=ensured,
    )
