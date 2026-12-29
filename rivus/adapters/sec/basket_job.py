"""SEC N-PORT-P ETF baskets published to the cold store as source ``nport_basket``.

``IngestionRequest.instruments`` are ETF ids, bare or prefixed; the window is the
filing-date window. A failed publish fails only that ETF's entry. The schedule
publishes SPY only: unmeasured QQQ/IWM/DIA constituents that cannot be resolved
would fail the daily run.
"""

from __future__ import annotations

import logging
import math
from datetime import date

from rivus.adapters.sec.basket_publisher import publish_basket
from rivus.adapters.sec.nport_basket_source import PREFIX
from rivus.adapters.sec.sp500_membership import publish_sp500_membership
from rivus.core.contracts.rivus_constant import SP500_INDEX_ID
from rivus.core.market_data.bars.ensure.deadline import EnsureDeadline
from rivus.core.market_data.baskets.client import BasketClient, get_storage_backend
from rivus.core.market_data.baskets.publish_targets import BasketPublishTargets
from rivus.core.market_data.baskets.types import BasketPublishRequest
from rivus.core.market_data.fields.ingestion.constant import CLIENT_NPORT_BASKET
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
)

logger = logging.getLogger(__name__)


def prefixed(instrument_id: str) -> str:
    return instrument_id if instrument_id.startswith(PREFIX) else f"{PREFIX}{instrument_id}"


def run_nport_basket(request: IngestionRequest, *, today: date) -> IngestionOutcome:
    if request.window is None:
        raise ValueError("nport_basket requires a window.")
    start, end = request.window
    client = BasketClient()
    backend = get_storage_backend()
    ingested: list[str] = []
    snapshots = 0
    for instrument_id in request.instruments:
        result = publish_basket(
            BasketPublishRequest(
                etf_instrument_id=prefixed(instrument_id),
                start=start,
                end=end,
                today=today,
                deadline=EnsureDeadline.after(math.inf),
            ),
            BasketPublishTargets(client=client, backend=backend),
        )
        ingested.append(instrument_id)
        snapshots += result.filings_new
    return IngestionOutcome(
        client=CLIENT_NPORT_BASKET,
        field_names=(),
        instruments_ingested=tuple(ingested),
        observations_written=snapshots,
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """The daily run: SPY's N-PORT holdings, then the S&P 500 list even if N-PORT failed."""
    try:
        return run_nport_basket(request, today=date.today())
    finally:
        if SP500_INDEX_ID in {prefixed(i) for i in request.instruments}:
            publish_sp500_membership(BasketClient(), get_storage_backend())
