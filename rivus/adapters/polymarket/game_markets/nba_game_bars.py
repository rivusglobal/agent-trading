"""Ensure the bars of the NBA games a universe filter would otherwise exclude for lack of them."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING, Mapping

from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.constant import CLIENT_VENUE_NBA
from rivus.core.market_data.bars.ensure.ensure import ensure
from rivus.core.market_data.bars.ensure.fetcher import Fetcher
from rivus.core.market_data.bars.ensure.types import NbaGameBarsRequest, Outcomes
from rivus.core.market_data.bars.ensure.vendor_text import clean_vendor_text

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend

logger = logging.getLogger(__name__)


def ensure_nba_game_bars(
    request: NbaGameBarsRequest,
    ensurers: Mapping[str, Fetcher],
    backend: "StorageBackend",
    as_of: datetime,
) -> Outcomes:
    """Ensure each ``polymarket_nba:`` game over the window; log every game that stays without bars.

    A game the source cannot supply is excluded by the filter's own gate afterwards (one ERROR
    line here names client, instrument, window and fetch time); the filter fails the job when no
    game remains. Transport errors and an in-lag window propagate.
    """
    window_start, window_end = request.window_start, request.window_end
    requests = [
        BarEnsureRequest(
            CLIENT_VENUE_NBA, instrument_id, request.frequency, window_start, window_end
        )
        for instrument_id in request.instrument_ids
    ]
    report = ensure(requests, ensurers, backend, as_of)
    for result in report.failed():
        logger.error(
            "nba_game_excluded_source_empty",
            extra={
                "client": result.request.client,
                "instrument_id": result.request.instrument_id,
                "window": f"{window_start.isoformat()}..{window_end.isoformat()}",
                "fetched_at": None if result.fetched_at is None else result.fetched_at.isoformat(),
                "status": result.status.value,
                "detail": clean_vendor_text(result.detail),
            },
        )
    return report
