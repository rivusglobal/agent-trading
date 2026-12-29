"""FundingRateClient — high-level OKX funding rate client with FundingBar output."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import TYPE_CHECKING, List, Optional

from rivus.adapters.okx.descriptor import OKX_FUNDING_BUCKET
from rivus.adapters.okx.funding_rate_fetcher import FundingRateFetcher
from rivus.core.market_data.funding_types import FundingBar, FundingSettlementsSource

if TYPE_CHECKING:
    from rivus.core.market_data.closure.adapters import FundingCachePrewarm
    from rivus.core.market_data.fetch.governor import JobRequestGovernor

logger = logging.getLogger(__name__)

# Mirrors RIVUS_BASKET_CACHE_ROOT's role for BasketClient: when set (by the
# sandboxed backtest child, wired in
# rivus/application/backtesting/bounded/strategy_backtest.py),
# a FundingRateClient constructed with cache_dir=None points at the parent's
# pre-warmed scratch cache instead of the cwd-relative default.
_FUNDING_CACHE_ROOT_ENV = "RIVUS_FUNDING_CACHE_ROOT"


class FundingRateClient:
    """High-level client for OKX funding rate history."""

    def __init__(
        self, settlements: FundingSettlementsSource, cache_dir: Optional[str] = None
    ) -> None:
        if cache_dir is not None:
            resolved_cache_dir = cache_dir
        else:
            explicit_env = (os.environ.get(_FUNDING_CACHE_ROOT_ENV) or "").strip()
            resolved_cache_dir = explicit_env or os.path.join(os.getcwd(), "state", "funding_rates")
        self._fetcher = FundingRateFetcher(settlements, cache_dir=resolved_cache_dir)

    def is_cached(self, instrument_id: str, start: datetime, end: datetime) -> bool:
        """True iff ``get_funding_rates`` would serve ``(instrument_id, start, end)``
        from cache with zero network I/O (a pure cache hit)."""
        return self._fetcher.is_cached(instrument_id, start, end)

    def get_funding_rates(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        use_cache: bool = True,
    ) -> List[FundingBar]:
        """Return 1h forward-filled funding rates over ``start``..``end`` (UTC).

        ``instrument_id`` may be ``okx_perp:BTC-USDT-SWAP`` or the raw ``BTC-USDT-SWAP``.
        ``use_cache`` uses the local Parquet cache.
        """
        rates_1h = self._fetcher.fetch_funding_rates_1h(
            instrument_id=instrument_id,
            start=start,
            end=end,
            use_cache=use_cache,
        )

        return [
            FundingBar(
                timestamp=r.timestamp,
                instrument_id=instrument_id,
                funding_rate=r.rate,
            )
            for r in rates_1h
        ]


def funding_cache_prewarm(settlements: FundingSettlementsSource) -> FundingCachePrewarm:
    """The closure's funding staging over ``settlements``, the validated charged-funding source,
    into the run's own cache.

    It raises ``RuntimeError`` when the source holds zero settlements for an instrument in the
    window (an empty result is never written, so it would surface later as an opaque cache miss
    inside the isolated child). When a ``governor`` is given, an instrument whose staging is not
    yet cached is paced by the ``OKX_FUNDING`` venue rate limiter BEFORE the read; pacing only
    delays, there is no request-count ceiling.
    """

    def prewarm(
        instrument_ids: List[str],
        start: datetime,
        end: datetime,
        *,
        funding_root: str,
        governor: "JobRequestGovernor | None" = None,
    ) -> None:

        client = FundingRateClient(settlements, cache_dir=funding_root)
        for instrument_id in instrument_ids:
            if governor is not None and not client.is_cached(instrument_id, start, end):
                governor.charge(OKX_FUNDING_BUCKET)
            bars = client.get_funding_rates(instrument_id, start, end, use_cache=True)
            if not bars:
                raise RuntimeError(
                    f"funding prewarm: no funding settlements stored for "
                    f"{instrument_id!r} in [{start.isoformat()}, {end.isoformat()}]. "
                    "The sandboxed child cannot fetch this data itself under network "
                    "isolation."
                )
            logger.info(
                "funding_prewarm_complete",
                extra={"instrument_id": instrument_id, "n_bars": len(bars)},
            )

    return prewarm
