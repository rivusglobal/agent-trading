"""Funding Rate Fetcher — OKX funding settlements with a local Parquet cache.

Settlements are every 8 h (00/08/16 UTC) and a rate applies to the NEXT 8 h period.
A positive rate means longs pay shorts.
"""

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import pandas as pd

from rivus.core.market_data.funding_types import FundingRate, FundingSettlementsSource
from rivus.core.market_data.hooks.live_fetch_hook import BAR_NO_BACKFILL_ENV, process_egress
from rivus.core.market_data.paths import get_trading_bot_root

logger = logging.getLogger(__name__)


class FundingRateFetcher:
    """Serves OKX funding settlements from a local cache, filled from ``settlements`` on a miss."""

    def __init__(self, settlements: FundingSettlementsSource, cache_dir: Optional[str] = None):
        self._cache_dir = cache_dir or str(
            get_trading_bot_root() / "cache" / "historical" / "funding"
        )
        Path(self._cache_dir).mkdir(parents=True, exist_ok=True)
        self._settlements = settlements

    def _cache_key(self, okx_inst_id: str, start: datetime, end: datetime) -> str:
        s = start.strftime("%Y%m%d%H")
        e = end.strftime("%Y%m%d%H")
        safe_inst = okx_inst_id.replace("-", "_")
        return f"funding_{safe_inst}_{s}_{e}.parquet"

    def _cache_path(self, okx_inst_id: str, start: datetime, end: datetime) -> str:
        return os.path.join(self._cache_dir, self._cache_key(okx_inst_id, start, end))

    def is_cached(self, instrument_id: str, start: datetime, end: datetime) -> bool:
        """True iff a cached parquet exists for ``(instrument_id, start, end)``."""
        okx_inst_id = self._parse_okx_inst_id(instrument_id)
        return os.path.exists(self._cache_path(okx_inst_id, start, end))

    def fetch_funding_rates(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        use_cache: bool = True,
    ) -> List[FundingRate]:
        """Fetch funding rate history for an instrument (UTC datetimes, local Parquet cache)."""
        # Extract OKX instrument ID from our internal format
        okx_inst_id = self._parse_okx_inst_id(instrument_id)

        # Try cache first
        cache_path = self._cache_path(okx_inst_id, start, end)
        if use_cache and os.path.exists(cache_path):
            logger.info("Funding rate cache hit: %s", cache_path)
            return self._load_from_parquet(cache_path)

        if not process_egress().open:
            raise FileNotFoundError(
                f"Funding rate parquet not found for {okx_inst_id!r} at {cache_path} and "
                "funding backfill is disabled in this sandboxed process "
                f"({BAR_NO_BACKFILL_ENV}=1). The trusted parent must prewarm the "
                "funding cache before spawning this child."
            )

        logger.info(
            "Reading funding settlements: %s from %s to %s",
            okx_inst_id,
            start.date(),
            end.date(),
        )
        rates = list(self._settlements(f"okx_perp:{okx_inst_id}", start, end))

        # Cache result
        if rates and use_cache:
            self._save_to_parquet(rates, cache_path)
            logger.info("Cached %d funding rates to %s", len(rates), cache_path)

        return rates

    def fetch_funding_rates_1h(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        use_cache: bool = True,
    ) -> List[FundingRate]:
        """Fetch funding rates and forward-fill to 1h granularity."""
        rates_8h = self.fetch_funding_rates(instrument_id, start, end, use_cache)
        if not rates_8h:
            return []

        # Build a pandas Series for forward-fill interpolation
        timestamps = [r.timestamp for r in rates_8h]
        values = [r.rate for r in rates_8h]
        sr = pd.Series(values, index=pd.DatetimeIndex(timestamps))

        # Create 1h index spanning the full range
        idx_1h = pd.date_range(start=start, end=end, freq="1h", tz=timezone.utc)
        # Forward-fill 8h rates into 1h slots. bfill() handles early timestamps
        # before the first available settlement (e.g., start < first funding time).
        sr_1h = sr.reindex(sr.index.union(idx_1h)).ffill()
        sr_1h = sr_1h.reindex(idx_1h).ffill().bfill()

        result = []
        for ts, rate in sr_1h.items():
            if pd.notna(rate):
                result.append(FundingRate(timestamp=ts.to_pydatetime(), rate=float(rate)))

        return result

    def _parse_okx_inst_id(self, instrument_id: str) -> str:
        """Extract OKX instrument ID from internal format."""
        if ":" in instrument_id:
            return instrument_id.split(":", 1)[1]
        return instrument_id

    def _save_to_parquet(self, rates: List[FundingRate], path: str) -> None:
        """Save funding rates to Parquet file."""
        df = pd.DataFrame([{"timestamp": r.timestamp, "rate": r.rate} for r in rates])
        df.to_parquet(path, index=False)

    def _load_from_parquet(self, path: str) -> List[FundingRate]:
        """Load funding rates from Parquet file."""
        df = pd.read_parquet(path)
        rates = []
        for _, row in df.iterrows():
            ts = row["timestamp"]
            if not isinstance(ts, datetime):
                ts = pd.Timestamp(ts).to_pydatetime()
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            rates.append(FundingRate(timestamp=ts, rate=float(row["rate"])))
        rates.sort(key=lambda r: r.timestamp)
        return rates
