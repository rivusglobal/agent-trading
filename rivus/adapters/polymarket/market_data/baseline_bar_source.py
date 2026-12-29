"""OPT-IN approximate historical bars for ``polymarket:`` instruments from Data API v2
``/prices-history``.

Used only when ``RivusConfig.polymarket_data_source == "clob_baseline"``; the default and the
``rivus`` path are unaffected. It trades fidelity for robustness (time-windowed price
requests per contract, no ``/trades`` completeness ceiling or rate-limit/OOM pain).

NOT SUITABLE FOR REAL STRATEGY EVALUATION: ``open == high == low == close`` (one midpoint per
sample, no executed range) and ``volume == 0`` always (never fabricated).

Cache identities carry ``CLOB_BASELINE_SOURCE_VERSION``, never ``TRADE_BAR_SOURCE_VERSION``,
so baseline and trade-aggregated bars can never be read as each other. Every window logs
``polymarket_clob_baseline_bars_used``.

Granularity follows ``POLYMARKET_CLOB_BASELINE_FIDELITY_MINUTES``; sub-minute fails loud. The
venue thins history with age (1m for about a week, 5m for about two months), so an older or
longer window at a fine frequency raises ``PolymarketPriceResolutionError``, never coarser bars.

Timestamps MUST be snapped to the bucket-start grid (``bucket_start_for_timestamp``, last
sample in a bucket wins): samples drift ~56-60s off the minute, and
:func:`densify_trade_bars` matches on exact equality, so un-snapped bars collapse to zero
("Backtest bar history is empty").
"""

from __future__ import annotations

import asyncio
import logging
import math
from datetime import datetime, timezone
from typing import List

from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.adapters.polymarket.market_data.constant import (
    POLYMARKET_CLOB_BASELINE_FIDELITY_MINUTES,
)
from rivus.core.market_data.bars.bar_builder import bucket_start_for_timestamp
from rivus.core.market_data.client import Bar
from rivus.core.prediction_markets.constant import PREDICTION_FREQUENCY_DELTAS
from rivus.core.prediction_markets.contracts.prediction_contract_spec import contract_life_end
from rivus.core.prediction_markets.contracts.spec_registry import PredictionContractSpecRegistry

logger = logging.getLogger(__name__)


class PolymarketClobBaselineBarSource:
    """Produce degenerate bars from ``/prices-history`` samples.

    Every bar has ``open == high == low == close`` and ``volume == 0.0`` (see the module docstring);
    the result must never be used for real strategy evaluation or promotion.
    """

    def __init__(
        self,
        client: PolymarketDataClient,
        registry: PredictionContractSpecRegistry,
    ) -> None:
        self._client = client
        self._registry = registry

    def fetch_window(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        **kwargs: object,
    ) -> List[Bar]:
        """Return degenerate baseline bars whose closes fall in ``(start, end]``.

        ``open == high == low == close`` at each retained price-history sample
        and ``volume == 0.0``. The sample spacing is derived from ``frequency``
        via :data:`POLYMARKET_CLOB_BASELINE_FIDELITY_MINUTES`; a sub-minute or
        unknown frequency fails loud. Each point-in-time sample is snapped to the
        frequency's absolute-epoch bucket-close grid (via
        :func:`bucket_start_for_timestamp`) exactly as Stage-A ``BarBuilder`` does
        for :meth:`PolymarketBarSource.fetch_window`, so both sources present
        byte-identical, grid-aligned bar shapes to ``HistoricalDataFetcher`` and its
        densify step — see the module docstring for why un-snapped drifting instants
        would otherwise collapse to zero bars.
        """
        kwargs.pop("use_history_endpoint", None)
        if kwargs:
            raise TypeError(
                f"Unsupported PolymarketClobBaselineBarSource options: {sorted(kwargs)}"
            )
        fidelity_minutes = POLYMARKET_CLOB_BASELINE_FIDELITY_MINUTES.get(frequency)
        if fidelity_minutes is None:
            raise ValueError(
                "PolymarketClobBaselineBarSource supports only minute-and-above CLOB "
                "fidelities; supported frequencies are "
                f"{sorted(POLYMARKET_CLOB_BASELINE_FIDELITY_MINUTES)}, got: {frequency!r}"
            )
        if asyncio._get_running_loop() is not None:
            raise RuntimeError(
                "PolymarketClobBaselineBarSource.fetch_window must be called from a sync "
                "context (asyncio loop already running)."
            )
        bucket_delta = PREDICTION_FREQUENCY_DELTAS[frequency]

        spec = self._registry.get(instrument_id)
        bounded_start = max(start, spec.market_start)
        bounded_end = min(end, contract_life_end(spec))
        if bounded_start >= bounded_end:
            raise ValueError(
                f"Empty Polymarket CLOB-baseline window for {instrument_id!r}: "
                f"[{bounded_start.isoformat()}, {bounded_end.isoformat()})"
            )

        points = asyncio.run(
            self._client.get_price_history(
                token_id=spec.yes_token_id,
                start_ts=math.floor(bounded_start.timestamp()),
                end_ts=math.ceil(bounded_end.timestamp()),
                fidelity=fidelity_minutes,
            )
        )

        # Snap each drifting point-in-time midpoint onto the frequency bucket-close
        # grid and keep the last sample per bucket as that bucket's degenerate close.
        # ``points`` is ascending by timestamp (``get_price_history`` returns them
        # sorted), so a later assignment for the same bucket-close overwrites an
        # earlier one — the latest observed price in the bucket wins.
        price_by_start: dict[datetime, float] = {}
        for sample_unix, price in points:
            sample_ts = datetime.fromtimestamp(sample_unix, tz=timezone.utc)
            bucket_start = bucket_start_for_timestamp(sample_ts, bucket_delta)
            bucket_close = bucket_start + bucket_delta
            if bucket_start < bounded_start or bucket_close > bounded_end:
                continue
            price_by_start[bucket_start] = price
        bars = [
            Bar(
                instrument_id=instrument_id,
                timestamp=bucket_start,
                open=price,
                high=price,
                low=price,
                close=price,
                volume=0.0,
            )
            for bucket_start, price in sorted(price_by_start.items())
        ]

        logger.info(
            "polymarket_clob_baseline_bars_used",
            extra={
                "instrument_id": instrument_id,
                "frequency": frequency,
                "fidelity_minutes": fidelity_minutes,
                "start": bounded_start.isoformat(),
                "end": bounded_end.isoformat(),
                "bar_count": len(bars),
                "degenerate": True,
                "volume_is_zero": True,
                "not_for_strategy_evaluation": True,
            },
        )
        return bars
