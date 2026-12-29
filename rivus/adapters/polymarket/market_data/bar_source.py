"""Generic Polymarket historical bars built from public executed trades."""

from __future__ import annotations

import asyncio
import math
from datetime import datetime
from typing import List

from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.adapters.polymarket.market_data.constant import POLYMARKET_FREQUENCY_TO_STAGE_A
from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.market_data.bars.bar_builder import BarBuilder
from rivus.core.market_data.client import Bar
from rivus.core.prediction_markets.constant import PREDICTION_FREQUENCY_DELTAS
from rivus.core.prediction_markets.contracts.prediction_contract_spec import contract_life_end
from rivus.core.prediction_markets.contracts.spec_registry import PredictionContractSpecRegistry
from rivus.core.prediction_markets.data.errors import EmptyWindowError


class PolymarketBarSource:
    """Aggregate canonical YES-token public trades through Stage-A ``BarBuilder``."""

    def __init__(
        self,
        client: PolymarketDataClient,
        registry: PredictionContractSpecRegistry,
        combined_tape: bool = False,
    ) -> None:
        """``combined_tape`` builds bars from the YES and NO tokens' trades together.

        A NO-token trade enters as a YES-equivalent at ``1 - q`` with its side flipped
        (``PolymarketDataClient.get_trades_combined``), so a bucket's volume is the sum of both
        tokens' sizes. Default False keeps the YES-token-only tape every existing caller uses.
        """
        self._client = client
        self._registry = registry
        self._combined_tape = combined_tape

    def fetch_window(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        **kwargs: object,
    ) -> List[Bar]:
        """Return complete sparse OHLCV buckets within ``[start, end]``.

        Trades are fetched and filtered with half-open ``[start, end)`` semantics.
        Bar timestamps are bucket-start times (start-aligned convention); a
        bucket is complete when its end/actionable instant ``start + delta`` is
        at or before the window end, so a complete terminal bar ending exactly
        at contract expiry is retained. Partially observed leading or trailing
        buckets are rejected and empty buckets are never synthesized.
        """
        kwargs.pop("use_history_endpoint", None)
        if kwargs:
            raise TypeError(f"Unsupported PolymarketBarSource options: {sorted(kwargs)}")
        if asyncio._get_running_loop() is not None:
            raise RuntimeError(
                "PolymarketBarSource.fetch_window must be called from a sync context "
                "(asyncio loop already running)."
            )
        stage_frequency = POLYMARKET_FREQUENCY_TO_STAGE_A.get(frequency)
        if stage_frequency is None:
            raise ValueError(f"Unsupported Polymarket trade-bar frequency: {frequency!r}")
        bucket_delta = PREDICTION_FREQUENCY_DELTAS[frequency]

        spec = self._registry.get(instrument_id)
        bounded_start = max(start, spec.market_start)
        bounded_end = min(end, contract_life_end(spec))
        if bounded_start >= bounded_end:
            raise EmptyWindowError(
                f"Empty Polymarket trade-bar window for {instrument_id!r}: "
                f"bounded=[{bounded_start.isoformat()}, {bounded_end.isoformat()}) "
                f"requested=[{start.isoformat()}, {end.isoformat()}) "
                f"spec=[{spec.market_start.isoformat()}, {contract_life_end(spec).isoformat()}]"
            )

        start_ts = math.floor(bounded_start.timestamp())
        end_ts = math.ceil(bounded_end.timestamp())
        if self._combined_tape:
            trades = asyncio.run(
                self._client.get_trades_combined(
                    condition_id=spec.condition_id,
                    yes_token_id=spec.yes_token_id,
                    no_token_id=spec.no_token_id,
                    start_ts=start_ts,
                    end_ts=end_ts,
                )
            )
        else:
            trades = asyncio.run(
                self._client.get_trades(
                    condition_id=spec.condition_id,
                    yes_token_id=spec.yes_token_id,
                    start_ts=start_ts,
                    end_ts=end_ts,
                )
            )
        # Concurrency: ``materialize._materialize_polymarket_bars`` Phase B runs
        # this method for MANY different contracts at once on a ThreadPoolExecutor,
        # sharing one ``PolymarketDataClient``. Every piece of bar state below is
        # a call-local — this ``BarBuilder`` (which owns all bucket state) and the
        # ``stage_bars``/``bars`` lists — so no two concurrent calls can observe
        # each other's trades. The only instance attributes, ``_client`` and
        # ``_registry``, are read-only lookups here. ``BarBuilder.apply_trade``
        # additionally rejects any event whose ``instrument_id`` differs from its
        # own, so a cross-contaminated trade cannot enter a bucket even in principle.
        builder = BarBuilder(instrument_id=instrument_id, frequency=stage_frequency)
        stage_bars = []
        for sequence, trade in enumerate(trades):
            if trade.timestamp < bounded_start or trade.timestamp >= bounded_end:
                continue
            event = MarketEvent(
                event_id=trade.stable_identity,
                instrument_id=instrument_id,
                event_type=EventType.TRADE,
                payload={
                    "price": trade.price,
                    "size": trade.size,
                    "side": trade.side,
                    "trade_id": trade.stable_identity,
                },
                timestamp=trade.timestamp,
                sequence=sequence,
                arrival_timestamp=trade.timestamp,
                provider="polymarket_data_api",
            )
            stage_bars.extend(builder.apply_trade(event))

        stage_bars.extend(builder.force_seal_all())
        bars: list[Bar] = []
        for stage_bar in stage_bars:
            if (
                stage_bar.timestamp < bounded_start
                or stage_bar.timestamp + bucket_delta > bounded_end
            ):
                continue
            bars.append(
                Bar(
                    instrument_id=instrument_id,
                    timestamp=stage_bar.timestamp,
                    open=float(stage_bar.open),
                    high=float(stage_bar.high),
                    low=float(stage_bar.low),
                    close=float(stage_bar.close),
                    volume=float(stage_bar.volume),
                )
            )
        return bars
