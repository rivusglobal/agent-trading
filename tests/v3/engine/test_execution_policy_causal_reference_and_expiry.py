"""Causal reference-bar threading and chase-exhausted expiry in engine/order queue."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Callable, List, Optional

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import FillResult, SimulatedAdapter
from rivus.core.trading.engine.market.exchange_event import ExchangeEventKind
from rivus.core.trading.engine.orders.lifecycle_counts import OrderLifecycleCounts
from rivus.core.trading.engine.orders.limit_request import LimitFillRequest
from rivus.core.trading.engine.orders.pending_order_queue import PendingOrderQueue
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.orders.types import (
    MarketFillRequest,
    PartialRemainderPolicy,
    SettledOrder,
    SubmitOrder,
)
from rivus.core.trading.engine.simulation_exchange import SimulationExchange
from rivus.core.trading.engine.trading_engine import TradingEngine

_INST = "okx_perp:AVAX-USDT-SWAP"
_T0 = datetime(2023, 3, 5, 0, 0, tzinfo=timezone.utc)


def _bar(day: int, open_: float, high: float, low: float, close: float) -> Bar:
    return Bar(
        instrument_id=_INST,
        timestamp=_T0 + timedelta(days=day),
        frequency=Frequency.D_1,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=1000.0,
        trade_count=100,
        vwap=close,
        is_sealed=True,
    )


class _OneShotShortStrategy(StrategyBase):
    """Submits one SHORT market signal on bar 0 only."""

    def __init__(self) -> None:
        self._sent = False

    def generate_signals(self, context: MarketContext) -> List[Signal]:
        if self._sent:
            return []
        self._sent = True
        return [
            Signal(
                signal_id="sig-short-0",
                strategy_id="causal-ref-test",
                instrument_id=_INST,
                timestamp=context.timestamp,
                signal_type=SignalType.TARGET_QUANTITY,
                value=Decimal("-10"),
                confidence=1.0,
            )
        ]


class _RecordingCausalAdapter:
    """Simulated adapter recording each MarketFillRequest and aborting after N attempts."""

    def __init__(self, *, abort_after: Optional[int] = None) -> None:
        self._inner = SimulatedAdapter()
        self._abort_after = abort_after
        self.requests: List[tuple[MarketFillRequest, Bar]] = []
        self.cancelled_ids: List[str] = []

    @property
    def is_simulated(self) -> bool:
        return True

    def try_fill_market_order(
        self,
        request: MarketFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        self.requests.append((request, bar))
        if self._abort_after is not None and len(self.requests) > self._abort_after:
            return FillResult(
                filled=False,
                declined=OrderDeclineReason.EXECUTION_POLICY_CHASE_EXHAUSTED,
            )
        return FillResult(filled=False)

    def try_fill_limit_order(
        self, request: LimitFillRequest, bar: Bar, timestamp: datetime
    ) -> FillResult:
        return self._inner.try_fill_limit_order(request, bar, timestamp)

    def try_fill_stop_order(
        self, request: StopFillRequest, bar: Bar, timestamp: datetime
    ) -> FillResult:
        return self._inner.try_fill_stop_order(request, bar, timestamp)

    def try_fill_market_order_on_close(
        self,
        instrument_id: str,
        order_id: str,
        quantity: Decimal,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        return self._inner.try_fill_market_order_on_close(
            instrument_id, order_id, quantity, bar, timestamp
        )

    def cancel_order(self, order_id: str) -> bool:
        self.cancelled_ids.append(order_id)
        return True

    def settle_held_orders(self, position_of: Callable[[str], Decimal]) -> list[SettledOrder]:
        return []

    def reconcile_at_startup(self, engine: TradingEngine) -> None:
        return None


def test_trading_engine_passes_strictly_prior_sealed_bar_as_reference_bar_and_expires() -> None:
    adapter = _RecordingCausalAdapter(abort_after=2)
    engine = TradingEngine(
        strategy=_OneShotShortStrategy(),
        execution_adapter=adapter,
        config=EngineConfig(
            initial_capital=Decimal("10000"),
            primary_frequency="1d",
            frequencies=["1d"],
            fees_bps=8.0,
            slippage_bps=2.0,
            max_historical_bars=50,
            limit_order_ttl_bars=4,
        ),
    )
    bars = [
        _bar(0, 16.00, 16.20, 15.90, 16.13),
        _bar(1, 16.13, 16.25, 16.10, 16.21),
        _bar(2, 16.21, 16.30, 16.05, 16.18),
        _bar(3, 16.18, 16.22, 16.00, 16.05),
        _bar(4, 16.05, 16.10, 15.95, 16.00),
    ]
    for bar in bars:
        engine.process_bar(bar)

    assert len(adapter.requests) == 3
    for idx, (req, exec_bar) in enumerate(adapter.requests):
        assert req.reference_bar is bars[idx]
        assert exec_bar is bars[idx + 1]
        assert req.reference_bar.end_ts < exec_bar.end_ts

    assert engine.pending_order_count == 0
    assert engine.trades == []
    assert engine._exchange.order_lifecycle == OrderLifecycleCounts(submitted=1, expired=1)
    assert len(adapter.cancelled_ids) == 1


def test_simulation_exchange_emits_expired_event_on_chase_exhausted_decline() -> None:
    adapter = _RecordingCausalAdapter(abort_after=0)
    exchange = SimulationExchange(
        default_limit_ttl=0,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.DROP,
    )
    portfolio = Portfolio(timestamp=_T0, cash=Decimal("10000"), positions={})
    exchange.bind(lambda: adapter, lambda: portfolio)

    bar0 = _bar(0, 100.0, 101.0, 99.0, 100.0)
    bar1 = _bar(1, 100.0, 105.0, 100.0, 104.0)
    exchange.on_bar(bar0, bar0.end_ts)

    signal = Signal(
        signal_id="sig-1",
        strategy_id="chase-test",
        instrument_id=_INST,
        timestamp=bar0.end_ts,
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("10"),
        confidence=1.0,
    )
    exchange.submit(
        SubmitOrder(
            order_id="ord-1",
            signal=signal,
            instrument_id=_INST,
            quantity=Decimal("10"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=bar0.end_ts,
            ttl_bars=0,
        )
    )
    events = exchange.on_bar(bar1, bar1.end_ts)

    assert len(events) == 1
    assert events[0].kind is ExchangeEventKind.EXPIRED
    assert events[0].order_id == "ord-1"
    assert events[0].remaining_quantity == Decimal("10")
    assert exchange.open_orders() == ()
    assert exchange.order_lifecycle == OrderLifecycleCounts(submitted=1, expired=1)
    assert adapter.requests[0][0].reference_bar == bar0


def test_pending_order_queue_releases_and_stops_retrying_chase_exhausted_order() -> None:
    adapter = _RecordingCausalAdapter(abort_after=0)
    queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    bar0 = _bar(0, 100.0, 101.0, 99.0, 100.0)
    bar1 = _bar(1, 100.0, 105.0, 100.0, 104.0)
    bar2 = _bar(2, 104.0, 106.0, 103.0, 105.0)
    signal = Signal(
        signal_id="sig-q",
        strategy_id="queue-test",
        instrument_id=_INST,
        timestamp=bar0.end_ts,
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("5"),
        confidence=1.0,
    )
    queue.add(
        PendingOrder(
            order_id="ord-q",
            signal=signal,
            instrument_id=_INST,
            quantity=Decimal("5"),
            order_type=SignalOrderType.MARKET,
            trigger_price=None,
            limit_price=None,
            created_bar_timestamp=bar0.end_ts,
            ttl_bars=0,
        )
    )
    portfolio = Portfolio(timestamp=bar0.end_ts, cash=Decimal("10000"), positions={})
    disp1 = queue.try_fill_all(bar1, bar1.end_ts, adapter, portfolio, reference_bar=bar0)
    disp2 = queue.try_fill_all(bar2, bar2.end_ts, adapter, portfolio, reference_bar=bar1)

    assert [o.order_id for o in disp1.released] == ["ord-q"]
    assert disp1.expired_ids == frozenset({"ord-q"})
    assert disp1.retained == []
    assert disp2.filled == []
    assert disp2.released == []
    assert len(adapter.requests) == 1
    assert queue.order_lifecycle == OrderLifecycleCounts(submitted=1, expired=1)


def test_pending_order_queue_forwards_reference_bar_without_stale_cache() -> None:
    """``PendingOrderQueue.try_fill_all`` forwards ``reference_bar`` verbatim instead of
    silently caching prior bars across calls."""
    adapter = _RecordingCausalAdapter()
    queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    bar0 = _bar(0, 100.0, 101.0, 99.0, 100.0)
    bar1 = _bar(1, 100.0, 105.0, 100.0, 104.0)
    bar2 = _bar(2, 104.0, 106.0, 103.0, 105.0)
    signal = Signal(
        signal_id="sig-no-cache",
        strategy_id="queue-test",
        instrument_id=_INST,
        timestamp=bar0.end_ts,
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("5"),
        confidence=1.0,
    )
    queue.add(
        PendingOrder(
            order_id="ord-no-cache",
            signal=signal,
            instrument_id=_INST,
            quantity=Decimal("5"),
            order_type=SignalOrderType.MARKET,
            trigger_price=None,
            limit_price=None,
            created_bar_timestamp=bar0.end_ts,
            ttl_bars=0,
        )
    )
    portfolio = Portfolio(timestamp=bar0.end_ts, cash=Decimal("10000"), positions={})
    queue.try_fill_all(bar1, bar1.end_ts, adapter, portfolio, reference_bar=bar0)
    queue.try_fill_all(bar2, bar2.end_ts, adapter, portfolio)

    assert adapter.requests[0][0].reference_bar is bar0
    assert adapter.requests[1][0].reference_bar is None
