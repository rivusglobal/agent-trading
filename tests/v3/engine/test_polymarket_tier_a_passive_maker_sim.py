"""Tier A bar-level 0%-fee Polymarket passive maker simulator tests.

Covers all 5 gaps plus 1m/3m/5m post-fill markout diagnostics across both 15s and 1m cadences.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, cast

import pytest

from rivus.core.backtesting.checkpoint_codec import decode_checkpoint_value, encode_checkpoint_value
from rivus.core.backtesting.run.result import BacktestResult
from rivus.core.contracts.errors import CandidateContractViolationError
from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Portfolio, Position, Trade
from rivus.core.contracts.signal import CancelSide, Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce, TimestampSemantic
from rivus.core.infra.config.errors import ConfigValidationError
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.strategies.pipeline.order_type import OrderType
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.strategies.pipeline.views.pending_order_view import (
    PendingOrderInfo,
    PendingOrderView,
)
from rivus.core.trading.engine.collateral_mode import CollateralMode
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.confirm.gate_adapter import ConfirmGateAdapter
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter, LiveAdapterPacing
from rivus.core.trading.engine.fee.model import FeeModelConfig, FeeModelKind
from rivus.core.trading.engine.fill.markout import compute_post_fill_markouts
from rivus.core.trading.engine.fill.reachability import price_reachability
from rivus.core.trading.engine.fill.types import FillVolumeBasis, LimitFillPolicy
from rivus.core.trading.engine.orders.admission import AllAdmissionGates
from rivus.core.trading.engine.orders.limit_request import LimitFillRequest
from rivus.core.trading.engine.orders.pending_order_queue import PendingOrderQueue
from rivus.core.trading.engine.orders.types import PartialRemainderPolicy
from rivus.core.trading.engine.proposal_port import EngineProposalPort
from rivus.core.trading.engine.risk.pre_trade_limits import PreTradeLimits
from rivus.core.trading.engine.signal_sizing import _single_instrument_exposure
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule
from rivus.core.trading.live.execution_engine import ExecutionEngine
from rivus.core.trading.live.state_records import deserialize_trade, serialize_trade

D = Decimal
_T0 = datetime(2026, 11, 1, 18, 0, 0, tzinfo=timezone.utc)
_NBA_GAME = "polymarket_nba:0xabc123"
_NFL_GAME = "polymarket_nfl:0xdef456"
_TENNIS_GAME = "polymarket_tennis:0x789abc"
_PM_A = "polymarket:cond-a"
_PM_B = "polymarket:cond-b"


class _StaticFeeRateSource:
    def __init__(self, schedule: VenueFeeSchedule) -> None:
        self._schedule = schedule

    def schedule_for(self, instrument_id: str) -> VenueFeeSchedule:
        return self._schedule


def _pm_schedule(rate: str = "0.02") -> VenueFeeSchedule:
    return VenueFeeSchedule(
        condition_id="0xabc123",
        captured_at=_T0,
        source_host="gamma-api.polymarket.com",
        fee_type="sports_taker",
        fees_enabled=True,
        rate=D(rate),
        exponent=1,
        taker_only=True,
        rebate_rate=D("0"),
    )


def _bar(
    instrument_id: str,
    ts: datetime,
    ohlc: Tuple[float, float, float, float],
    *,
    volume: float = 1000.0,
    frequency: Frequency = Frequency.M_1,
) -> Bar:
    open_, high, low, close = ohlc
    return Bar(
        instrument_id=instrument_id,
        timestamp=ts,
        frequency=frequency,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        trade_count=10,
        is_sealed=True,
    )


def _side_bar(
    instrument_id: str,
    ts: datetime,
    ohlc: Tuple[float, float, float, float],
    volumes: Tuple[float, float, float],
    frequency: Frequency = Frequency.S_15,
) -> Bar:
    open_, high, low, close = ohlc
    total_vol, buy_vol, sell_vol = volumes
    return Bar(
        instrument_id=instrument_id,
        timestamp=ts,
        frequency=frequency,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=total_vol,
        buy_volume=buy_vol,
        sell_volume=sell_vol,
        trade_count=10,
        is_sealed=True,
    )


def _pending_limit(
    order_id: str,
    instrument_id: str,
    qty: str,
    limit_price: str,
    *,
    post_only: bool = False,
) -> PendingOrder:
    sig = Signal(
        signal_id=f"sig-{order_id}",
        strategy_id="TestMM",
        instrument_id=instrument_id,
        timestamp=_T0,
        signal_type=SignalType.TARGET_QUANTITY,
        value=D(qty),
        confidence=1.0,
        order_type=SignalOrderType.LIMIT,
        limit_price=D(limit_price),
        post_only=post_only,
    )
    return PendingOrder(
        order_id=order_id,
        signal=sig,
        instrument_id=instrument_id,
        quantity=D(qty),
        order_type=SignalOrderType.LIMIT,
        trigger_price=None,
        limit_price=D(limit_price),
        created_bar_timestamp=_T0,
        ttl_bars=10,
        bars_elapsed=0,
        post_only=post_only,
    )


class _ScriptedStrategy:
    """Pipeline strategy emitting scripted intents per step and recording PendingOrderView."""

    def __init__(
        self, intents_by_step: Mapping[int, List[TradingIntent]], freq: str = "1m"
    ) -> None:
        self._intents_by_step = dict(intents_by_step)
        self._freq = freq
        self._step = 0
        self.view: Optional[PendingOrderView] = None
        self.observed_views: List[Tuple[PendingOrderInfo, ...]] = []

    def set_pending_order_view(self, view: PendingOrderView) -> None:
        self.view = view

    def required_warmup_bars(self) -> Mapping[str, int]:
        return {self._freq: 0}

    def target_intents(self, ctx: object, portfolio: Portfolio) -> List[TradingIntent]:
        if self.view is not None:
            self.observed_views.append(self.view.all_pending_orders())
        intents = list(self._intents_by_step.get(self._step, []))
        self._step += 1
        return intents


# ---------------------------------------------------------------------------
# Gap 1: Explicit post_only and crossing-order taker reclassification
# ---------------------------------------------------------------------------


def test_gap1_post_only_crossing_declines_and_passive_fills_zero_fee() -> None:
    schedule = _pm_schedule("0.02")
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            slippage_bps=10.0,
            fee_model=FeeModelConfig(kind=FeeModelKind.VENUE_SCHEDULE, taker_rate=0.0),
            limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
        ),
        fee_rates=_StaticFeeRateSource(schedule),
    )
    bar = _bar(_NBA_GAME, _T0, (0.50, 0.56, 0.44, 0.51), volume=500.0)

    cross_buy = adapter.try_fill_limit_order(
        LimitFillRequest(_NBA_GAME, "b-cross", D("100"), D("0.50"), False, post_only=True),
        bar,
        _T0,
    )
    assert cross_buy.filled is False
    assert cross_buy.trade is None
    assert cross_buy.declined is OrderDeclineReason.POST_ONLY_WOULD_CROSS

    cross_sell = adapter.try_fill_limit_order(
        LimitFillRequest(_NBA_GAME, "s-cross", D("-100"), D("0.50"), False, post_only=True),
        bar,
        _T0,
    )
    assert cross_sell.filled is False
    assert cross_sell.declined is OrderDeclineReason.POST_ONLY_WOULD_CROSS

    passive_buy = adapter.try_fill_limit_order(
        LimitFillRequest(_NBA_GAME, "b-passive", D("100"), D("0.48"), False, post_only=True),
        bar,
        _T0,
    )
    assert passive_buy.filled is True
    assert passive_buy.trade is not None
    assert passive_buy.trade.is_maker is True
    assert passive_buy.trade.price == D("0.48")
    assert passive_buy.trade.fees == D("0")
    assert passive_buy.trade.slippage_bps == D("0")

    passive_sell = adapter.try_fill_limit_order(
        LimitFillRequest(_NBA_GAME, "s-passive", D("-100"), D("0.53"), False, post_only=True),
        bar,
        _T0,
    )
    assert passive_sell.filled is True
    assert passive_sell.trade is not None
    assert passive_sell.trade.is_maker is True
    assert passive_sell.trade.price == D("0.53")
    assert passive_sell.trade.fees == D("0")
    assert passive_sell.trade.slippage_bps == D("0")


def test_gap1_resting_post_only_order_fills_passively_on_gap_through() -> None:
    schedule = _pm_schedule("0.02")
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            slippage_bps=10.0,
            fee_model=FeeModelConfig(kind=FeeModelKind.VENUE_SCHEDULE, taker_rate=0.0),
            limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
        ),
        fee_rates=_StaticFeeRateSource(schedule),
    )
    gap_bar = _bar(_NBA_GAME, _T0, (0.45, 0.47, 0.42, 0.44), volume=500.0)
    res = adapter.try_fill_limit_order(
        LimitFillRequest(
            _NBA_GAME, "b-resting", D("50"), D("0.48"), False, post_only=True, is_marketable=False
        ),
        gap_bar,
        _T0,
    )
    assert res.filled is True
    assert res.trade is not None
    assert res.trade.is_maker is True
    assert res.trade.price == D("0.48")
    assert res.trade.fees == D("0")
    assert res.trade.slippage_bps == D("0")


def test_gap1_non_post_only_crossing_reclassified_as_taker_with_fee_and_slippage() -> None:
    schedule = _pm_schedule("0.02")
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            slippage_bps=20.0,
            fee_model=FeeModelConfig(kind=FeeModelKind.VENUE_SCHEDULE, taker_rate=0.0),
            limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
        ),
        fee_rates=_StaticFeeRateSource(schedule),
    )
    before = _bar(_NBA_GAME, _T0 - timedelta(minutes=1), (0.50, 0.51, 0.48, 0.49), volume=500.0)
    bar = _bar(_NBA_GAME, _T0, (0.50, 0.58, 0.42, 0.52), volume=500.0)

    # Aggressive buy at 0.55 when open is 0.50: slips to 0.50 * 1.002 = 0.501 <= 0.55
    buy_res = adapter.try_fill_limit_order(
        LimitFillRequest(_NBA_GAME, "b-aggr", D("100"), D("0.55"), False, reference_bar=before),
        bar,
        _T0,
    )
    assert buy_res.filled is True
    assert buy_res.trade is not None
    assert buy_res.trade.is_maker is False
    expected_buy_price = D("0.50") * (D("1") + D("20") / D("10000"))
    assert buy_res.trade.price == expected_buy_price
    assert buy_res.trade.slippage_bps == D("20.0")
    assert buy_res.trade.fees == schedule.fee(D("100"), expected_buy_price, is_maker=False)
    assert buy_res.trade.fees > D("0")
    assert buy_res.fill_proportion == D("1")

    # Buy exactly at bar.open = 0.50: limit caps slippage at 0.50, still taker fee!
    at_open = adapter.try_fill_limit_order(
        LimitFillRequest(_NBA_GAME, "b-at-open", D("100"), D("0.50"), False, reference_bar=before),
        bar,
        _T0,
    )
    assert at_open.filled is True
    assert at_open.trade is not None
    assert at_open.trade.is_maker is False
    assert at_open.trade.price == D("0.50")
    assert at_open.trade.fees == schedule.fee(D("100"), D("0.50"), is_maker=False)

    # Aggressive sell at 0.45 when open is 0.50: slips to 0.50 * 0.998 = 0.499 >= 0.45
    sell_res = adapter.try_fill_limit_order(
        LimitFillRequest(_NBA_GAME, "s-aggr", D("-100"), D("0.45"), False, reference_bar=before),
        bar,
        _T0,
    )
    assert sell_res.filled is True
    assert sell_res.trade is not None
    assert sell_res.trade.is_maker is False
    expected_sell_price = D("0.50") * (D("1") - D("20") / D("10000"))
    assert sell_res.trade.price == expected_sell_price
    assert sell_res.trade.fees == schedule.fee(D("-100"), expected_sell_price, is_maker=False)


def test_gap1_queue_releases_declined_post_only_order_immediately() -> None:
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=0.0,
            fees_taker_bps=50.0,
            slippage_bps=10.0,
            limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
        )
    )
    queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.REST)
    order = _pending_limit("po-cross", _NBA_GAME, "50", "0.52", post_only=True)
    queue.add(order)
    bar_t1 = _bar(_NBA_GAME, _T0 + timedelta(minutes=1), (0.50, 0.55, 0.48, 0.51))
    portfolio = Portfolio(timestamp=_T0, cash=D("1000"))
    disp = queue.try_fill_all(bar_t1, bar_t1.end_ts, adapter, portfolio)

    assert disp.filled == []
    assert [o.order_id for o in disp.released] == ["po-cross"]
    assert disp.retained == []


# ---------------------------------------------------------------------------
# Gap 2: STRICT_TOUCH_THROUGH reachability & config wiring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        ("0.48", "0.55", "0.48", True, LimitFillPolicy.TOUCH, True),
        ("0.48", "0.55", "0.48", True, LimitFillPolicy.STRICT_TOUCH_THROUGH, False),
        ("0.479", "0.55", "0.48", True, LimitFillPolicy.STRICT_TOUCH_THROUGH, True),
        ("0.45", "0.52", "0.52", False, LimitFillPolicy.TOUCH, True),
        ("0.45", "0.52", "0.52", False, LimitFillPolicy.STRICT_TOUCH_THROUGH, False),
        ("0.45", "0.521", "0.52", False, LimitFillPolicy.STRICT_TOUCH_THROUGH, True),
        ("0.50", "0.50", "0.50", True, LimitFillPolicy.STRICT_TOUCH_THROUGH, False),
        ("0.50", "0.50", "0.50", False, LimitFillPolicy.STRICT_TOUCH_THROUGH, False),
    ],
)
def test_gap2_strict_touch_through_equality_boundaries(
    case: Tuple[str, str, str, bool, LimitFillPolicy, bool],
) -> None:
    low, high, price, is_buy, policy, expected_reached = case
    reach = price_reachability(D(low), D(high), D(price), is_buy=is_buy, policy=policy)
    assert reach.reached is expected_reached
    if not expected_reached:
        assert reach.proportion == D("0")


def test_gap2_config_wires_strict_touch_through_and_refuses_venue_routed_modes() -> None:
    bt_cfg = RivusConfig.from_dict(
        {
            "mode": "backtest",
            "strategy_name": "test_mm",
            "instruments": [_NBA_GAME],
            "limit_fill_policy": "strict_touch_through",
        }
    )
    assert bt_cfg.limit_fill_policy is LimitFillPolicy.STRICT_TOUCH_THROUGH
    assert bt_cfg.to_dict()["limit_fill_policy"] == "strict_touch_through"

    paper_cfg = RivusConfig.from_dict(
        {
            "mode": "paper",
            "strategy_name": "test_mm",
            "instruments": [_PM_A],
            "limit_fill_policy": "strict_touch_through",
        }
    )
    paper_cfg.validate()

    live_cfg = RivusConfig.from_dict(
        {
            "mode": "live",
            "strategy_name": "test_mm",
            "instruments": [_PM_A],
            "limit_fill_policy": "strict_touch_through",
        }
    )
    with pytest.raises(ConfigValidationError, match="limit_fill_policy"):
        live_cfg.validate()

    engine_cfg = EngineConfig(
        initial_capital=D("10000"),
        primary_frequency="15s",
        frequencies=["15s"],
        limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
    )
    assert engine_cfg.limit_fill_policy is LimitFillPolicy.STRICT_TOUCH_THROUGH


# ---------------------------------------------------------------------------
# Gap 3: Resting limit preservation, side-specific cancel, PendingOrderView, shared bar volume
# ---------------------------------------------------------------------------


def test_gap3_preserves_unchanged_resting_limits_supports_side_cancel_and_enriches_view() -> None:
    bid = TradingIntent(
        _NBA_GAME,
        Side.LONG,
        D("0.10"),
        "mm_bid",
        order_type=OrderType.LIMIT,
        limit_price=D("0.45"),
        target_quantity=D("100"),
        post_only=True,
    )
    ask = TradingIntent(
        _NBA_GAME,
        Side.SHORT,
        D("-0.10"),
        "mm_ask",
        order_type=OrderType.LIMIT,
        limit_price=D("0.55"),
        target_quantity=D("-100"),
        post_only=True,
    )
    cancel_bid_only = TradingIntent(
        _NBA_GAME,
        Side.FLAT,
        D("0"),
        "cancel_bid",
        order_type=OrderType.CANCEL,
        cancel_side=Side.LONG,
    )
    repriced_ask = TradingIntent(
        _NBA_GAME,
        Side.SHORT,
        D("-0.10"),
        "mm_ask_reprice",
        order_type=OrderType.LIMIT,
        limit_price=D("0.56"),
        target_quantity=D("-100"),
        post_only=True,
    )

    strategy = _ScriptedStrategy(
        {
            0: [bid, ask],  # Submit both sides
            1: [bid, ask],  # Re-emit identical quotes -> must preserve order_ids and age
            2: [cancel_bid_only],  # Cancel ONLY the buy side -> ask stays resting
            3: [repriced_ask],  # Reprice ask -> replaces ask with new order_id
        },
        freq="15s",
    )
    cfg = EngineConfig(
        initial_capital=D("10000"),
        primary_frequency="15s",
        frequencies=["15s"],
        fees_bps=0.0,
        fees_maker_bps=0.0,
        slippage_bps=0.0,
        limit_order_ttl_bars=20,
        limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
        partial_remainder_policy=PartialRemainderPolicy.REST,
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=0.0,
            fees_taker_bps=0.0,
            slippage_bps=0.0,
            limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
        )
    )
    engine = TradingEngine(strategy=strategy, execution_adapter=adapter, config=cfg)

    for step in range(5):
        ts = _T0 + timedelta(seconds=15 * step)
        engine.process_bar(
            _bar(
                _NBA_GAME,
                ts,
                (0.50, 0.52, 0.48, 0.50),
                volume=500.0,
                frequency=Frequency.S_15,
            )
        )

    # Step 0: nothing pending yet
    assert strategy.observed_views[0] == ()
    # Step 1: both bid and ask are pending with bars_resting=0 (tick happens after strategy runs)
    step1 = {o.side: o for o in strategy.observed_views[1]}
    assert set(step1) == {Side.LONG, Side.SHORT}
    assert step1[Side.LONG].limit_price == D("0.45")
    assert step1[Side.LONG].remaining_quantity == D("100")
    assert step1[Side.LONG].signed_quantity == D("100")
    assert step1[Side.LONG].post_only is True
    assert step1[Side.SHORT].limit_price == D("0.55")
    assert step1[Side.SHORT].remaining_quantity == D("100")
    assert step1[Side.SHORT].signed_quantity == D("-100")
    assert step1[Side.SHORT].post_only is True

    # Step 2: identical re-emission at step 1 preserved exact order_ids and incremented bars_resting
    step2 = {o.side: o for o in strategy.observed_views[2]}
    assert step2[Side.LONG].order_id == step1[Side.LONG].order_id
    assert step2[Side.SHORT].order_id == step1[Side.SHORT].order_id
    assert step2[Side.LONG].bars_resting == 1
    assert step2[Side.SHORT].bars_resting == 1

    # Step 3: side-specific cancel dropped ONLY the buy limit; ask still rests with same order_id
    assert len(strategy.observed_views[3]) == 1
    surviving_ask = strategy.observed_views[3][0]
    assert surviving_ask.side is Side.SHORT
    assert surviving_ask.order_id == step1[Side.SHORT].order_id
    assert surviving_ask.bars_resting == 2

    # Step 4: repriced ask replaced the resting ask with a new order_id at 0.56
    assert len(strategy.observed_views[4]) == 1
    new_ask = strategy.observed_views[4][0]
    assert new_ask.side is Side.SHORT
    assert new_ask.limit_price == D("0.56")
    assert new_ask.order_id != step1[Side.SHORT].order_id

    # Filtered PendingOrderView queries
    assert strategy.view is not None
    assert strategy.view.has_pending(_NBA_GAME) is True
    assert strategy.view.pending_orders(_NBA_GAME, side=Side.LONG) == ()
    short_limits = strategy.view.pending_orders(
        _NBA_GAME, side=Side.SHORT, order_type=OrderType.LIMIT
    )
    assert len(short_limits) == 1

    # Only 3 real submissions happened (initial bid, initial ask, repriced ask) — NOT 5!
    result = engine.get_result()
    assert result.order_lifecycle.submitted == 3


def test_gap3_shared_bar_volume_cap_across_competing_fills() -> None:
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=0.0,
            fees_taker_bps=0.0,
            slippage_bps=0.0,
            max_participation_rate=D("0.5"),
            limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
        )
    )
    queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.REST)
    # Two competing resting limits (80 buy + 80 sell) on a bar with volume=100, rate=0.5 -> cap=50
    queue.add(_pending_limit("buy-1", _NBA_GAME, "80", "0.48", post_only=True))
    queue.add(_pending_limit("sell-1", _NBA_GAME, "-80", "0.52", post_only=True))

    bar = _bar(
        _NBA_GAME,
        _T0 + timedelta(seconds=15),
        (0.50, 0.55, 0.45, 0.50),
        volume=100.0,
        frequency=Frequency.S_15,
    )
    portfolio = Portfolio(timestamp=_T0, cash=D("10000"))
    disp = queue.try_fill_all(bar, bar.end_ts, adapter, portfolio)

    total_filled_mag = sum((abs(t.quantity) for t in disp.filled), D("0"))
    assert total_filled_mag == D("50")
    assert len(disp.filled) == 1
    assert disp.filled[0].quantity == D("50")
    # Remainder of buy-1 (30) and untouched sell-1 (-80) both stay resting
    retained_by_id = {o.order_id: o.quantity for o in disp.retained}
    assert retained_by_id == {"buy-1": D("30"), "sell-1": D("-80")}


def test_gap3_shared_bar_volume_cap_splits_across_two_fills_and_respects_side_basis() -> None:
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=0.0,
            fees_taker_bps=0.0,
            slippage_bps=0.0,
            max_participation_rate=D("1"),
            fill_volume_basis=FillVolumeBasis.OPPOSITE_SIDE_TAKER,
            limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
        )
    )
    queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.REST)
    # Resting buy takes sell_volume (30); resting sell takes buy_volume (40); total bar volume = 50
    queue.add(_pending_limit("buy-1", _NBA_GAME, "25", "0.48", post_only=True))
    queue.add(_pending_limit("sell-1", _NBA_GAME, "-40", "0.52", post_only=True))

    bar = _side_bar(
        _NBA_GAME,
        _T0 + timedelta(seconds=15),
        (0.50, 0.55, 0.45, 0.50),
        (50.0, 40.0, 30.0),
    )
    portfolio = Portfolio(timestamp=_T0, cash=D("10000"))
    disp = queue.try_fill_all(bar, bar.end_ts, adapter, portfolio)

    assert [t.quantity for t in disp.filled] == [D("25"), D("-25")]
    assert sum((abs(t.quantity) for t in disp.filled), D("0")) == D("50")


def test_gap3_refused_fill_releases_bar_volume_back_for_sibling_order() -> None:
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=0.0,
            fees_taker_bps=0.0,
            slippage_bps=0.0,
            max_participation_rate=D("1"),
            limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
        )
    )
    queue = PendingOrderQueue(
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.REST,
    )
    # First order requires 48 USDC and its cut to 25 cash (52 shares) is under the venue minimum
    # of 60, so it is refused; the second requires 20 USDC -> fills!
    queue.cut_buy_size = lambda _instrument_id, size: D("0") if size < 60 else size
    queue.add(_pending_limit("too-big", _NBA_GAME, "100", "0.48", post_only=True))
    queue.add(_pending_limit("fits", _NBA_GAME, "50", "0.40", post_only=True))

    bar = _bar(
        _NBA_GAME,
        _T0 + timedelta(seconds=15),
        (0.50, 0.55, 0.35, 0.45),
        volume=100.0,
        frequency=Frequency.S_15,
    )
    portfolio = Portfolio(timestamp=_T0, cash=D("25"))
    disp = queue.try_fill_all(bar, bar.end_ts, adapter, portfolio)

    assert [o.order_id for o in disp.released] == ["too-big"]
    assert len(disp.filled) == 1
    assert disp.filled[0].quantity == D("50")
    assert disp.filled[0].price == D("0.40")


# ---------------------------------------------------------------------------
# Gap 4: Resting binary short limit cash reservation in _other_book_exposure
# ---------------------------------------------------------------------------


def test_gap4_binary_short_limit_reserves_worst_case_collateral_in_other_book_exposure() -> None:
    portfolio = Portfolio(timestamp=_T0, cash=D("100"))
    short_order = _pending_limit("s-a", _PM_A, "-100", "0.60")

    # Priced binary instrument: 100 short @ limit 0.60 -> collateral = 100 * (1 - 0.60) = $40
    priced = _single_instrument_exposure(_PM_A, portfolio, [short_order], lambda _: D("0.55"))
    assert priced is not None and priced[0] is True and priced[1] is not None
    _, priced_buys = priced[1]
    assert priced_buys == D("40.00")

    # Unpriced binary instrument: matches priced worst-case collateral = $40
    unpriced = _single_instrument_exposure(_PM_A, portfolio, [short_order], lambda _: None)
    assert unpriced == (True, (D("40.00"), D("40.00")))

    # Closing an existing binary long (+100 settled) reserves $0 cash collateral
    long_portfolio = Portfolio(
        timestamp=_T0,
        cash=D("100"),
        positions={
            _PM_A: Position(
                instrument_id=_PM_A,
                quantity=D("100"),
                entry_price=D("0.50"),
                current_price=D("0.55"),
            )
        },
    )
    closing = _single_instrument_exposure(_PM_A, long_portfolio, [short_order], lambda _: D("0.55"))
    assert closing is not None and closing[1] is not None
    assert closing[1][1] == D("0")

    # Flip sell (-100 against +40 settled) reserves collateral only for the 60 short-opening shares
    partial_portfolio = Portfolio(
        timestamp=_T0,
        cash=D("100"),
        positions={
            _PM_A: Position(
                instrument_id=_PM_A,
                quantity=D("40"),
                entry_price=D("0.50"),
                current_price=D("0.55"),
            )
        },
    )
    flip = _single_instrument_exposure(_PM_A, partial_portfolio, [short_order], lambda _: D("0.55"))
    assert flip is not None and flip[1] is not None
    assert flip[1][1] == D("24.00")


def test_gap4_simultaneous_binary_quotes_cannot_overcommit_buying_power() -> None:
    limits = PreTradeLimits(
        max_gross_leverage=D("5"),
        cash_floor=D("0"),
        instrument_cost_cap_pct=None,
        collateral=CollateralMode.FULLY_COLLATERALIZED,
        allow_short=True,
    )
    cfg = EngineConfig(
        initial_capital=D("100"),
        primary_frequency="1m",
        frequencies=["1m"],
        fees_bps=0.0,
        fees_maker_bps=0.0,
        slippage_bps=0.0,
        limit_order_ttl_bars=10,
        limits=limits,
    )
    # Step 0: place a resting binary short limit on _PM_A locking $70 collateral (100 * (1 - 0.30)),
    # then simultaneously try to buy $80 of _PM_B. Cash remaining is $30, so _PM_B must be clipped!
    strategy = _ScriptedStrategy(
        {
            0: [
                TradingIntent(
                    _PM_A,
                    Side.SHORT,
                    D("-0.70"),
                    "quote_short_a",
                    order_type=OrderType.LIMIT,
                    limit_price=D("0.30"),
                    target_quantity=D("-100"),
                    post_only=True,
                ),
                TradingIntent(
                    _PM_B,
                    Side.LONG,
                    D("0.80"),
                    "quote_long_b",
                    order_type=OrderType.LIMIT,
                    limit_price=D("0.50"),
                    target_quantity=D("160"),
                    post_only=True,
                ),
            ]
        }
    )
    engine = TradingEngine(
        strategy=strategy,
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=cfg,
    )
    engine.process_step(
        [
            _bar(_PM_A, _T0, (0.30, 0.32, 0.28, 0.30)),
            _bar(_PM_B, _T0, (0.50, 0.52, 0.48, 0.50)),
        ]
    )

    other_fast = engine._other_book_exposure(_PM_B, engine._tracker.portfolio)
    other_slow = engine._other_book_exposure_full_scan(_PM_B, engine._tracker.portfolio)
    assert other_fast == other_slow
    assert other_fast is not None and other_fast[1] == D("70.00")

    orders = {o.instrument_id: o for o in engine._exchange.open_orders()}
    assert orders[_PM_A].quantity == D("-100")
    # $30 cash left / $0.50 per share = 60 shares max on _PM_B (clipped from 160!)
    assert orders[_PM_B].quantity == D("60")


# ---------------------------------------------------------------------------
# Gap 5: is_maker fee split + 1m / 3m / 5m post-fill markout on 15s and 1m cadences
# ---------------------------------------------------------------------------


def _build_15s_markout_bars() -> List[Bar]:
    closes = [0.50] * 26
    closes[5] = 0.52
    closes[7] = 0.46
    closes[13] = 0.58
    closes[15] = 0.55
    closes[21] = 0.44
    closes[23] = 0.52
    bars: List[Bar] = []
    for i in range(26):
        low = 0.46 if i in (1, 24) else min(0.50, closes[i])
        open_ = 0.51 if i == 24 else 0.50
        bars.append(
            _bar(
                _NBA_GAME,
                _T0 + timedelta(seconds=15 * i),
                (open_, max(open_, closes[i], 0.51), low, closes[i]),
                volume=500.0,
                frequency=Frequency.S_15,
            )
        )
    return bars


def test_gap5_15s_cadence_maker_taker_split_and_exact_1m_3m_5m_markouts() -> None:
    schedule = _pm_schedule("0.02")
    fee_model = FeeModelConfig(kind=FeeModelKind.VENUE_SCHEDULE, taker_rate=0.0)
    cfg = EngineConfig(
        initial_capital=D("10000"),
        primary_frequency="15s",
        frequencies=["15s"],
        fees_bps=0.0,
        fees_maker_bps=0.0,
        slippage_bps=0.0,
        fee_model=fee_model,
        limit_order_ttl_bars=10,
        limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
        partial_remainder_policy=PartialRemainderPolicy.REST,
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            slippage_bps=0.0,
            fee_model=fee_model,
            limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
        ),
        fee_rates=_StaticFeeRateSource(schedule),
    )

    # Bar 0: passive BUY @ 0.48; bar 2: crossing SELL @ 0.40; bar 23: late passive BUY @ 0.50.
    strategy = _ScriptedStrategy(
        {
            0: [
                TradingIntent(
                    _NBA_GAME,
                    Side.LONG,
                    D("0.10"),
                    "passive_bid",
                    order_type=OrderType.LIMIT,
                    limit_price=D("0.48"),
                    target_quantity=D("100"),
                    post_only=True,
                )
            ],
            2: [
                TradingIntent(
                    _NBA_GAME,
                    Side.FLAT,
                    D("0"),
                    "aggressive_cross_exit",
                    order_type=OrderType.LIMIT,
                    limit_price=D("0.40"),
                    post_only=False,
                )
            ],
            23: [
                TradingIntent(
                    _NBA_GAME,
                    Side.LONG,
                    D("0.10"),
                    "late_passive_bid",
                    order_type=OrderType.LIMIT,
                    limit_price=D("0.50"),
                    target_quantity=D("50"),
                    post_only=True,
                )
            ],
        },
        freq="15s",
    )
    engine = TradingEngine(strategy=strategy, execution_adapter=adapter, config=cfg)
    bars = _build_15s_markout_bars()
    for bar in bars:
        engine.process_bar(bar)

    result = engine.get_result()
    real_trades = [t for t in result.trades if t.fill_type != "settlement"]
    assert len(real_trades) == 3

    t_maker_1, t_taker, t_maker_2 = real_trades
    expected_taker_fee = schedule.fee(D("-100"), D("0.50"), is_maker=False)
    assert t_maker_1.is_maker is True and t_maker_1.fees == D("0")
    assert t_taker.is_maker is False and t_taker.fees == expected_taker_fee > D("0")
    assert t_maker_2.is_maker is True and t_maker_2.fees == D("0")

    mt = result.maker_taker_summary
    assert (mt.maker_fill_count, mt.taker_fill_count) == (2, 1)
    assert (mt.maker_fees, mt.taker_fees) == (D("0"), expected_taker_fee)
    assert mt.maker_fill_ratio == pytest.approx(2.0 / 3.0)
    assert result.maker_fees + result.taker_fees + mt.unclassified_fees == result.total_fees

    mo = result.markout_diagnostics
    assert mo is not None and mo.cadence == "15s"
    m1, m2, m3 = mo.per_trade
    assert (m1.markout_1m, m1.markout_3m, m1.markout_5m) == (D("0.04"), D("0.10"), D("-0.04"))
    assert (m2.markout_1m, m2.markout_3m, m2.markout_5m) == (D("0.04"), D("-0.05"), D("-0.02"))
    assert (m3.markout_1m, m3.markout_3m, m3.markout_5m) == (None, None, None)

    assert (mo.markout_1m.sample_count, mo.markout_1m.missing_count) == (2, 1)
    assert mo.markout_1m.mean_markout == pytest.approx(0.04)
    assert mo.markout_3m.mean_markout == pytest.approx(0.025)
    assert mo.markout_5m.mean_markout == pytest.approx(-0.03)
    assert mo.markout_3m.maker_mean_markout == pytest.approx(0.10)
    assert mo.markout_3m.taker_mean_markout == pytest.approx(-0.05)

    assert compute_post_fill_markouts(result.trades, {_NBA_GAME: bars}, "15s") == mo

    rendered = BacktestResult.from_engine_result(result).format_summary()
    assert "Maker/Taker Fills: 2 maker / 1 taker" in rendered
    assert "Post-Fill Markout (15s):" in rendered
    assert "1m (+60s):" in rendered and "3m (+180s):" in rendered and "5m (+300s):" in rendered


def test_gap5_1m_cadence_markouts_and_partial_tail_and_nan_safety() -> None:
    # 1m cadence across NFL & Tennis instruments:
    # - Buy at bar 1 (close instant t0+2m) @ 0.40:
    #     bar 2 (+1m): 0.45 -> +0.05
    #     bar 4 (+3m): NaN (skipped!), bar 5 (+4m): 0.50 -> +0.10 (NaN-safe, never poisons mean!)
    #     bar 6 (+5m): 0.42 -> +0.02
    # - Sell at bar 4 (t0+5m) @ 0.60 (only 2m left until bar 6 -> 1m valid, 3m/5m None):
    #     bar 5 (+1m): 0.55 -> -(0.55 - 0.60) = +0.05
    #     +3m / +5m: None
    nfl_bars: Sequence[Bar] = [
        _bar(_NFL_GAME, _T0 + timedelta(minutes=i), (0.40, 0.52, 0.38, c))
        for i, c in enumerate([0.40, 0.40, 0.45, 0.47, float("nan"), 0.50, 0.42])
    ]
    tennis_bars: Sequence[Bar] = [
        _bar(_TENNIS_GAME, _T0 + timedelta(minutes=i), (0.60, 0.62, 0.54, c))
        for i, c in enumerate([0.60, 0.60, 0.60, 0.60, 0.60, 0.55, 0.53])
    ]
    trades = [
        Trade(
            trade_id="nfl-buy",
            instrument_id=_NFL_GAME,
            timestamp=nfl_bars[1].end_ts,
            quantity=D("100"),
            price=D("0.40"),
            fees=D("0"),
            fill_type="limit",
            timestamp_semantic=TimestampSemantic.BUCKET_CLOSE,
            is_maker=True,
        ),
        Trade(
            trade_id="tennis-sell",
            instrument_id=_TENNIS_GAME,
            timestamp=tennis_bars[4].end_ts,
            quantity=D("-100"),
            price=D("0.60"),
            fees=D("0"),
            fill_type="limit",
            timestamp_semantic=TimestampSemantic.BUCKET_CLOSE,
            is_maker=True,
        ),
    ]

    diag = compute_post_fill_markouts(
        trades, {_NFL_GAME: nfl_bars, _TENNIS_GAME: tennis_bars}, "1m"
    )
    assert diag.cadence == "1m"
    tm_buy, tm_sell = diag.per_trade
    assert (tm_buy.markout_1m, tm_buy.markout_3m, tm_buy.markout_5m) == (
        D("0.05"),
        D("0.10"),
        D("0.02"),
    )
    assert (tm_sell.markout_1m, tm_sell.markout_3m, tm_sell.markout_5m) == (
        D("0.05"),
        None,
        None,
    )
    assert diag.markout_1m.sample_count == 2 and diag.markout_1m.missing_count == 0
    assert diag.markout_1m.mean_markout == pytest.approx(0.05)
    assert diag.markout_3m.sample_count == 1 and diag.markout_3m.missing_count == 1
    assert diag.markout_5m.sample_count == 1 and diag.markout_5m.missing_count == 1

    # Coarse 1h cadence: sub-bar 1m/3m/5m horizons stay unsampled (never fabricated from +1h bar)
    hourly_bars = [
        _bar(
            _NFL_GAME,
            _T0 + timedelta(hours=i),
            (0.50, 0.55, 0.45, 0.50 + 0.05 * i),
            frequency=Frequency.H_1,
        )
        for i in range(3)
    ]
    hourly_diag = compute_post_fill_markouts(
        [
            Trade(
                trade_id="h1",
                instrument_id=_NFL_GAME,
                timestamp=hourly_bars[0].end_ts,
                quantity=D("10"),
                price=D("0.50"),
                fill_type="limit",
                is_maker=True,
            )
        ],
        {_NFL_GAME: hourly_bars},
        "1h",
    )
    assert hourly_diag.has_samples is False
    assert hourly_diag.markout_1m.mean_markout is None
    assert hourly_diag.markout_3m.mean_markout is None
    assert hourly_diag.markout_5m.mean_markout is None


def test_checkpoint_and_wal_roundtrip_and_backward_compatibility() -> None:
    trade = Trade(
        trade_id="t1",
        instrument_id=_NBA_GAME,
        timestamp=_T0,
        quantity=D("50"),
        price=D("0.48"),
        fees=D("0"),
        fill_type="limit",
        timestamp_semantic=TimestampSemantic.BUCKET_CLOSE,
        is_maker=True,
    )
    # WAL serialize/deserialize preserves is_maker and tolerates legacy missing is_maker
    wal_row = serialize_trade(trade)
    assert wal_row["is_maker"] is True
    assert deserialize_trade(wal_row).is_maker is True
    legacy_wal = dict(wal_row)
    legacy_wal.pop("is_maker")
    assert deserialize_trade(legacy_wal).is_maker is None

    # Checkpoint codec roundtrips new fields AND decodes pre-change payloads cleanly
    order = _pending_limit("po-1", _NBA_GAME, "25", "0.48", post_only=True)
    encoded_order = encode_checkpoint_value(order)
    assert decode_checkpoint_value(encoded_order) == order

    assert isinstance(encoded_order, dict)
    raw_fields = encoded_order["fields"]
    assert isinstance(raw_fields, dict)
    legacy_fields = dict(raw_fields)
    legacy_fields.pop("post_only")
    raw_sig = legacy_fields["signal"]
    assert isinstance(raw_sig, dict)
    raw_sig_fields = raw_sig["fields"]
    assert isinstance(raw_sig_fields, dict)
    legacy_sig_fields = dict(raw_sig_fields)
    legacy_sig_fields.pop("post_only")
    assert "cancel_side" not in legacy_sig_fields
    legacy_sig: Dict[str, object] = {**raw_sig, "fields": legacy_sig_fields}
    legacy_fields["signal"] = legacy_sig
    legacy_encoded_order: Dict[str, object] = {**encoded_order, "fields": legacy_fields}
    decoded_legacy = decode_checkpoint_value(legacy_encoded_order)
    assert isinstance(decoded_legacy, PendingOrder)
    assert decoded_legacy.post_only is False
    assert decoded_legacy.signal.post_only is False
    assert decoded_legacy.signal.cancel_side is None

    # CancelSide enum roundtrips through checkpoint codec
    cancel_sig = Signal(
        signal_id="c1",
        strategy_id="TestMM",
        instrument_id=_NBA_GAME,
        timestamp=_T0,
        signal_type=SignalType.TARGET_WEIGHT,
        value=D("0"),
        confidence=1.0,
        order_type=SignalOrderType.CANCEL,
        cancel_side=CancelSide.BUY,
    )
    assert decode_checkpoint_value(encode_checkpoint_value(cancel_sig)) == cancel_sig


def test_intent_and_signal_validation_rejects_invalid_post_only_and_cancel_side() -> None:
    with pytest.raises(CandidateContractViolationError, match="post_only"):
        TradingIntent(
            _NBA_GAME, Side.LONG, D("0.1"), "bad", order_type=OrderType.MARKET, post_only=True
        )
    with pytest.raises(CandidateContractViolationError, match="cancel_side"):
        TradingIntent(
            _NBA_GAME,
            Side.FLAT,
            D("0"),
            "bad",
            order_type=OrderType.CANCEL,
            cancel_side=Side.FLAT,
        )
    with pytest.raises(CandidateContractViolationError, match="cancel_side"):
        TradingIntent(
            _NBA_GAME,
            Side.LONG,
            D("0.1"),
            "bad",
            order_type=OrderType.LIMIT,
            limit_price=D("0.50"),
            cancel_side=Side.LONG,
        )
    with pytest.raises(ValueError, match="post_only"):
        Signal(
            signal_id="s-bad",
            strategy_id="TestMM",
            instrument_id=_NBA_GAME,
            timestamp=_T0,
            signal_type=SignalType.TARGET_WEIGHT,
            value=D("0.1"),
            confidence=1.0,
            order_type=SignalOrderType.MARKET,
            post_only=True,
        )


def test_side_specific_cancel_drops_closing_ask_while_preserving_bid_when_holding_long() -> None:
    cfg = EngineConfig(
        initial_capital=D("10000"),
        primary_frequency="15s",
        frequencies=["15s"],
        fees_bps=0.0,
        fees_maker_bps=0.0,
        slippage_bps=0.0,
        limit_order_ttl_bars=20,
        limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=0.0,
            fees_taker_bps=0.0,
            slippage_bps=0.0,
            limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
        )
    )
    # Bar 0: buy 50 via market (fills at bar 1 open -> now holding +50 LONG).
    # Bar 2: post resting bid (+50 @ 0.45) and resting closing ask (FLAT @ 0.55 -> -50).
    # Bar 3: cancel ONLY Side.SHORT (the closing ask!) -> resting bid survives, ask is cancelled!
    strategy = _ScriptedStrategy(
        {
            0: [
                TradingIntent(
                    _NBA_GAME,
                    Side.LONG,
                    D("0.10"),
                    "open_long",
                    order_type=OrderType.MARKET,
                    target_quantity=D("50"),
                )
            ],
            2: [
                TradingIntent(
                    _NBA_GAME,
                    Side.LONG,
                    D("0.20"),
                    "add_bid",
                    order_type=OrderType.LIMIT,
                    limit_price=D("0.45"),
                    target_quantity=D("100"),
                    post_only=True,
                ),
                TradingIntent(
                    _NBA_GAME,
                    Side.FLAT,
                    D("0"),
                    "closing_ask",
                    order_type=OrderType.LIMIT,
                    limit_price=D("0.55"),
                    post_only=True,
                ),
            ],
            3: [
                TradingIntent(
                    _NBA_GAME,
                    Side.FLAT,
                    D("0"),
                    "cancel_ask_only",
                    order_type=OrderType.CANCEL,
                    cancel_side=Side.SHORT,
                )
            ],
        },
        freq="15s",
    )
    engine = TradingEngine(strategy=strategy, execution_adapter=adapter, config=cfg)
    for i in range(5):
        engine.process_bar(
            _bar(
                _NBA_GAME,
                _T0 + timedelta(seconds=15 * i),
                (0.50, 0.52, 0.48, 0.50),
                volume=500.0,
                frequency=Frequency.S_15,
            )
        )
    # At step 3 (before cancel runs), both bid (+50) and closing ask (-50) were pending
    step3_sides = {o.side for o in strategy.observed_views[3]}
    assert step3_sides == {Side.LONG, Side.SHORT}
    # At step 4 (after Side.SHORT cancel), ONLY the bid remains
    assert len(strategy.observed_views[4]) == 1
    assert strategy.observed_views[4][0].side is Side.LONG
    assert strategy.observed_views[4][0].limit_price == D("0.45")


# ---------------------------------------------------------------------------
# Round 2 regression proofs: stored-shape codec, TOUCH vs STRICT volume cap,
# post_only arrival bypass prevention, and LiveAdapter/ConfirmGateAdapter fail-closed
# ---------------------------------------------------------------------------


def test_r2_checkpoint_codec_omits_default_new_fields_and_roundtrips_non_defaults() -> None:
    default_order = _pending_limit("o-default", _PM_A, "25", "0.45", post_only=False)
    encoded_default = encode_checkpoint_value(default_order)
    assert isinstance(encoded_default, dict)
    order_fields = encoded_default["fields"]
    assert isinstance(order_fields, dict)
    assert "post_only" not in order_fields
    sig_fields = order_fields["signal"]["fields"]
    assert "post_only" not in sig_fields
    assert "cancel_side" not in sig_fields
    assert decode_checkpoint_value(encoded_default) == default_order

    default_trade = Trade(
        trade_id="t-default",
        instrument_id=_PM_A,
        timestamp=_T0,
        quantity=D("10"),
        price=D("0.50"),
        fees=D("0"),
    )
    encoded_default_trade = encode_checkpoint_value(default_trade)
    assert isinstance(encoded_default_trade, dict)
    assert "is_maker" not in encoded_default_trade["fields"]
    assert decode_checkpoint_value(encoded_default_trade) == default_trade

    po_order = _pending_limit("o-po", _PM_A, "25", "0.45", post_only=True)
    encoded_po = encode_checkpoint_value(po_order)
    assert isinstance(encoded_po, dict)
    assert encoded_po["fields"]["post_only"] is True
    assert encoded_po["fields"]["signal"]["fields"]["post_only"] is True
    assert decode_checkpoint_value(encoded_po) == po_order

    cancel_sig = Signal(
        signal_id="s-cancel",
        strategy_id="TestMM",
        instrument_id=_PM_A,
        timestamp=_T0,
        signal_type=SignalType.TARGET_WEIGHT,
        value=D("0"),
        confidence=1.0,
        order_type=SignalOrderType.CANCEL,
        cancel_side=CancelSide.SELL,
    )
    encoded_cancel = encode_checkpoint_value(cancel_sig)
    assert isinstance(encoded_cancel, dict)
    assert encoded_cancel["fields"]["cancel_side"] == {"$enum": "CancelSide", "value": "sell"}
    assert "post_only" not in encoded_cancel["fields"]
    assert decode_checkpoint_value(encoded_cancel) == cancel_sig

    for flag in (True, False):
        trade = Trade(
            trade_id=f"t-{flag}",
            instrument_id=_PM_A,
            timestamp=_T0,
            quantity=D("10"),
            price=D("0.50"),
            fees=D("0"),
            is_maker=flag,
        )
        encoded_trade = encode_checkpoint_value(trade)
        assert isinstance(encoded_trade, dict)
        assert encoded_trade["fields"]["is_maker"] is flag
        assert decode_checkpoint_value(encoded_trade) == trade


def test_r2_the_orders_of_one_bar_share_its_volume_under_both_policies() -> None:
    def _market_order(order_id: str, qty: str) -> PendingOrder:
        sig = Signal(
            signal_id=f"sig-{order_id}",
            strategy_id="TestMM",
            instrument_id=_NBA_GAME,
            timestamp=_T0,
            signal_type=SignalType.TARGET_WEIGHT,
            value=D("0.5"),
            confidence=1.0,
            order_type=SignalOrderType.MARKET,
        )
        return PendingOrder(
            order_id=order_id,
            signal=sig,
            instrument_id=_NBA_GAME,
            quantity=D(qty),
            order_type=SignalOrderType.MARKET,
            trigger_price=None,
            limit_price=None,
            created_bar_timestamp=_T0,
            ttl_bars=0,
        )

    bar_t1 = _side_bar(
        _NBA_GAME,
        _T0 + timedelta(seconds=15),
        (0.60, 0.70, 0.50, 0.65),
        (400.0, 300.0, 100.0),
    )
    portfolio = Portfolio(timestamp=_T0, cash=D("100000"))

    touch_queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    touch_queue.add(_market_order("a", "1000"))
    touch_queue.add(_market_order("b", "100"))
    touch_adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=0.0,
            fees_taker_bps=0.0,
            slippage_bps=0.0,
            fill_volume_basis=FillVolumeBasis.SAME_SIDE_TAKER,
            limit_fill_policy=LimitFillPolicy.TOUCH,
        )
    )
    touch_trades = touch_queue.try_fill_all(bar_t1, bar_t1.end_ts, touch_adapter, portfolio).filled
    assert [t.quantity for t in touch_trades] == [D("300")]

    strict_queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    strict_queue.add(_market_order("a", "1000"))
    strict_queue.add(_market_order("b", "100"))
    strict_adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=0.0,
            fees_taker_bps=0.0,
            slippage_bps=0.0,
            fill_volume_basis=FillVolumeBasis.SAME_SIDE_TAKER,
            limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
        )
    )
    strict_trades = strict_queue.try_fill_all(
        bar_t1, bar_t1.end_ts, strict_adapter, portfolio
    ).filled
    assert [t.quantity for t in strict_trades] == [D("300")]


def test_r2_post_only_arrival_crossing_declines_on_zero_thin_and_exhausted_volume() -> None:
    portfolio = Portfolio(timestamp=_T0, cash=D("10000"))
    t1 = _T0 + timedelta(seconds=15)
    t2 = _T0 + timedelta(seconds=30)

    # Case A: zero-volume bar on arrival (t+1) must STILL decline crossing post_only and release it
    adapter_zero = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=0.0,
            fees_taker_bps=50.0,
            slippage_bps=0.0,
            limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
        )
    )
    q_zero = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.REST)
    q_zero.add(_pending_limit("po-zero", _NBA_GAME, "100", "0.55", post_only=True))
    zero_bar_t1 = _bar(
        _NBA_GAME, t1, (0.50, 0.50, 0.50, 0.50), volume=0.0, frequency=Frequency.S_15
    )
    disp_t1 = q_zero.try_fill_all(zero_bar_t1, zero_bar_t1.end_ts, adapter_zero, portfolio)
    assert disp_t1.filled == []
    assert [o.order_id for o in disp_t1.released] == ["po-zero"]
    assert disp_t1.retained == []
    assert adapter_zero.fills_capped_by_participation == 0

    # Advancing to t+2 with ample volume must NOT produce a delayed 0%-fee maker fill
    q_zero.tick(_NBA_GAME)
    active_bar_t2 = _bar(
        _NBA_GAME, t2, (0.48, 0.52, 0.44, 0.49), volume=500.0, frequency=Frequency.S_15
    )
    disp_t2 = q_zero.try_fill_all(active_bar_t2, active_bar_t2.end_ts, adapter_zero, portfolio)
    assert disp_t2.filled == []

    # Case B: thin non-zero bar (volume < quantity) declines crossing post_only without bumping cap
    adapter_thin = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=0.0,
            fees_taker_bps=50.0,
            slippage_bps=0.0,
            max_participation_rate=D("1"),
            limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
        )
    )
    thin_bar = _bar(_NBA_GAME, t1, (0.50, 0.56, 0.48, 0.52), volume=25.0, frequency=Frequency.S_15)
    thin_res = adapter_thin.try_fill_limit_order(
        LimitFillRequest(_NBA_GAME, "po-thin", D("100"), D("0.55"), False, post_only=True),
        thin_bar,
        thin_bar.end_ts,
    )
    assert thin_res.filled is False
    assert thin_res.declined is OrderDeclineReason.POST_ONLY_WOULD_CROSS
    assert adapter_thin.fills_capped_by_participation == 0

    # Case C: BarVolumeBudget exhausted by sibling order on t+1 still declines crossing post_only
    adapter_exhausted = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=0.0,
            fees_taker_bps=50.0,
            slippage_bps=0.0,
            max_participation_rate=D("1"),
            limit_fill_policy=LimitFillPolicy.STRICT_TOUCH_THROUGH,
        )
    )
    q_exhausted = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.REST)
    q_exhausted.add(_pending_limit("sibling", _NBA_GAME, "100", "0.48", post_only=True))
    q_exhausted.add(_pending_limit("po-after", _NBA_GAME, "100", "0.55", post_only=True))
    exhaust_bar = _bar(
        _NBA_GAME, t1, (0.50, 0.56, 0.45, 0.49), volume=100.0, frequency=Frequency.S_15
    )
    disp_exh = q_exhausted.try_fill_all(
        exhaust_bar, exhaust_bar.end_ts, adapter_exhausted, portfolio
    )
    assert len(disp_exh.filled) == 1
    assert disp_exh.filled[0].price == D("0.48")
    assert [o.order_id for o in disp_exh.released] == ["po-after"]
    assert disp_exh.retained == []
    assert adapter_exhausted.fills_capped_by_participation == 0


def test_r2_live_adapter_and_confirm_gate_refuse_post_only_fail_closed() -> None:
    class _FailIfCalledExecutionEngine:
        def __init__(self) -> None:
            self.calls = 0

        def __getattr__(self, name: str) -> object:
            self.calls += 1
            raise AssertionError(f"execution_engine.{name} must not be called for post_only=True")

    class _ConfirmInnerStub:
        is_simulated = False
        execution_venue = "robinhood_equity"

        def __init__(self) -> None:
            self.calls = 0

        def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
            return ProposalTimeInForce.GTC

        def try_fill_limit_order(
            self,
            request: LimitFillRequest,
            bar: Bar,
            timestamp: datetime,
            wire_client_order_id: Optional[str] = None,
        ) -> object:
            self.calls += 1
            raise AssertionError("inner.try_fill_limit_order must not be called for post_only=True")

    class _ConfirmPortStub:
        def __init__(self) -> None:
            self.calls = 0

        def create(self, proposal: object) -> object:
            self.calls += 1
            raise AssertionError("port.create must not be called for post_only=True")

    exec_stub = _FailIfCalledExecutionEngine()
    live_adapter = LiveAdapter(
        cast(ExecutionEngine, exec_stub),
        order_admission=AllAdmissionGates(gates=()),
        pacing=LiveAdapterPacing(sleeper=lambda _: None, clock=lambda: 0.0),
    )
    bar = _bar(_PM_A, _T0, (0.50, 0.55, 0.45, 0.50), volume=100.0)
    req = LimitFillRequest(_PM_A, "live-po-1", D("10"), D("0.48"), False, post_only=True)
    live_res = live_adapter.try_fill_limit_order(req, bar, _T0)
    assert live_res.filled is False
    assert live_res.fill_proportion == D("0")
    assert live_res.declined is OrderDeclineReason.ORDER_KIND_UNSUPPORTED
    assert exec_stub.calls == 0

    confirm_inner = _ConfirmInnerStub()
    confirm_port = _ConfirmPortStub()
    gate = ConfirmGateAdapter(
        cast(LiveAdapter, confirm_inner),
        cast(EngineProposalPort, confirm_port),
        user_id="user-1",
        engine_id="engine-1",
        clock=lambda: _T0,
    )
    eq_bar = _bar("alpaca_equity:AAPL", _T0, (100.0, 101.0, 99.0, 100.0), volume=1000.0)
    eq_req = LimitFillRequest(
        "alpaca_equity:AAPL", "confirm-po-1", D("5"), D("99.50"), False, post_only=True
    )
    gate_res = gate.try_fill_limit_order(eq_req, eq_bar, _T0)
    assert gate_res.filled is False
    assert gate_res.fill_proportion == D("0")
    assert gate_res.declined is OrderDeclineReason.ORDER_KIND_UNSUPPORTED
    assert confirm_inner.calls == 0
    assert confirm_port.calls == 0
