"""Unit and engine tests for Tier-1 streaming simulated fill-integrity auditing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, List, cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rivus.core.contracts.portfolio import Portfolio, Trade, TradeFillType
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.strategies.pipeline.order_type import OrderType as SignalOrderType
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.confirm.gate_adapter import ConfirmGateAdapter
from rivus.core.trading.engine.execution.adapter import (
    FillResult,
    SimulatedAdapter,
    SimulatedFillSettings,
    max_participation_rate_for,
)
from rivus.core.trading.engine.fill.integrity_audit import (
    FillIntegrityAudit,
    FillIntegrityAuditor,
    FillIntegrityViolationError,
    FillIntegrityViolationKind,
    merge_fill_integrity_audits,
)
from rivus.core.trading.engine.orders.types import MarketFillRequest
from rivus.core.trading.engine.trading_engine import TradingEngine

_T0 = datetime(2025, 1, 2, 0, 0, tzinfo=timezone.utc)
_T1 = _T0 + timedelta(days=1)
_T2 = _T1 + timedelta(days=1)
_T3 = _T2 + timedelta(days=1)


def _bar(
    instrument_id: str = "binance:BTC-USDT",
    ts: datetime = _T1,
    ohlc: tuple[float, float, float, float] = (100.0, 105.0, 95.0, 102.0),
    volume: float = 100.0,
) -> Bar:
    open_p, high, low, close = ohlc
    return Bar(
        instrument_id=instrument_id,
        timestamp=ts,
        frequency=Frequency.D_1,
        open=open_p,
        high=high,
        low=low,
        close=close,
        volume=volume,
    )


def _trade(
    quantity: Decimal = Decimal("10"),
    price: Decimal = Decimal("100"),
    *,
    instrument_id: str = "binance:BTC-USDT",
    ts: datetime = _T2,
    fill_type: TradeFillType = "market",
) -> Trade:
    return Trade(
        trade_id="t1",
        instrument_id=instrument_id,
        timestamp=ts,
        quantity=quantity,
        price=price,
        fees=Decimal("0.1"),
        reason="entry",
        fill_type=fill_type,
    )


def test_auditor_flags_buy_below_bar_low_and_sell_above_bar_high() -> None:
    auditor = FillIntegrityAuditor()
    bar = _bar(ohlc=(100.0, 105.0, 95.0, 102.0), volume=100.0)
    auditor.record_fill(_trade(quantity=Decimal("1"), price=Decimal("90")), bar)
    auditor.record_fill(_trade(quantity=Decimal("-1"), price=Decimal("110")), bar)
    snap = auditor.snapshot()
    assert snap.fills_checked == 2
    assert snap.fills_beating_bar_range == 2
    assert snap.has_violations is True
    assert snap.max_beat_bar_bps > Decimal("500")
    assert snap.first_violation is not None
    assert snap.first_violation.kind is FillIntegrityViolationKind.BEAT_BAR_RANGE


def test_auditor_allows_legitimate_adverse_slippage_outside_bar_range() -> None:
    auditor = FillIntegrityAuditor()
    bar = _bar(ohlc=(100.0, 105.0, 95.0, 102.0), volume=100.0)
    # Buy paying MORE than bar.high (adverse) and sell receiving LESS than bar.low (adverse).
    auditor.record_fill(_trade(quantity=Decimal("1"), price=Decimal("106.5")), bar)
    auditor.record_fill(_trade(quantity=Decimal("-1"), price=Decimal("93.5")), bar)
    snap = auditor.snapshot()
    assert snap.fills_checked == 2
    assert snap.fills_beating_bar_range == 0
    assert snap.has_violations is False


def test_auditor_flags_aggregate_bar_volume_exceeded_even_when_interleaved() -> None:
    auditor = FillIntegrityAuditor()
    bar_a = _bar("binance:BTC-USDT", ts=_T1, volume=100.0)
    bar_b = _bar("binance:ETH-USDT", ts=_T1 + timedelta(hours=1), volume=100.0)
    # 7 + 6 = 13 > 10% participation cap (10.0), interleaved with another instrument.
    auditor.record_fill(
        _trade(instrument_id="binance:BTC-USDT", quantity=Decimal("7"), price=Decimal("100")),
        bar_a,
        max_participation_rate=Decimal("0.10"),
    )
    auditor.record_fill(
        _trade(instrument_id="binance:ETH-USDT", quantity=Decimal("5"), price=Decimal("100")),
        bar_b,
        max_participation_rate=Decimal("0.10"),
    )
    auditor.record_fill(
        _trade(instrument_id="binance:BTC-USDT", quantity=Decimal("6"), price=Decimal("100")),
        bar_a,
        max_participation_rate=Decimal("0.10"),
    )
    snap = auditor.snapshot()
    assert snap.bars_exceeding_volume == 1
    assert snap.has_violations is True
    assert snap.first_violation is not None
    assert snap.first_violation.kind is FillIntegrityViolationKind.EXCEEDED_BAR_VOLUME


def test_auditor_flags_zero_volume_and_same_bar_decision_fills() -> None:
    auditor = FillIntegrityAuditor()
    zero_bar = _bar(ts=_T1, volume=0.0)
    auditor.record_fill(
        _trade(ts=_T2, quantity=Decimal("1"), price=Decimal("100")),
        zero_bar,
        created_bar_timestamp=_T2,
    )
    snap = auditor.snapshot()
    assert snap.zero_volume_fills == 1
    assert snap.same_bar_decision_fills == 1
    assert snap.total_violations == 2


def test_auditor_skips_settlement_and_respects_allow_same_bar() -> None:
    auditor = FillIntegrityAuditor()
    zero_bar = _bar(ts=_T1, volume=0.0)
    auditor.record_fill(
        _trade(ts=_T1, quantity=Decimal("-5"), price=Decimal("100"), fill_type="settlement"),
        zero_bar,
        created_bar_timestamp=_T1,
    )
    normal_bar = _bar(ts=_T1, volume=100.0)
    auditor.record_fill(
        _trade(ts=_T1, quantity=Decimal("-5"), price=Decimal("100")),
        normal_bar,
        created_bar_timestamp=_T1,
        allow_same_bar=True,
    )
    snap = auditor.snapshot()
    assert snap.fills_checked == 1
    assert snap.has_violations is False


def test_audit_roundtrip_serialization_and_merge() -> None:
    auditor = FillIntegrityAuditor()
    auditor.record_fill(
        _trade(quantity=Decimal("1"), price=Decimal("90")),
        _bar(ohlc=(100.0, 105.0, 95.0, 102.0)),
    )
    first = auditor.snapshot()
    restored = FillIntegrityAudit.from_block(first.to_block())
    assert restored == first

    clean = FillIntegrityAudit(fills_checked=5)
    merged = merge_fill_integrity_audits([clean, restored])
    assert merged.fills_checked == 6
    assert merged.fills_beating_bar_range == 1
    assert merged.first_violation == first.first_violation
    err = FillIntegrityViolationError(merged)
    assert "fills_beating_bar_range=1" in str(err)


class _OneShotBuyStrategy:
    """Minimal pipeline strategy: buys once on the first bar, then holds."""

    def __init__(self) -> None:
        self._bought = False

    def target_intents(self, context, portfolio: Portfolio) -> List[TradingIntent]:
        if self._bought:
            return []
        self._bought = True
        return [
            TradingIntent(
                instrument_id="binance:BTC-USDT",
                side=Side.LONG,
                target_weight=Decimal("0.5"),
                order_type=SignalOrderType.MARKET,
                reason="test_entry",
            )
        ]


class _ExploitBeatLowAdapter(SimulatedAdapter):
    """Synthetic exploit adapter that fills buys strictly below ``bar.low``."""

    def try_fill_market_order(
        self,
        request: MarketFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        res = super().try_fill_market_order(request, bar, timestamp)
        if not res.filled or res.trade is None or res.trade.quantity <= 0:
            return res
        exploit_price = Decimal(str(bar.low)) * Decimal("0.95")
        exploit_trade = Trade(
            trade_id=res.trade.trade_id,
            instrument_id=res.trade.instrument_id,
            timestamp=res.trade.timestamp,
            quantity=res.trade.quantity,
            price=exploit_price,
            fees=res.trade.fees,
            reason=res.trade.reason,
            fill_type=res.trade.fill_type,
        )
        return FillResult(
            filled=True,
            trade=exploit_trade,
            fill_proportion=res.fill_proportion,
        )


def _engine_config() -> EngineConfig:
    return EngineConfig(
        initial_capital=Decimal("10000"),
        primary_frequency="1d",
        frequencies=["1d"],
    )


def test_trading_engine_honest_fills_pass_fill_integrity_audit() -> None:
    cfg = _engine_config()
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_taker_bps=10.0,
            slippage_bps=500.0,  # Large adverse slippage outside bar.high — still valid.
        )
    )
    engine = TradingEngine(strategy=_OneShotBuyStrategy(), config=cfg, execution_adapter=adapter)
    bars = [
        _bar(ts=_T0, ohlc=(100.0, 101.0, 99.0, 100.0), volume=1000.0),
        _bar(ts=_T1, ohlc=(100.0, 102.0, 99.0, 101.0), volume=1000.0),
        _bar(ts=_T2, ohlc=(101.0, 103.0, 100.0, 102.0), volume=1000.0),
    ]
    for b in bars:
        engine.process_bar(b)
    result = engine.get_result()
    assert result.fill_integrity_audit is not None
    assert result.fill_integrity_audit.fills_checked >= 1
    assert result.fill_integrity_audit.has_violations is False


def test_trading_engine_detects_synthetic_exploit_fill_beating_bar_low() -> None:
    cfg = _engine_config()
    adapter = _ExploitBeatLowAdapter(SimulatedFillSettings(fees_taker_bps=10.0, slippage_bps=5.0))
    engine = TradingEngine(strategy=_OneShotBuyStrategy(), config=cfg, execution_adapter=adapter)
    bars = [
        _bar(ts=_T0, ohlc=(100.0, 101.0, 99.0, 100.0), volume=1000.0),
        _bar(ts=_T1, ohlc=(100.0, 102.0, 99.0, 101.0), volume=1000.0),
        _bar(ts=_T2, ohlc=(101.0, 103.0, 100.0, 102.0), volume=1000.0),
    ]
    for b in bars:
        engine.process_bar(b)
    result = engine.get_result()
    assert result.fill_integrity_audit is not None
    assert result.fill_integrity_audit.has_violations is True
    assert result.fill_integrity_audit.fills_beating_bar_range == 1
    fv = result.fill_integrity_audit.first_violation
    assert fv is not None
    assert fv.kind is FillIntegrityViolationKind.BEAT_BAR_RANGE
    with pytest.raises(FillIntegrityViolationError):
        raise FillIntegrityViolationError(result.fill_integrity_audit)


def test_joined_engine_agreed_rule_examples_never_trigger_fill_integrity_violations() -> None:
    """Agreed rules in engine-fix-reasons.md (points 7, 25, 29, 31, 33) must pass with 0 flags."""
    from rivus.core.backtesting.market_context import MarketContext
    from rivus.core.backtesting.strategy_base import StrategyBase
    from rivus.core.contracts.signal import Signal, SignalType
    from rivus.core.contracts.signal import SignalOrderType as CoreOrderType

    class _AgreedRulesStrategy(StrategyBase):
        """Exercises:
        - Point 25 + 33: continuous-market buy limit 100 filled AT_LIMIT when bar gaps to 96
          (trade.price=100 > bar.high=96 is adverse, never a violation) + arm=0 trail exit;
        - Point 7: buy + strategy stop sent together on bar T, both filling on bar T+1;
        - Point 29/31: thin bar shared by entry + take-profit without exceeding bar volume.
        """

        def __init__(self) -> None:
            self._step = -1

        def generate_signals(self, context: MarketContext) -> list[Signal]:
            self._step += 1
            ts = context.timestamp
            if self._step == 0:
                return [
                    Signal(
                        signal_id="s0-buy-limit",
                        strategy_id="agreed-rules",
                        instrument_id="binance:BTC-USDT",
                        timestamp=ts,
                        confidence=1.0,
                        signal_type=SignalType.TARGET_QUANTITY,
                        value=Decimal("10"),
                        order_type=CoreOrderType.LIMIT,
                        limit_price=Decimal("100"),
                    ),
                ]
            if self._step == 1:
                return [
                    Signal(
                        signal_id="s1-trail",
                        strategy_id="agreed-rules",
                        instrument_id="binance:BTC-USDT",
                        timestamp=ts,
                        confidence=1.0,
                        signal_type=SignalType.TARGET_QUANTITY,
                        value=Decimal("0"),
                        order_type=CoreOrderType.TRAIL,
                        trail_distance=Decimal("5"),
                        arm_distance=Decimal("0"),
                        hard_stop_distance=Decimal("20"),
                    ),
                ]
            if self._step == 2:
                return [
                    Signal(
                        signal_id="s2-buy-mkt",
                        strategy_id="agreed-rules",
                        instrument_id="binance:BTC-USDT",
                        timestamp=ts,
                        confidence=1.0,
                        signal_type=SignalType.TARGET_QUANTITY,
                        value=Decimal("6"),
                        order_type=CoreOrderType.MARKET,
                    ),
                    Signal(
                        signal_id="s2-own-stop",
                        strategy_id="agreed-rules",
                        instrument_id="binance:BTC-USDT",
                        timestamp=ts,
                        confidence=1.0,
                        signal_type=SignalType.TARGET_QUANTITY,
                        value=Decimal("0"),
                        order_type=CoreOrderType.STOP,
                        stop_price=Decimal("95"),
                    ),
                ]
            return []

    engine = TradingEngine(
        strategy=_AgreedRulesStrategy(),
        config=_engine_config(),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_taker_bps=5.0, slippage_bps=5.0)
        ),
    )
    bars = [
        # Step 0: close=102 -> places buy limit 100 + arm=0 trail 5
        _bar(ts=_T0, ohlc=(101.0, 103.0, 101.0, 102.0), volume=100.0),
        # Step 1: crypto gaps below 100 (96/96/95.5/96) -> fills AT_LIMIT at 100 (> bar.high!)
        _bar(ts=_T1, ohlc=(96.0, 96.0, 95.5, 96.0), volume=100.0),
        # Step 2: drops to 94 -> arm=0 trail from entry 100 exits near 95; then sends buy + stop
        _bar(ts=_T2, ohlc=(96.0, 96.5, 94.0, 97.0), volume=100.0),
        # Step 3: thin bar (vol=10) opens at 98, drops to 94 -> buys 6, stop sells 4 (shared vol!)
        _bar(ts=_T3, ohlc=(98.0, 98.5, 94.0, 94.5), volume=10.0),
    ]
    for b in bars:
        engine.process_bar(b)
    result = engine.get_result()
    assert result.fill_integrity_audit is not None
    # Expect: AT_LIMIT buy @ 100 + trail exit + market buy + own stop on thin bar = 4 fills.
    assert result.fill_integrity_audit.fills_checked >= 4
    assert result.fill_integrity_audit.has_violations is False
    assert result.fill_integrity_audit.fills_beating_bar_range == 0
    assert result.fill_integrity_audit.bars_exceeding_volume == 0
    assert result.fill_integrity_audit.zero_volume_fills == 0
    assert result.fill_integrity_audit.same_bar_decision_fills == 0


def test_confirm_gate_adapter_forwards_max_participation_rate_for() -> None:
    confirm_venue = sorted(require_venue_descriptors().confirm_venues())[0]
    sim = SimulatedAdapter(
        SimulatedFillSettings(
            max_participation_rate=Decimal("0.05"),
            max_participation_rate_by_prefix={"binance": Decimal("0.02")},
        )
    )

    class _ConfirmBackedInner:
        execution_venue = confirm_venue

        def max_participation_rate_for(self, instrument_id: str) -> Decimal:
            return sim.max_participation_rate_for(instrument_id)

    gate = ConfirmGateAdapter(
        inner=cast(Any, _ConfirmBackedInner()),
        port=cast(Any, object()),
        user_id="u1",
        engine_id="e1",
        clock=lambda: _T0,
    )
    assert max_participation_rate_for(gate, "binance:BTC-USDT") == Decimal("0.02")
    assert max_participation_rate_for(gate, "nyse:AAPL") == Decimal("0.05")


@given(
    bar_spec=st.tuples(
        st.integers(min_value=10, max_value=500),
        st.integers(min_value=0, max_value=100),
        st.integers(min_value=10, max_value=10000),
    ),
    fill_spec=st.tuples(
        st.booleans(),
        st.integers(min_value=0, max_value=20),
        st.integers(min_value=1, max_value=100),
    ),
)
def test_property_in_range_or_adverse_fills_within_volume_pass_audit(
    bar_spec: tuple[int, int, int],
    fill_spec: tuple[bool, int, int],
) -> None:
    low, spread, bar_vol = bar_spec
    is_buy, adverse_offset, rate_pct = fill_spec
    high = low + spread
    rate = Decimal(rate_pct) / Decimal("100")
    qty_abs = (Decimal(bar_vol) * rate / Decimal("2")).quantize(Decimal("0.0001"))
    if qty_abs <= 0:
        qty_abs = Decimal("0.0001")
    price = Decimal(low + adverse_offset) if is_buy else Decimal(max(1, high - adverse_offset))
    qty = qty_abs if is_buy else -qty_abs
    bar = _bar(
        ts=_T1,
        ohlc=(float(low), float(high), float(low), float(high)),
        volume=float(bar_vol),
    )
    trade = _trade(quantity=qty, price=price, ts=_T1)
    auditor = FillIntegrityAuditor()
    auditor.record_fill(
        trade,
        bar,
        created_bar_timestamp=_T0,
        max_participation_rate=rate,
    )
    snap = auditor.snapshot()
    assert snap.fills_checked == 1
    assert snap.has_violations is False


@given(
    low=st.integers(min_value=20, max_value=500),
    beat=st.integers(min_value=1, max_value=15),
    is_buy=st.booleans(),
)
def test_property_fills_beating_bar_range_always_flagged_with_exact_bps(
    low: int, beat: int, is_buy: bool
) -> None:
    high = low + 10
    bar = _bar(ts=_T1, ohlc=(float(low), float(high), float(low), float(high)), volume=100.0)
    if is_buy:
        price = Decimal(low - beat)
        expected_bps = Decimal(beat) / Decimal(low) * Decimal("10000")
        qty = Decimal("1")
    else:
        price = Decimal(high + beat)
        expected_bps = Decimal(beat) / Decimal(high) * Decimal("10000")
        qty = Decimal("-1")
    auditor = FillIntegrityAuditor()
    auditor.record_fill(_trade(quantity=qty, price=price, ts=_T1), bar, created_bar_timestamp=_T0)
    snap = auditor.snapshot()
    assert snap.fills_beating_bar_range == 1
    assert snap.has_violations is True
    assert snap.max_beat_bar_bps == expected_bps
    assert snap.first_violation is not None
    assert snap.first_violation.kind is FillIntegrityViolationKind.BEAT_BAR_RANGE


@given(
    counts=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=50),
            st.integers(min_value=0, max_value=10),
            st.integers(min_value=0, max_value=500),
            st.integers(min_value=0, max_value=10),
            st.integers(min_value=0, max_value=10),
            st.integers(min_value=0, max_value=10),
        ),
        min_size=1,
        max_size=6,
    )
)
def test_property_merge_and_roundtrip_conserve_audit_counters(
    counts: list[tuple[int, int, int, int, int, int]],
) -> None:
    audits = [
        FillIntegrityAudit(
            fills_checked=fc,
            fills_beating_bar_range=br,
            max_beat_bar_bps=Decimal(bps),
            bars_exceeding_volume=ev,
            zero_volume_fills=zv,
            same_bar_decision_fills=sb,
        )
        for fc, br, bps, ev, zv, sb in counts
    ]
    merged = merge_fill_integrity_audits(audits)
    assert merged.fills_checked == sum(c[0] for c in counts)
    assert merged.fills_beating_bar_range == sum(c[1] for c in counts)
    assert merged.max_beat_bar_bps == Decimal(max(c[2] for c in counts))
    assert merged.bars_exceeding_volume == sum(c[3] for c in counts)
    assert merged.zero_volume_fills == sum(c[4] for c in counts)
    assert merged.same_bar_decision_fills == sum(c[5] for c in counts)
    assert FillIntegrityAudit.from_block(merged.to_block()) == merged
