"""Regression and invariant tests for price-scaled bar volume alignment.

Covers HFQ (backward-adjusted, ``adj_factor > 1``) and QFQ (forward-adjusted, ``rel < 1``)
equity bars whose OHLC prices are scaled by ``price_scale_factor`` while ``bar.volume`` remains
in raw unadjusted shares. Verifies that ``allowance.py`` and ``integrity_audit.py`` enforce the
exact same notional-invariant participation bound (``qty_adj * price_adj == qty_raw * price_raw``),
fail loud on invalid scale factors, and leave unadjusted US/crypto bars untouched.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from typing import List, cast

import pyarrow as pa
import pytest
from hypothesis import given
from hypothesis import strategies as st

from rivus.adapters.tencent.bars import AShareBarFetchSource, AshareHistoryPayloadError, _scale_bar
from rivus.core.backtesting.bar_snapshot import BarSnapshot
from rivus.core.backtesting.checkpoint_codec import decode_checkpoint_value, encode_checkpoint_value
from rivus.core.contracts.market_event import BarValues, EventHeader, MarketEvent
from rivus.core.contracts.portfolio import Portfolio, Trade
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.bars.rest_conversion import (
    convert_rest_bar_to_engine_bar,
    convert_rest_bars_to_engine_bars,
)
from rivus.core.market_data.client import Bar as RestBar
from rivus.core.strategies.pipeline.order_type import OrderType as SignalOrderType
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import (
    SimulatedAdapter,
    SimulatedFillSettings,
)
from rivus.core.trading.engine.fill.allowance import (
    BarVolumeBudget,
    FillAllowance,
    aligned_bar_volume,
    compute_fill_allowance,
    resolve_volume_price_scale,
)
from rivus.core.trading.engine.fill.integrity_audit import (
    FillIntegrityAuditor,
    FillIntegrityViolationKind,
)
from rivus.core.trading.engine.fill.types import FillVolumeBasis
from rivus.core.trading.engine.market.bar_data_producer import BarDataProducer
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.execution.a_share_policy import (
    AShareSessionContext,
    clear_a_share_session_context_resolvers,
    register_a_share_session_context_resolver,
    unregister_a_share_session_context_resolver,
)
from rivus.core.trading.recording.timeline_spill_codec import BAR_STRUCT, _decode_bars, _encode_bar

_UTC = timezone.utc
_T0 = datetime(2025, 1, 2, 0, 0, tzinfo=_UTC)
_T1 = _T0 + timedelta(days=1)
_T2 = _T1 + timedelta(days=1)


def _engine_bar(
    *,
    instrument_id: str = "ashare_equity:600519.SH",
    ts: datetime = _T1,
    price: float = 100.0,
    volume: float = 1_000_000.0,
    price_scale_factor: float = float("nan"),
) -> Bar:
    return Bar(
        instrument_id=instrument_id,
        timestamp=ts,
        frequency=Frequency.D_1,
        open=price,
        high=price * 1.02,
        low=price * 0.98,
        close=price,
        volume=volume,
        is_sealed=True,
        price_scale_factor=price_scale_factor,
    )


def _trade(
    quantity: Decimal,
    price: Decimal,
    *,
    instrument_id: str = "ashare_equity:600519.SH",
    ts: datetime = _T2,
) -> Trade:
    return Trade(
        trade_id="t-align",
        instrument_id=instrument_id,
        timestamp=ts,
        quantity=quantity,
        price=price,
        fees=Decimal("0"),
        reason="entry",
        fill_type="market",
    )


def test_hfq_bar_caps_order_at_exact_5pct_of_adjusted_volume_not_50pct() -> None:
    """HFQ (adj_factor=10): 5% cap on 1,000,000 raw shares is 5,000 HFQ units (= 5% notional)."""
    raw_price = Decimal("10")
    adj_factor = Decimal("10")
    hfq_price = raw_price * adj_factor  # 100
    raw_volume = Decimal("1000000")  # raw notional = 10,000,000
    rate = Decimal("0.05")  # 5% notional = 500,000 => 5,000 HFQ units

    bar_with_field = _engine_bar(
        instrument_id="tushare_ashare:600519.SH",
        price=float(hfq_price),
        volume=float(raw_volume),
        price_scale_factor=float(adj_factor),
    )
    allowance = compute_fill_allowance(bar_with_field, Decimal("20000"), rate)
    assert allowance.bar_volume == Decimal("100000")
    assert allowance.fillable_quantity == Decimal("5000")
    assert allowance.capped is True
    assert allowance.fillable_quantity * hfq_price == raw_volume * raw_price * rate

    # Explicit price_scale_factor override (e.g. from AShareSessionContext when bar field is NaN).
    bar_without_field = _engine_bar(
        instrument_id="tushare_ashare:600519.SH",
        price=float(hfq_price),
        volume=float(raw_volume),
    )
    override_allowance = compute_fill_allowance(
        bar_without_field, Decimal("20000"), rate, price_scale_factor=adj_factor
    )
    assert override_allowance.bar_volume == Decimal("100000")
    assert override_allowance.fillable_quantity == Decimal("5000")
    assert override_allowance.capped is True

    # Shared BarVolumeBudget across competing fills enforces the same 5,000 HFQ-unit cap.
    budget = BarVolumeBudget()
    first = compute_fill_allowance(
        bar_without_field, Decimal("3000"), rate, price_scale_factor=adj_factor
    )
    assert first.fillable_quantity == Decimal("3000")
    budget.consume(bar_without_field, first.fillable_quantity, FillVolumeBasis.TOTAL)
    second_raw = compute_fill_allowance(
        bar_without_field, Decimal("4000"), rate, price_scale_factor=adj_factor
    )
    second_capped = budget.cap_allowance(
        bar_without_field, Decimal("4000"), rate, FillVolumeBasis.TOTAL, second_raw
    )
    assert second_capped.fillable_quantity == Decimal("2000")
    assert second_capped.capped is True


def test_qfq_bar_caps_order_at_exact_5pct_of_adjusted_volume_not_2_5pct() -> None:
    """QFQ (rel=0.5): 5% cap on 1,000,000 raw shares is 100,000 QFQ units (= 5% notional)."""
    raw_price = Decimal("100")
    rel = Decimal("0.5")
    qfq_price = raw_price * rel  # 50
    raw_volume = Decimal("1000000")  # raw notional = 100,000,000
    rate = Decimal("0.05")  # 5% notional = 5,000,000 => 100,000 QFQ units

    bar = _engine_bar(
        instrument_id="ashare_equity:600519.SH",
        price=float(qfq_price),
        volume=float(raw_volume),
        price_scale_factor=float(rel),
    )
    allowance = compute_fill_allowance(bar, Decimal("200000"), rate)
    assert allowance.bar_volume == Decimal("2000000")
    assert allowance.fillable_quantity == Decimal("100000")
    assert allowance.capped is True
    assert allowance.fillable_quantity * qfq_price == raw_volume * raw_price * rate

    # Competing fills on the same QFQ bar share the exact 100,000 QFQ-unit budget.
    budget = BarVolumeBudget()
    first = compute_fill_allowance(bar, Decimal("60000"), rate)
    assert first.fillable_quantity == Decimal("60000")
    budget.consume(bar, first.fillable_quantity, FillVolumeBasis.TOTAL)
    second_raw = compute_fill_allowance(bar, Decimal("60000"), rate)
    second_capped = budget.cap_allowance(
        bar, Decimal("60000"), rate, FillVolumeBasis.TOTAL, second_raw
    )
    assert second_capped.fillable_quantity == Decimal("40000")
    assert second_capped.capped is True


def test_integrity_auditor_agrees_identically_with_allowance_on_hfq_and_qfq_bars() -> None:
    rate = Decimal("0.05")

    # 1. HFQ (adj_factor=10): exact 5,000 passes; naive raw-volume 50,000 trips EXCEEDED_BAR_VOLUME.
    hfq_bar = _engine_bar(
        instrument_id="tushare_ashare:600519.SH",
        price=100.0,
        volume=1_000_000.0,
        price_scale_factor=10.0,
    )
    hfq_allowance = compute_fill_allowance(hfq_bar, Decimal("20000"), rate)
    assert hfq_allowance.fillable_quantity == Decimal("5000")

    ok_hfq = FillIntegrityAuditor()
    ok_hfq.record_fill(
        _trade(
            hfq_allowance.fillable_quantity,
            Decimal("100"),
            instrument_id=hfq_bar.instrument_id,
        ),
        hfq_bar,
        created_bar_timestamp=_T0,
        max_participation_rate=rate,
    )
    assert ok_hfq.snapshot().has_violations is False

    bad_hfq = FillIntegrityAuditor()
    bad_hfq.record_fill(
        _trade(Decimal("50000"), Decimal("100"), instrument_id=hfq_bar.instrument_id),
        hfq_bar,
        created_bar_timestamp=_T0,
        max_participation_rate=rate,
    )
    snap_bad_hfq = bad_hfq.snapshot()
    assert snap_bad_hfq.bars_exceeding_volume == 1
    assert snap_bad_hfq.first_violation is not None
    assert snap_bad_hfq.first_violation.kind is FillIntegrityViolationKind.EXCEEDED_BAR_VOLUME

    # 2. QFQ (rel=0.5): exact 100,000 passes (no false trip!); 100,001 trips EXCEEDED_BAR_VOLUME.
    qfq_bar = _engine_bar(
        instrument_id="ashare_equity:600519.SH",
        price=50.0,
        volume=1_000_000.0,
        price_scale_factor=0.5,
    )
    qfq_allowance = compute_fill_allowance(qfq_bar, Decimal("200000"), rate)
    assert qfq_allowance.fillable_quantity == Decimal("100000")

    ok_qfq = FillIntegrityAuditor()
    ok_qfq.record_fill(
        _trade(qfq_allowance.fillable_quantity, Decimal("50"), instrument_id=qfq_bar.instrument_id),
        qfq_bar,
        created_bar_timestamp=_T0,
        max_participation_rate=rate,
    )
    assert ok_qfq.snapshot().has_violations is False

    bad_qfq = FillIntegrityAuditor()
    bad_qfq.record_fill(
        _trade(Decimal("100001"), Decimal("50"), instrument_id=qfq_bar.instrument_id),
        qfq_bar,
        created_bar_timestamp=_T0,
        max_participation_rate=rate,
    )
    snap_bad_qfq = bad_qfq.snapshot()
    assert snap_bad_qfq.bars_exceeding_volume == 1
    assert snap_bad_qfq.first_violation is not None
    assert snap_bad_qfq.first_violation.kind is FillIntegrityViolationKind.EXCEEDED_BAR_VOLUME


def test_unadjusted_and_us_and_crypto_bars_are_100pct_unchanged() -> None:
    rate = Decimal("0.05")
    cases = [
        _engine_bar(instrument_id="binance:BTC-USDT", price=50000.0, volume=1000.0),
        _engine_bar(
            instrument_id="binance:BTC-USDT",
            price=50000.0,
            volume=1000.0,
            price_scale_factor=1.0,
        ),
        # US equity bar with split_factor=4.0: volume is already split-adjusted, so
        # price_scale_factor is NaN and volume must NOT be divided by split_factor.
        Bar(
            instrument_id="us_equity:NVDA",
            timestamp=_T1,
            frequency=Frequency.D_1,
            open=125.0,
            high=127.5,
            low=122.5,
            close=125.0,
            volume=1000.0,
            is_sealed=True,
            split_factor=4.0,
        ),
        _engine_bar(
            instrument_id="ashare_equity:600519.SH",
            price=1000.0,
            volume=1000.0,
        ),
    ]
    for bar in cases:
        allowance = compute_fill_allowance(bar, Decimal("200"), rate)
        assert allowance == FillAllowance(
            fillable_quantity=Decimal("50"),
            requested_quantity=Decimal("200"),
            bar_volume=Decimal("1000"),
            capped=True,
        )
        auditor = FillIntegrityAuditor()
        auditor.record_fill(
            _trade(Decimal("50"), Decimal(str(bar.open)), instrument_id=bar.instrument_id),
            bar,
            created_bar_timestamp=_T0,
            max_participation_rate=rate,
        )
        assert auditor.snapshot().has_violations is False
        auditor.record_fill(
            _trade(Decimal("1"), Decimal(str(bar.open)), instrument_id=bar.instrument_id),
            bar,
            created_bar_timestamp=_T0,
            max_participation_rate=rate,
        )
        assert auditor.snapshot().bars_exceeding_volume == 1


@pytest.mark.parametrize("bad_scale", [0.0, -1.0, float("inf"), float("-inf")])
def test_invalid_bar_price_scale_factor_fails_loud_even_on_zero_volume(bad_scale: float) -> None:
    bar = _engine_bar(volume=0.0, price_scale_factor=bad_scale)
    with pytest.raises(ValueError, match="price_scale_factor"):
        compute_fill_allowance(bar, Decimal("10"), Decimal("0.05"))
    auditor = FillIntegrityAuditor()
    with pytest.raises(ValueError, match="price_scale_factor"):
        auditor.record_fill(
            _trade(Decimal("10"), Decimal("100")),
            bar,
            created_bar_timestamp=_T0,
            max_participation_rate=Decimal("0.05"),
        )


@pytest.mark.parametrize(
    "bad_override",
    [Decimal("0"), Decimal("-2"), Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")],
)
def test_invalid_explicit_price_scale_factor_fails_loud(bad_override: Decimal) -> None:
    bar = _engine_bar(volume=1000.0)
    with pytest.raises(ValueError, match="price_scale_factor"):
        compute_fill_allowance(bar, Decimal("10"), Decimal("0.05"), price_scale_factor=bad_override)
    with pytest.raises(ValueError, match="price_scale_factor"):
        resolve_volume_price_scale(bar, bad_override)
    auditor = FillIntegrityAuditor(price_scale_factor_resolver=lambda _iid, _b: bad_override)
    with pytest.raises(ValueError, match="price_scale_factor"):
        auditor.record_fill(
            _trade(Decimal("10"), Decimal("100")),
            bar,
            created_bar_timestamp=_T0,
            max_participation_rate=Decimal("0.05"),
        )


def test_tencent_scale_bar_rejects_non_positive_or_non_finite_multiplier() -> None:
    raw = RestBar("ashare_equity:600519.SH", _T0, 100.0, 102.0, 99.0, 101.0, 1_000_000.0)
    for bad in (0.0, -0.5, float("nan"), float("inf"), True, False):
        with pytest.raises(AshareHistoryPayloadError, match="price scale multiplier"):
            _scale_bar(raw, cast(float, bad))


def test_conflicting_bar_and_resolver_price_scale_factor_fails_loud() -> None:
    """Disagreeing bar.price_scale_factor and explicit resolver scale must raise ValueError."""
    bar_qfq = _engine_bar(price=50.0, volume=1_000_000.0, price_scale_factor=0.5)
    with pytest.raises(ValueError, match="Conflicting price_scale_factor"):
        resolve_volume_price_scale(bar_qfq, Decimal("10.0"))
    with pytest.raises(ValueError, match="Conflicting price_scale_factor"):
        compute_fill_allowance(
            bar_qfq, Decimal("1000"), Decimal("0.05"), price_scale_factor=Decimal("10.0")
        )
    auditor = FillIntegrityAuditor(price_scale_factor_resolver=lambda _iid, _b: Decimal("10.0"))
    with pytest.raises(ValueError, match="Conflicting price_scale_factor"):
        auditor.record_fill(
            _trade(Decimal("1000"), Decimal("50")),
            bar_qfq,
            created_bar_timestamp=_T0,
            max_participation_rate=Decimal("0.05"),
        )

    bar_unit = _engine_bar(price=100.0, volume=1_000_000.0, price_scale_factor=1.0)
    with pytest.raises(ValueError, match="Conflicting price_scale_factor"):
        resolve_volume_price_scale(bar_unit, Decimal("10.0"))

    # Matching bar and resolver values (exact or within tight float tolerance) succeed cleanly.
    bar_hfq = _engine_bar(price=100.0, volume=1_000_000.0, price_scale_factor=10.0)
    assert resolve_volume_price_scale(bar_hfq, Decimal("10.0")) == Decimal("10.0")
    assert resolve_volume_price_scale(bar_hfq, Decimal("10.0000000001")) == Decimal("10.0000000001")


@pytest.mark.parametrize("bad_bool", [True, False])
def test_bool_price_scale_factor_is_rejected_with_value_error(bad_bool: bool) -> None:
    bar_with_bool = _engine_bar(volume=1000.0, price_scale_factor=cast(float, bad_bool))
    with pytest.raises(ValueError, match="price_scale_factor"):
        resolve_volume_price_scale(bar_with_bool)
    with pytest.raises(ValueError, match="price_scale_factor"):
        compute_fill_allowance(bar_with_bool, Decimal("10"), Decimal("0.05"))
    auditor = FillIntegrityAuditor()
    with pytest.raises(ValueError, match="price_scale_factor"):
        auditor.record_fill(
            _trade(Decimal("10"), Decimal("100")),
            bar_with_bool,
            created_bar_timestamp=_T0,
            max_participation_rate=Decimal("0.05"),
        )

    plain_bar = _engine_bar(volume=1000.0)
    with pytest.raises(ValueError, match="price_scale_factor"):
        resolve_volume_price_scale(plain_bar, cast(Decimal, bad_bool))
    with pytest.raises(ValueError, match="price_scale_factor"):
        compute_fill_allowance(
            plain_bar, Decimal("10"), Decimal("0.05"), price_scale_factor=cast(Decimal, bad_bool)
        )


class _OneShotLimitBuyStrategy:
    """Queues one resting LIMIT buy on the first bar to test suspended/halted zero-volume days."""

    def __init__(self, instrument_id: str, limit_price: Decimal) -> None:
        self._instrument_id = instrument_id
        self._limit_price = limit_price
        self._sent = False

    def target_intents(self, _context: object, _portfolio: Portfolio) -> List[TradingIntent]:
        if self._sent:
            return []
        self._sent = True
        return [
            TradingIntent(
                instrument_id=self._instrument_id,
                side=Side.LONG,
                target_weight=Decimal("0.20"),
                order_type=SignalOrderType.LIMIT,
                limit_price=self._limit_price,
                reason="test_resting_limit",
            )
        ]


@pytest.mark.parametrize(
    ("is_suspended", "is_intraday_halt", "zero_vol"),
    [
        (True, False, 0.0),
        (False, True, 0.0),
        (True, False, float("nan")),
    ],
)
def test_suspended_or_halted_zero_volume_bar_does_not_crash_resting_limit(
    is_suspended: bool,
    is_intraday_halt: bool,
    zero_vol: float,
) -> None:
    """Resting LIMIT order skips a suspended/halted zero-volume bar missing scale and fills next."""
    instrument = "tushare_ashare:600519.SH"
    adj_factor = Decimal("10")
    day_queue = datetime(2025, 1, 2, 0, 0, tzinfo=_UTC)  # Thu: emits LIMIT @ 95
    day_rest = datetime(2025, 1, 3, 0, 0, tzinfo=_UTC)  # Fri: low 98 > 95, order rests
    day_halted = datetime(2025, 1, 6, 0, 0, tzinfo=_UTC)  # Mon: suspended/halted, vol=0/NaN
    day_resume = datetime(2025, 1, 7, 0, 0, tzinfo=_UTC)  # Tue: active, opens 94 -> fills
    seen_halted_day = False

    def _resolver(
        instrument_id: str, now: datetime, _field_store: object | None
    ) -> AShareSessionContext | None:
        nonlocal seen_halted_day
        if instrument_id != instrument:
            return None
        if now.date() == day_halted.date():
            seen_halted_day = True
            return AShareSessionContext(
                is_suspended=is_suspended,
                is_intraday_halt=is_intraday_halt,
                price_scale_factor=None,
                require_price_scale_factor=True,
            )
        return AShareSessionContext(
            price_scale_factor=adj_factor,
            require_price_scale_factor=True,
        )

    register_a_share_session_context_resolver(_resolver)
    try:
        cfg = EngineConfig(
            initial_capital=Decimal("10000000"),
            primary_frequency="1d",
            frequencies=["1d"],
            market_rule_policy="a_share",
            limit_order_ttl_bars=5,
        )
        adapter = SimulatedAdapter(
            SimulatedFillSettings(
                fees_taker_bps=0.0,
                slippage_bps=0.0,
                max_participation_rate=Decimal("0.05"),
            )
        )
        engine = TradingEngine(
            strategy=_OneShotLimitBuyStrategy(instrument, limit_price=Decimal("95")),
            config=cfg,
            execution_adapter=adapter,
        )
        bars = [
            _engine_bar(instrument_id=instrument, ts=day_queue, price=100.0, volume=1_000_000.0),
            _engine_bar(instrument_id=instrument, ts=day_rest, price=100.0, volume=1_000_000.0),
            _engine_bar(instrument_id=instrument, ts=day_halted, price=95.0, volume=zero_vol),
            _engine_bar(instrument_id=instrument, ts=day_resume, price=94.0, volume=1_000_000.0),
        ]
        for b in bars:
            engine.process_bar(b)
        assert seen_halted_day is True
        result = engine.get_result()
        limit_trades = [t for t in result.trades if t.fill_type != "settlement"]
        assert len(limit_trades) == 1
        assert limit_trades[0].quantity == Decimal("5000")
        assert result.fill_integrity_audit is not None
        assert result.fill_integrity_audit.fills_checked == 1
        assert result.fill_integrity_audit.has_violations is False

        # Positive-volume suspended bar with missing required scale still fails loud.
        pos_bar = _engine_bar(instrument_id=instrument, ts=day_halted, price=95.0, volume=100.0)
        with pytest.raises(ValueError, match="requires a positive price_scale_factor"):
            engine._a_share_price_scale_factor(instrument, pos_bar)
    finally:
        unregister_a_share_session_context_resolver(_resolver)
        clear_a_share_session_context_resolvers()


class _OneShotTargetWeightStrategy:
    """Requests a single large market buy on the first bar so participation caps are exercised."""

    def __init__(self, instrument_id: str, weight: Decimal = Decimal("0.5")) -> None:
        self._instrument_id = instrument_id
        self._weight = weight
        self._sent = False

    def target_intents(self, _context: object, _portfolio: Portfolio) -> List[TradingIntent]:
        if self._sent:
            return []
        self._sent = True
        return [
            TradingIntent(
                instrument_id=self._instrument_id,
                side=Side.LONG,
                target_weight=self._weight,
                order_type=SignalOrderType.MARKET,
                reason="test_participation",
            )
        ]


def test_engine_hfq_session_context_aligns_adapter_and_auditor_end_to_end() -> None:
    """HFQ bars with NaN bar.price_scale_factor align via AShareSessionContextResolver."""
    instrument = "tushare_ashare:600519.SH"
    adj_factor = Decimal("10")

    def _resolver(
        instrument_id: str, _now: datetime, _field_store: object | None
    ) -> AShareSessionContext | None:
        if instrument_id == instrument:
            return AShareSessionContext(
                price_scale_factor=adj_factor,
                require_price_scale_factor=True,
            )
        return None

    register_a_share_session_context_resolver(_resolver)
    try:
        cfg = EngineConfig(
            initial_capital=Decimal("10000000"),
            primary_frequency="1d",
            frequencies=["1d"],
            market_rule_policy="a_share",
        )
        adapter = SimulatedAdapter(
            SimulatedFillSettings(
                fees_taker_bps=0.0,
                slippage_bps=0.0,
                max_participation_rate=Decimal("0.05"),
            )
        )
        engine = TradingEngine(
            strategy=_OneShotTargetWeightStrategy(instrument, weight=Decimal("0.20")),
            config=cfg,
            execution_adapter=adapter,
        )
        # Raw price = 10, HFQ price = 100, raw volume = 1,000,000 => 5% adjusted cap = 5,000 HFQ.
        # Weight 20% of 10,000,000 = 2,000,000 => 20,000 HFQ requested -> capped at 5,000.
        bars = [
            _engine_bar(instrument_id=instrument, ts=_T0, price=100.0, volume=1_000_000.0),
            _engine_bar(instrument_id=instrument, ts=_T1, price=100.0, volume=1_000_000.0),
        ]
        for b in bars:
            engine.process_bar(b)
        result = engine.get_result()
        market_trades = [t for t in result.trades if t.fill_type != "settlement"]
        assert len(market_trades) == 1
        assert market_trades[0].quantity == Decimal("5000")
        assert result.fill_integrity_audit is not None
        assert result.fill_integrity_audit.fills_checked == 1
        assert result.fill_integrity_audit.has_violations is False
    finally:
        unregister_a_share_session_context_resolver(_resolver)
        clear_a_share_session_context_resolvers()


def test_engine_qfq_tencent_bars_align_adapter_and_auditor_end_to_end() -> None:
    """Tencent QFQ bars (rel=0.5) carry price_scale_factor through conversion, fill, and audit."""
    instrument = "ashare_equity:600519.SH"
    # Raw price 100 -> QFQ price 50 (rel=0.5); raw volume 10,000 lots = 1,000,000 shares.
    raw_rows = [
        ["2025-01-02", "100.0", "100.0", "102.0", "98.0", "10000.0"],
        ["2025-01-03", "100.0", "100.0", "102.0", "98.0", "10000.0"],
    ]
    hfq_payload = json.dumps(
        {
            "total": 2,
            "data": [
                {"d": "2026-06-01", "f": "8.0"},
                {"d": "2020-01-01", "f": "4.0"},
            ],
        }
    )
    hfq_text = f"var sh600519hfq={hfq_payload}\n"

    def _get(
        url: str, params: dict[str, str] | None = None, timeout: float = 0.0
    ) -> SimpleNamespace:
        del params, timeout
        if "hfq.js" in url:
            return SimpleNamespace(status_code=200, ok=True, text=hfq_text, headers={})
        payload = {"data": {"sh600519": {"day": raw_rows}}}
        return SimpleNamespace(status_code=200, ok=True, text="", headers={}, json=lambda: payload)

    rest_bars = AShareBarFetchSource(SimpleNamespace(get=_get)).fetch_window(
        instrument,
        datetime(2025, 1, 1, tzinfo=_UTC),
        datetime(2025, 1, 5, tzinfo=_UTC),
        "1d",
    )
    assert len(rest_bars) == 2
    assert all(b.close == pytest.approx(50.0) for b in rest_bars)
    assert all(b.volume == pytest.approx(1_000_000.0) for b in rest_bars)
    assert all(b.price_scale_factor == pytest.approx(0.5) for b in rest_bars)

    engine_bars = [convert_rest_bar_to_engine_bar(b, Frequency.D_1) for b in rest_bars]
    assert all(b.price_scale_factor == pytest.approx(0.5) for b in engine_bars)

    # Target weight 10% of 100,000,000 = 10,000,000 => 200,000 QFQ units requested.
    # 5% of adjusted volume (1,000,000 / 0.5 = 2,000,000) = 100,000 QFQ units (= 5,000,000 CNY).
    cfg = EngineConfig(
        initial_capital=Decimal("100000000"),
        primary_frequency="1d",
        frequencies=["1d"],
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_taker_bps=0.0,
            slippage_bps=0.0,
            max_participation_rate=Decimal("0.05"),
        )
    )
    engine = TradingEngine(
        strategy=_OneShotTargetWeightStrategy(instrument, weight=Decimal("0.10")),
        config=cfg,
        execution_adapter=adapter,
    )
    for b in engine_bars:
        engine.process_bar(b)
    result = engine.get_result()
    market_trades = [t for t in result.trades if t.fill_type != "settlement"]
    assert len(market_trades) == 1
    assert market_trades[0].quantity == Decimal("100000")
    assert market_trades[0].quantity * market_trades[0].price == Decimal("5000000")
    assert result.fill_integrity_audit is not None
    assert result.fill_integrity_audit.fills_checked == 1
    assert result.fill_integrity_audit.has_violations is False


def test_bar_price_scale_factor_roundtrips_through_codecs_and_events() -> None:
    rest_bar = RestBar(
        "ashare_equity:600519.SH", _T1, 50.0, 51.0, 49.0, 50.5, 1_000_000.0, price_scale_factor=0.5
    )
    converted = convert_rest_bars_to_engine_bars({"ashare_equity:600519.SH": {"1d": [rest_bar]}})
    eng_bar = converted["ashare_equity:600519.SH"]["1d"][0]
    assert eng_bar.price_scale_factor == pytest.approx(0.5)

    # Checkpoint codec round-trip + legacy decode without price_scale_factor.
    snap = BarSnapshot(
        timestamp=_T1,
        bar_index=0,
        bar=eng_bar,
        signals_generated=[],
        signals_suppressed=[],
        suppression_reasons=[],
        trades_filled=[],
        pending_orders=[],
        orders_expired=[],
        portfolio=Portfolio(timestamp=_T1, cash=Decimal("1000"), positions={}),
        equity=Decimal("1000"),
    )
    restored_snap = decode_checkpoint_value(json.loads(json.dumps(encode_checkpoint_value(snap))))
    assert isinstance(restored_snap, BarSnapshot)
    assert restored_snap.bar.price_scale_factor == pytest.approx(0.5)

    # Timeline spill codec round-trip.
    arr = pa.array([_encode_bar(eng_bar)], type=BAR_STRUCT)
    (decoded_spill_bar,) = _decode_bars(arr)
    assert decoded_spill_bar.price_scale_factor == pytest.approx(0.5)

    # MarketEvent -> BarDataProducer round-trip.
    event = MarketEvent.create_bar_event(
        EventHeader(instrument_id=eng_bar.instrument_id, timestamp=_T1, sequence=1),
        Frequency.D_1,
        BarValues(
            open=50.0,
            high=51.0,
            low=49.0,
            close=50.5,
            volume=1_000_000.0,
            price_scale_factor=0.5,
        ),
    )
    producer = BarDataProducer(instrument_ids=[eng_bar.instrument_id], frequencies=["1d"])
    emitted = producer.process_event(event)
    assert len(emitted) == 1
    assert emitted[0].price_scale_factor == pytest.approx(0.5)

    # Unscaled bar omits price_scale_factor from payload and decodes as NaN.
    plain_event = MarketEvent.create_bar_event(
        EventHeader(instrument_id="binance:BTC-USDT", timestamp=_T1, sequence=2),
        Frequency.D_1,
        BarValues(open=100.0, high=101.0, low=99.0, close=100.0, volume=10.0),
    )
    assert "price_scale_factor" not in plain_event.payload
    plain_producer = BarDataProducer(instrument_ids=["binance:BTC-USDT"], frequencies=["1d"])
    (plain_bar,) = plain_producer.process_event(plain_event)
    assert math.isnan(float(plain_bar.price_scale_factor))


@given(
    raw_price_cents=st.integers(min_value=100, max_value=100_000),
    raw_volume=st.integers(min_value=100, max_value=1_000_000),
    scale_bps=st.sampled_from([1000, 2500, 5000, 10000, 20000, 50000, 100000]),
    rate_pct=st.integers(min_value=1, max_value=100),
    order_mult_pct=st.integers(min_value=1, max_value=200),
)
def test_property_notional_volume_invariance_and_allowance_audit_agreement(
    raw_price_cents: int,
    raw_volume: int,
    scale_bps: int,
    rate_pct: int,
    order_mult_pct: int,
) -> None:
    """Notional cap is invariant under price scaling, and audit agrees with allowance."""
    raw_price = Decimal(raw_price_cents) / Decimal("100")
    scale = Decimal(scale_bps) / Decimal("10000")
    adj_price = raw_price * scale
    raw_vol = Decimal(raw_volume)
    rate = Decimal(rate_pct) / Decimal("100")

    raw_notional_cap = raw_vol * raw_price * rate
    requested_notional = raw_notional_cap * Decimal(order_mult_pct) / Decimal("100")
    requested_qty_adj = requested_notional / adj_price

    bar = Bar(
        instrument_id="ashare_equity:600519.SH",
        timestamp=_T1,
        frequency=Frequency.D_1,
        open=adj_price,
        high=adj_price,
        low=adj_price,
        close=adj_price,
        volume=raw_vol,
        is_sealed=True,
        price_scale_factor=scale,
    )
    allowance = compute_fill_allowance(bar, requested_qty_adj, rate)
    assert aligned_bar_volume(bar, raw_vol) == raw_vol / scale

    expected_notional = min(requested_notional, raw_notional_cap)
    actual_notional = allowance.fillable_quantity * adj_price
    rel_err = abs(actual_notional - expected_notional) / max(expected_notional, Decimal("1"))
    assert rel_err < Decimal("1e-20")

    auditor = FillIntegrityAuditor()
    auditor.record_fill(
        _trade(allowance.fillable_quantity, adj_price),
        bar,
        created_bar_timestamp=_T0,
        max_participation_rate=rate,
    )
    assert auditor.snapshot().has_violations is False
