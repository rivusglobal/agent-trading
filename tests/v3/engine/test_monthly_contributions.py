"""Tests for recurring monthly cash contributions, rebalance-band bypass, and XIRR."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import List, Optional

import pytest

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.signal import Signal, SignalType
from rivus.core.contracts.types import PositionBasis
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.research.analysis.trade.analyzer import TradeAnalyzer
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.constant import QUANTITY_TOO_SMALL_REASON
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.portfolio.contributions import compute_xirr_pct
from rivus.core.trading.engine.portfolio.tracker import PortfolioTracker
from rivus.core.trading.engine.signal_processor import SignalProcessor
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus_sdk import DataContext, Portfolio, Side, TradingIntent

_SPY_REFERENCE_ENV = os.environ.get("RIVUS_SPY_REFERENCE_JSON")
_SPY_REFERENCE_JSON = Path(_SPY_REFERENCE_ENV) if _SPY_REFERENCE_ENV else None
_INST = "us_equity:SPY"


class _MonthlyDcaStrategy:
    """Buy-only DCA strategy: either every month or on a percentage dip below N-day high."""

    def __init__(
        self,
        instrument_id: str = _INST,
        *,
        dip_pct: Optional[float] = None,
        lookback_days: int = 20,
    ) -> None:
        self._instrument_id = instrument_id
        self._dip_pct = dip_pct
        self._lookback_days = lookback_days
        self._last_month: Optional[tuple[int, int]] = None

    def required_warmup_bars(self) -> dict[str, int]:
        return {"1d": max(self._lookback_days + 5, 25)}

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> List[TradingIntent]:
        closes = [
            point.value
            for point in ctx.get_raw_bar_field_or_empty(
                self._instrument_id,
                "close",
                grid="1d",
                window=max(self._lookback_days + 5, 25),
            )
        ]
        if not closes:
            return []
        latest = ctx.get_raw_bar_field_or_empty(self._instrument_id, "close", grid="1d", window=1)[
            -1
        ]
        ym = (latest.timestamp.year, latest.timestamp.month)
        new_month = ym != self._last_month
        self._last_month = ym
        if portfolio.cash <= Decimal("0"):
            return []
        if self._dip_pct is None:
            if not new_month:
                return []
        else:
            window = closes[-self._lookback_days :]
            top = max(window)
            if closes[-1] > top * (1.0 - self._dip_pct):
                return []
        return [TradingIntent(self._instrument_id, Side.LONG, Decimal("1"), reason="monthly_dca")]


def _make_daily_bar(
    day: datetime, price: float, *, open_price: Optional[float] = None, instrument_id: str = _INST
) -> Bar:
    op = price if open_price is None else open_price
    return Bar(
        instrument_id=instrument_id,
        frequency=Frequency.D_1,
        timestamp=day,
        open=op,
        high=max(op, price) * 1.005,
        low=min(op, price) * 0.995,
        close=price,
        volume=1_000_000.0,
    )


def test_xirr_single_lump_sum_matches_exact_cagr() -> None:
    start = datetime(2021, 1, 1, tzinfo=timezone.utc)
    end = start + timedelta(days=730)  # exactly 2 years
    # $1,000 -> $1,210 in 2 years => exactly 10% annualized XIRR
    xirr = compute_xirr_pct([(start, Decimal("1000"))], Decimal("1210"), end)
    assert xirr is not None
    assert xirr == pytest.approx(10.0, abs=1e-4)


def test_xirr_monthly_inflows_differs_from_naive_simple_return() -> None:
    # Two $500 inflows: one at t=0, one at t=0.5yr; ends at $1,100 at t=1yr.
    # Naive simple return = 10%, but average dollar was invested only 0.75yr -> XIRR > 13%.
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    t_mid = t0 + timedelta(days=182)
    t_end = t0 + timedelta(days=365)
    xirr = compute_xirr_pct(
        [(t0, Decimal("500")), (t_mid, Decimal("500"))],
        Decimal("1100"),
        t_end,
    )
    assert xirr is not None
    assert 13.0 < xirr < 14.5
    # Verify exact NPV == 0
    r = xirr / 100.0
    npv = -500.0 - 500.0 / ((1.0 + r) ** (182.0 / 365.0)) + 1100.0 / ((1.0 + r) ** 1.0)
    assert abs(npv) < 1e-6


def test_xirr_handles_loss_and_empty_inflows() -> None:
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    t1 = t0 + timedelta(days=365)
    assert compute_xirr_pct([], Decimal("100"), t1) is None
    assert compute_xirr_pct([(t0, Decimal("500"))], Decimal("0"), t1) == -100.0
    loss_xirr = compute_xirr_pct([(t0, Decimal("1000"))], Decimal("800"), t1)
    assert loss_xirr is not None
    assert loss_xirr == pytest.approx(-20.0, abs=1e-4)


def test_tracker_contribution_and_checkpoint_backward_compatibility() -> None:
    # Without contributions, checkpoint schema stays the exact legacy 4-key dict.
    plain = PortfolioTracker(Decimal("10000"))
    plain_state = plain.export_checkpoint_state()
    assert set(plain_state) == {"initial_capital", "cash", "positions", "latest_timestamp"}
    restored_plain = PortfolioTracker(Decimal("10000"))
    restored_plain.restore_checkpoint_state(plain_state)
    assert restored_plain.total_contributed == Decimal("10000")
    assert restored_plain.contributions == ()

    # With contributions, cash, total_contributed, and contribution ledger round-trip.
    dca = PortfolioTracker(Decimal("0"))
    ts = datetime(2024, 1, 2, tzinfo=timezone.utc)
    dca.apply_contribution(Decimal("500"), ts)
    assert dca.cash == Decimal("500")
    assert dca.total_contributed == Decimal("500")
    assert len(dca.contributions) == 1
    state = dca.export_checkpoint_state()
    restored = PortfolioTracker(Decimal("0"))
    restored.restore_checkpoint_state(state)
    assert restored.cash == Decimal("500")
    assert restored.total_contributed == Decimal("500")
    assert restored.contributions == dca.contributions


def test_signal_processor_bypasses_rebalance_band_only_when_requested() -> None:
    processor = SignalProcessor(rebalance_band_pct=Decimal("0.02"))
    # Holding $40,000 (100 shares @ $400) + $500 new cash => 1.23% delta (< 2% band).
    basis = PositionBasis(
        instrument_id=_INST,
        settled_quantity=Decimal("100"),
        in_flight_quantity=Decimal("0"),
        committed_quantity=Decimal("100"),
        equity=Decimal("40500"),
        as_of=datetime(2025, 1, 2, tzinfo=timezone.utc),
    )
    signal = Signal(
        signal_id="sig-dca-1",
        strategy_id="dca_test",
        instrument_id=_INST,
        signal_type=SignalType.TARGET_WEIGHT,
        value=Decimal("1"),
        confidence=1.0,
        timestamp=datetime(2025, 1, 2, tzinfo=timezone.utc),
        reason="monthly_dca",
    )

    # Standard non-contribution rebalance MUST still be skipped by the 2% threshold.
    normal = processor.size_order(signal, basis, Decimal("400"))
    assert normal.quantity is None
    assert normal.reject_reason == QUANTITY_TOO_SMALL_REASON

    # Recurring-contribution buy MUST bypass the 2% threshold and buy $500 / $400 = 1.25 shares.
    dca = processor.size_order(signal, basis, Decimal("400"), bypass_rebalance_band=True)
    assert dca.reject_reason is None
    assert dca.quantity == Decimal("1.25")


def test_config_validation_for_monthly_contribution() -> None:
    cfg = EngineConfig(
        initial_capital=Decimal("0"),
        monthly_contribution=Decimal("500"),
        primary_frequency="1d",
        frequencies=["1d"],
    )
    assert cfg.monthly_contribution == Decimal("500")

    with pytest.raises(ValueError, match="initial_capital must be > 0"):
        EngineConfig(initial_capital=Decimal("0"), primary_frequency="1d", frequencies=["1d"])

    with pytest.raises(ValueError, match="monthly_contribution must be > 0"):
        EngineConfig(
            initial_capital=Decimal("0"),
            monthly_contribution=Decimal("0"),
            primary_frequency="1d",
            frequencies=["1d"],
        )

    rc = RivusConfig.from_dict(
        {
            "mode": "paper",
            "exchange": "robinhood",
            "strategy_name": "dca_test",
            "initial_capital": "0",
            "monthly_contribution": "500",
            "instruments": [_INST],
            "bar_frequencies": ["1d"],
        }
    )
    rc.validate()
    assert rc.monthly_contribution == Decimal("500")
    assert rc.to_dict()["monthly_contribution"] == "500"


def test_engine_monthly_dca_60_months_never_skipped_by_rebalance_band() -> None:
    """Synthetic 60-month rising series verifies all 60 buys fill even past $25k equity."""
    bars: List[Bar] = []
    # 25 weekday warmup bars in late 2020 + 3 weekdays per month for 60 months (2021-2025)
    warmup_day = datetime(2020, 11, 20, tzinfo=timezone.utc)
    while len(bars) < 25:
        if warmup_day.weekday() < 5:
            bars.append(_make_daily_bar(warmup_day, 350.0))
        warmup_day += timedelta(days=1)
    price = 370.0
    for year in range(2021, 2026):
        for month in range(1, 13):
            added = 0
            day = 8
            while added < 3:
                ts = datetime(year, month, day, tzinfo=timezone.utc)
                if ts.weekday() < 5:
                    price += 1.5
                    bars.append(_make_daily_bar(ts, price))
                    added += 1
                day += 1

    cfg = EngineConfig(
        initial_capital=Decimal("0"),
        monthly_contribution=Decimal("500"),
        primary_frequency="1d",
        frequencies=["1d"],
        fees_bps=0.0,
        slippage_bps=5.0,
        start_trading_date=datetime(2021, 1, 1, tzinfo=timezone.utc),
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_taker_bps=0.0, fees_maker_bps=0.0, slippage_bps=5.0)
    )
    result = TradingEngine(
        strategy=_MonthlyDcaStrategy(),
        execution_adapter=adapter,
        config=cfg,
    ).run(iter(bars))

    cs = result.contribution_summary
    assert cs is not None
    assert cs.total_contributed == Decimal("30000")
    assert cs.num_buys == 60
    assert cs.cash_remaining < Decimal("0.01")
    assert cs.max_cash_waiting < Decimal("0.01")
    assert cs.money_weighted_return_pct is not None and cs.money_weighted_return_pct > 0.0


def test_engine_without_monthly_contribution_preserves_legacy_behavior() -> None:
    bars = [
        _make_daily_bar(datetime(2024, 1, day, tzinfo=timezone.utc), 100.0 + day)
        for day in range(1, 15)
    ]
    cfg = EngineConfig(
        initial_capital=Decimal("10000"),
        primary_frequency="1d",
        frequencies=["1d"],
        fees_bps=0.0,
        slippage_bps=0.0,
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_taker_bps=0.0, fees_maker_bps=0.0, slippage_bps=0.0)
    )
    result = TradingEngine(
        strategy=_MonthlyDcaStrategy(),
        execution_adapter=adapter,
        config=cfg,
    ).run(iter(bars))
    assert result.contribution_summary is None
    assert result.initial_capital == Decimal("10000")


def test_engine_synthetic_dip_buy_accumulates_cash_and_tracks_monthly_points() -> None:
    """Self-contained CI test verifying dip-buying cash accumulation, max cash waiting, and XIRR."""
    bars: List[Bar] = []
    warmup_day = datetime(2023, 11, 20, tzinfo=timezone.utc)
    while len(bars) < 25:
        if warmup_day.weekday() < 5:
            bars.append(_make_daily_bar(warmup_day, 100.0))
        warmup_day += timedelta(days=1)

    # 6 months of daily bars (Jan..Jun 2024): flat/rising in Jan-Feb (no dip -> $1,000 waiting),
    # 10% dip mid-Mar (deploys $1,500), flat in Apr (no dip -> $500 waiting),
    # 10% dip mid-May (deploys $1,000), flat in Jun (no dip -> $500 cash remaining).
    month_prices = {
        1: [100.0, 101.0, 102.0, 103.0],
        2: [104.0, 105.0, 106.0, 107.0],
        3: [108.0, 95.0, 96.0, 98.0],
        4: [104.0, 105.0, 106.0, 108.0],
        5: [109.0, 97.0, 98.0, 101.0],
        6: [104.0, 105.0, 106.0, 107.0],
    }
    for month, prices in month_prices.items():
        day = 2
        idx = 0
        while idx < len(prices):
            ts = datetime(2024, month, day, tzinfo=timezone.utc)
            if ts.weekday() < 5:
                bars.append(_make_daily_bar(ts, prices[idx]))
                idx += 1
            day += 1

    cfg = EngineConfig(
        initial_capital=Decimal("0"),
        monthly_contribution=Decimal("500"),
        primary_frequency="1d",
        frequencies=["1d"],
        fees_bps=0.0,
        slippage_bps=5.0,
        start_trading_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_taker_bps=0.0, fees_maker_bps=0.0, slippage_bps=5.0)
    )
    result = TradingEngine(
        strategy=_MonthlyDcaStrategy(dip_pct=0.05, lookback_days=20),
        execution_adapter=adapter,
        config=cfg,
    ).run(iter(bars))

    cs = result.contribution_summary
    assert cs is not None
    assert cs.total_contributed == Decimal("3000")
    assert cs.num_buys == 2
    assert abs(float(cs.cash_remaining) - 500.0) < 0.01
    assert abs(float(cs.max_cash_waiting) - 1500.0) < 0.01
    assert cs.max_cash_waiting_date is not None and cs.max_cash_waiting_date.startswith("2024-03")
    assert len(cs.monthly_points) == 6
    assert [pt.bought for pt in cs.monthly_points] == [False, False, True, False, True, False]
    assert [pt.buys_cumulative for pt in cs.monthly_points] == [0, 0, 1, 1, 2, 2]
    assert cs.monthly_points[2].cash_peak_before_buy == Decimal("1500")
    assert cs.money_weighted_return_pct is not None and cs.money_weighted_return_pct > 0.0
    assert cs.time_weighted_max_drawdown_pct > 0.0


class _ContinuableDipDcaStrategy(StrategyBase):
    """Minimal StrategyBase supporting stateful checkpoints for contribution round-trip tests."""

    def __init__(self, instrument_id: str = _INST, dip_pct: float = 0.05) -> None:
        super().__init__()
        self._instrument_id = instrument_id
        self._dip_pct = dip_pct
        self._peak_close = 0.0

    @classmethod
    def supports_backtest_continuation(cls) -> bool:
        return True

    def export_backtest_state(self) -> dict[str, object]:
        return {"peak_close": self._peak_close}

    def restore_backtest_state(self, state: Mapping[str, object]) -> None:
        peak = state["peak_close"]
        assert isinstance(peak, (int, float))
        self._peak_close = float(peak)

    def generate_signals(self, context: MarketContext) -> List[Signal]:
        by_freq = context.bars.get(self._instrument_id)
        if not by_freq:
            return []
        daily_bars = by_freq.get("1d")
        if not daily_bars:
            return []
        bar = daily_bars[-1]
        close_val = float(bar.close)
        if close_val > self._peak_close:
            self._peak_close = close_val
        if context.portfolio.cash <= Decimal("0"):
            return []
        if self._peak_close <= 0.0 or close_val > self._peak_close * (1.0 - self._dip_pct):
            return []
        return [
            Signal(
                signal_id=f"dip-{bar.timestamp.date().isoformat()}",
                strategy_id="continuable_dip_dca",
                instrument_id=self._instrument_id,
                signal_type=SignalType.TARGET_WEIGHT,
                value=Decimal("1"),
                confidence=1.0,
                timestamp=bar.timestamp,
                reason="monthly_dip_dca",
            )
        ]


def test_engine_checkpoint_roundtrip_preserves_all_12_contribution_fields() -> None:
    """Splitting a run mid-month across checkpoint/restore preserves every contribution field."""
    bars: List[Bar] = []
    month_prices = {
        1: [100.0, 102.0, 104.0, 105.0],
        2: [106.0, 107.0, 108.0, 109.0],
        3: [110.0, 98.0, 99.0, 103.0],  # mid-month split right after day 3 (bought=True, peak=1500)
        4: [106.0, 107.0, 108.0, 109.0],
        5: [110.0, 99.0, 100.0, 104.0],
        6: [106.0, 107.0, 108.0, 109.0],
    }
    for month, prices in month_prices.items():
        day = 2
        idx = 0
        while idx < len(prices):
            ts = datetime(2024, month, day, tzinfo=timezone.utc)
            if ts.weekday() < 5:
                bars.append(_make_daily_bar(ts, prices[idx]))
                idx += 1
            day += 1

    def _make_engine() -> TradingEngine:
        cfg = EngineConfig(
            initial_capital=Decimal("0"),
            monthly_contribution=Decimal("500"),
            primary_frequency="1d",
            frequencies=["1d"],
            fees_bps=0.0,
            slippage_bps=5.0,
            record_signal_history=False,
        )
        adapter = SimulatedAdapter(
            SimulatedFillSettings(fees_taker_bps=0.0, fees_maker_bps=0.0, slippage_bps=5.0)
        )
        return TradingEngine(
            strategy=_ContinuableDipDcaStrategy(),
            execution_adapter=adapter,
            config=cfg,
        )

    full_result = _make_engine().run(iter(bars))

    # Split mid-March (bar index 11: after March's 3rd bar, while March is open & bought=True).
    split = 11
    first = _make_engine()
    for bar in bars[:split]:
        first.process_bar(bar)
    engine_state, strategy_state = first.export_checkpoint_state()
    # Prove JSON-round-trip safety of all 12 serialized fields.
    engine_state_json = json.loads(json.dumps(engine_state))
    strategy_state_json = json.loads(json.dumps(strategy_state))

    second = _make_engine()
    second.restore_checkpoint_state(engine_state_json, strategy_state_json)
    chained_result = second.run(iter(bars[split:]))

    full_cs = full_result.contribution_summary
    chained_cs = chained_result.contribution_summary
    assert full_cs is not None and chained_cs is not None
    assert chained_cs == full_cs
    assert len(chained_cs.monthly_points) == 6
    assert chained_cs.monthly_points[2].bought is True
    assert chained_cs.monthly_points[2].cash_peak_before_buy == Decimal("1500")
    assert chained_result.max_drawdown_pct == full_result.max_drawdown_pct


@pytest.mark.skipif(
    _SPY_REFERENCE_JSON is None or not _SPY_REFERENCE_JSON.exists(),
    reason="RIVUS_SPY_REFERENCE_JSON env var not set to local SPY reference fixture",
)
def test_spy_2021_2025_exact_60_buy_and_21_buy_parity() -> None:
    """Real SPY 2021-2025 parity: 60 monthly buys (~$43,709) vs 21 dip buys (~$43,457)."""
    assert _SPY_REFERENCE_JSON is not None
    raw = json.loads(_SPY_REFERENCE_JSON.read_text())["chart"]["result"][0]
    quote = raw["indicators"]["quote"][0]
    bars: List[Bar] = []
    for ts_sec, open_px, high_px, low_px, close_px, vol in zip(
        raw["timestamp"],
        quote["open"],
        quote["high"],
        quote["low"],
        quote["close"],
        quote["volume"],
        strict=False,
    ):
        if close_px is None:
            continue
        day = datetime.fromtimestamp(ts_sec, timezone.utc).date()
        if day > datetime(2025, 12, 31, tzinfo=timezone.utc).date():
            continue
        bars.append(
            Bar(
                instrument_id=_INST,
                frequency=Frequency.D_1,
                timestamp=datetime(day.year, day.month, day.day, tzinfo=timezone.utc),
                open=float(open_px),
                high=float(high_px),
                low=float(low_px),
                close=float(close_px),
                volume=float(vol or 1_000_000.0),
            )
        )

    start_trading = datetime(2021, 1, 4, tzinfo=timezone.utc)

    # 1. Every month
    cfg_monthly = EngineConfig(
        initial_capital=Decimal("0"),
        monthly_contribution=Decimal("500"),
        primary_frequency="1d",
        frequencies=["1d"],
        fees_bps=0.0,
        slippage_bps=5.0,
        start_trading_date=start_trading,
    )
    adapter_monthly = SimulatedAdapter(
        SimulatedFillSettings(fees_taker_bps=0.0, fees_maker_bps=0.0, slippage_bps=5.0)
    )
    res_monthly = TradingEngine(
        strategy=_MonthlyDcaStrategy(dip_pct=None),
        execution_adapter=adapter_monthly,
        config=cfg_monthly,
    ).run(iter(bars))
    cs_monthly = res_monthly.contribution_summary
    assert cs_monthly is not None
    assert cs_monthly.total_contributed == Decimal("30000")
    assert cs_monthly.num_buys == 60
    assert abs(float(cs_monthly.cash_remaining)) < 0.01
    assert abs(float(cs_monthly.max_cash_waiting)) < 0.01
    assert abs(float(cs_monthly.ending_value) - 43709.21) < 100.0
    assert cs_monthly.money_weighted_return_pct is not None
    assert cs_monthly.money_weighted_return_pct == pytest.approx(15.0, abs=0.5)
    assert cs_monthly.time_weighted_max_drawdown_pct == pytest.approx(25.4, abs=0.6)
    assert res_monthly.max_drawdown_pct == pytest.approx(25.4, abs=0.6)
    assert len(cs_monthly.monthly_points) == 60

    # 2. Waiting for 5% dip below 20-day highest close
    cfg_dip = EngineConfig(
        initial_capital=Decimal("0"),
        monthly_contribution=Decimal("500"),
        primary_frequency="1d",
        frequencies=["1d"],
        fees_bps=0.0,
        slippage_bps=5.0,
        start_trading_date=start_trading,
    )
    adapter_dip = SimulatedAdapter(
        SimulatedFillSettings(fees_taker_bps=0.0, fees_maker_bps=0.0, slippage_bps=5.0)
    )
    res_dip = TradingEngine(
        strategy=_MonthlyDcaStrategy(dip_pct=0.05, lookback_days=20),
        execution_adapter=adapter_dip,
        config=cfg_dip,
    ).run(iter(bars))
    cs_dip = res_dip.contribution_summary
    assert cs_dip is not None
    assert cs_dip.total_contributed == Decimal("30000")
    assert cs_dip.num_buys == 21
    assert abs(float(cs_dip.cash_remaining) - 500.0) < 0.01
    assert abs(float(cs_dip.max_cash_waiting) - 4500.0) < 0.01
    assert cs_dip.max_cash_waiting_date is not None
    assert cs_dip.max_cash_waiting_date.startswith("2021-09")
    assert abs(float(cs_dip.ending_value) - 43457.39) < 100.0
    assert cs_dip.money_weighted_return_pct is not None
    assert cs_dip.money_weighted_return_pct == pytest.approx(14.8, abs=0.5)
    assert cs_dip.time_weighted_max_drawdown_pct == pytest.approx(23.9, abs=0.8)
    assert res_dip.max_drawdown_pct == pytest.approx(23.9, abs=0.8)
    assert len(cs_dip.monthly_points) == 60


@pytest.mark.skipif(
    _SPY_REFERENCE_JSON is None or not _SPY_REFERENCE_JSON.exists(),
    reason="RIVUS_SPY_REFERENCE_JSON env var not set to local SPY reference fixture",
)
def test_spy_2021_2025_rule_test_costs_exact_60_and_21_buys() -> None:
    """Rule-test costs (3 bps fee + 5 bps slippage) keep exact 60 & 21 buys with zero dust."""
    assert _SPY_REFERENCE_JSON is not None
    raw = json.loads(_SPY_REFERENCE_JSON.read_text())["chart"]["result"][0]
    quote = raw["indicators"]["quote"][0]
    bars = [
        Bar(
            instrument_id=_INST,
            frequency=Frequency.D_1,
            timestamp=datetime(day.year, day.month, day.day, tzinfo=timezone.utc),
            open=float(open_px),
            high=float(high_px),
            low=float(low_px),
            close=float(close_px),
            volume=float(vol or 1_000_000.0),
        )
        for ts_sec, open_px, high_px, low_px, close_px, vol in zip(
            raw["timestamp"],
            quote["open"],
            quote["high"],
            quote["low"],
            quote["close"],
            quote["volume"],
            strict=False,
        )
        if close_px is not None
        and (day := datetime.fromtimestamp(ts_sec, timezone.utc).date())
        <= datetime(2025, 12, 31, tzinfo=timezone.utc).date()
    ]
    start_trading = datetime(2021, 1, 4, tzinfo=timezone.utc)
    for dip_pct, expected_buys, expected_end, expected_cash, expected_max_wait in (
        (None, 60, 43694.80, 0.0, 0.0),
        (0.05, 21, 43393.28, 500.0, 4500.0),
    ):
        cfg_prod = EngineConfig(
            initial_capital=Decimal("0"),
            monthly_contribution=Decimal("500"),
            primary_frequency="1d",
            frequencies=["1d"],
            fees_bps=3.0,
            slippage_bps=5.0,
            start_trading_date=start_trading,
        )
        adapter_prod = SimulatedAdapter(
            SimulatedFillSettings(fees_taker_bps=3.0, fees_maker_bps=3.0, slippage_bps=5.0)
        )
        res_prod = TradingEngine(
            strategy=_MonthlyDcaStrategy(dip_pct=dip_pct, lookback_days=20),
            execution_adapter=adapter_prod,
            config=cfg_prod,
        ).run(iter(bars))
        cs_prod = res_prod.contribution_summary
        assert cs_prod is not None
        assert cs_prod.total_contributed == Decimal("30000")
        assert cs_prod.num_buys == expected_buys
        assert float(cs_prod.ending_value) == pytest.approx(expected_end, abs=1.0)
        assert float(cs_prod.cash_remaining) == pytest.approx(expected_cash, abs=0.01)
        assert float(cs_prod.max_cash_waiting) == pytest.approx(expected_max_wait, abs=0.01)
        if dip_pct is None:
            assert cs_prod.cash_remaining == Decimal("0")
            assert cs_prod.max_cash_waiting == Decimal("0")
            assert cs_prod.max_cash_waiting_date is None


def test_sub_cent_cash_dust_never_triggers_monthly_buy_or_waiting_cash_peak() -> None:
    """With fees > 0, consecutive dip bars after a fill leave < $0.01 dust that must not buy."""
    start = datetime(2024, 1, 7, tzinfo=timezone.utc)
    # Warmup flat at $400 (26 bars), then dip bars Feb 2-5 (all in one month).
    prices = [400.0] * 26 + [376.0, 370.0, 370.0, 370.0]
    bars = [
        _make_daily_bar(start + timedelta(days=i), px, open_price=px) for i, px in enumerate(prices)
    ]
    start_trading = start + timedelta(days=27)
    cfg = EngineConfig(
        initial_capital=Decimal("0"),
        monthly_contribution=Decimal("500"),
        primary_frequency="1d",
        frequencies=["1d"],
        fees_bps=3.0,
        slippage_bps=5.0,
        start_trading_date=start_trading,
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_taker_bps=3.0, fees_maker_bps=3.0, slippage_bps=5.0)
    )
    res = TradingEngine(
        strategy=_MonthlyDcaStrategy(dip_pct=0.05, lookback_days=20),
        execution_adapter=adapter,
        config=cfg,
    ).run(iter(bars))
    cs = res.contribution_summary
    assert cs is not None
    assert cs.num_buys == 1
    assert cs.cash_remaining == Decimal("0")
    assert cs.max_cash_waiting == Decimal("0")
    assert cs.max_cash_waiting_date is None


class _BuyThenExitStrategy:
    """Buys on first bar with cash, exits on the next bar to produce closed round trips."""

    def required_warmup_bars(self) -> dict[str, int]:
        return {"1d": 2}

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> List[TradingIntent]:
        pos = portfolio.positions.get(_INST)
        if pos is not None and pos.quantity > 0:
            return [TradingIntent(_INST, Side.FLAT, Decimal("0"), reason="exit")]
        if portfolio.cash > Decimal("0"):
            return [TradingIntent(_INST, Side.LONG, Decimal("1"), reason="entry")]
        return []


def test_monthly_contribution_zero_initial_capital_trade_analyzer_round_trip() -> None:
    """EngineResult.win_rate and TradeAnalyzer handle initial_capital=0 with closed round trips."""
    start = datetime(2024, 1, 29, tzinfo=timezone.utc)
    prices = [100.0, 100.0, 100.0, 105.0, 110.0, 110.0]
    bars = [_make_daily_bar(start + timedelta(days=i), px) for i, px in enumerate(prices)]
    cfg = EngineConfig(
        initial_capital=Decimal("0"),
        monthly_contribution=Decimal("500"),
        primary_frequency="1d",
        frequencies=["1d"],
        fees_bps=0.0,
        slippage_bps=0.0,
        start_trading_date=datetime(2024, 2, 1, tzinfo=timezone.utc),
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_taker_bps=0.0, fees_maker_bps=0.0, slippage_bps=0.0)
    )
    res = TradingEngine(
        strategy=_BuyThenExitStrategy(),
        execution_adapter=adapter,
        config=cfg,
    ).run(iter(bars))

    assert len(res.trades) >= 2
    report = TradeAnalyzer().analyze(res.trades, cfg.initial_capital)
    assert res.win_rate == report.summary.win_rate
    assert report.monthly_returns == {}
    assert report.summary.total_trades >= 1
