"""Regression tests for backtest-only ``reference_instruments[*].hedge = true`` in engine/config."""

from __future__ import annotations

import datetime as dt
import math
from decimal import Decimal
from pathlib import Path
from typing import cast

import pytest

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.infra.config.errors import ConfigValidationError
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.catalog.index_membership import MembershipSchedule
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.result import EngineResult
from rivus.core.trading.engine.risk.pre_trade_limits import CollateralMode, PreTradeLimits
from rivus.core.trading.engine.run_spec import RunSpec
from rivus.core.trading.engine.trading_engine import EngineAttachments, TradingEngine
from tests.support.index_change_baskets import CHANGE, JOINER, LEAVER, index_change_membership

STAYER = "us_equity:AAPL"
HEDGE_ETF = "us_equity:SPY"
UNFLAGGED_REF = "us_equity:QQQ"
UNIVERSE_NAMES = (STAYER, JOINER, LEAVER)
ALL_NAMES = (*UNIVERSE_NAMES, HEDGE_ETF, UNFLAGGED_REF)

SESSIONS = BarGrid(Frequency("1d"), MarketCalendar.XNYS).points_in_range(
    dt.datetime(2020, 12, 1, tzinfo=dt.timezone.utc),
    dt.datetime(2021, 1, 15, tzinfo=dt.timezone.utc),
)


@pytest.fixture
def schedule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MembershipSchedule:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    return index_change_membership(tmp_path).schedule(SESSIONS[0].date(), SESSIONS[-1].date())


class _HedgeAndMemberStrategy:
    """Emits long member intents plus short intents on both ``HEDGE_ETF`` and ``UNFLAGGED_REF``."""

    def __init__(self) -> None:
        self.active_by_day: dict[dt.date, set[str]] = {}
        self.full_universes: list[tuple[str, ...]] = []
        self.hedge_bars_readable: list[bool] = []

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        day = (ctx.timestamp - dt.timedelta(days=1)).date()
        self.active_by_day[day] = set(ctx.universe.active())
        self.full_universes.append(tuple(ctx.universe.full()))
        self.hedge_bars_readable.append(ctx.get_field(HEDGE_ETF, "close", 1) is not None)
        intents = [
            TradingIntent(name, Side.LONG, Decimal("0.15"), reason="member")
            for name in ctx.universe.active()
        ]
        intents.extend(
            [
                TradingIntent(HEDGE_ETF, Side.SHORT, Decimal("-0.5"), reason="index_hedge"),
                TradingIntent(UNFLAGGED_REF, Side.SHORT, Decimal("-0.2"), reason="unflagged_ref"),
            ]
        )
        return intents


def _daily_bars() -> dict[str, dict[str, list[Bar]]]:
    bars: dict[str, dict[str, list[Bar]]] = {}
    for i, name in enumerate(ALL_NAMES):
        series = []
        for n, stamp in enumerate(SESSIONS):
            price = Decimal(str(round(100 + 10 * i + math.sin(n + i), 4)))
            series.append(
                Bar(
                    instrument_id=name,
                    timestamp=stamp,
                    frequency=Frequency("1d"),
                    open=price,
                    high=price + 1,
                    low=price - 1,
                    close=price,
                    volume=Decimal("1000000"),
                )
            )
        bars[name] = {"1d": series}
    return bars


def _run_engine(
    membership: MembershipSchedule,
    *,
    hedge_ids: frozenset[str] = frozenset({HEDGE_ETF}),
    allow_short: bool = True,
    market_rule_policy: str = "none",
) -> tuple[EngineResult, _HedgeAndMemberStrategy, MarketContext]:
    strategy = _HedgeAndMemberStrategy()
    limits = PreTradeLimits(
        max_gross_leverage=Decimal("2"),
        instrument_cost_cap_pct=None,
        cash_floor=Decimal("0"),
        collateral=CollateralMode.MARGIN if allow_short else CollateralMode.FULLY_COLLATERALIZED,
        allow_short=allow_short,
    )
    config = EngineConfig(
        initial_capital=Decimal("100000"),
        primary_frequency="1d",
        frequencies=["1d"],
        fees_bps=0.0,
        slippage_bps=0.0,
        max_historical_bars=100,
        limit_order_ttl_bars=1,
        record_timeline=True,
        limits=limits,
        market_rule_policy=market_rule_policy,
        record_signal_history=True,
        universe_membership=membership,
    )
    engine = TradingEngine(
        strategy=strategy,
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=config,
        attachments=EngineAttachments(
            run_spec=RunSpec(
                reference_instrument_ids=frozenset({HEDGE_ETF, UNFLAGGED_REF}),
                hedge_instrument_ids=hedge_ids,
            )
        ),
    )
    steps: dict[dt.datetime, list[Bar]] = {}
    for bar_list in _daily_bars().values():
        for bar in bar_list["1d"]:
            steps.setdefault(bar.timestamp, []).append(bar)
    for ts in sorted(steps):
        engine.process_step(steps[ts])
    market_ctx = engine._build_market_context(SESSIONS[-1])
    return engine._finalize(), strategy, market_ctx


def _fills(result: EngineResult, name: str) -> list[tuple[dt.date, Decimal]]:
    return [
        ((t.timestamp - dt.timedelta(days=1)).date(), t.quantity)
        for t in result.trades
        if t.instrument_id == name
    ]


def test_hedge_reference_trades_short_while_staying_out_of_universe_and_ic(
    schedule: MembershipSchedule,
) -> None:
    result, strategy, market_ctx = _run_engine(schedule)

    # Strict PIT constituent filtering remains intact; reference/hedge ETFs never enter
    # ctx.universe.
    assert all(
        (JOINER in names) == (day >= CHANGE) for day, names in strategy.active_by_day.items()
    )
    assert all((LEAVER in names) == (day < CHANGE) for day, names in strategy.active_by_day.items())
    assert all(
        HEDGE_ETF not in full and UNFLAGGED_REF not in full for full in strategy.full_universes
    )
    assert all(strategy.hedge_bars_readable)
    assert HEDGE_ETF in market_ctx.reference_instrument_ids
    assert UNFLAGGED_REF in market_ctx.reference_instrument_ids
    assert market_ctx.full_instrument_ids is not None
    assert HEDGE_ETF not in market_ctx.full_instrument_ids
    assert UNFLAGGED_REF not in market_ctx.full_instrument_ids

    # Declared hedge ETF executes short and stays open across member-change days (no leaver exit)
    # until final end-of-run close.
    hedge_fills = _fills(result, HEDGE_ETF)
    assert any(q < 0 for _, q in hedge_fills)
    assert [d for d, q in hedge_fills if q > 0] == [SESSIONS[-1].date()]

    # Unflagged reference instrument stays suppressed as ``not_index_member`` and never trades.
    assert _fills(result, UNFLAGGED_REF) == []
    assert result.timeline is not None
    suppressed = [
        (sig.instrument_id, reason)
        for snap in result.timeline
        for sig, reason in zip(snap.signals_suppressed, snap.suppression_reasons, strict=True)
    ]
    assert (UNFLAGGED_REF, "not_index_member") in suppressed
    assert (HEDGE_ETF, "not_index_member") not in suppressed

    # IC / signal_scores never records reference instruments (including hedge=true).
    assert result.signal_scores is not None
    for row in result.signal_scores:
        recorded_ids = {s.instrument_id for s in row.scores}
        assert HEDGE_ETF not in recorded_ids
        assert UNFLAGGED_REF not in recorded_ids


def test_hedge_reference_still_respects_allow_short_and_a_share_guards(
    schedule: MembershipSchedule,
) -> None:
    short_blocked, _, _ = _run_engine(schedule, allow_short=False, market_rule_policy="none")
    assert _fills(short_blocked, HEDGE_ETF) == []

    a_share_blocked, _, _ = _run_engine(schedule, allow_short=True, market_rule_policy="a_share")
    assert _fills(a_share_blocked, HEDGE_ETF) == []


def test_rivus_config_hedge_reference_validation_and_round_trip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        RivusConfig,
        "_resolve_reference_fetch_id",
        lambda self, raw_id, _freqs: raw_id if ":" in raw_id else f"ashare_equity:{raw_id}",
    )
    base = {
        "exchange": "prefix_routed",
        "instruments": ["ashare_equity:600519.SH"],
        "strategy_name": "test",
        "bar_frequencies": ["1d"],
        "primary_frequency": "1d",
        "backtest_start": "2023-06-01",
        "backtest_end": "2023-07-05",
        "max_historical_bars": 100,
        "limit_order_ttl_bars": 1,
        "reference_instruments": [
            {
                "instrument_id": "ashare_equity:510300.SH",
                "frequencies": ["1d"],
                "hedge": True,
                "optional": True,
            },
            {"instrument_id": "ashare_equity:000300.SH", "frequencies": ["1d"]},
        ],
    }

    backtest_cfg = RivusConfig.from_dict({**base, "mode": "backtest"})
    backtest_cfg.validate()
    assert backtest_cfg.hedge_reference_instrument_ids() == ["ashare_equity:510300.SH"]
    assert RivusConfig.from_dict(backtest_cfg.to_dict()).hedge_reference_instrument_ids() == [
        "ashare_equity:510300.SH"
    ]
    backtest_cfg.drop_reference_instruments({"ashare_equity:510300.SH"})
    assert backtest_cfg.hedge_reference_instrument_ids() == []

    bad_flag_cfg = RivusConfig.from_dict(
        {
            **base,
            "mode": "backtest",
            "reference_instruments": [
                {"instrument_id": "ashare_equity:510300.SH", "frequencies": ["1d"], "hedge": "yes"}
            ],
        }
    )
    with pytest.raises(ConfigValidationError, match="hedge flags must be booleans"):
        bad_flag_cfg.validate()

    for non_backtest_mode in ("paper", "live", "confirm"):
        cfg = RivusConfig.from_dict(
            cast(dict, {**base, "mode": non_backtest_mode, "exchange": "alpaca"})
        )
        assert any("hedge=true is backtest-only" in e for e in cfg._reference_instrument_errors())
        with pytest.raises(ConfigValidationError, match="hedge=true is backtest-only"):
            cfg.validate()
