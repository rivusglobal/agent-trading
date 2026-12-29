#!/usr/bin/env python3
"""A simple strategy through TradingEngine: trades, costs and a result.

    python examples/07_backtest_a_strategy.py

Real Binance.US BTC/USDT daily bars (network needed, no key). The rule: hold bitcoin while the
close is above its 20-day average, hold cash otherwise. An order decided at one close fills at the
next bar's open. One run of one rule over one period says nothing about whether it makes money.

The engine trims a 100% buy by the fee so the account never goes past 100%, and logs that each
time; this example shows the note once.

A run on 2026-12-25 printed: 333 daily bars, 30 trades, fees 316.96 on 10,000, strategy after
costs +11.54% against bitcoin's price -31.57% over the same days.

To stay short, the rule keeps its own list of closes and does not read ``ctx``, so the look-ahead
protection of ``DataContext`` does not cover it. ``examples/03`` reads through ``ctx``.
"""

from __future__ import annotations

import logging
import sys
from collections import deque
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal

from rivus.adapters.binance.client import BinanceClient
from rivus.adapters.local.bootstrap import compose_local
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.strategies.pipeline.trading_intent import Side, TradingIntent
from rivus.core.trading.engine.collateral_mode import CollateralMode
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.risk.pre_trade_limits import default_pre_trade_limits
from rivus.core.trading.engine.trading_engine import TradingEngine

INSTRUMENT = "binance_spot:BTCUSDT"
START = datetime(2026, 1, 1, tzinfo=timezone.utc)
END = datetime(2026, 12, 1, tzinfo=timezone.utc)
CAPITAL = Decimal("10000")
FEE_BPS, SLIPPAGE_BPS = 10.0, 5.0


class _OnceEach(logging.Filter):
    def __init__(self) -> None:
        super().__init__()
        self.seen: set[str] = set()

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        first = message not in self.seen
        self.seen.add(message)
        return first


class AboveAverage:
    """The strategy: it sees closed bars only, and returns an intent when its mind changes."""

    def __init__(self, days: int = 20) -> None:
        self.closes: deque[float] = deque(maxlen=days)
        self.holding = False

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        full = len(self.closes) == self.closes.maxlen
        want = full and self.closes[-1] > sum(self.closes) / len(self.closes)
        if want == self.holding:
            return []
        self.holding = want
        side, weight = (Side.LONG, Decimal("1")) if want else (Side.FLAT, Decimal("0"))
        return [TradingIntent(INSTRUMENT, side, weight, "above_average")]


def main() -> None:
    compose_local()
    note = logging.StreamHandler()
    note.setFormatter(logging.Formatter("engine note (shown once): %(message)s"))
    note.addFilter(_OnceEach())
    logging.getLogger("rivus").addHandler(note)
    client = BinanceClient(rest_base_url="https://api.binance.us")
    bars = client.get_historical_bars(INSTRUMENT, START, END, "1d")
    strategy = AboveAverage()
    engine = TradingEngine(
        strategy,
        SimulatedAdapter(
            SimulatedFillSettings(
                fees_taker_bps=FEE_BPS, fees_maker_bps=FEE_BPS, slippage_bps=SLIPPAGE_BPS
            )
        ),
        EngineConfig(
            initial_capital=CAPITAL,
            primary_frequency="1d",
            frequencies=["1d"],
            fees_bps=FEE_BPS,
            slippage_bps=SLIPPAGE_BPS,
            rebalance_band_pct=Decimal("0"),
            min_trade_notional=Decimal("0"),
            # Lets the fee on a 100% order borrow a little cash instead of refusing the order.
            limits=replace(default_pre_trade_limits(), collateral=CollateralMode.MARGIN),
        ),
    )
    for bar in bars:
        strategy.closes.append(bar.close)
        engine.process_step(
            [
                Bar(
                    instrument_id=INSTRUMENT,
                    timestamp=bar.timestamp,
                    frequency=Frequency("1d"),
                    open=bar.open,
                    high=bar.high,
                    low=bar.low,
                    close=bar.close,
                    volume=bar.volume,
                    is_sealed=True,
                )
            ]
        )
    for trade in engine.trades:
        side = "buy " if trade.quantity > 0 else "sell"
        sys.stdout.write(
            f"{trade.timestamp:%Y-%m-%d} {side} {abs(trade.quantity):.5f} at {trade.price:,.2f}\n"
        )
    fees = sum(trade.fees for trade in engine.trades)
    result = float(engine.portfolio.total_equity) / float(CAPITAL) - 1
    held = float(bars[-1].close) / float(bars[0].open) - 1
    sys.stdout.write(
        f"{len(bars)} daily bars, {len(engine.trades)} trades, fees {fees:,.2f} on {CAPITAL:,}\n"
        f"strategy after costs {result:+.2%}; bitcoin's price over the same days {held:+.2%}\n"
    )


if __name__ == "__main__":
    main()
