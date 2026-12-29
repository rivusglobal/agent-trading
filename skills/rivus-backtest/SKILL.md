---
name: rivus-backtest
description: Build a rivus_sdk strategy and backtest it on real market bars through TradingEngine with explicit fees, slippage, next-bar open fills, and order lifecycle checks.
---

# Rivus Backtest

Use the same `Strategy` + `TradingEngine` execution path for historical backtests and simulated paper runs. Never fabricate or substitute market prices: fail loudly if real bars are missing.

## 1. Initialize local wiring once

Call `compose_local()` from `rivus_sdk.local` once at script startup before loading adapters, field stores, or engine defaults. It registers local storage and venue rules without opening sockets or requiring API keys.

## 2. Implement a `rivus_sdk` strategy

Implement `target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]` (or compose an `AlphaFamily` with `CrossSectionalStrategy`, `IdentityForecaster`, and `TopNConstructor` from `rivus_sdk`; see [examples/03_strategy_and_book_plugin.py](../../examples/03_strategy_and_book_plugin.py)).

Key engine contracts:

- `ctx.timestamp` is the sealed bar's `close_time` (`bar.timestamp + bar_duration` on continuous bars). Read fields through `ctx` so the store cuts every read at `ctx.timestamp`.
- Orders generated at bar `T` queue as pending orders and fill no earlier than bar `T + 1` open (`SimulatedAdapter`), preventing same-bar look-ahead.
- Use `Decimal` for target weights and capital.

## 3. Run `TradingEngine` with realistic costs

Set explicit taker/maker fees and slippage on both `SimulatedFillSettings` and `EngineConfig` (default realistic baseline: `10.0` bps fee, `5.0` bps slippage):

```python
from datetime import datetime, timezone
from decimal import Decimal

from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus_sdk import DataContext, Portfolio, Side, TradingIntent
from rivus_sdk.local import compose_local


class AlwaysFlatStrategy:
    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        return []


compose_local()
engine = TradingEngine(
    AlwaysFlatStrategy(),
    SimulatedAdapter(
        SimulatedFillSettings(fees_taker_bps=10.0, fees_maker_bps=10.0, slippage_bps=5.0)
    ),
    EngineConfig(
        initial_capital=Decimal("10000"),
        primary_frequency="1d",
        frequencies=["1d"],
        fees_bps=10.0,
        slippage_bps=5.0,
    ),
)
engine.process_step(
    [
        Bar(
            instrument_id="binance_spot:BTCUSDT",
            timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            frequency=Frequency("1d"),
            open=Decimal("90000"),
            high=Decimal("91000"),
            low=Decimal("89000"),
            close=Decimal("90500"),
            volume=Decimal("100"),
            is_sealed=True,
        )
    ]
)
result = engine.get_result()
equity = result.final_portfolio.total_equity
net_pnl = result.total_pnl
expired_orders = result.order_lifecycle.expired
```

Run the real-data reference backtests (require network, no API key):

```bash
python examples/07_backtest_a_strategy.py   # crypto: Binance.US BTC/USDT daily bars
python examples/09_backtest_us_equity.py    # US stocks: Yahoo Finance SPY daily bars (pip install yfinance)
```

## 4. Read results accurately

- Call `engine.get_result()` once at the end (it finalizes and closes the run; inspect `engine.portfolio` and `engine.trades` mid-run).
- Read ending equity from `result.final_portfolio.total_equity` and net P&L after fees from `result.total_pnl` (there is no `result.total_equity` attribute; `Portfolio.total_pnl` omits fees and closed positions).
- Inspect `result.order_lifecycle` (`submitted`, `fully_filled`, `partially_filled`, `expired`, `pending_at_end`, `cancelled`, `refused_for_cash`). `result.order_lifecycle.expired` counts TTL and `valid_for` event-time expiries on MARKET/LIMIT orders, whereas `result.pending_orders_expired` counts skipped limit and stop orders.
- Inspect `result.constraint_adjustments` to see any cash refusals (`ORDER_REFUSED_CASH`) or clamped weights.
- Verify stop-fill (`StopFillModel`), shorting (`allow_short`), and single-currency settlement assumptions before relying on a run.

## 5. Never confuse a backtest with live proof

Label every historical run honestly as a backtest. One rule over one period is not proof of edge or profitability. Next steps: audit the run with [rivus-audit](../rivus-audit/SKILL.md) and move to forward paper logging with [rivus-paper](../rivus-paper/SKILL.md).
