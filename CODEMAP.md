# Map of the code

## The three packages

| Package | What it is |
|---|---|
| `rivus.core` | The rules: data contracts, the trading engine, strategies, formulas. It never imports `rivus.adapters` |
| `rivus.adapters` | Everything that talks to the outside: exchanges, data vendors, files. See [CONNECTORS.md](CONNECTORS.md) |
| `rivus_sdk` | The names your code imports. `rivus_sdk` for strategies and formulas; `rivus_sdk.local` to record decisions on your machine |

## Where to start reading

1. `examples/07_backtest_a_strategy.py`: a rule, the engine, trades and costs.
2. `rivus/core/trading/engine/trading_engine.py`: the one engine that turns intents into fills.
3. `rivus/core/contracts/decision_log.py`: what one recorded decision is.
4. `rivus/core/research/features/formula/engine.py`: how a formula is checked and run.

## To add something

- A formula or a strategy: see [AGENTS.md](AGENTS.md).
- A connector: a folder under `rivus/adapters`, a test for it, and a row in
  [CONNECTORS.md](CONNECTORS.md). If the local run must know its venue, register it in
  `rivus/adapters/local/bootstrap.py`.

## Main folders

| Folder | What it does |
|---|---|
| `rivus/core/contracts` | Shared types: signals, portfolio, venues, decisions |
| `rivus/core/trading` | Engine, order handling, fills, risk limits, live and paper execution |
| `rivus/core/strategies` | The strategy pipeline: scores, forecasts, portfolio construction |
| `rivus/core/research` | Formulas, alpha families, evaluation and model training |
| `rivus/core/market_data` | Bars, fields, calendars, storage and point-in-time reads |
| `rivus/core/backtesting` | `rivus-judge` scoring and support code for backtest runs. The engine is in `trading/engine` |
| `rivus/core/prediction_markets` | Prediction-market contracts and helpers |
| `rivus/core/infra` | Storage, logging and process helpers |
| `rivus/adapters/local` | The wiring for your own machine: `compose_local()`, files, `rivus-judge` |
| `examples` | Runnable programs |
| `tests` | The offline test suite |

Some comments name `rivus.application`, `rivus.entry` or `rivus.agents`. Those
belong to the hosted product and are not part of this package.
