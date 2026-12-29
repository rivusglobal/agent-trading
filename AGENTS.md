# AGENTS.md

`agent-trading` is an agent-native quantitative trading platform covering causal alpha
research, `TradingEngine` backtesting and simulated paper runs, and tamper-evident decision
verification (`rivus-judge`).

## Skills

Five task-focused playbooks live under `skills/` (loaded automatically when installed as an agent
plugin via `plugin.json`, `.claude-plugin/`, or `.codex-plugin/`):

- `skills/rivus-research/SKILL.md`: hypothesis, sandboxed `FormulaEngine`, next-bar IC and turnover.
- `skills/rivus-backtest/SKILL.md`: `rivus_sdk` strategies on `TradingEngine` with realistic costs.
- `skills/rivus-prove/SKILL.md`: `record_forward`, `rivus-judge stamp`, `verify`, and raw `openssl`.
- `skills/rivus-audit/SKILL.md`: adversarial look-ahead, cost sensitivity, sparse-tape, and log audits.
- `skills/rivus-paper/SKILL.md`: forward paper simulation on public bars before any live connector.

## Record, stamp, and verify decisions

### 1. Record each decision when it is made

```python
from decimal import Decimal
from pathlib import Path
from rivus_sdk.local import AgentDecision, AppendOnlyDecisionLog, hash_prompt, stamp_decision_log

log = AppendOnlyDecisionLog(Path("my_agent.jsonl"))
record = log.record_forward(
    AgentDecision("binance_spot:BTCUSDT", "my-model", hash_prompt("my prompt"), "run-1",
                  target_weight=Decimal("0.5"))
)
```

- `target_weight` is the share of the account to hold, from `-1` to `1` (`0.5` is half, `0` is
  cash; a negative weight is a short and needs `--allow-short` when you score). You can pass
  `action=DecisionAction.BUY`, `EXIT`, `HOLD`, or `SELL` instead (import `DecisionAction` from
  `rivus_sdk.local`).
- `record_forward` returns a `DecisionRecord` with `.seq`, `.entry_hash`, and `.recorded_at`
  (UTC). `stamp_decision_log(log.path)` returns `(envelope, signed_at)` where `envelope.digest`
  is the hex SHA-256 and `signed_at` is a UTC `datetime`.
- `instrument_id` is `binance_spot:<SYMBOL>`, for example `binance_spot:ETHUSDT`. Scoring downloads
  its prices from Binance.US. A US stock (`us_equity:<SYMBOL>`) needs your own split-adjusted
  `--bars` CSV.
- Call `record_forward` at the moment of the decision, before the bar it acts on opens. Never
  write decisions afterwards with `append_retrospective`: they are labelled "written afterwards"
  and cannot be proven.
- One log file holds one instrument and one run, or pass `--instrument` and `--run-id` when you
  score. Never edit the file by hand: the log is refused.

### 2. Stamp it at once

```python
envelope, signed_at = stamp_decision_log(log.path)
```

Or on the command line: `rivus-judge stamp my_agent.jsonl`. This sends a 64-character hash of the
log to a public time authority (RFC 3161, DigiCert by default) and saves its signed answer in
`my_agent.jsonl.stamps.jsonl`, next to the log. Needs the network and the `openssl` program; no
account or key. Stamp after every decision: a stamp covers the lines before it, and a decision
counts as proven only if it was stamped before the price bar that scores it opened. You can check
the hash chain and stamp signature right away with `rivus-judge verify my_agent.jsonl --no-bars`.

### 3. Score it

```bash
rivus-judge my_agent.jsonl
```

It prints the agent's return after fees and slippage next to buy and hold, what it could and could
not prove, and writes a chart (`my_agent.judge.svg`). It reads the stamp file next to the log by
itself. Supported `--bar` sizes are `5m`, `15m`, `1h` (default), and `1d`. A decision fills at the
first bar open after it and can be scored once that bar closes (for a brand-new decision with
`--bar 5m`, wait until the next 5-minute bar finishes closing — up to 10 minutes). Add `--json` for
a machine-readable result. A low return, "written afterwards" or "not time-proven" is a real
answer: report it to the user as it is, and do not stamp or rewrite a log to improve it.

`rivus-judge --help` lists every option and flag.

## Other ways in

- Convert another project's decisions: `examples/05_from_ai_hedge_fund.py` and
  `examples/06_from_tradingagents.py` write a log you can score.
- Score a CSV of `time,target_weight` rows: `rivus-judge weights.csv --instrument
  binance_spot:BTCUSDT`. A CSV is always labelled written afterwards.
- Score a US stock: `rivus-judge decisions.jsonl --instrument us_equity:AAPL --bars aapl.csv`
  (your own split-adjusted daily prices; dividends are not added).
- Ask a model for each decision and record it: `examples/08_ask_a_model.py`.

## Setup and check

```bash
python3.13 -m venv .venv && . .venv/bin/activate   # Python 3.13+
pip install -e .                                    # enough for the examples
python examples/04_research_loop.py                 # propose -> reject -> evaluate -> record -> replay
pip install -e '.[dev]' && make test                # the full test suite
```

The examples up to 07 need no API key, and only 07 needs the network. Example 08 calls a model
you choose.

## What the library does for an agent

| When your agent | You get |
|---|---|
| Decides at 2pm | Replay does not show the call before it was recorded |
| Goes quiet | Its last call is kept, or, with an expiry you set, a stale call is an error |
| Would answer differently if asked again | The answer in the log, with no model call |
| Proposes code that imports modules or opens files by name | A rejection that says why, before it runs |

## Add a formula

Add one string to `propose()` in `examples/04_research_loop.py` and run it.

- A formula is an expression over `$field` arrays shaped `(instruments, bars)`,
  oldest bar first: `$open $high $low $close $volume`.
- A bare `$close` is the whole window. Use `lag($close, 0)` for the latest value
  and `lag($close, 4)` for the value 4 bars ago.
- It must return one value per instrument, for example
  `cross_sectional_rank(time_series_slope($close, 8))`.
- Operators are the names in `GLOBAL_OPS`
  (`rivus/core/research/features/ops.py`): `time_series_*`,
  `cross_sectional_*`, `lag`, `safe_divide`, `safe_log` and a few more.
- Windows cannot exceed `LOOKBACK` bars. Imports, file access and `out=` are rejected.

Accepted formulas print their mean next-bar IC and a replay hash; rejected ones
print why. The bundled bars are synthetic, so an IC here proves the mechanics and
says nothing about a market. Use real data before believing any number. To use a real model,
put its call inside `propose()`: everything after it is unchanged.

## Write a strategy

`examples/03_strategy_and_book_plugin.py` shows the shape: an alpha family
computes a score per instrument, and `CrossSectionalStrategy` turns scores into
target intents with a forecaster and a portfolio constructor. User code imports
from `rivus_sdk`.
`examples/07_backtest_a_strategy.py` runs a rule through `TradingEngine` to
trades, costs and a result.

Key `TradingEngine` contracts to keep straight:

- `ctx.timestamp` is the sealed bar's `close_time` (`bar.timestamp + bar_duration` on continuous
  bars); signals generated at bar `T` queue as pending orders and fill no earlier than bar `T + 1`
  open.
- Read ending equity from `EngineResult.final_portfolio.total_equity` and net P&L after fees from
  `EngineResult.total_pnl` (there is no `EngineResult.total_equity`; call `get_result()` once at
  the end).
- `EngineResult.order_lifecycle.expired` counts TTL and `valid_for` event-time expiries on
  MARKET/LIMIT orders; `EngineResult.pending_orders_expired` counts skipped limit and stop orders.

When a script of yours uses adapters, field stores or engine defaults without the hosted server,
call `compose_local()` from `rivus_sdk.local` once at startup. It registers local file storage,
venue descriptors and symbol rules, and opens no sockets and needs no API keys. See `CODEMAP.md`
for where things live.

## Rules that prevent look-ahead

1. Read data through `DataContext`. Never slice bar arrays by hand: the store
   returns only bars that have closed at `ctx.timestamp`.
2. A decision recorded forward is visible from its `recorded_at`; a retrospective one from
   its `decision_instant`.
3. Use `record_forward` for a decision made now. Anything written afterwards goes
   through `append_retrospective` and is labelled `unverified`.
4. Grade with later bars only after the decision is recorded.
5. A language model may already know the past. A backtest cannot detect that, so
   only forward-recorded decisions are evidence about the model.
6. Fail loudly when data is missing. Never fill it in.

## Contributing

See `CONTRIBUTING.md`. Run `make test` and `make lint` before a pull request.
