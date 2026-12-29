---
name: rivus-paper
description: Step a validated strategy or trading agent into forward paper simulation on public market bars with RFC 3161 decision logging before ever touching broker credentials or live capital.
---

# Rivus Paper Simulation

Move a researched and audited strategy into forward paper execution on live public bars before considering any broker integration. `agent-trading` has no built-in daemon or server; you schedule each bar-close step from your own script, cron job, or workflow.

## 1. Fetch closed public bars without API keys

Use public market data first (for example `BinanceClient(rest_base_url="https://api.binance.us")` for Binance.US spot bars, which requires no API key and is the connector verified against a live service in [CONNECTORS.md](../../CONNECTORS.md)):

```python
from datetime import datetime, timedelta, timezone

from rivus.adapters.binance.client import BinanceClient
from rivus_sdk.local import compose_local

compose_local()
client = BinanceClient(rest_base_url="https://api.binance.us")
end = datetime.now(timezone.utc)
start = end - timedelta(days=30)
bars = client.get_historical_bars("binance_spot:BTCUSDT", start, end, "1d")
```

Only feed sealed, closed bars into `TradingEngine.process_step(...)` or your agent prompt. Never include a partially formed current bar when evaluating a bar-close rule.

## 2. Run the same engine path and log forward

On each closed bar:

1. Evaluate your `Strategy` through `TradingEngine` + `SimulatedAdapter` (with realistic `fees_taker_bps`, `fees_maker_bps`, and `slippage_bps`) or call your model with strictly closed bars (see [examples/08_ask_a_model.py](../../examples/08_ask_a_model.py)).
2. Append the decision immediately via `AppendOnlyDecisionLog.record_forward(...)`.
3. Time-stamp the chain head immediately via `stamp_decision_log(log.path)` (or `rivus-judge stamp <log>`) before the next bar opens.
4. Track misses and errors explicitly rather than silently filling or retrying with future data.

## 3. Score forward paper results out-of-sample

Once bars after your stamped decisions close, score the forward log next to buy-and-hold:

```bash
rivus-judge my_paper_run.jsonl --bar 1h
```

Wait until you have at least 30 meaningful position changes (>= 25% weight change) and an audited cost sensitivity check ([rivus-audit](../rivus-audit/SKILL.md)) before drawing conclusions.

## 4. Safety gate before any live connector

Never read broker/exchange API keys, instantiate a live order connector, or submit real-money orders without explicit user approval for that specific live action.

Before discussing any live connector, inspect [CONNECTORS.md](../../CONNECTORS.md) and surface the relevant caveats:

- Most exchange/broker connectors have offline tests only and were not run against live venues for this release.
- `okx` orders target production by default (`OkxConnection(..., simulated=True)` adds the `x-simulated-trading: 1` demo header, not yet verified against a live OKX demo key), and a standalone live feed does not backfill missed events without a gap-recovery callback.
- `alpaca`, `okx`, and `coinbase` cancel resting orders on the engine's instruments at startup.
- `polymarket` requires `POLY_*` env vars to be exported in the process environment when constructing its trading client.
- `kalshi` order submission is unfinished and does not work.
