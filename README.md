<p align="left">
  <a href="https://rivus.global">
    <img src="https://raw.githubusercontent.com/rivusglobal/agent-trading/main/docs/assets/rivus-logo.svg" alt="Rivus" width="56" height="56">
  </a>
</p>

# agent-trading

**Build serious trading bots with your AI agent. Compose signals in our custom alpha DSL, optimize with Ledoit-Wolf + OSQP, backtest stocks, crypto, and prediction markets with zero look-ahead, and trade the same deterministic engine on Alpaca, Robinhood, OKX, Coinbase, and Polymarket.**

For the ready-to-use app and advanced agent autoresearch, visit <a href="https://rivus.global"><img src="https://raw.githubusercontent.com/rivusglobal/agent-trading/main/docs/assets/rivus-logo.svg" alt="" width="16" height="16" align="absmiddle"> rivus.global</a>.

[![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/pytest-6%2C169%20passed-2EA043?style=flat-square)](Makefile)
[![Typecheck](https://img.shields.io/badge/mypy-1%2C798%20files%20clean-007ACC?style=flat-square)](Makefile)
[![Lint](https://img.shields.io/badge/ruff-lint%20%26%20format%20clean-6E40C9?style=flat-square)](Makefile)
[![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-57606A?style=flat-square)](LICENSE)

`agent-trading` is a Python 3.13+ quantitative trading system built so AI agents and quantitative developers share one deterministic pipeline.

> **License:** **Source-available** under [PolyForm Noncommercial 1.0.0](LICENSE) — free for personal and non-commercial research use, **zero commercial use**.<br>
> For commercial licensing inquiries, reach out via [rivus.global](https://rivus.global).

```bash
pip install agent-trading                       # Python 3.13+ on macOS and Linux (extras: '[ml]', '[adapters]')
# or from a local checkout:
python3.13 -m venv .venv && . .venv/bin/activate && pip install -e .
```

<p align="center">
  <img src="https://raw.githubusercontent.com/rivusglobal/agent-trading/main/docs/assets/agent-trading-demo-v2.gif" alt="Terminal demo of agent-trading: AST-sandboxed FormulaEngine on Binance.US BTC/USDT bars, SPY backtest through TradingEngine, and DigiCert RFC 3161 + OpenSSL verification" width="880">
</p>

> **Demo walkthrough (Python 3.13):** AST-sandboxed `FormulaEngine` clock-cut & replay on **Binance.US** public `BTC/USDT` 1d bars (`2026-08-25` to `2026-12-23`, 121 bars), a 20-day SMA `TradingEngine` run (`examples/09_backtest_us_equity.py`) on **Yahoo Finance** split-adjusted `SPY` daily bars (`2026-01-02` to `2026-11-30`, 229 `XNYS` bars, 34 trades on `$10,000` with modeled `10 bps` fee + `5 bps` slippage, `$347.06` fees, `-2.04%` after costs vs. `+6.88%` `SPY` price; dividends, taxes, and market impact excluded), and a forward decision log stamped via **DigiCert RFC 3161** (`2026-12-30 04:19:45 UTC`) and verified with `rivus-judge` and raw `openssl`. Simulated results on past data. Not investment advice.

## What's in the box

| Pillar | What ships in this repository | Entrypoint / Docs |
|---|---|---|
| **`agent-trading` Core (`rivus.core`)** | Point-in-time `FieldStore` & `DataContext`, AST-sandboxed `FormulaEngine` alpha DSL (`GLOBAL_OPS`), Ledoit-Wolf + OSQP portfolio optimizer, ML model zoo (`[ml]`: LightGBM, XGBoost, DoubleEnsemble, MLP, `TorchTabularModel`, Transformer, TRA, embargo folds), and single deterministic `TradingEngine` (backtest / simulated paper / live). | [`rivus/core/`](rivus/core/) |
| **Typed SDK (`rivus_sdk` & `rivus_sdk.local`)** | Stable public boundary (`Strategy.target_intents`, `TradingIntent`, `DataContext`, `AppendOnlyDecisionLog`, `stamp_decision_log`, plus `BookBuilder` plugin protocol in `rivus.core.market_data.book_plugins`) so agents build against clean types instead of engine internals. | [`rivus_sdk`](rivus_sdk/__init__.py) · [`rivus_sdk.local`](rivus_sdk/local.py) |
| **5 Portable Agent Skills & Plugin (`skills/`, `plugin.json`)** | `rivus-research`, `rivus-backtest`, `rivus-paper`, `rivus-prove`, `rivus-audit` — standard `agentskills.io` `SKILL.md` playbooks for Claude Code, ChatGPT/Codex, Cursor, Antigravity, and Gemini CLI. | [`skills/`](skills/) · [`plugin.json`](plugin.json) |
| **Exchange, Broker & Data Connectors (`rivus.adapters`)** | US equities (Alpaca, Robinhood, Yahoo Finance, SEC 13F/XBRL, FINRA short interest, OpenFIGI, FRED), crypto (OKX, Coinbase, Binance.US), and prediction markets (Polymarket, Polymarket US, Kalshi). | [`CONNECTORS.md`](CONNECTORS.md) |
| **Independent Decision Verification (`rivus-judge` CLI)** | SHA-256 hash-chained JSONL logs, DigiCert RFC 3161 timestamps, pre-bar scoring after costs, standalone `openssl` verification, and external agent ledger converters. | [`skills/rivus-prove/SKILL.md`](skills/rivus-prove/SKILL.md) |
| **9 Runnable Examples (`examples/01`–`09`)** | Offline causal replay (`01`), formula parity (`02`), plugin book builder (`03`), adversarial research loop (`04`), external agent converters (`05`–`06`), OpenAI-compatible forward recorder (`08`), and real US stock (`SPY`/`AAPL`, `09`) & crypto (`BTCUSDT`, `07`) backtests. | [`examples/`](examples/) |

**Scope (v1):** Python library, `rivus-judge` CLI, and skills-only agent plugin — no built-in daemon/server, no bundled MCP server or executable hooks, and no proprietary signals (see [This Repository vs. Hosted Cloud](#this-repository-vs-hosted-cloud-rivusglobal) and [Status & License](#status--license) for the optional hosted app and separate [`rivus-mcp-plugin`](https://github.com/rivusglobal/rivus-mcp-plugin)).

| Quick entrypoint | Command | Next step |
|---|---|---|
| **Core & SDK** | `pip install agent-trading` (`'[ml]'`, `'[adapters]'`) | [`examples/04_research_loop.py`](examples/04_research_loop.py) · [`CODEMAP.md`](CODEMAP.md) |
| **Agent plugin & skills** | `/plugin marketplace add rivusglobal/agent-trading` | [`skills/`](skills/) · [`AGENTS.md`](AGENTS.md) · [Plugin setup](#use-as-a-plugin) |
| **Verify decisions** | `rivus-judge verify <log>.jsonl --no-bars` | [`skills/rivus-prove/SKILL.md`](skills/rivus-prove/SKILL.md) · [Record & stamp](#3-record-stamp-and-verify-real-forward-decisions) |

## Architecture

Every layer enforces one contract: agents propose formulas, strategies, or position weights; deterministic code cuts the clock, sizes and fills orders, and verifies logs.

```mermaid
flowchart TD
    subgraph Deterministic["Deterministic Core"]
        direction TB
        L1["1. Data &amp; Connectors<br/>rivus.core.market_data · rivus.adapters<br/>Sealed OHLCV bars · point-in-time FieldStore · venue descriptors<br/>Alpaca · Robinhood · OKX · Coinbase · Polymarket · Binance.US"]
        L2["2. Custom Financial Alpha DSL &amp; Research<br/>rivus.core.research · DataContext<br/>FormulaEngine ($field / field('name')) · well-defined GLOBAL_OPS<br/>AST-validated, clock-bound FieldFormulaAlphaFamily · next-bar IC &amp; turnover"]
        L3["3. One TradingEngine<br/>rivus.core.trading.engine · rivus_sdk<br/>Strategy.target_intents(ctx, portfolio) → TradingIntent (Decimal)<br/>Next-bar open fills · fees &amp; slippage · PreTradeLimits · order lifecycle<br/>Sparse-tape event-time expiry (Backtest / Simulated Paper / Live)"]
        L1 --> L2 --> L3
    end

    subgraph Propose["Propose"]
        direction TB
        L4["4. Agent Skills &amp; SDK<br/>skills/ · plugin.json · rivus_sdk · rivus_sdk.local<br/>Portable SKILL.md playbooks for Claude Code, Codex, Cursor, Antigravity &amp; Gemini CLI<br/>Strict SDK / local adapter boundary"]
    end

    subgraph Verify["Verify"]
        direction TB
        L5["5. Tamper-Evident Verification<br/>rivus-judge · AppendOnlyDecisionLog<br/>SHA-256 hash-chained JSONL logs · RFC 3161 public timestamps (DigiCert)<br/>Pre-bar scoring after costs · independent verification via raw openssl"]
    end

    L3 --> L4 --> L5

    classDef det fill:none,stroke:#00B8D9,stroke-width:1.5px
    classDef prop fill:none,stroke:#8B5CF6,stroke-width:1.5px
    classDef ver fill:none,stroke:#10B981,stroke-width:1.5px

    class L1,L2,L3 det
    class L4 prop
    class L5 ver

    style Deterministic fill:none,stroke:#00B8D9,stroke-dasharray:4 4
    style Propose fill:none,stroke:#8B5CF6,stroke-dasharray:4 4
    style Verify fill:none,stroke:#10B981,stroke-dasharray:4 4
```

## Why This Exists

`agent-trading` is extracted directly from the production trading engine powering [`rivus.global`](https://rivus.global). Rather than a thin prompt wrapper over a toy backtester, it exposes the same deterministic engine path used for backtest, simulated paper, and live execution across US equities, crypto, and prediction markets.

Every core quantitative discipline is inspectable directly in this repository:

- **Point-in-time clock-cut `FieldStore` & causal replay hashing** — `DataContext` cuts every field read at `ctx.timestamp` ([`store.py`](rivus/core/market_data/fields/field/store.py)), paired with deterministic SHA-256 replay verification ([`01_causal_decision_replay.py`](examples/01_causal_decision_replay.py), [`04_research_loop.py`](examples/04_research_loop.py)).
- **Custom financial alpha DSL & IC diagnostics** — a custom financial alpha DSL (`FormulaEngine`, [`engine.py`](rivus/core/research/features/formula/engine.py)) with well-defined time-series and cross-sectional operators (`GLOBAL_OPS`, `$field` / `field("name")`), AST-validated and clock-bound so AI agents can compose vectorized alphas freely, paired with next-bar IC, turnover, and IC-decay diagnostics ([`ic_runner.py`](rivus/core/research/features/alpha/ic_runner.py), [`ic_decay.py`](rivus/core/research/ml/ic_decay.py)).
- **Ledoit-Wolf covariance shrinkage & OSQP portfolio optimization** — analytical shrinkage covariance estimation ([`ledoit_wolf.py`](rivus/core/strategies/risk/ledoit_wolf.py)) driving OSQP quadratic-programming portfolio construction ([`qp_optimizer.py`](rivus/core/strategies/risk/qp_optimizer.py), [`osqp_epigraph.py`](rivus/core/strategies/risk/osqp_epigraph.py)).
- **Purged & embargoed walk-forward ML folds** — bar-count purging and label-horizon embargo rules ([`trainer.py`](rivus/core/research/ml/fold/trainer.py), [`embargo.py`](rivus/core/research/ml/label/embargo.py)) across `LightGBM`, `XGBoost`, `MLP`, `PyTorch Tabular`, `Transformer`, `TRA`, and `DoubleEnsemble`.
- **`Decimal` accounting, realistic fills & crash recovery** — exact `Decimal` accounting, next-bar open fills with fees, slippage, and per-bar volume participation caps (`max_participation_rate`), atomic write-ahead trade logging ([`state_manager.py`](rivus/adapters/local/state_manager.py)), and versioned checkpoint recovery ([`engine_checkpoint.py`](rivus/core/trading/engine/engine_checkpoint.py), [`continuation_checkpoint.py`](rivus/core/backtesting/continuation_checkpoint.py)).
- **Multi-venue broker & exchange connectors** — execution and data adapters under [`rivus/adapters/`](rivus/adapters/) covering US stocks (`Alpaca`, `Robinhood`), crypto (`OKX`, `Coinbase`, plus `Binance.US` spot market data), and prediction markets (`Polymarket`, `Polymarket US`), alongside market-data and fundamental feeds (`Tiingo`, `Polygon`, `Yahoo Finance`, `SEC`, `FRED`, `Databento`, and more). Only Binance.US spot bars and Yahoo Finance US equity daily bars were exercised live for this release — see [`CONNECTORS.md`](CONNECTORS.md) for exact per-venue capabilities, standalone caveats (including OKX), and API key setup.
- **Cryptographic RFC 3161 decision time-stamping** — SHA-256 hash-chained JSONL logs anchored to public RFC 3161 timestamps via `rivus-judge`, independently verifiable with raw `openssl`.

Verified continuously in CI on Python 3.13: **6,169 passing tests** (`make test`), **`mypy` clean across 1,798 source files** (`make typecheck`), and **`ruff` lint & format clean** (`make lint`, `make format-check`).

## This Repository vs. Hosted Cloud ([rivus.global](https://rivus.global))

This repository ships the deterministic core, research building blocks, adapters, and `rivus-judge` CLI. It does **not** ship the hosted web application, managed autoresearch runtime, or hosted data feeds.

| Area | Local Package (PolyForm Noncommercial 1.0.0) | Hosted Cloud (<a href="https://rivus.global"><img src="https://raw.githubusercontent.com/rivusglobal/agent-trading/main/docs/assets/rivus-logo.svg" alt="" width="16" height="16" align="absmiddle"> rivus.global</a>) |
|---|---|---|
| **Interface & setup** | Python 3.13+ library, `rivus-judge` CLI, and local agent `skills/` (no web UI, server, or daemon) | Hosted web app (`app.rivus.global`), chat-first interface, and remote OAuth 2.1 MCP server for Claude Code, Cursor, Codex, and ChatGPT — nothing to install |
| **Agent autoresearch** | Local research primitives (`FormulaEngine`, `AlphaIcRunner`, `TradingEngine`, `SKILL.md` playbooks); no hosted campaign runtime or prompt orchestration | Managed multi-step alpha, AI model, and strategy research campaigns on cloud compute with IS/OOS holdout gates, Alpha Pool, and pre-launch approval prompts |
| **Market & fundamental data** | Bring-your-own bars/keys plus 47-symbol US equity seed (`us_equity_seed.csv`), 361-symbol OKX tokenized stock perp seed, Yahoo Finance US equity daily bars, and Binance.US public bars | Pre-wired hosted historical and point-in-time US equities market and fundamental data feeds — see [rivus.global](https://rivus.global) for current coverage |
| **Paper & live execution** | Library-level `TradingEngine` and adapter classes (see [`CONNECTORS.md`](CONNECTORS.md)); you run your own process supervision, scheduling, and monitoring | Hosted paper-trading engines with daily parity monitoring; live trading is waitlist-gated with interactive web legal consent and optional Robinhood per-order Human Approval |
| **Broker & account setup** | Local environment variables and direct adapter calls you manage yourself | Turnkey broker, exchange, and wallet connections stored with encryption at rest in Rivus Settings; assets stay in your own account |
| **License & usage** | Source-available for personal and non-commercial research only ([PolyForm Noncommercial 1.0.0](LICENSE)) | Self-serve and Enterprise plans — see [rivus.global](https://rivus.global) for current pricing; you retain ownership of your strategies and research output |

## Capabilities

| Capability | What runs standalone today | Reference |
|---|---|---|
| **Causal point-in-time replay** | `DataContext` cuts every field read at `ctx.timestamp` (sealed bar close time). `AppendOnlyDecisionLog` + `DecisionLogScoreSource` enforce strict `AS_OF` visibility and `HoldPolicy` expiry. | [`examples/01_causal_decision_replay.py`](examples/01_causal_decision_replay.py) |
| **Custom financial alpha DSL** | `FormulaEngine` and `FieldFormulaAlphaFamily` provide a custom financial alpha DSL with well-defined operators (`GLOBAL_OPS`, `$field` / `field("name")`) so AI agents can compose vectorized `(instruments, bars)` alphas freely while AST validation and clock bounds reject dunder access (`__import__`), disallowed I/O (`np.load`), in-place `out=` aliasing, and undeclared fields. | [`examples/02_formula_engine_parity.py`](examples/02_formula_engine_parity.py), [`examples/04_research_loop.py`](examples/04_research_loop.py) |
| **One engine path (backtest, paper, live)** | `TradingEngine` executes `rivus_sdk` strategies (`Strategy` / `CrossSectionalStrategy`) with `Decimal` accounting, NYSE (`XNYS`) and 24/7 calendars, next-bar open fills, explicit fees/slippage, `PreTradeLimits`, and typed `EngineResult`. | [`examples/03_strategy_and_book_plugin.py`](examples/03_strategy_and_book_plugin.py), [`examples/07_backtest_a_strategy.py`](examples/07_backtest_a_strategy.py), [`examples/09_backtest_us_equity.py`](examples/09_backtest_us_equity.py) |
| **Sparse-tape expiry & order lifecycle** | `OrderLifecycleCounts` tracks `submitted`, `fully_filled`, `partially_filled`, `expired` (TTL and `valid_for` event-time expiries), `pending_at_end`, `cancelled`, and `refused_for_cash`; `HoldPolicy.EXPIRE_AFTER_DURATION` fails loudly on stale agent calls. | [`rivus/core/trading/engine/orders/lifecycle_counts.py`](rivus/core/trading/engine/orders/lifecycle_counts.py) |
| **Multi-agent plugin & skills** | Five shared `skills/*/SKILL.md` playbooks backed by root `plugin.json`, `.claude-plugin/`, and `.codex-plugin/` manifests — zero duplicated skill text. | [`skills/`](skills/), [`AGENTS.md`](AGENTS.md) |
| **Tamper-evident verification** | `rivus-judge` checks SHA-256 hash chains, stamps chain heads via RFC 3161 (DigiCert by default, ~1s, bare hash only), scores decisions after costs next to buy-and-hold, and supports standalone `openssl` verification. | [`skills/rivus-prove/SKILL.md`](skills/rivus-prove/SKILL.md) |

## What Is Included (Platform Modules)

Every module below ships directly in this repository (`rivus/` and `rivus_sdk/`):

| Layer | Verified modules in this repository | Install notes |
|---|---|---|
| **Custom financial alpha DSL & research** | `FormulaEngine` ([`formula/engine.py`](rivus/core/research/features/formula/engine.py)), `FieldFormulaAlphaFamily` ([`field/formula_alpha_family.py`](rivus/core/research/features/field/formula_alpha_family.py)), `GLOBAL_OPS` ([`ops.py`](rivus/core/research/features/ops.py)), AST validation, and `AlphaIcRunner` next-bar IC & turnover evaluation ([`ic_runner.py`](rivus/core/research/features/alpha/ic_runner.py), [`examples/02`](examples/02_formula_engine_parity.py), [`examples/04`](examples/04_research_loop.py)). *Proprietary signals and alpha families are not included.* | Included in base install |
| **Portfolio optimizer & risk** | `QPOptimizer` ([`qp_optimizer.py`](rivus/core/strategies/risk/qp_optimizer.py), OSQP quadratic optimizer), [`osqp_epigraph.py`](rivus/core/strategies/risk/osqp_epigraph.py), Ledoit-Wolf covariance shrinkage ([`ledoit_wolf.py`](rivus/core/strategies/risk/ledoit_wolf.py)), [`strategy_allocator.py`](rivus/core/strategies/risk/strategy_allocator.py), `solve_optimized_book` / `OptimizedBookProblem` ([`optimized_book.py`](rivus/core/strategies/pipeline/books/optimized_book.py)), [`constraint_resolver.py`](rivus/core/strategies/pipeline/constraint_resolver.py), and `TopNConstructor` ([`portfolio_constructor.py`](rivus/core/strategies/pipeline/portfolio_constructor.py)). | Included in base install (`osqp`, `scipy`) |
| **ML model zoo & fold training** | `LGBModel` ([`lgb_model.py`](rivus/core/research/ml/models/lgb_model.py)), `XGBModel` ([`xgb_model.py`](rivus/core/research/ml/models/xgb_model.py)), `DoubleEnsembleModel` ([`double_ensemble_model.py`](rivus/core/research/ml/models/double_ensemble_model.py)), `MLPModel` ([`mlp_model.py`](rivus/core/research/ml/models/mlp_model.py)), `TorchTabularModel` ([`torch_tabular_model.py`](rivus/core/research/ml/models/torch_tabular_model.py)), `TransformerModel` ([`transformer_model.py`](rivus/core/research/ml/models/transformer_model.py)), and `TRAModel` ([`tra_model.py`](rivus/core/research/ml/models/tra_model.py)), plus fold trainer ([`fold/trainer.py`](rivus/core/research/ml/fold/trainer.py)), embargo labels ([`label/embargo.py`](rivus/core/research/ml/label/embargo.py)), target calculators ([`target/calculator.py`](rivus/core/research/ml/target/calculator.py), [`targets/`](rivus/core/research/ml/targets/)), IC & IC decay diagnostics ([`ic.py`](rivus/core/research/ml/ic.py), [`ic_decay.py`](rivus/core/research/ml/ic_decay.py), [`diagnostics.py`](rivus/core/research/ml/diagnostics.py)), and sandboxed user ML execution ([`bounded_user_ml_exec.py`](rivus/core/research/ml/bounded_user_ml_exec.py), [`user_code_sandbox.py`](rivus/core/research/ml/user_code_sandbox.py)). | `pip install 'agent-trading[ml]'` for `scikit-learn`, `lightgbm`, `xgboost`; PyTorch models import `torch` lazily and require a separate `pip install torch` |
| **Strategy pipeline & plugins** | `CrossSectionalStrategy` ([`cross_sectional_strategy.py`](rivus/core/strategies/pipeline/cross_sectional_strategy.py)), `CombinedAlphaFamily` ([`combined_alpha_family.py`](rivus/core/strategies/pipeline/combined_alpha_family.py)), `MLScoreBookStrategy` ([`ml_score_book.py`](rivus/core/strategies/pipeline/books/ml_score_book.py)), `solve_optimized_book` ([`optimized_book.py`](rivus/core/strategies/pipeline/books/optimized_book.py)), `exceptional_legs` ([`exceptional_book.py`](rivus/core/strategies/pipeline/books/exceptional_book.py)), `CryptoSignalAdapter` ([`crypto_signal_adapter.py`](rivus/core/strategies/signal_adapters/crypto_signal_adapter.py)), `PredictionSignalAdapter` ([`prediction_signal_adapter.py`](rivus/core/strategies/signal_adapters/prediction_signal_adapter.py)), AST validator ([`ast_validator.py`](rivus/core/strategies/validation/ast_validator.py)), `WarmupHoldLedger` ([`hold_ledger.py`](rivus/core/strategies/pipeline/warmup/hold_ledger.py)), and deterministic versioning/replay hashing ([`versioning.py`](rivus/core/research/ml/versioning.py), [`risk/constant.py`](rivus/core/strategies/risk/constant.py)). | Included in base install |
| **Execution & verification** | `TradingEngine` (one engine path across backtest, simulated paper, and live in [`trading_engine.py`](rivus/core/trading/engine/trading_engine.py)), exchange/broker/data connectors ([`CONNECTORS.md`](CONNECTORS.md)), and `rivus-judge` (SHA-256 hash-chained decision logs, RFC 3161 DigiCert timestamps, and standalone `openssl` verification). | Base install; optional connectors via `pip install 'agent-trading[adapters]'` |

## Quick Start

### 1. Run the causal research loop (offline, ~1s)

An agent proposes formula strings; `FormulaEngine` rejects hostile or malformed expressions and evaluates valid ones strictly point-in-time (synthetic bars here verify mechanics only — always use real market data before interpreting any IC):

```bash
python examples/04_research_loop.py
```

Verified output:

```text
=== Demo 04: research loop (synthetic bars; mechanics only) ===
ACCEPTED  cross_sectional_rank(time_series_slope($close, 8))
          mean next-bar IC +0.099 | store clock cut: PASS
          replay sha256 d869715c4f60911e (equals what was recorded)
ACCEPTED  -cross_sectional_zscore(time_series_zscore($close, 12))
          mean next-bar IC -0.058 | store clock cut: PASS
          replay sha256 fa1158facc7aed36 (equals what was recorded)
REJECTED  lag($close, 0) + __import__('os').system('echo pwned')
          Formula '...' names the disallowed dunder '__import__'
REJECTED  time_series_mean($close, 
          '(' was never closed (<unknown>, line 1)
REJECTED  lag($close, 0) + np.load('/etc/passwd')
          Formula '...' calls disallowed numpy function np.load. ...
REJECTED  lag($sentiment, 0)
          Unknown field 'sentiment': ...
```

### 2. Exercise `TradingEngine` on real US equity and crypto bars (no API key)

Two standalone runnable demos exercise the exact same `TradingEngine` execution path (`Decimal` accounting, `10 bps` fee, `5 bps` slippage, next-bar open fills, `PreTradeLimits`, and typed `EngineResult`) across both exchange-calendar US equities and 24/7 crypto spot markets (network needed, zero API keys):

**US stocks (`us_equity:SPY`, NYSE `XNYS` session calendar via `YFinanceEquityBarFetchSource`):**

```bash
pip install yfinance                    # or: pip install 'agent-trading[adapters]'
python examples/09_backtest_us_equity.py
# or pass any US ticker:
python examples/09_backtest_us_equity.py --symbol AAPL
```

Fetches split-adjusted daily bars on the NYSE (`XNYS`) calendar (dividends omitted) and prints bar count, trade count, fees paid, and after-cost equity summary.

**Crypto (`binance_spot:BTCUSDT`, 24/7 daily bars via `BinanceClient`):**

```bash
python examples/07_backtest_a_strategy.py
```

Fetches public Binance.US spot daily bars and runs the same deterministic engine path with explicit transaction costs and order lifecycle accounting. Both scripts are engine usability demos, not strategy recommendations.

### 3. Record, stamp, and verify real forward decisions

When running your own agent live or on paper, record each decision at the moment it is made and stamp the hash chain immediately before the scoring bar opens:

```python
from decimal import Decimal
from pathlib import Path

from rivus_sdk.local import (
    AgentDecision,
    AppendOnlyDecisionLog,
    hash_prompt,
    stamp_decision_log,
)

log = AppendOnlyDecisionLog(Path("my_agent.jsonl"))
log.record_forward(
    AgentDecision(
        instrument_id="binance_spot:BTCUSDT",
        model_id="my-model",
        prompt_hash=hash_prompt("my prompt"),
        run_id="run-1",
        target_weight=Decimal("0.5"),
    )
)
stamp_decision_log(log.path)
```

Verify the hash chain and RFC 3161 timestamp immediately, then score on real bars once the bar after your decision closes (`1h` default; `--bar 5m`, `15m`, `1h`, or `1d`):

```bash
rivus-judge stamp my_agent.jsonl             # if not already stamped in Python
rivus-judge verify my_agent.jsonl --no-bars  # offline chain + RFC 3161 signature check
rivus-judge my_agent.jsonl --bar 1h          # score after costs next to buy-and-hold
```

You do not have to trust this package to verify a timestamp. Anyone can verify `my_agent.jsonl.stamps.jsonl` with raw `openssl` (`CA=/etc/ssl/cert.pem` on macOS, `/etc/ssl/certs/ca-certificates.crt` on Debian/Ubuntu):

```bash
stamps=my_agent.jsonl.stamps.jsonl; CA=/etc/ssl/cert.pem
digest=$(head -1 "$stamps" | python3 -c 'import json,sys; print(json.load(sys.stdin)["digest"])')
head -1 "$stamps" | python3 -c 'import json,sys,base64; sys.stdout.buffer.write(base64.b64decode(json.load(sys.stdin)["token_b64"]))' > token.tst
openssl pkcs7 -inform DER -in token.tst -print_certs -out chain.pem
openssl ts -verify -token_in -in token.tst -digest "$digest" -CAfile "$CA" -untrusted chain.pem
openssl ts -reply -token_in -in token.tst -text | grep "Time stamp"
```

What stamps cannot prove: hidden parallel runs (cherry-picking), logging gaps or unstamped tails, a log cut short at a peak, or whether a human or model produced the call.

## Use as a Plugin

This repository ships five shared `SKILL.md` playbooks under [`skills/`](skills/) and plugin manifests for major coding-agent hosts (skills-only in v1; no executable hooks or bundled MCP server):

| Skill | Workflow |
|---|---|
| [`rivus-research`](skills/rivus-research/SKILL.md) | Hypothesis, sandboxed `FormulaEngine`, `DataContext` clock-cut, next-bar IC & turnover |
| [`rivus-backtest`](skills/rivus-backtest/SKILL.md) | `rivus_sdk` strategies on `TradingEngine` with realistic costs and `EngineResult` checks |
| [`rivus-prove`](skills/rivus-prove/SKILL.md) | `record_forward`, `rivus-judge stamp`, `verify`, and raw `openssl` checks |
| [`rivus-audit`](skills/rivus-audit/SKILL.md) | Adversarial look-ahead, cost sensitivity, sparse-tape expiry, AST, and log-integrity audit |
| [`rivus-paper`](skills/rivus-paper/SKILL.md) | Forward paper simulation on public bars before ever touching broker credentials |

- **Claude Code:** `.claude-plugin/plugin.json` and `.claude-plugin/marketplace.json` point directly to the root `skills/` folder. From a checkout or once the repository is accessible to your Claude Code install, register the marketplace with `/plugin marketplace add rivusglobal/agent-trading` (or add the local checkout path) and install `agent-trading`.
- **ChatGPT & Codex:** root `plugin.json` (with `.codex-plugin/plugin.json` fallback) declares `"skills": "./skills/"` for portable Agent Plugins loading from a checkout or archive.
- **Cursor, Antigravity, and Gemini CLI:** point your agent workspace at the checkout's `skills/` directory and [`AGENTS.md`](AGENTS.md); every skill uses standard `agentskills.io` YAML frontmatter.
- **Python package note:** `pip install agent-trading` (and `uvx --python 3.13 --from agent-trading ...`) installs the Python library (`rivus`, `rivus_sdk`) and `rivus-judge` CLI once published to PyPI; plugin manifests and `skills/` live in the Git repository rather than inside the Python wheel.

## Documentation

- [`AGENTS.md`](AGENTS.md) — Concise coding-agent reference for research, strategies, `TradingEngine` contracts, and decision logs
- [`CODEMAP.md`](CODEMAP.md) — Package layout across `rivus.core`, `rivus.adapters`, and `rivus_sdk`
- [`CONNECTORS.md`](CONNECTORS.md) — Honest status of every exchange, broker, market-data, and fundamental adapter
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Local test/lint setup and DCO sign-off (`git commit -s`)
- [`LICENSE`](LICENSE) — PolyForm Noncommercial License 1.0.0

## More Examples

- [`examples/01_causal_decision_replay.py`](examples/01_causal_decision_replay.py) — Strict `AS_OF` decision replay, causal invariance, and `HoldPolicy` expiry
- [`examples/02_formula_engine_parity.py`](examples/02_formula_engine_parity.py) — Direct `FormulaEngine` vs `FieldFormulaAlphaFamily` parity and AST rejections
- [`examples/03_strategy_and_book_plugin.py`](examples/03_strategy_and_book_plugin.py) — Typed `CrossSectionalStrategy` + inverted `BookBuilder` plugin boundary
- [`examples/05_from_ai_hedge_fund.py`](examples/05_from_ai_hedge_fund.py) & [`examples/06_from_tradingagents.py`](examples/06_from_tradingagents.py) — Convert external agent ledgers into retrospective decision logs
- [`examples/08_ask_a_model.py`](examples/08_ask_a_model.py) — Query any OpenAI-compatible model endpoint and record forward decisions
- [`examples/09_backtest_us_equity.py`](examples/09_backtest_us_equity.py) — Backtest a deterministic 20-day SMA rule on real US equity daily bars (`us_equity:SPY`, NYSE `XNYS` calendar)

## Status & License

First version, for Python 3.13+ on macOS and Linux. This package has no built-in daemon, live runner, or server — read [`CONNECTORS.md`](CONNECTORS.md) before relying on any run.

Rivus also offers an optional hosted product ([rivus.global](https://rivus.global/playground/?instrument=AAPL)) and [Rivus MCP plugin](https://github.com/rivusglobal/rivus-mcp-plugin). Nothing in this repository requires them.

Source-available under [PolyForm Noncommercial 1.0.0](LICENSE) — free for personal and non-commercial research use, no commercial use. Nothing in this repository is investment advice or a claim that any strategy makes money.
