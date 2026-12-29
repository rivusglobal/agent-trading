---
name: rivus-audit
description: Run an adversarial self-check on a Rivus formula, strategy, backtest, or decision log to catch look-ahead bias, fee fragility, sparse-tape order expiry, AST escapes, and log truncation or backdating.
---

# Rivus Audit (Adversarial Self-Check)

Run every check below before trusting or presenting a formula, backtest, or agent track record.

## 1. Look-ahead and causal invariance check

- **Formula / alpha clock cut:** Truncate the bar history at the midpoint timestamp `T_mid` and confirm scores computed at `T_mid` on the truncated bars equal scores on the full bar series (`np.testing.assert_array_equal`, as in [examples/04_research_loop.py](../../examples/04_research_loop.py)).
- **Decision replay invariance:** Append a strictly future decision after the evaluation horizon and confirm the replayed intent digest does not change (as in [examples/01_causal_decision_replay.py](../../examples/01_causal_decision_replay.py)).
- **DataContext discipline:** Confirm strategy code reads prices and fields through `DataContext` rather than slicing raw arrays directly, and check `result.fill_integrity_audit` when present.

## 2. Fee and slippage sensitivity

Re-run the backtest or `rivus-judge` at 1x, 2x, and 3x realistic costs (for example 10/5 bps, 20/10 bps, and 30/15 bps via `SimulatedFillSettings` or `--fee-bps` / `--slippage-bps`). Flag any strategy whose net return flips sign on modest cost increases or high turnover.

## 3. Sparse-tape timeouts and order lifecycle

- Check `result.order_lifecycle`:
  - `expired` (TTL and `valid_for` event-time expiries on MARKET/LIMIT orders)
  - `pending_at_end` (still queued at close)
  - `refused_for_cash` (cash-insufficient refusals)
  - `cancelled` (derived unfilled cancellations)
- Check `result.pending_orders_expired` (skipped limit and stop orders) and `result.constraint_adjustments` (`ORDER_REFUSED_CASH`, clamped weights).
- For sparse agents replayed via `DecisionLogScoreSource`, test `HoldPolicy.EXPIRE_AFTER_DURATION` with an explicit `max_hold_duration` so silent agents raise `StaleDecisionError` instead of silently holding stale exposures.

## 4. Decision-log integrity, backdating, and truncation

Verify both the hash chain and RFC 3161 stamps:

```python
from pathlib import Path

from rivus_sdk.local import AppendOnlyDecisionLog, verify_decision_log_chain

# Verify a saved JSONL decision log directly in Python:
# report = verify_decision_log_chain(AppendOnlyDecisionLog(Path("my_agent.jsonl")).read().entries)
```

And via CLI:

```bash
rivus-judge verify my_agent.jsonl --json
rivus-judge my_agent.jsonl --json
```

Audit the JSON fields carefully:

- From `rivus-judge verify --json`:
  - `chain_status`: must be `intact` (any edit/deletion/reorder fails with `TAMPERED_LOG`).
  - `anchor_status`, `decisions_proven_before_bar`, `decisions_scored`, `decisions_anchored_after_bar`, `decisions_unanchored`: any unstamped or post-bar decisions mean hindsight was possible.
- From `rivus-judge <log> --json`:
  - `decisions_written_afterwards`: retrospective rows are never live evidence.
  - `enough_trades`: fewer than 30 position changes of 25%+ is flagged inconclusive.
- Check timestamps and decision cadence for suspicious gaps, unstamped tail lines, or an early cutoff at a local equity peak.

## 5. Strategy and formula AST safety

Before executing agent-authored strategy code, run the static AST validator:

```python
from rivus.core.strategies.validation.ast_validator import validate_strategy_ast

err = validate_strategy_ast("from rivus_sdk.local import compose_local\n")
assert err is not None
```

Note: AST checks reduce mistakes and catch common escapes, but in-process Python execution is not a security sandbox for untrusted code.
