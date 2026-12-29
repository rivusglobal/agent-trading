---
name: rivus-research
description: Develop and evaluate point-in-time quantitative alpha formulas with Rivus FormulaEngine and FieldFormulaAlphaFamily, computing next-bar IC and signal turnover while rejecting unsafe or look-ahead expressions.
---

# Rivus Alpha Research

Follow this workflow to turn a trading hypothesis into a causally evaluated, sandboxed alpha formula.

## 1. State the hypothesis and data source

- Write down the economic mechanism, target universe, bar frequency, and lookback window before writing a formula.
- Use real market bars (for example `BinanceClient(rest_base_url="https://api.binance.us")` or your own split-adjusted CSV) before interpreting any IC number. Synthetic bars in [examples/04_research_loop.py](../../examples/04_research_loop.py) validate mechanics only and say nothing about a market.

## 2. Express and sandbox-validate the formula

Formulas operate on `(instruments, bars)` arrays, oldest bar first (`$open`, `$high`, `$low`, `$close`, `$volume`, or declared catalog fields via `field("name")`). Operators live in `GLOBAL_OPS` (`rivus/core/research/features/ops.py`), and a formula must reduce to one value per instrument.

```python
import numpy as np

from rivus.core.research.features.formula.engine import (
    FormulaEngine,
    canonicalize_formula,
    formula_hash,
)

expr = "cross_sectional_rank(time_series_slope($close, 8))"
canonical = canonicalize_formula(expr)
digest = formula_hash(canonical)

# Quick shape & sandbox check on an (n_instruments, n_bars) array:
engine = FormulaEngine()
close = np.array(
    [
        [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0],
        [100.0, 99.5, 99.0, 98.5, 98.0, 97.5, 97.0, 96.5],
        [50.0, 50.2, 50.1, 50.4, 50.3, 50.6, 50.5, 50.8],
    ]
)
scores = engine.evaluate(canonical, {"close": close})
assert scores.shape == (3,) and np.isfinite(scores).all()
```

Hostile or malformed expressions (dunder access like `__import__`, disallowed numpy I/O like `np.load`, in-place `out=` aliasing, unclosed syntax, unknown fields) are rejected before execution.

## 3. Evaluate point-in-time via `DataContext`

Wrap the formula in `FieldFormulaAlphaFamily(expr, lookback=LOOKBACK)` and evaluate through `DataContext` backed by `FieldStore` so every read is cut strictly at `ctx.timestamp` (see [examples/02_formula_engine_parity.py](../../examples/02_formula_engine_parity.py) and [examples/04_research_loop.py](../../examples/04_research_loop.py)).

Run the reference offline loop to verify your environment:

```bash
python examples/04_research_loop.py
```

## 4. Measure next-bar IC, turnover, and causal invariance

For each step `t >= LOOKBACK`:

1. Score at `asof = bar_close(t - 1)` using only closed bars `0..t-1`.
2. Grade against next-bar forward return `close[:, t] / close[:, t - 1] - 1.0` via cross-sectional correlation (IC).
3. Compute step-to-step weight turnover (`0.5 * sum(abs(w_t - w_{t-1}))`) on demeaned, L1-normalized weights so high-churn noise does not look attractive before costs.
4. Run a clock-cut check: truncate all bars from the midpoint onward and assert `np.testing.assert_array_equal` on scores at the midpoint.

## 5. Reject weak or invalid candidates

Reject a formula if:

- `FormulaEngine` or `FieldFormulaAlphaFamily` raises an AST, syntax, or `UnknownFieldError` error.
- Scores contain `NaN`/`Inf` or are constant across instruments (zero cross-sectional variance).
- The clock-cut invariance check fails.
- Mean next-bar IC collapses or turnover overwhelms realistic fees and slippage (see [rivus-backtest](../rivus-backtest/SKILL.md) and [rivus-audit](../rivus-audit/SKILL.md)).
