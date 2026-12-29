#!/usr/bin/env python3
"""Demo 04: the research loop. An agent proposes formulas; deterministic code judges.

propose -> reject unsafe or invalid -> evaluate point-in-time -> record -> replay.

Offline, no API key. The bars are SYNTHETIC and only show the mechanics: the
scores below say nothing about any market. To use a real model, replace
``propose()``; everything after it is unchanged.

An excerpt of its output:

    ACCEPTED  cross_sectional_rank(time_series_slope($close, 8))
              mean next-bar IC +0.099 | store clock cut: PASS
              replay sha256 d869715c4f60911e (equals what was recorded)
    REJECTED  lag($close, 0) + __import__('os').system('echo pwned')
              Formula '...' names the disallowed dunder '__import__'
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import cast

import numpy as np

from rivus.adapters.local.storage.decision_log_store import read_decision_log_jsonl
from rivus.core.contracts.decision_log import HoldPolicy
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.bars.provider import BarProvider
from rivus.core.market_data.catalog.field_store import builtin_bar_field_definitions
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.instrument_meta import InstrumentMeta
from rivus.core.market_data.fields.types import CarryRoute, ResolvedUniverse
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.research.features.field.formula_alpha_family import FieldFormulaAlphaFamily
from rivus.core.strategies.pipeline.decision_log_scores import DecisionLogScoreSource
from rivus_sdk.local import AgentDecision, AppendOnlyDecisionLog, compose_local, hash_prompt

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
INSTRUMENTS = ("demo:ALPHA", "demo:BETA", "demo:GAMMA", "demo:DELTA", "demo:EPSILON")
N_BARS = 60
LOOKBACK = 12
HOUR = timedelta(hours=1)


def say(line: str) -> None:
    sys.stdout.write(line + "\n")


# Formulas the judge must refuse, each with the reason it must give. Each reads a
# field, so only the named check can be what rejects it.
HOSTILE = {
    "lag($close, 0) + __import__('os').system('echo pwned')": "disallowed dunder",
    "time_series_mean($close, ": "was never closed",
    "lag($close, 0) + np.load('/etc/passwd')": "disallowed numpy function",
    "lag($sentiment, 0)": "Unknown field",
}


def propose() -> list[str]:
    """The agent's turn. Plug your model in here: return formula strings."""
    return [
        "cross_sectional_rank(time_series_slope($close, 8))",
        "-cross_sectional_zscore(time_series_zscore($close, 12))",
        *HOSTILE,
    ]


def synthetic_bars() -> dict[str, list[Bar]]:
    rng = np.random.default_rng(7)
    bars: dict[str, list[Bar]] = {}
    for instrument in INSTRUMENTS:
        closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, N_BARS)))
        # Open, range and volume all vary, so no input is constant and cheap to overfit.
        opens = np.concatenate([closes[:1], closes[:-1]]) * np.exp(rng.normal(0.0, 0.002, N_BARS))
        highs = np.maximum(opens, closes) * (1 + np.abs(rng.normal(0.0, 0.004, N_BARS)))
        lows = np.minimum(opens, closes) * (1 - np.abs(rng.normal(0.0, 0.004, N_BARS)))
        volumes = rng.lognormal(7.0, 0.5, N_BARS)
        bars[instrument] = [
            Bar(
                instrument_id=instrument,
                timestamp=T0 + t * HOUR,
                frequency=Frequency.H_1,
                open=Decimal(f"{opens[t]:.4f}"),
                high=Decimal(f"{highs[t]:.4f}"),
                low=Decimal(f"{lows[t]:.4f}"),
                close=Decimal(f"{c:.4f}"),
                volume=Decimal(f"{volumes[t]:.0f}"),
                is_sealed=True,
            )
            for t, c in enumerate(closes)
        ]
    return bars


class Bars:
    """Hands the store EVERY bar, future ones included: the store must cut at the clock."""

    def __init__(self, bars: dict[str, list[Bar]]) -> None:
        self.bars = bars

    def get_bars(self, instrument_id: str, lookback: int, frequency: str) -> list[Bar]:
        del lookback, frequency
        return list(self.bars[instrument_id])


def context(bars: dict[str, list[Bar]], root: Path, asof: datetime) -> DataContext:
    store = FieldStore(
        {d.name: d for d in builtin_bar_field_definitions()},
        location=FieldStoreLocation(root=root),
        policy=FieldSeriesPolicy(
            bar_provider=cast(BarProvider, Bars(bars)), carry_route=CarryRoute.ENGINE
        ),
    )
    return DataContext(
        timestamp=asof,
        universe=ResolvedUniverse(
            full_instruments=INSTRUMENTS,
            active_instruments=INSTRUMENTS,
            metas={i: InstrumentMeta(instrument_id=i) for i in INSTRUMENTS},
        ),
        _store=store,
        bar_grid=BarGrid(bar_frequency=Frequency.H_1, market_calendar=MarketCalendar.CONTINUOUS),
    )


def scores(formula: str, ctx: DataContext) -> np.ndarray:
    family = FieldFormulaAlphaFamily(formula, lookback=LOOKBACK)
    panel = family.compute(ctx)
    return np.array([panel[i][family.feature_name] for i in INSTRUMENTS], dtype=np.float64)


def weights(values: np.ndarray) -> list[Decimal]:
    centred = values - values.mean()
    scale = np.abs(centred).sum()
    return [Decimal(f"{v / scale if scale else 0.0:.6f}") for v in centred]


def research(
    formula: str, bars: dict[str, list[Bar]], work: Path, log_path: Path
) -> tuple[float, list[dict[str, float]]]:
    """Decide at each clock tick, record it, and only then look at the next bar to grade it."""
    log = AppendOnlyDecisionLog(path=log_path, clock=lambda: T0 + N_BARS * HOUR)
    closes = np.array([[float(b.close) for b in bars[i]] for i in INSTRUMENTS])
    ics: list[float] = []
    recorded: list[dict[str, float]] = []
    for t in range(LOOKBACK, N_BARS):
        asof = T0 + t * HOUR  # bars 0..t-1 have closed; bar t has not
        values = scores(formula, context(bars, work, asof))
        if not np.isfinite(values).all():
            raise ValueError("no finite value: is a window longer than LOOKBACK?")
        target = weights(values)
        recorded.append({i: float(w) for i, w in zip(INSTRUMENTS, target, strict=True)})
        for instrument, weight in zip(INSTRUMENTS, target, strict=True):
            # Recorded after the fact, so the log honestly says "unverified".
            log.append_retrospective(
                AgentDecision(
                    instrument_id=instrument,
                    model_id="scripted-proposer",
                    prompt_hash=hash_prompt(formula),
                    run_id="research-loop",
                    target_weight=weight,
                ),
                decision_instant=asof,
            )
        forward = closes[:, t] / closes[:, t - 1] - 1.0
        ics.append(float(np.corrcoef(values, forward)[0, 1]))
    mean_ic = float(np.mean(ics))
    if not np.isfinite(mean_ic):
        raise ValueError("formula score is not a number: it ranks every instrument the same")
    return mean_ic, recorded


def replay(log_path: Path, bars: dict[str, list[Bar]], work: Path) -> list[dict[str, float]]:
    """Re-read the log: the weights a strategy sees at each tick. No formula, no model."""
    source = DecisionLogScoreSource(
        log=read_decision_log_jsonl(log_path), hold_policy=HoldPolicy.HOLD_UNTIL_NEXT_DECISION
    )
    seen = []
    for t in range(LOOKBACK, N_BARS):
        values = source.scores_at(context(bars, work, T0 + t * HOUR)).values
        seen.append({instrument: float(row[0]) for instrument, row in values.items()})
    return seen


def main() -> None:
    compose_local()
    bars = synthetic_bars()
    say("=== Demo 04: research loop (synthetic bars; mechanics only) ===")
    with tempfile.TemporaryDirectory(prefix="agent_trading_demo04_") as tmp:
        work = Path(tmp)
        for n, formula in enumerate(propose()):
            log_path = work / f"decisions_{n}.jsonl"
            try:
                mean_ic, recorded = research(formula, bars, work, log_path)
            except (
                ArithmeticError,
                LookupError,
                NameError,
                SyntaxError,
                TypeError,
                ValueError,
            ) as exc:  # a bad proposal is rejected, never fatal to the loop
                assert HOSTILE.get(formula, "") in str(exc), str(exc)
                say(f"REJECTED  {formula}\n          {exc}")
            else:
                assert formula not in HOSTILE, f"accepted a hostile formula: {formula}"
                replayed = replay(log_path, bars, work)
                assert recorded and replayed == recorded, "replay differs from what was recorded"
                digest = hashlib.sha256(json.dumps(replayed, sort_keys=True).encode()).hexdigest()
                # Look-ahead check: destroy every bar from the halfway clock on.
                half = N_BARS // 2
                cut = {i: series[:half] for i, series in bars.items()}
                np.testing.assert_array_equal(
                    scores(formula, context(bars, work, T0 + half * HOUR)),
                    scores(formula, context(cut, work, T0 + half * HOUR)),
                )
                say(f"ACCEPTED  {formula}")
                say(f"          mean next-bar IC {mean_ic:+.3f} | store clock cut: PASS")
                say(f"          replay sha256 {digest[:16]} (equals what was recorded)")


if __name__ == "__main__":
    main()
