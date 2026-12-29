#!/usr/bin/env python3
"""Demo 02: Reference $field Formula Engine & Deterministic Golden Parity Vectors.

This offline demo requires zero API keys and zero network access. It proves:
1. Canonicalization and AST hashing of `$field` / `field("name")` expressions.
2. Exact numerical evaluation across a deterministic multi-instrument panel of
   synthetic OHLCV bars and point-in-time fundamental fields (`earnings_yield`).
3. Parity between direct 2D `FormulaEngine` evaluation and clock-bound `DataContext`
   evaluation via `FieldFormulaAlphaFamily` over `FieldStore`.
4. Fail-loud AST sandboxing against unsafe expressions (I/O escapes, imports,
   in-place `out=` array aliasing).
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

from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.bars.provider import BarProvider
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.field_store import builtin_bar_field_definitions
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.field.types import FieldCadence, FieldObservation
from rivus.core.market_data.fields.ingestion.field.writer import write_field_series
from rivus.core.market_data.fields.instrument_meta import InstrumentMeta
from rivus.core.market_data.fields.types import AlignmentPolicy, Carry, CarryRoute, ResolvedUniverse
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.research.features.field.formula_alpha_family import FieldFormulaAlphaFamily
from rivus.core.research.features.formula.engine import (
    FormulaEngine,
    canonicalize_formula,
    formula_hash,
)
from rivus_sdk.local import compose_local

T0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
INSTRUMENTS = ("demo:ALPHA", "demo:BETA", "demo:GAMMA", "demo:DELTA", "demo:EPSILON")
N_BARS = 24
LOOKBACK = 12

# Curated reference formulas spanning time-series, cross-sectional, and multi-field ops.
REFERENCE_FORMULAS: tuple[tuple[str, str], ...] = (
    ("ts_zscore_close", "time_series_zscore($close, 12)"),
    ("pv_correlation", "time_series_correlation($close, $volume, 12)"),
    (
        "composite_mom_value",
        "cross_sectional_zscore("
        "time_series_zscore($close, 12) + 0.5 * cross_sectional_rank($earnings_yield[:, -1])"
        ")",
    ),
    (
        "range_norm_slope",
        "cross_sectional_zscore("
        "safe_divide(time_series_slope($close, 8), "
        "add(time_series_mean($high - $low, 8), 1e-8))"
        ")",
    ),
)

UNSAFE_EXPRESSIONS: tuple[tuple[str, str], ...] = (
    ("numpy_io_escape", "np.load('/etc/passwd')"),
    ("import_escape", "__import__('os').system('echo pwned')"),
    ("inplace_out_alias", "np.clip($close, 0.0, 1.0, out=$close)"),
)

# Published deterministic golden parity vectors (rounded to 10 decimal places).
GOLDEN_VECTORS: dict[str, tuple[float, ...]] = {
    "ts_zscore_close": (0.6589095042, -1.0797826981, 1.5336216593, 0.6069801894, 0.3015075946),
    "pv_correlation": (-0.0298051672, -0.0623735376, -0.1955525133, 0.1012232561, 0.6050060184),
    "composite_mom_value": (0.1727185495, -1.6438080906, 1.5044001116, -0.0629627965, 0.0296522259),
    "range_norm_slope": (0.3344189327, -1.3689438869, 1.2646356848, 0.7181246039, -0.9482353346),
}
EXPECTED_PARITY_SHA256 = "103ab445d7e2d1ca2998ab51e74d34d957a3b21a831c79416da624cc5208b03f"


def say(line: str) -> None:
    sys.stdout.write(line + "\n")


def build_deterministic_panel() -> tuple[dict[str, np.ndarray], dict[str, list[Bar]]]:
    """Generate a reproducible (n_instruments, N_BARS) OHLCV + fundamental panel."""
    n_inst = len(INSTRUMENTS)
    close = np.zeros((n_inst, N_BARS), dtype=np.float64)
    high = np.zeros((n_inst, N_BARS), dtype=np.float64)
    low = np.zeros((n_inst, N_BARS), dtype=np.float64)
    volume = np.zeros((n_inst, N_BARS), dtype=np.float64)
    earnings_yield = np.zeros((n_inst, N_BARS), dtype=np.float64)
    bars_by_inst: dict[str, list[Bar]] = {}

    drifts = (0.35, -0.20, 0.12, 0.45, -0.08)
    ey_base = (0.042, 0.078, 0.055, 0.031, 0.064)

    for i, inst in enumerate(INSTRUMENTS):
        base = 100.0 + 25.0 * i
        inst_bars: list[Bar] = []
        for t in range(N_BARS):
            wave = 1.5 * np.sin((t + 1) * (0.4 + 0.1 * i))
            c = round(base + drifts[i] * t + wave, 6)
            h = round(c + 0.8 + 0.05 * (t % 4), 6)
            lo = round(c - 0.7 - 0.04 * (t % 3), 6)
            v = round(10_000.0 + 500.0 * (i + 1) + 250.0 * ((t * (i + 2)) % 7), 4)
            ey = round(ey_base[i] + (0.004 if t >= 12 else 0.0), 6)

            close[i, t] = c
            high[i, t] = h
            low[i, t] = lo
            volume[i, t] = v
            earnings_yield[i, t] = ey

            inst_bars.append(
                Bar(
                    instrument_id=inst,
                    timestamp=T0 + timedelta(hours=t),
                    frequency=Frequency.H_1,
                    open=Decimal(str(c)),
                    high=Decimal(str(h)),
                    low=Decimal(str(lo)),
                    close=Decimal(str(c)),
                    volume=Decimal(str(v)),
                    is_sealed=True,
                )
            )
        bars_by_inst[inst] = inst_bars

    panel = {
        "close": close,
        "high": high,
        "low": low,
        "volume": volume,
        "earnings_yield": earnings_yield,
    }
    return panel, bars_by_inst


class _InMemoryBarProvider:
    def __init__(self, bars_by_inst: dict[str, list[Bar]]) -> None:
        self._bars = bars_by_inst

    def get_bars(self, instrument_id: str, lookback: int, frequency: str) -> list[Bar]:
        del frequency
        series = self._bars.get(instrument_id, [])
        return series[-lookback:] if lookback > 0 else list(series)


def main() -> None:
    compose_local()
    panel, bars_by_inst = build_deterministic_panel()
    engine = FormulaEngine()

    # Build a real FieldStore + clock-bound DataContext so FieldFormulaAlphaFamily
    # evaluates the exact same formulas over sealed bars + PIT external fundamentals.
    ey_def = FieldDefinition(
        name="earnings_yield",
        cadence=FieldCadence.QUARTERLY,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=Carry(engine_max_gap_bars=None, eval_max_gap_bars=None),
        description="Point-in-time synthetic earnings yield for offline parity demo.",
    )
    definitions = {d.name: d for d in builtin_bar_field_definitions()}
    definitions[ey_def.name] = ey_def

    with tempfile.TemporaryDirectory(prefix="agent_trading_demo02_") as tmp:
        store = FieldStore(
            definitions,
            location=FieldStoreLocation(root=Path(tmp)),
            policy=FieldSeriesPolicy(
                bar_provider=cast(BarProvider, _InMemoryBarProvider(bars_by_inst)),
                carry_route=CarryRoute.ENGINE,
            ),
        )
        for i, inst in enumerate(INSTRUMENTS):
            obs = [
                FieldObservation(T0, float(panel["earnings_yield"][i, 0])),
                FieldObservation(T0 + timedelta(hours=12), float(panel["earnings_yield"][i, 12])),
            ]
            write_field_series(store, inst, "earnings_yield", obs)

        asof = T0 + timedelta(hours=N_BARS)
        universe = ResolvedUniverse(
            full_instruments=INSTRUMENTS,
            active_instruments=INSTRUMENTS,
            metas={inst: InstrumentMeta(instrument_id=inst) for inst in INSTRUMENTS},
        )
        ctx = DataContext(
            timestamp=asof,
            universe=universe,
            _store=store,
            bar_grid=BarGrid(
                bar_frequency=Frequency.H_1,
                market_calendar=MarketCalendar.CONTINUOUS,
            ),
        )

        # Evaluate every reference formula both directly via FormulaEngine and through
        # FieldFormulaAlphaFamily(DataContext), asserting exact 1e-12 parity.
        window_slice = {k: v[:, -LOOKBACK:] for k, v in panel.items()}
        records: list[dict] = []
        for label, expr in REFERENCE_FORMULAS:
            canonical = canonicalize_formula(expr)
            fhash = formula_hash(expr)
            direct_vec = engine.evaluate(expr, window_slice)
            family = FieldFormulaAlphaFamily(expr, lookback=LOOKBACK)
            ctx_panel = family.compute(ctx)
            ctx_vec = np.array(
                [ctx_panel[inst][family.feature_name] for inst in INSTRUMENTS],
                dtype=np.float64,
            )
            np.testing.assert_allclose(ctx_vec, direct_vec, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                direct_vec,
                np.array(GOLDEN_VECTORS[label], dtype=np.float64),
                rtol=1e-9,
                atol=1e-9,
            )
            records.append(
                {
                    "label": label,
                    "formula_hash": fhash,
                    "canonical": canonical,
                    "values": [round(float(x), 10) for x in direct_vec],
                }
            )

    # Verify AST sandbox rejects all unsafe expressions loudly.
    sandbox_results: list[tuple[str, str]] = []
    for label, bad_expr in UNSAFE_EXPRESSIONS:
        try:
            engine.evaluate(bad_expr, window_slice)
        except ValueError as exc:
            sandbox_results.append((label, str(exc)))
        else:
            raise AssertionError(f"Sandbox failed to reject {label!r}: {bad_expr!r}")

    canonical_json = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    parity_sha256 = hashlib.sha256(canonical_json).hexdigest()
    assert parity_sha256 == EXPECTED_PARITY_SHA256

    say("=== Demo 02: $field Formula Engine & Golden Parity Vectors ===")
    for rec in records:
        say(f"  [{rec['label']}] hash={rec['formula_hash']}")
        say(f"    canonical: {rec['canonical']}")
        say(f"    vector   : {rec['values']}")
    say("FormulaEngine <-> FieldFormulaAlphaFamily parity: PASS (rtol=1e-12, atol=1e-12)")
    say(f"parity_vectors_sha256: {parity_sha256}")
    for label, err in sandbox_results:
        say(f"sandbox_blocked[{label}]: PASS ({err})")


if __name__ == "__main__":
    main()
