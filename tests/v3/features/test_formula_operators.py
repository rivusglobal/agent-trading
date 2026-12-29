"""Formula operators: missing stays missing, cross-sections are per bar, panels are as-of."""

from __future__ import annotations

import tracemalloc
import warnings
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from functools import partial

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from rivus.core.market_data.bars.bar_builder import Bar, Frequency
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
from rivus.core.research.features import ops
from rivus.core.research.features.alpha.replay_panel import AlphaReplayPanel
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.research.features.field.formula_alpha_family import FieldFormulaAlphaFamily
from rivus.core.research.features.formula.alpha_family import FormulaAlphaFamily
from rivus.core.research.features.formula.engine import FormulaEngine
from rivus.core.research.features.operators import safediv
from rivus.core.research.features.ops import GLOBAL_OPS

_R = (
    "cross_sectional_demean(safe_log(safe_divide("
    "field('close'), lag(field('close'), 24, rolling=True))))"
)
_GATED = "time_series_mean(select_where(multiply(R,R) > {0}, multiply(-1.0,R), 0.0), 24)"
# stored sources of v-d67dd2eb50fb8e77, v-7c91682319e8c24c and v-e4c46cbec815406e
_STORED = (
    _GATED.format("0.0004").replace("R", _R),
    _GATED.format("0.0016").replace("R", _R),
    "time_series_mean(multiply(-1.0,R), 24)".replace("R", _R),
)
_CROSS_SECTIONAL = sorted(name for name in GLOBAL_OPS if name.startswith("cross_sectional_"))


def _prices(n_inst: int, n_bars: int) -> np.ndarray:
    steps = np.random.default_rng(7).normal(0.0, 0.006, (n_inst, n_bars))
    return 100.0 * np.exp(np.cumsum(steps, axis=1))


def test_event_gates_change_the_score_under_a_rolling_lag() -> None:
    engine = FormulaEngine()
    data = {"close": _prices(15, 60)}
    low_gate, high_gate, control = (engine.evaluate(f, data) for f in _STORED)

    assert np.isfinite([low_gate, high_gate, control]).all()
    assert not np.allclose(low_gate, high_gate)
    assert not np.allclose(low_gate, control)
    assert not np.allclose(high_gate, control)


def test_safe_divide_fills_only_a_zero_denominator() -> None:
    num = np.array([6.0, 6.0, 6.0, np.nan])
    denom = np.array([2.0, 0.0, np.nan, 0.0])

    np.testing.assert_array_equal(
        GLOBAL_OPS["safe_divide"](num, denom, fill=-1.0), [3.0, -1.0, np.nan, np.nan]
    )
    np.testing.assert_array_equal(
        GLOBAL_OPS["safe_log"](np.array([np.nan, 0.0])), [np.nan, np.log(1e-10)]
    )


_CELLS = st.one_of(
    st.floats(-1e3, 1e3, allow_nan=False),
    st.sampled_from([np.nan, np.inf, 0.0, 1.0]),
)


@pytest.mark.parametrize("name", _CROSS_SECTIONAL)
@given(panel=arrays(np.float64, st.tuples(st.integers(1, 20), st.integers(1, 5)), elements=_CELLS))
def test_cross_sectional_operator_on_a_panel_is_the_per_bar_result(name, panel) -> None:
    op = GLOBAL_OPS[name]
    per_bar = np.stack([op(panel[:, t]) for t in range(panel.shape[1])], axis=1)

    np.testing.assert_allclose(op(panel), per_bar, rtol=1e-12, atol=1e-12)


_LOOKBACK = 60
_START = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _bars(closes: np.ndarray) -> dict[str, list[Bar]]:
    return {
        f"I{i}": [
            Bar(f"I{i}", _START + timedelta(hours=t), Frequency.H_1, c, c, c, c, 1.0)
            for t, c in enumerate(row.tolist())
        ]
        for i, row in enumerate(closes)
    }


def _field_scores(tmp_path, closes: np.ndarray, clock: datetime) -> dict:
    bars = _bars(closes)
    ids = tuple(bars)
    store = FieldStore(
        {d.name: d for d in builtin_bar_field_definitions()},
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(
            live_bars={i: {"1h": b} for i, b in bars.items()}, carry_route=CarryRoute.EVAL
        ),
    )
    ctx = DataContext(
        clock,
        ResolvedUniverse(ids, ids, {i: InstrumentMeta(i) for i in ids}),
        store,
        bar_grid=BarGrid(Frequency.H_1, MarketCalendar.CONTINUOUS),
    )
    return FieldFormulaAlphaFamily(_STORED[0], _LOOKBACK).compute(ctx)


def test_field_formula_panel_never_includes_later_bars(tmp_path) -> None:
    closes = _prices(6, 90)
    clock = _START + timedelta(hours=70)  # bar 69 is the last one closed at the clock
    changed_later = closes.copy()
    changed_later[:, 70:] *= np.arange(1, 7)[:, None]
    changed_last = closes.copy()
    changed_last[:, 69] *= np.arange(1, 7)

    scores = _field_scores(tmp_path, closes, clock)

    assert len(scores) == 6
    assert _field_scores(tmp_path, changed_later, clock) == scores
    assert _field_scores(tmp_path, changed_last, clock) != scores


def test_batch_formula_panel_never_includes_later_bars() -> None:
    closes = _prices(6, 90)
    changed_later = closes.copy()
    changed_later[:, 70:] *= np.arange(1, 7)[:, None]
    stamp = _START + timedelta(hours=69)
    family = FormulaAlphaFamily(_STORED[0], _LOOKBACK, "1h")

    def scores(values: np.ndarray) -> dict:
        panel = AlphaReplayPanel.build(_bars(values), frozenset(), [stamp], _LOOKBACK, None)
        return family.compute_batch(panel, [0])[stamp]

    assert len(scores(closes)) == 6
    assert scores(changed_later) == scores(closes)


_Z = np.sqrt(1.5)  # z-score of the ends of three evenly spaced values
_nan = np.nan


def test_zscore_known_values_per_bar() -> None:
    # columns: gappy with inf | flat | flat with a gap | small spread on a huge level | empty
    panel = np.array(
        [
            [1.0, 5.0, 5.0, 1e13, np.nan],
            [2.0, 5.0, 5.0, 1e13 + 2, np.inf],
            [3.0, 5.0, np.nan, 1e13 + 4, np.nan],
            [np.nan, 5.0, np.nan, np.nan, np.nan],
            [np.inf, 5.0, np.nan, np.nan, np.nan],
        ]
    )
    expected = np.array(
        [
            [-_Z, 0.0, 0.0, -_Z, _nan],
            [0.0, 0.0, 0.0, 0.0, _nan],
            [_Z, 0.0, _nan, _Z, _nan],
            [_nan, 0.0, _nan, _nan, _nan],
            [_nan, 0.0, _nan, _nan, _nan],
        ]
    )

    np.testing.assert_allclose(GLOBAL_OPS["cross_sectional_zscore"](panel), expected, atol=1e-12)


def test_winsorize_known_values_clip_both_tails_and_treat_inf_as_missing() -> None:
    column = np.array([1.0, 2.0, 3.0, 4.0, 100.0, np.inf])

    np.testing.assert_allclose(
        GLOBAL_OPS["cross_sectional_winsorize"](column, 0.25), [2.0, 2.0, 3.0, 4.0, 4.0, np.nan]
    )


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "cross_sectional_demean",
            [[-1.0, 1.0], [0.0, -1.0], [1.0, 0.0], [-10.0, 0.0], [10.0, _nan]],
        ),
        (
            "cross_sectional_zscore",
            [[-_Z, _Z], [0.0, -_Z], [_Z, 0.0], [-1.0, 0.0], [1.0, _nan]],
        ),
        (
            "cross_sectional_rank",
            [[0.0, 1.0], [0.5, 0.0], [1.0, 0.5], [0.0, 0.5], [1.0, _nan]],
        ),
    ],
)
def test_grouped_operator_works_within_each_group_and_bar(name, expected) -> None:
    panel = np.array([[1.0, 3.0], [2.0, 1.0], [3.0, 2.0], [10.0, 7.0], [30.0, np.nan]])
    group = np.array([0, 0, 0, 1, 1])

    np.testing.assert_allclose(GLOBAL_OPS[name](panel, group=group), expected, atol=1e-12)


@pytest.mark.parametrize("name", ["cross_sectional_demean", "cross_sectional_zscore"])
def test_a_panel_column_is_the_one_bar_result_bit_for_bit(name) -> None:
    panel = _prices(101, 7)
    op = GLOBAL_OPS[name]

    np.testing.assert_array_equal(op(panel), np.stack([op(panel[:, t]) for t in range(7)], axis=1))


def test_array_safediv_fills_only_a_zero_denominator() -> None:
    num = np.array([6.0, 6.0, 6.0, np.nan])
    denom = np.array([2.0, 0.0, np.nan, 0.0])

    np.testing.assert_array_equal(safediv(num, denom, fill=-1.0), [3.0, -1.0, np.nan, np.nan])


def test_time_series_product_known_values_and_edges() -> None:
    op = GLOBAL_OPS["time_series_product"]
    panel = np.array(
        [
            [2.0, 3.0, 4.0, 5.0],
            [2.0, np.nan, 3.0, 0.0],
            [np.nan, np.nan, np.inf, -np.inf],
            [-2.0, 3.0, -1.0, 2.0],
        ]
    )
    expected_w3 = np.array(
        [
            [np.nan, np.nan, 24.0, 60.0],
            [np.nan, np.nan, 6.0, 0.0],
            [np.nan, np.nan, np.nan, np.nan],
            [np.nan, np.nan, 6.0, -6.0],
        ]
    )
    np.testing.assert_allclose(op(panel, 3, rolling=True), expected_w3, atol=1e-12)
    np.testing.assert_allclose(op(panel, 3), expected_w3[:, -1], atol=1e-12)
    np.testing.assert_allclose(
        op(panel, 1, rolling=True),
        np.where(np.isfinite(panel), panel, np.nan),
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="window must be >= 1"):
        op(panel, 0)

    engine = FormulaEngine()
    np.testing.assert_allclose(
        engine.evaluate("tsprod($x, 3)", {"x": panel}),
        engine.evaluate("time_series_product(field('x'), 3)", {"x": panel}),
        atol=1e-12,
    )


@given(
    panel=arrays(
        np.float64,
        st.tuples(st.integers(1, 8), st.integers(1, 10)),
        elements=st.one_of(
            st.floats(-10.0, 10.0, allow_nan=False, allow_infinity=False),
            st.sampled_from([np.nan, np.inf, -np.inf, 0.0]),
        ),
    ),
    window=st.integers(1, 5),
)
def test_time_series_product_matches_reference_per_window(panel: np.ndarray, window: int) -> None:
    op = GLOBAL_OPS["time_series_product"]
    n_inst, n_time = panel.shape
    clean = np.where(np.isfinite(panel), panel, np.nan)
    expected = np.full((n_inst, n_time), np.nan, dtype=np.float64)
    for t in range(window - 1, n_time):
        slice_ = clean[:, t - window + 1 : t + 1]
        for i in range(n_inst):
            finite = slice_[i][~np.isnan(slice_[i])]
            if finite.size > 0:
                expected[i, t] = float(np.prod(finite))

    rolling_out = op(panel, window, rolling=True)
    np.testing.assert_allclose(rolling_out, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(op(panel, window), expected[:, -1], rtol=1e-12, atol=1e-12)


def test_time_series_argmin_known_values_and_edges() -> None:
    op = GLOBAL_OPS["time_series_argmin"]
    panel = np.array(
        [
            [5.0, 2.0, 4.0, 1.0],
            [3.0, 1.0, 1.0, 2.0],
            [1.0, np.nan, 2.0, 3.0],
            [4.0, 3.0, -np.inf, 2.0],
        ]
    )
    expected_w3 = np.array(
        [
            [np.nan, np.nan, 2.0, 3.0],
            [np.nan, np.nan, 2.0, 1.0],
            [np.nan, np.nan, np.nan, np.nan],
            [np.nan, np.nan, np.nan, np.nan],
        ]
    )
    np.testing.assert_array_equal(op(panel, 3, rolling=True), expected_w3)
    np.testing.assert_array_equal(op(panel, 3), expected_w3[:, -1])
    np.testing.assert_array_equal(
        op(panel, 1, rolling=True),
        np.where(np.isfinite(panel), 1.0, np.nan),
    )
    with pytest.raises(ValueError, match="window must be >= 1"):
        op(panel, 0)

    engine = FormulaEngine()
    np.testing.assert_array_equal(
        engine.evaluate("tsargmin($x, 3)", {"x": panel}),
        engine.evaluate("time_series_argmin(field('x'), 3)", {"x": panel}),
    )


@given(
    panel=arrays(
        np.float64,
        st.tuples(st.integers(1, 8), st.integers(1, 10)),
        elements=st.one_of(
            st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False),
            st.sampled_from([np.nan, np.inf, -np.inf, 0.0, 1.0]),
        ),
    ),
    window=st.integers(1, 5),
)
def test_time_series_argmin_matches_reference_per_window(panel: np.ndarray, window: int) -> None:
    op = GLOBAL_OPS["time_series_argmin"]
    n_inst, n_time = panel.shape
    clean = np.where(np.isfinite(panel), panel, np.nan)
    expected = np.full((n_inst, n_time), np.nan, dtype=np.float64)
    for t in range(window - 1, n_time):
        slice_ = clean[:, t - window + 1 : t + 1]
        for i in range(n_inst):
            row = slice_[i]
            if not np.isnan(row).any():
                expected[i, t] = float(int(np.argmin(row)) + 1)

    rolling_out = op(panel, window, rolling=True)
    np.testing.assert_array_equal(rolling_out, expected)
    np.testing.assert_array_equal(op(panel, window), expected[:, -1])


def test_signed_power_known_values_and_zero_neg_guard() -> None:
    op = GLOBAL_OPS["signed_power"]
    x = np.array([-4.0, -0.0, 0.0, 0.0, 4.0, np.nan, np.inf, -2.0])
    a = np.array([2.0, -1.0, -2.0, 0.0, 0.5, 2.0, 2.0, -1.0])
    expected = np.array([-16.0, np.nan, np.nan, 0.0, 2.0, np.nan, np.nan, -0.5])

    out = op(x, a)
    assert not np.isinf(out).any()
    np.testing.assert_allclose(out, expected, atol=1e-12)
    np.testing.assert_allclose(op(np.array([-3.0, 0.0, 3.0]), 2.0), [-9.0, 0.0, 9.0], atol=1e-12)

    engine = FormulaEngine()
    data = {"x": x, "a": a}
    np.testing.assert_allclose(
        engine.evaluate("signedpower($x, $a)", data),
        engine.evaluate("signed_power(field('x'), field('a'))", data),
        atol=1e-12,
    )


@given(
    x=arrays(
        np.float64,
        st.tuples(st.integers(1, 6), st.integers(1, 5)),
        elements=st.one_of(
            st.floats(-10.0, 10.0, allow_nan=False, allow_infinity=False),
            st.sampled_from([0.0, -0.0, np.nan, np.inf, -np.inf]),
        ),
    ),
    a=arrays(
        np.float64,
        st.tuples(st.integers(1, 6), st.integers(1, 5)),
        elements=st.one_of(
            st.floats(-3.0, 3.0, allow_nan=False, allow_infinity=False),
            st.sampled_from([0.0, -1.0, 2.0, np.nan, np.inf]),
        ),
    ),
)
def test_signed_power_preserves_sign_and_never_emits_inf_for_zero_base(
    x: np.ndarray, a: np.ndarray
) -> None:
    rows = min(x.shape[0], a.shape[0])
    cols = min(x.shape[1], a.shape[1])
    xs, as_ = x[:rows, :cols], a[:rows, :cols]
    out = GLOBAL_OPS["signed_power"](xs, as_)

    zero_neg = (xs == 0.0) & np.isfinite(as_) & (as_ < 0.0)
    assert np.isnan(out[zero_neg]).all()
    assert not np.isinf(out[xs == 0.0]).any()
    both_finite = np.isfinite(xs) & np.isfinite(as_) & ~zero_neg
    with np.errstate(over="ignore"):
        expected = np.sign(xs[both_finite]) * np.power(np.abs(xs[both_finite]), as_[both_finite])
    np.testing.assert_allclose(out[both_finite], expected, rtol=1e-12, atol=1e-12)


def _zscore_every_bar_alone(panel: np.ndarray, groups: np.ndarray, clip: float) -> np.ndarray:
    """Slow reference: each bar and each label by itself, on plain numbers."""
    out = np.full(panel.shape, np.nan)
    for t in range(panel.shape[1]):
        for label in {g for g in groups[:, t] if not np.isnan(g)}:
            members = [
                i
                for i in range(panel.shape[0])
                if groups[i, t] == label and np.isfinite(panel[i, t])
            ]
            values = [panel[i, t] for i in members]
            if not values:
                continue
            mean = sum(values) / len(values)
            std = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
            for i in members:
                out[i, t] = 0.0 if std < 1e-9 else np.clip((panel[i, t] - mean) / std, -clip, clip)
    return out


def test_zscore_in_groups_over_a_window_reads_every_bar_alone() -> None:
    # sector 1 trends up, sector 2 is flat in time: pooling the window mixes level and trend
    base = np.array([10.0, 12.0, 15.0, 20.0, 50.0, 55.0, 65.0, 80.0])
    close = base[:, None] * np.array([1.0, 1.5, 2.0, 3.0, 4.0])
    close[4:] = base[4:, None]
    sector = np.repeat([1.0, 2.0], 4)[:, None] * np.ones(5)

    out = FormulaEngine().evaluate(
        "time_series_mean(cross_sectional_zscore(field('close'), field('sic_sector')), 5)",
        {"close": close, "sic_sector": sector},
    )

    # within a sector every bar is a multiple of the base row, so each bar has its z-scores
    expected = np.concatenate([(s - s.mean()) / s.std() for s in (base[:4], base[4:])])
    np.testing.assert_allclose(out, expected, rtol=1e-12)


@pytest.mark.parametrize("clip", [3.0, 1.0])
@given(data=st.data(), shape=st.tuples(st.integers(1, 9), st.integers(1, 6)))
def test_zscore_with_changing_groups_matches_every_bar_alone(
    clip: float, data: st.DataObject, shape: tuple[int, int]
) -> None:
    cells = st.one_of(st.integers(-50, 50).map(float), st.sampled_from([np.nan, np.inf]))
    panel = data.draw(arrays(np.float64, shape, elements=cells))
    groups = data.draw(
        arrays(np.float64, shape, elements=st.sampled_from([10.0, 20.0, 30.0, np.nan]))
    )
    op = GLOBAL_OPS["cross_sectional_zscore"]

    out = op(panel, groups, clip)

    np.testing.assert_allclose(out, _zscore_every_bar_alone(panel, groups, clip), atol=1e-9)
    # not one bit away from the same bar scored as a cross-section of its own
    per_bar = [op(panel[:, t], groups[:, t], clip) for t in range(shape[1])]
    np.testing.assert_array_equal(out, np.stack(per_bar, axis=1))
    # 1D fixed labels match 2D broadcasted labels bit-for-bit
    fixed_2d = np.broadcast_to(groups[:, :1], shape)
    np.testing.assert_array_equal(op(panel, groups[:, 0], clip), op(panel, fixed_2d, clip))


def test_zscore_with_changing_groups_handles_edges_dtypes_and_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    op = GLOBAL_OPS["cross_sectional_zscore"]
    # Columns: large offset | Amihud tiny scale | flat + singleton + all-NaN + NaN label
    panel = np.array(
        [
            [1e13, 1e-12, 5.0],
            [1e13 + 2.0, 2e-12, 5.0],
            [1e13 + 4.0, 3e-12, 7.0],
            [10.0, np.nan, np.nan],
            [20.0, np.inf, np.inf],
            [30.0, 4.0, 9.0],
        ],
        dtype=np.float64,
    )
    groups = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 2.0],
            [1.0, np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    expected = np.array(
        [
            [-_Z, -_Z, 0.0],
            [0.0, 0.0, 0.0],
            [_Z, _Z, 0.0],
            [-_Z, _nan, _nan],
            [0.0, _nan, _nan],
            [_Z, _nan, _nan],
        ],
        dtype=np.float64,
    )
    out = op(panel, groups)
    np.testing.assert_allclose(out, expected, atol=1e-12)

    # Non-float 2D labels (int and string)
    str_groups = np.array(
        [
            ["A", "B", "A"],
            ["A", "B", "A"],
            ["A", "B", "C"],
            ["B", "C", "C"],
            ["B", "C", "D"],
            ["B", "D", "D"],
        ]
    )
    per_bar_str = np.stack([op(panel[:, t], str_groups[:, t]) for t in range(3)], axis=1)
    np.testing.assert_array_equal(op(panel, str_groups), per_bar_str)

    int_groups = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 2], [1, 2, 2], [1, 2, 3], [1, 3, 3]])
    per_bar_int = np.stack([op(panel[:, t], int_groups[:, t]) for t in range(3)], axis=1)
    np.testing.assert_array_equal(op(panel, int_groups), per_bar_int)

    # Empty shapes preserve shape and float64 dtype
    for shape in ((0,), (0, 4), (4, 0)):
        empty_x = np.empty(shape, dtype=np.float64)
        empty_g = np.empty(shape, dtype=np.float64)
        empty_out = op(empty_x, empty_g)
        assert empty_out.shape == shape and empty_out.dtype == np.float64

    # Multi-block execution matches single-block bit-for-bit
    rng = np.random.default_rng(19)
    wide_x = rng.normal(size=(12, 9))
    wide_g = rng.integers(0, 4, size=(12, 9)).astype(np.float64)
    wide_g[0, 3] = np.nan
    single_block = op(wide_x, wide_g)
    single_block_1d = op(wide_x, wide_g[:, 0])
    monkeypatch.setattr(ops, "_WINDOW_BLOCK_BYTES_BUDGET", 1)
    np.testing.assert_array_equal(op(wide_x, wide_g), single_block)
    np.testing.assert_array_equal(op(wide_x, wide_g[:, 0]), single_block_1d)


def test_zscore_grouped_preserves_numerical_dtype_and_missing_label_parity() -> None:
    op = GLOBAL_OPS["cross_sectional_zscore"]

    # Constant large-offset groups match ungrouped zscore_s bit-for-bit (no reduceat drift)
    for n, val in ((8, 1e6 + 0.1), (32, 5e5 + 0.3), (64, 1e6 + 0.1)):
        x_const = np.full((n, 2), val, dtype=np.float64)
        ungrouped = op(x_const, None)
        np.testing.assert_array_equal(op(x_const, np.zeros(n)), ungrouped)
        np.testing.assert_array_equal(op(x_const, np.zeros((n, 2))), ungrouped)
        if n in (8, 32):
            np.testing.assert_array_equal(op(x_const, np.zeros(n)), 0.0)

    # int64 > 2**53 and +/-1e308 match ungrouped zscore_s bit-for-bit without overflow warnings
    x_big_int = np.array([2**53 + 2, 2**53 + 4, 2**53 + 6], dtype=np.int64)
    np.testing.assert_array_equal(op(x_big_int, np.zeros(3)), op(x_big_int, None))

    x_extreme = np.array([1e308, 1e308, -1e308, np.nan], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out_extreme = op(x_extreme, np.zeros(4))
    assert np.isnan(out_extreme).all()

    # float32 and float16 preserve native-dtype precision matching ungrouped zscore_s
    rng = np.random.default_rng(31)
    for dt in (np.float32, np.float16):
        x_low = rng.normal(size=(16, 4)).astype(dt)
        x_low[0, 1] = np.nan
        ungrouped = op(x_low, None)
        out_1d = op(x_low, np.zeros(16))
        out_2d = op(x_low, np.zeros((16, 4)))
        assert out_1d.dtype == np.float64 and out_2d.dtype == np.float64
        np.testing.assert_array_equal(out_1d, ungrouped)
        np.testing.assert_array_equal(out_2d, ungrouped)

    # Object labels with np.nan / None do not split equal labels across missing entries
    x4 = np.array([1.0, 2.0, 3.0, 4.0])
    expected_x4 = np.array([-1.0, np.nan, 1.0, 0.0])
    for obj_g in (
        np.array([1.0, np.nan, 1.0, 2.0], dtype=object),
        np.array([1, np.nan, 1, 2], dtype=object),
        np.array(["A", None, "A", "B"], dtype=object),
    ):
        np.testing.assert_array_equal(op(x4, obj_g), expected_x4)
        x4_2d = np.column_stack([x4, x4[::-1]])
        expected_2d = np.column_stack([expected_x4, np.array([1.0, np.nan, -1.0, 0.0])])
        np.testing.assert_array_equal(op(x4_2d, obj_g), expected_2d)
        np.testing.assert_array_equal(op(x4_2d, np.column_stack([obj_g, obj_g])), expected_2d)

    # datetime64/timedelta64 NaT and complex NaN labels produce NaN rather than singleton 0.0
    x_nat = np.array([1.0, 3.0, 2.0, 8.0])
    for missing_g in (
        np.array([1, "NaT", 1, 2], dtype="timedelta64[D]"),
        np.array(["2020-01-01", "NaT", "2020-01-01", "2020-01-02"], dtype="datetime64[D]"),
        np.array([1 + 0j, np.nan + 0j, 1 + 0j, 2 + 0j], dtype=np.complex128),
        np.array([1 + 0j, complex(1.0, np.nan), 1 + 0j, 2 + 0j], dtype=np.complex64),
    ):
        np.testing.assert_array_equal(op(x_nat, missing_g), expected_x4)
        x_nat_2d = np.column_stack([x_nat, x_nat * 2.0])
        g_2d = np.column_stack([missing_g, missing_g])
        expected_nat_2d = np.column_stack([expected_x4, expected_x4])
        np.testing.assert_array_equal(op(x_nat_2d, missing_g), expected_nat_2d)
        np.testing.assert_array_equal(op(x_nat_2d, g_2d), expected_nat_2d)


@pytest.mark.parametrize(
    ("formula", "reason"),
    [
        (
            "cross_sectional_zscore(time_series_mean(field('close'), 5), field('sic_sector'))",
            "one group label per value or per instrument",
        ),
        (
            "indneutralize(time_series_mean(field('close'), 5), field('sic_sector'))",
            "one group label per value or per instrument",
        ),
        (
            "cross_sectional_winsorize(lag(field('close'), 0), lag(field('sic_sector'), 0))",
            "winsorize takes one number",
        ),
    ],
)
def test_a_group_that_cannot_be_right_is_refused(formula: str, reason: str) -> None:
    rng = np.random.default_rng(3)
    data = {name: rng.uniform(1.0, 2.0, (6, 5)) for name in ("close", "sic_sector")}
    with pytest.raises(ValueError, match=reason):
        FormulaEngine().evaluate(formula, data)


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        ("cross_sectional_zscore(lag(field('close'), 0), 3.0) + lag(field('x'), 0)", [5.0, 6.0]),
        ("cross_sectional_scale(lag(field('close'), 0), lag(field('x'), 0))", [1.25, 4.5]),
    ],
)
def test_a_formula_a_running_bot_may_use_keeps_its_number(
    formula: str, expected: list[float]
) -> None:
    data = {"close": np.array([[9.0, 1.0], [9.0, 3.0]]), "x": np.array([[1.0, 5.0], [2.0, 6.0]])}

    np.testing.assert_array_equal(FormulaEngine().evaluate(formula, data), expected)


def test_cross_sectional_demean_supports_2d_groups_skips_nan_labels_and_indneutralize_alias() -> (
    None
):
    op = GLOBAL_OPS["cross_sectional_demean"]
    panel = np.array(
        [
            [1.0, 10.0, 5.0],
            [3.0, 20.0, 7.0],
            [10.0, 30.0, np.nan],
            [30.0, 40.0, 11.0],
            [99.0, 50.0, 13.0],
        ]
    )
    groups = np.array(
        [
            [10.0, 10.0, 20.0],
            [10.0, 20.0, 20.0],
            [20.0, 10.0, 20.0],
            [20.0, 20.0, np.nan],
            [np.nan, np.inf, 30.0],
        ]
    )
    expected = np.array(
        [
            [-1.0, -10.0, -1.0],
            [1.0, -10.0, 1.0],
            [-10.0, 10.0, np.nan],
            [10.0, 10.0, np.nan],
            [np.nan, np.nan, 0.0],
        ]
    )
    out = op(panel, group=groups)
    np.testing.assert_allclose(out, expected, atol=1e-12)
    per_bar = np.stack([op(panel[:, t], group=groups[:, t]) for t in range(3)], axis=1)
    np.testing.assert_array_equal(out, per_bar)

    with pytest.raises(ValueError, match="group shape"):
        op(panel, group=np.array([1, 2]))
    with pytest.raises(ValueError, match="group shape"):
        op(panel[:, 0], group=groups)

    engine = FormulaEngine()
    np.testing.assert_allclose(
        engine.evaluate("indneutralize($x, $g)", {"x": panel[:, 0], "g": groups[:, 0]}),
        engine.evaluate("sub_s($x, $g)", {"x": panel[:, 0], "g": groups[:, 0]}),
        atol=1e-12,
    )


@given(
    panel=arrays(
        np.float64,
        st.tuples(st.integers(1, 10), st.integers(1, 5)),
        elements=_CELLS,
    ),
    groups=arrays(
        np.float64,
        st.tuples(st.integers(1, 10), st.integers(1, 5)),
        elements=st.sampled_from([10.0, 20.0, 30.0, np.nan, np.inf]),
    ),
)
def test_cross_sectional_demean_2d_group_matches_per_bar_and_skips_missing_labels(
    panel: np.ndarray, groups: np.ndarray
) -> None:
    op = GLOBAL_OPS["cross_sectional_demean"]
    rows = min(panel.shape[0], groups.shape[0])
    cols = min(panel.shape[1], groups.shape[1])
    x = panel[:rows, :cols]
    g = groups[:rows, :cols]

    out = op(x, group=g)
    per_bar = np.stack([op(x[:, t], group=g[:, t]) for t in range(cols)], axis=1)
    np.testing.assert_array_equal(out, per_bar)
    assert np.isnan(out[~np.isfinite(g)]).all()
    for t in range(cols):
        for label in (10.0, 20.0, 30.0):
            mask = g[:, t] == label
            finite = mask & np.isfinite(x[:, t])
            if finite.any():
                expected = x[finite, t] - np.mean(x[finite, t])
                np.testing.assert_allclose(out[finite, t], expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("name", "operator", "budgets"),
    [
        ("time_series_correlation", partial(ops.tscorr, rolling=True), 3),
        ("time_series_residual", partial(ops.tsresid, rolling=True), 3),
        ("time_series_kurtosis", partial(ops.tskurt, rolling=True), 2),
    ],
)
def test_a_constant_series_costs_little_memory_and_the_same_scores(
    monkeypatch, name: str, operator: Callable[..., np.ndarray], budgets: int
) -> None:
    """A constant window has no spread, so every window goes to the exact kernel."""
    other = np.random.default_rng(1).uniform(1.0, 9.0, (4, 1500))
    constant = np.full((4, 1500), 3.0)
    constant[1, 700:] = other[1, 700:]
    inputs = {
        "time_series_correlation": (other, constant),
        "time_series_covariance": (other, constant),
        "time_series_residual": (other, constant),
        "time_series_quantile": (constant, 0.5),
    }.get(name, (constant,))
    expected = operator(*inputs, 100)

    budget = 2**20
    monkeypatch.setattr(ops, "_WINDOW_BLOCK_BYTES_BUDGET", budget)
    tracemalloc.start()
    try:
        result = operator(*inputs, 100)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < budgets * budget
    # Its sum depends on the block size in the last bit (see ``_last_window``).
    rounding = 1e-15 if name == "linear_decay_mean" else 0.0
    np.testing.assert_allclose(result, expected, rtol=rounding, atol=0.0)
