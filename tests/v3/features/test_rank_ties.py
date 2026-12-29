"""Instruments with equal values rank equally, whatever their place in the list."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import rankdata

from rivus.core.research.features import ops as ops_mod
from rivus.core.research.features.alpha.brain_sim import SimMode, build_target_weights
from rivus.core.research.features.formula.engine import FormulaEngine
from rivus.core.research.features.operators import rank_pct
from rivus.core.research.features.ops import GLOBAL_OPS

_RANK_OPS = ("cross_sectional_rank", "cross_sectional_rank_panel")
_few_values = st.sampled_from([-1.0, -0.0, 0.0, 0.5, 2.0, np.nan, np.inf, -np.inf])


@st.composite
def _tied_values_and_order(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    values = draw(st.lists(_few_values, min_size=1, max_size=25))
    order = draw(st.permutations(range(len(values))))
    return np.array(values), np.array(order)


def _reference(values: np.ndarray) -> np.ndarray:
    out = np.full(values.shape, np.nan)
    valid = np.isfinite(values)
    n = int(valid.sum())
    out[valid] = (rankdata(values[valid]) - 1) / (n - 1) if n > 1 else 0.5
    return out


@pytest.mark.parametrize("name", _RANK_OPS)
@given(case=_tied_values_and_order())
def test_rank_is_the_tie_average_and_follows_a_shuffled_list(
    name: str, case: tuple[np.ndarray, np.ndarray]
) -> None:
    values, order = case
    ranks = GLOBAL_OPS[name](values)

    assert_allclose(ranks, _reference(values), atol=1e-15)
    assert_array_equal(GLOBAL_OPS[name](values[order]), ranks[order])


@given(seed=st.integers(0, 2**32 - 1), n=st.integers(2, 60))
def test_untied_ranks_keep_every_bit(seed: int, n: int) -> None:
    rng = np.random.default_rng(seed)
    panel = rng.normal(size=(n, 3))
    ordinal = panel.argsort(axis=0).argsort(axis=0).astype(np.float64) / (n - 1)
    op = GLOBAL_OPS["cross_sectional_rank"]

    assert_array_equal(op(panel), ordinal)
    assert_array_equal(op(panel[:, 0]), ordinal[:, 0])
    assert_array_equal(op(panel, group=np.zeros(n)), ordinal)
    assert_array_equal(rank_pct(panel[:, 0]), ordinal[:, 0])


def test_ties_are_averaged_inside_each_group() -> None:
    values = np.array([1.0, 1.0, 5.0, 7.0, 7.0, np.nan])
    group = np.array([0, 0, 0, 1, 1, 1])

    assert_allclose(
        GLOBAL_OPS["cross_sectional_rank"](values, group=group),
        [0.25, 0.25, 1.0, 0.5, 0.5, np.nan],
    )


def test_a_grouped_rank_over_a_window_ranks_each_bar_with_its_own_groups() -> None:
    rng = np.random.default_rng(7)
    close = rng.integers(1, 5, (8, 6)).astype(float)
    sector = rng.integers(0, 2, (8, 6)).astype(float)
    formula = "time_series_mean(cross_sectional_rank(field('close'), field('sector')), 5)"
    rank = GLOBAL_OPS["cross_sectional_rank"]
    per_bar = [rank(close[:, t], group=sector[:, t]) for t in range(6)]

    scores = FormulaEngine().evaluate(formula, {"close": close, "sector": sector})

    assert_allclose(scores, np.mean(per_bar[1:], axis=0))


def _grouped_rank_reference(panel: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = np.full(panel.shape, np.nan, dtype=np.float64)
    for t in range(panel.shape[1]):
        for label in {g for g in groups[:, t] if not np.isnan(g)}:
            mask = groups[:, t] == label
            out[mask, t] = _reference(panel[mask, t])
    return out


@given(data=st.data(), shape=st.tuples(st.integers(1, 12), st.integers(1, 6)))
def test_grouped_rank_with_changing_groups_matches_reference_and_ignores_order(
    data: st.DataObject, shape: tuple[int, int]
) -> None:
    panel = data.draw(arrays(np.float64, shape, elements=_few_values))
    groups = data.draw(arrays(np.float64, shape, elements=st.sampled_from([0.0, 1.0, 2.0, np.nan])))
    order = np.array(data.draw(st.permutations(range(shape[0]))))
    op = GLOBAL_OPS["cross_sectional_rank"]

    out = op(panel, group=groups)

    assert_allclose(out, _grouped_rank_reference(panel, groups), atol=1e-12)
    per_bar = np.stack([op(panel[:, t], group=groups[:, t]) for t in range(shape[1])], axis=1)
    assert_array_equal(out, per_bar)
    assert_array_equal(op(panel[order], group=groups[order]), out[order])
    fixed_2d = np.broadcast_to(groups[:, :1], shape)
    assert_array_equal(op(panel, group=groups[:, 0]), op(panel, group=fixed_2d))


def test_grouped_rank_handles_near_ties_dtypes_empty_and_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    op = GLOBAL_OPS["cross_sectional_rank"]
    # Near-tie within 1e-12 merges; gap > 1e-12 splits; singleton -> 0.5; NaN/empty -> NaN
    panel = np.array(
        [
            [1.0, 5.0],
            [1.0 + 5e-13, np.nan],
            [1.0 + 2e-12, np.inf],
            [7.0, 3.0],
            [np.nan, 3.0],
            [9.0, 8.0],
        ],
        dtype=np.float64,
    )
    groups = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 2.0],
            [1.0, 2.0],
            [np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    expected = np.array(
        [
            [0.25, 0.5],
            [0.25, np.nan],
            [1.0, np.nan],
            [0.5, 0.5],
            [np.nan, 0.5],
            [np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    assert_allclose(op(panel, group=groups), expected, atol=1e-12)

    # String and integer 2D labels
    str_groups = np.array([["A", "B"], ["A", "B"], ["A", "C"], ["B", "C"], ["B", "D"], ["C", "D"]])
    assert_array_equal(
        op(panel, group=str_groups),
        np.stack([op(panel[:, t], group=str_groups[:, t]) for t in range(2)], axis=1),
    )
    int_groups = np.array([[0, 1], [0, 1], [0, 2], [1, 2], [1, 3], [2, 3]])
    assert_array_equal(
        op(panel, group=int_groups),
        np.stack([op(panel[:, t], group=int_groups[:, t]) for t in range(2)], axis=1),
    )

    # Empty shapes preserve shape and float64 dtype
    for shape in ((0,), (0, 4), (4, 0)):
        empty_x = np.empty(shape, dtype=np.float64)
        empty_g = np.empty(shape, dtype=np.float64)
        empty_out = op(empty_x, group=empty_g)
        assert empty_out.shape == shape and empty_out.dtype == np.float64

    # Multi-block execution matches single-block bit-for-bit
    rng = np.random.default_rng(23)
    wide_x = rng.integers(0, 5, size=(12, 9)).astype(np.float64)
    wide_g = rng.integers(0, 4, size=(12, 9)).astype(np.float64)
    wide_g[1, 4] = np.nan
    single_block = op(wide_x, group=wide_g)
    single_block_1d = op(wide_x, group=wide_g[:, 0])
    monkeypatch.setattr(ops_mod, "_WINDOW_BLOCK_BYTES_BUDGET", 1)
    assert_array_equal(op(wide_x, group=wide_g), single_block)
    assert_array_equal(op(wide_x, group=wide_g[:, 0]), single_block_1d)


def test_grouped_rank_handles_object_nat_and_complex_missing_labels() -> None:
    op = GLOBAL_OPS["cross_sectional_rank"]
    x4 = np.array([1.0, 2.0, 3.0, 4.0])
    expected = np.array([0.0, np.nan, 1.0, 0.5])
    x4_2d = np.column_stack([x4, x4[::-1]])
    expected_2d = np.column_stack([expected, np.array([1.0, np.nan, 0.0, 0.5])])

    for obj_g in (
        np.array([1.0, np.nan, 1.0, 2.0], dtype=object),
        np.array([1, np.nan, 1, 2], dtype=object),
        np.array(["A", None, "A", "B"], dtype=object),
    ):
        assert_array_equal(op(x4, group=obj_g), expected)
        assert_array_equal(op(x4_2d, group=obj_g), expected_2d)
        assert_array_equal(op(x4_2d, group=np.column_stack([obj_g, obj_g])), expected_2d)

    x_nat = np.array([1.0, 3.0, 2.0, 8.0])
    for missing_g in (
        np.array([1, "NaT", 1, 2], dtype="timedelta64[D]"),
        np.array(["2020-01-01", "NaT", "2020-01-01", "2020-01-02"], dtype="datetime64[D]"),
        np.array([1 + 0j, np.nan + 0j, 1 + 0j, 2 + 0j], dtype=np.complex128),
        np.array([1 + 0j, complex(1.0, np.nan), 1 + 0j, 2 + 0j], dtype=np.complex64),
    ):
        assert_array_equal(op(x_nat, group=missing_g), expected)
        x_nat_2d = np.column_stack([x_nat, x_nat * 2.0])
        g_2d = np.column_stack([missing_g, missing_g])
        assert_array_equal(op(x_nat_2d, group=missing_g), np.column_stack([expected, expected]))
        assert_array_equal(op(x_nat_2d, group=g_2d), np.column_stack([expected, expected]))


@pytest.mark.parametrize("number", [20, 3.0, np.float64(1.0)])
def test_a_number_as_the_group_is_one_group(number: float) -> None:
    panel = np.random.default_rng(1).normal(size=(9, 4))
    panel[2, 1] = np.nan
    rank = GLOBAL_OPS["cross_sectional_rank"]

    assert_array_equal(rank(panel, number), rank(panel))
    assert_array_equal(rank(panel[:, 1], number), rank(panel[:, 1]))
    scores = FormulaEngine().evaluate(
        "cross_sectional_rank(time_series_mean(field('close'), 4), 20)", {"close": panel}
    )
    assert np.nanmin(scores) == 0.0 and np.nanmax(scores) == 1.0


def test_a_group_of_another_shape_is_refused() -> None:
    with pytest.raises(ValueError, match="one group label per value"):
        GLOBAL_OPS["cross_sectional_rank"](np.ones(4), group=np.ones((4, 3)))


def test_rank_pct_averages_ties_and_keeps_missing_values_missing() -> None:
    assert_allclose(rank_pct(np.array([3.0, np.nan, 1.0, 3.0])), [0.75, np.nan, 0.0, 0.75])


def test_ranked_sign_of_momentum_favours_no_position_in_the_list() -> None:
    steps = np.random.default_rng(3).normal(0.0, 0.01, (20, 1500))
    close = 100.0 * np.exp(np.cumsum(steps, axis=1))
    engine = FormulaEngine()
    formula = "cross_sectional_rank(np.sign(field('close')[:, -1] - lag(field('close'), 5)))"
    ranks = np.array(
        [engine.evaluate(formula, {"close": close[:, t - 6 : t]}) for t in range(6, 1501, 5)]
    )

    assert_allclose(ranks.mean(axis=0), 0.5, atol=0.09)


@st.composite
def _tied_scores_and_columns(draw: st.DrawFn) -> tuple[pd.DataFrame, list[str]]:
    ids = [f"okx_perp:{i:02d}" for i in range(draw(st.integers(5, 12)))]
    row = st.lists(st.sampled_from([-1.0, 0.0, 1.0, np.nan]), min_size=len(ids), max_size=len(ids))
    rows = draw(st.lists(row, min_size=1, max_size=4))
    return pd.DataFrame(rows, columns=ids), list(draw(st.permutations(ids)))


@given(case=_tied_scores_and_columns())
def test_top_and_bottom_book_ignores_column_order_and_holds_each_name_once(
    case: tuple[pd.DataFrame, list[str]],
) -> None:
    scores, shuffled = case

    def book(frame: pd.DataFrame) -> pd.DataFrame:
        weights, _, _ = build_target_weights(
            frame, sim_mode=SimMode.BRAIN_LONG_SHORT, gross_exposure=1.0, n_long=2, n_short=2
        )
        return weights

    weights = book(scores)
    pd.testing.assert_frame_equal(book(scores[shuffled])[list(scores.columns)], weights)
    for (_, score), (_, weight) in zip(scores.iterrows(), weights.iterrows(), strict=True):
        if score.count() < 4 or score.nunique() == 1:
            assert (weight == 0.0).all()
        else:
            assert (weight == 0.25).sum() == (weight == -0.25).sum() == 2
            assert score[weight > 0].min() >= score[weight == 0].max() or score.count() == 4
            assert score[weight < 0].max() <= score[weight == 0].min() or score.count() == 4


def test_equal_scores_at_the_cut_are_chosen_by_instrument_id() -> None:
    scores = pd.DataFrame([[1.0, 1.0, 3.0, 1.0, 1.0]], columns=["d", "b", "e", "a", "c"])
    weights, _, _ = build_target_weights(
        scores, sim_mode=SimMode.BRAIN_LONG_SHORT, gross_exposure=1.0, n_long=2, n_short=2
    )

    assert weights.iloc[0].to_dict() == {"d": -0.25, "b": 0.0, "e": 0.25, "a": 0.25, "c": -0.25}
