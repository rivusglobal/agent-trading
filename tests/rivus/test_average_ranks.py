"""``average_ranks`` equals ``scipy.stats.rankdata``: tie-averaged 1-based ranks."""

from __future__ import annotations

import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose
from scipy.stats import rankdata, spearmanr

from rivus.core.research.analysis.rank import average_ranks, spearman_correlation


@given(st.lists(st.integers(min_value=-5, max_value=5), min_size=0, max_size=60))
def test_ranks_match_scipy_on_tied_and_untied_values(values: list[int]) -> None:
    array = np.asarray(values, dtype=float)
    assert_allclose(average_ranks(array), rankdata(array))


def test_tied_values_share_their_average_rank() -> None:
    assert_allclose(average_ranks(np.array([10.0, 20.0, 20.0, 5.0])), [2.0, 3.5, 3.5, 1.0])


@given(
    st.lists(
        st.tuples(st.integers(min_value=-4, max_value=4), st.integers(min_value=-4, max_value=4)),
        min_size=3,
        max_size=40,
    )
)
def test_spearman_matches_scipy_and_is_nan_for_a_constant_input(
    pairs: list[tuple[int, int]],
) -> None:
    x = np.asarray([a for a, _ in pairs], dtype=float)
    y = np.asarray([b for _, b in pairs], dtype=float)
    expected = float(spearmanr(x, y).statistic)
    actual = spearman_correlation(x, y)
    if np.isnan(expected):
        assert np.isnan(actual)
    else:
        assert_allclose(actual, expected, atol=1e-12)
