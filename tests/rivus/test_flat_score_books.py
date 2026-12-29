"""A constructed book keeps running when ranked scores tie at the median or are all equal."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from rivus.core.contracts.portfolio import Portfolio
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.ops import rank_s
from rivus.core.strategies.pipeline.books.optimized_book import score_z
from rivus.core.strategies.pipeline.constraint_resolver import HOLD_LIMIT, ConstraintError
from rivus.core.strategies.pipeline.construction import ConstructedBookStrategy

_IDS = [f"okx_perp:{i:02d}" for i in range(20)]
_T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
_LOOKBACK = 40
_CLOSES = 100.0 * np.exp(
    np.cumsum(np.random.default_rng(5).normal(0, 0.02, (20, _LOOKBACK + 1)), axis=1)
)
_SIGNAL = np.linspace(-1.0, 1.0, 20)
_FLAT = np.full(20, 0.5)
_OPTIMIZED = {
    "weighting": "optimized",
    "net_exposure": Decimal("0"),
    "risk_aversion": Decimal("1"),
    "expected_ic": Decimal("0.05"),
    "covariance_lookback_bars": _LOOKBACK,
    "trade_cost_bps": Decimal("0"),
}
_SCORE = {"weighting": "score_proportional"}
_LONG_ONLY = {**_SCORE, "mode": "long_only_score", "n_short": 0}
_BETA_NEUTRAL = {**_SCORE, "neutrality": "beta", "beta_lookback_bars": _LOOKBACK}


class _Book:
    """Feeds one row of scores per bar to a strategy that starts flat."""

    def __init__(self, **options: object) -> None:
        self._row: dict[str, dict[str, float]] = {}
        shape = {"bar_frequency": "1d", "n_long": 3, "n_short": 3, "gross_exposure": Decimal("1")}
        self.strategy = ConstructedBookStrategy(self, "score", **{**shape, **options})
        self._bar = 0
        self.closes = _CLOSES

    def compute(self, ctx: object) -> dict[str, dict[str, float]]:
        return self._row

    def weights(self, scores: np.ndarray, ids: list[str] = _IDS) -> dict[str, float]:
        self._bar += 1
        now = _T0 + timedelta(days=self._bar)
        self._row = {i: {"score": float(s)} for i, s in zip(ids, scores, strict=True)}
        ctx = SimpleNamespace(
            timestamp=now,
            bar_grid=SimpleNamespace(market_calendar=MarketCalendar.CONTINUOUS),
            get_field=lambda i, _field, n: self.closes[_IDS.index(i), -n:].tolist(),
        )
        portfolio = Portfolio(timestamp=now, cash=Decimal("100000"))
        intents = self.strategy.target_intents(cast(DataContext, ctx), portfolio)
        return {i.instrument_id: float(i.target_weight) for i in intents}


def _momentum_sign_ranks() -> list[np.ndarray]:
    steps = np.random.default_rng(3).normal(0.0, 0.01, (20, 305))
    path = np.cumsum(steps, axis=1)
    return [rank_s(np.sign(path[:, t] - path[:, t - 5])) for t in range(5, 305)]


def test_a_two_valued_rank_keeps_both_sides_at_full_size_on_every_bar() -> None:
    book = _Book(**_SCORE)

    for scores in _momentum_sign_ranks():
        weights = book.weights(scores)
        assert sum(w for w in weights.values() if w > 0) == pytest.approx(0.5)
        assert sum(w for w in weights.values() if w < 0) == pytest.approx(-0.5)


@pytest.mark.parametrize("weighting", ["score_proportional", "inverse_vol"])
def test_a_two_valued_rank_keeps_a_long_only_book_full_on_every_bar(weighting: str) -> None:
    book = _Book(**{**_LONG_ONLY, "weighting": weighting})

    for scores in _momentum_sign_ranks():
        weights = book.weights(scores)
        assert sum(weights.values()) == pytest.approx(1.0)
        assert min(weights.values()) > 0


def test_a_side_on_the_median_is_shared_equally() -> None:
    scores = np.array([1.0] * 12 + [0.5, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, -1.0])

    weights = _Book(**_SCORE).weights(scores)

    assert [weights[i] for i in _IDS[:3]] == pytest.approx([1 / 6] * 3)
    assert [weights[i] for i in _IDS[17:]] == pytest.approx([-0.125, -0.125, -0.25])


def test_one_leg_on_the_median_gets_nothing_beside_a_leg_away_from_it() -> None:
    scores = np.array([3.0] + [1.0] * 16 + [0.0, 0.0, 0.0])

    long_short = _Book(**_SCORE).weights(scores)
    long_only = _Book(**_LONG_ONLY).weights(scores)

    assert {i: w for i, w in long_short.items() if w > 0} == pytest.approx({_IDS[0]: 0.5})
    assert long_only == pytest.approx({_IDS[0]: 1.0})


def test_a_long_only_leg_below_the_median_stays_out_of_a_shared_side() -> None:
    scores = np.array([1.0] * 12 + [0.0] * 8)

    weights = _Book(**{**_LONG_ONLY, "n_long": 15}).weights(scores)

    assert weights == pytest.approx({i: 1 / 12 for i in _IDS[:12]})


@pytest.mark.parametrize(
    "options", [_OPTIMIZED, _SCORE, _LONG_ONLY, {**_LONG_ONLY, "weighting": "inverse_vol"}]
)
@pytest.mark.parametrize("flat", [_FLAT, np.full(20, 97123.45)])
def test_flat_bars_hold_the_last_book_and_the_next_signal_trades(
    options: dict[str, object], flat: np.ndarray
) -> None:
    book = _Book(**options)
    first = book.weights(_SIGNAL)

    held = [book.weights(flat) for _ in range(HOLD_LIMIT + 2)]
    after = book.weights(-_SIGNAL)

    assert first and held == [first] * len(held)
    assert after == _Book(**options).weights(-_SIGNAL) != first


def test_a_flat_bar_neither_counts_as_a_failure_nor_forgives_one() -> None:
    book = _Book(**_OPTIMIZED)
    book.weights(_SIGNAL)

    for _ in range(HOLD_LIMIT):
        book.weights(_SIGNAL[:1], _IDS[:1])
        book.weights(_FLAT)

    with pytest.raises(ConstraintError, match="consecutive infeasible bars"):
        book.weights(_SIGNAL[:1], _IDS[:1])


def test_ties_that_leave_a_beta_neutral_side_too_thin_never_end_the_strategy() -> None:
    book = _Book(**_BETA_NEUTRAL, max_weight=Decimal("0.2"))
    first = book.weights(_SIGNAL)
    thin = np.array([3.0] + [1.0] * 16 + [0.0, 0.0, 0.0])

    assert first and [book.weights(thin) for _ in range(HOLD_LIMIT + 2)] == [first] * 5


@pytest.mark.parametrize("options", [_OPTIMIZED, _SCORE, _LONG_ONLY])
def test_very_small_scores_give_the_same_book_as_large_ones(options: dict[str, object]) -> None:
    small = _Book(**options).weights(_SIGNAL * 1e-14)

    assert small == pytest.approx(_Book(**options).weights(_SIGNAL), rel=1e-6)
    assert len(small) >= 3


_BESIDE_AN_OUTLIER = {0: 0.1863, 1: 0.1667, 2: 0.1471, 17: -0.1406, 18: -0.1594, 19: -0.2}


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (_LONG_ONLY, {0: 0.3725, 1: 0.3333, 2: 0.2941}),
        ({**_SCORE, "max_weight": Decimal("0.2")}, _BESIDE_AN_OUTLIER),
        ({**_BETA_NEUTRAL, "max_weight": Decimal("0.2")}, _BESIDE_AN_OUTLIER),
    ],
)
def test_one_huge_score_does_not_make_the_other_scores_equal(
    options: dict[str, object], expected: dict[int, float]
) -> None:
    scores = np.append(_SIGNAL[:0:-1], -1e13)

    weights = _Book(**options).weights(scores)

    assert weights == pytest.approx({_IDS[n]: w for n, w in expected.items()}, abs=1e-4)


def test_a_rounding_difference_at_the_median_is_a_tie() -> None:
    # 14 names score 0.57 on paper; the first one is one rounding step higher
    scores = np.array([0.5701754385964912] + [0.5701754385964911] * 13 + [0.2] * 3 + [0.1] * 3)

    long_only = _Book(**_LONG_ONLY).weights(scores)
    long_short = _Book(**_SCORE).weights(scores)

    assert long_only == pytest.approx({i: 1 / 3 for i in _IDS[:3]})
    assert {i: w for i, w in long_short.items() if w > 0} == pytest.approx(
        {i: 1 / 6 for i in _IDS[:3]}
    )


def test_a_long_only_leg_one_rounding_step_below_the_median_shares_the_side() -> None:
    scores = np.array([0.5701754385964912] * 11 + [0.5701754385964911] + [0.1] * 8)

    weights = _Book(**{**_LONG_ONLY, "n_long": 12}).weights(scores)

    assert weights == pytest.approx({i: 1 / 12 for i in _IDS[:12]})


def test_score_z_takes_decimals_and_no_scores() -> None:
    decimals = cast(dict[str, float], {"a": Decimal("1"), "b": Decimal("3")})

    assert score_z(decimals) == {"a": -1.0, "b": 1.0}
    assert score_z({}) == {}


def test_an_infinite_score_is_not_mistaken_for_equal_scores() -> None:
    assert score_z({"a": np.inf, "b": 1.0}) is not None


@pytest.mark.parametrize("weighting", ["score_proportional", "inverse_vol"])
def test_one_scored_name_never_takes_the_whole_long_only_book(weighting: str) -> None:
    book = _Book(**{**_LONG_ONLY, "weighting": weighting})
    first = book.weights(_SIGNAL)
    one_name = np.append(np.full(19, np.nan), 1.0)

    assert len(first) == 3
    assert [book.weights(one_name) for _ in range(HOLD_LIMIT)] == [first] * HOLD_LIMIT
    with pytest.raises(ConstraintError, match="consecutive infeasible bars"):
        book.weights(one_name)


def test_an_equal_weight_book_stays_empty_on_a_flat_bar() -> None:
    book = _Book(weighting="equal")
    book.weights(_SIGNAL)

    weights = book.weights(_FLAT)

    assert weights == {}


@pytest.mark.parametrize("scores", [[2.0, 1.0, 0.5, 0.2, 0.0], [2.0, 1.0, 1.0, 1.0, 0.0]])
def test_a_beta_neutral_book_that_can_never_be_built_ends_the_strategy(
    scores: list[float],
) -> None:
    book = _Book(**_BETA_NEUTRAL, max_weight=Decimal("0.15"), n_long=2)

    for _ in range(HOLD_LIMIT):
        assert book.weights(np.array(scores), _IDS[:5]) == {}
    with pytest.raises(ConstraintError, match="consecutive infeasible bars"):
        book.weights(np.array(scores), _IDS[:5])


def test_a_beta_neutral_book_that_only_equal_weights_would_fit_ends_the_strategy() -> None:
    # The two heavy longs have beta 2 and the light one 0: too much beta by score, not by count.
    betas = np.array([2.0, 2.0, 0.0] + [1.0] * 17)
    market = np.random.default_rng(1).normal(0, 0.02, _LOOKBACK + 1)
    noise = np.random.default_rng(2).normal(0, 1e-4, (20, _LOOKBACK + 1))
    closes = 100.0 * np.exp(np.cumsum(np.outer(betas, market) + noise, axis=1))
    scores = np.array([9.0, 8.0, 0.1, *np.linspace(0.05, -0.05, 14), -0.5, -0.6, -0.7])
    by_score = _Book(**_BETA_NEUTRAL, max_weight=Decimal("0.2"))
    by_count = _Book(**{**_BETA_NEUTRAL, "weighting": "equal"}, max_weight=Decimal("0.2"))
    by_score.closes = by_count.closes = closes

    assert len(by_count.weights(scores)) == 6
    assert [by_score.weights(scores) for _ in range(HOLD_LIMIT)] == [{}] * HOLD_LIMIT
    with pytest.raises(ConstraintError, match="consecutive infeasible bars"):
        by_score.weights(scores)


def test_the_first_flat_bar_of_a_row_warns_once(caplog: pytest.LogCaptureFixture) -> None:
    book = _Book(**_SCORE)

    for scores in (_SIGNAL, _FLAT, _FLAT, _SIGNAL, _FLAT, _FLAT):
        book.weights(scores)

    warned = [r for r in caplog.records if r.getMessage() == "book_held_without_signal"]
    assert len(warned) == 2
