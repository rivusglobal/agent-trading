"""A non-finite score never takes a seat in the long/short book."""

from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import cast

import pytest

from rivus.core.contracts.portfolio import Portfolio, Position
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.strategies.pipeline.construction import ConstructedBookStrategy
from rivus.core.strategies.pipeline.cross_sectional_strategy import CrossSectionalStrategy
from rivus.core.strategies.pipeline.family_protocol import AlphaFamilyLike
from rivus.core.strategies.pipeline.forecaster import IdentityForecaster
from rivus.core.strategies.pipeline.portfolio_constructor import TopNConstructor

_NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _book(scores: dict[str, float]) -> dict[str, Decimal]:
    family = SimpleNamespace(compute=lambda ctx: {i: {"s": v} for i, v in scores.items()})
    strategy = CrossSectionalStrategy(
        family, "s", IdentityForecaster(), TopNConstructor(2, 2, Decimal("1"))
    )
    intents = strategy.target_intents(
        cast(DataContext, SimpleNamespace(timestamp=_NOW)),
        Portfolio(timestamp=_NOW, cash=Decimal("1000")),
    )
    return {i.instrument_id: i.target_weight for i in intents}


@pytest.mark.parametrize("missing", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_score_is_neither_bought_nor_sold(missing: float) -> None:
    book = _book({"I0": 1.003, "I1": 1.016, "I2": missing, "I3": 1.042, "I4": 1.061, "I5": 1.080})

    assert book == {
        "I5": Decimal("0.25"),
        "I4": Decimal("0.25"),
        "I1": Decimal("-0.25"),
        "I0": Decimal("-0.25"),
    }


def test_a_bar_with_no_finite_score_trades_nothing() -> None:
    assert _book({"I0": float("nan"), "I1": float("nan"), "I2": float("nan")}) == {}


def _constructed(family: AlphaFamilyLike, n_long: int, n_short: int) -> ConstructedBookStrategy:
    return ConstructedBookStrategy(
        family,
        "s",
        bar_frequency="1d",
        n_long=n_long,
        n_short=n_short,
        gross_exposure=Decimal("1"),
    )


def _top_n(family: AlphaFamilyLike, n_long: int, n_short: int) -> CrossSectionalStrategy:
    return CrossSectionalStrategy(
        family, "s", IdentityForecaster(), TopNConstructor(n_long, n_short, Decimal("1"))
    )


def _book_on_equal_scores(build, names: int, n_long: int, n_short: int) -> dict[str, Decimal]:
    """Targets of a book holding I0, with ``names`` equal scores."""
    family = SimpleNamespace(compute=lambda ctx: {f"I{n}": {"s": 0.5} for n in range(names)})
    held = Position("I0", Decimal("1"), Decimal("100"), Decimal("100"), Decimal("0"))
    intents = build(family, n_long, n_short).target_intents(
        cast(
            DataContext,
            SimpleNamespace(timestamp=_NOW, bar_grid=SimpleNamespace(market_calendar=None)),
        ),
        Portfolio(timestamp=_NOW, cash=Decimal("900"), positions={"I0": held}),
    )
    return {i.instrument_id: i.target_weight for i in intents}


@pytest.mark.parametrize("build", [_constructed, _top_n])
@pytest.mark.parametrize(("names", "n_long", "n_short"), [(5, 2, 2), (5, 4, 0), (5, 0, 4)])
def test_equal_scores_fill_no_place_when_the_name_decides_who_gets_one(
    build, names: int, n_long: int, n_short: int
) -> None:
    assert _book_on_equal_scores(build, names, n_long, n_short) == {"I0": 0}


@pytest.mark.parametrize("build", [_constructed, _top_n])
def test_equal_scores_fill_no_place_when_the_name_decides_the_side(build) -> None:
    assert _book_on_equal_scores(build, 4, 2, 2) == {"I0": 0}


@pytest.mark.parametrize("build", [_constructed, _top_n])
@pytest.mark.parametrize(("n_long", "n_short", "weight"), [(4, 0, "0.25"), (0, 4, "-0.25")])
def test_equal_scores_keep_every_instrument_when_one_side_has_a_place_for_each(
    build, n_long: int, n_short: int, weight: str
) -> None:
    book = _book_on_equal_scores(build, 4, n_long, n_short)

    assert book == {f"I{n}": Decimal(weight) for n in range(4)}
