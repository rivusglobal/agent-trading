"""A turn from one side to the other sizes the new side with what closing the old one frees.

The price series and end values are those of the local package decision judge, without costs,
so both engines are held to the same numbers.
"""

from __future__ import annotations

import pytest

from tests.v3.engine import test_size_after_same_bar_fill as harness

A = harness.A
PRICES = [(100, 100), (100, 104), (110, 110), (110, 108), (120, 121)]
THREE_TURNS = [(100, 100), (100, 104), (110, 110), (99, 99), (120, 121)]


@pytest.mark.parametrize(
    ("targets", "prices", "equity", "position", "margin"),
    [
        ((1.0, -1.0), PRICES, 9900, -100, False),
        # With margin=False (1x gross leverage at fill), the overnight jump from 104 to 110 caps
        # the -1.0x bar-close target (-98.07692308) to -10500/110 = -95.45454545 shares.
        ((0.5, -1.0), PRICES, 9450.0, -95.45454545, False),
        ((0.5, -1.0), PRICES, 9421.1538, -98.07692308, True),
        ((-1.0, 1.0), PRICES, 9900, 81.81818181, False),
        ((1.0, -1.0, 1.0), THREE_TURNS, 14300, 100, False),
    ],
)
def test_one_target_turns_the_whole_position(
    targets: tuple[float, ...],
    prices: list[tuple[int, int]],
    equity: float,
    position: float,
    margin: bool,
) -> None:
    engine = harness._simulate(
        {step: [harness.Want(A, target)] for step, target in enumerate(targets)},
        {A: prices},
        paper=False,
        margin=margin,
        sizing_mark=harness.OrderSizingMark.BAR_CLOSE,
    )

    held = engine.portfolio.get_position(A)
    assert held is not None
    assert float(held.quantity) == pytest.approx(position)
    assert float(engine.portfolio.total_equity) == pytest.approx(equity)
