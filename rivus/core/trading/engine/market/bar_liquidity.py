"""The one predicate deciding whether a bar can fill an order at all.

Zero traded volume means no counterparty, whatever produced the bar (densified second,
gap placeholder, empty exchange bucket), so the gate keys on volume, not provenance. It
applies to entries and exits alike: a phantom entry fabricates every downstream figure.
"""

from __future__ import annotations

from decimal import Decimal

from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.trading.engine.fill.allowance import compute_fill_allowance


def bar_has_tradeable_liquidity(bar: Bar) -> bool:
    """Whether trading occurred in ``bar``'s bucket.

    Derived from :func:`compute_fill_allowance` so the boolean gate and the size cap cannot
    drift. Raises ``ValueError`` on negative volume (impossible, not "no liquidity").
    """
    allowance = compute_fill_allowance(bar, Decimal("1"), Decimal("1"))
    return allowance.fillable_quantity > Decimal("0")
