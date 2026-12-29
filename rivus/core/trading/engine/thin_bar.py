"""The thin flat bar predicate: a bar whose price was carried, not discovered."""

from __future__ import annotations

from decimal import Decimal

from rivus.core.market_data.bars.bar_builder import Bar


def is_thin_flat_bar(bar: Bar, min_volume: Decimal) -> bool:
    """True iff ``bar`` has open == high == low == close and volume below ``min_volume`` shares.

    A flat bar that traded little leaves the price where it was carried, so a fill against it
    would trade at a level nothing was discovered at. ``min_volume`` of 0 switches the rule off.
    A bar with NaN prices is not flat (NaN != NaN); a NaN volume is not a known-thin volume, so
    the bar is not thin (an ordering comparison with NaN would raise InvalidOperation).
    """
    flat = bar.open == bar.high == bar.low == bar.close
    volume = bar.volume
    return flat and volume == volume and volume < min_volume
