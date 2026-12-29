"""Size an order against the venue minimum: the one rule backtest,
paper and live share.

Signed quantities: + long / buy, - short / sell. ``committed`` is the position
including in-flight orders; ``order_qty`` the delta the signal asks for.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Optional


class MinimumSizingAction(StrEnum):
    PASS = "pass"
    # A partial exit would leave a remainder below the minimum: exit it all.
    WIDEN_TO_FULL_EXIT = "widen_to_full_exit"
    # The order itself is below the minimum and the position is not the problem.
    REJECT_BELOW_MINIMUM = "reject_below_minimum"
    # The whole position is below the minimum: no order can exit it.
    DUST_EXIT = "dust_exit"


@dataclass(frozen=True)
class MinimumSizing:
    action: MinimumSizingAction
    quantity: Decimal  # order quantity to place (signed); the requested one unless widened


@dataclass(frozen=True)
class VenueSizingVerdict:
    """What the engine does with a sized order: queue ``quantity``, or reject with
    ``reject_reason`` (exactly one of the two is meaningful). ``cut_reason`` says why part
    of the order is not in the queued ``quantity``. ``target_quantity`` overrides the
    simulated limit target when clipping against settled shares changed ``quantity`` without
    moving the intended post-limit position."""

    quantity: Decimal
    reject_reason: Optional[str]
    cut_reason: Optional[str] = None
    target_quantity: Optional[Decimal] = None


def size_order_against_minimum(
    committed: Decimal, order_qty: Decimal, min_size: Decimal
) -> MinimumSizing:
    remainder = committed + order_qty
    reduces = (
        committed != 0 and (committed > 0) != (order_qty > 0) and abs(order_qty) <= abs(committed)
    )
    if not reduces:
        if abs(order_qty) >= min_size:
            return MinimumSizing(MinimumSizingAction.PASS, order_qty)
        return MinimumSizing(MinimumSizingAction.REJECT_BELOW_MINIMUM, order_qty)

    if remainder == 0:
        if abs(order_qty) >= min_size:
            return MinimumSizing(MinimumSizingAction.PASS, order_qty)
        return MinimumSizing(MinimumSizingAction.DUST_EXIT, order_qty)

    if abs(remainder) < min_size:
        if abs(committed) >= min_size:
            return MinimumSizing(MinimumSizingAction.WIDEN_TO_FULL_EXIT, -committed)
        return MinimumSizing(MinimumSizingAction.DUST_EXIT, -committed)

    if abs(order_qty) >= min_size:
        return MinimumSizing(MinimumSizingAction.PASS, order_qty)
    return MinimumSizing(MinimumSizingAction.REJECT_BELOW_MINIMUM, order_qty)
