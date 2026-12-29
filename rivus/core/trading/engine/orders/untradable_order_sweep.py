"""Pending-order sweep policy: which resting orders sit on an untradable instrument.

Pure planning only; ``TradingEngine._release_untradable_orders`` cancels through the
venue-confirming cancel path. Off unless ``EngineConfig.untradable_sweep`` names a family.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import ClassVar, Collection, Mapping, Sequence

from rivus.core.contracts.instrument_convention import VenueFamily
from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.market_data.errors.code import CodedError
from rivus.core.prediction_markets.venue_family import venue_family_for_instrument


@dataclass(frozen=True)
class UntradableSweepPolicy:
    """Halt bound for one venue family; both fields are required, there is no default."""

    max_orders: int
    max_fraction: Decimal

    def __post_init__(self) -> None:
        if self.max_orders < 1:
            raise ValueError(f"max_orders must be >= 1, got {self.max_orders}")
        if not Decimal("0") < self.max_fraction <= Decimal("1"):
            raise ValueError(f"max_fraction must be in (0, 1], got {self.max_fraction}")


class UntradableSweepHaltedError(CodedError):
    """A sweep would cancel more orders than its family's bound allows; nothing was cancelled."""

    code: ClassVar[str] = "UntradableSweepHalted"

    def __init__(self, family: VenueFamily, candidates: int, open_orders: int) -> None:
        super().__init__(
            f"untradable-order sweep halted: {candidates} of {open_orders} open "
            f"{family} orders are on untradable instruments"
        )
        self.family = family
        self.candidates = candidates
        self.open_orders = open_orders


def plan_untradable_sweep(
    open_orders: Sequence[PendingOrder],
    untradable: Collection[str],
    held_instruments: Collection[str],
    policies: Mapping[VenueFamily, UntradableSweepPolicy],
) -> list[PendingOrder]:
    """Orders to cancel; raises ``UntradableSweepHaltedError`` when a family is over its bound.

    A reduce-only order on a held position is never a candidate (a protective exit outlives
    universe removal). A family without a policy is never swept.
    """
    totals: dict[VenueFamily, int] = {}
    candidates: dict[VenueFamily, list[PendingOrder]] = {}
    for order in open_orders:
        family = venue_family_for_instrument(order.instrument_id)
        totals[family] = totals.get(family, 0) + 1
        if family not in policies or order.instrument_id not in untradable:
            continue
        if order.reduce_only and order.instrument_id in held_instruments:
            continue
        candidates.setdefault(family, []).append(order)
    for family, orders in candidates.items():
        policy = policies[family]
        if (
            len(orders) > policy.max_orders
            or Decimal(len(orders)) > policy.max_fraction * totals[family]
        ):
            raise UntradableSweepHaltedError(family, len(orders), totals[family])
    return [order for orders in candidates.values() for order in orders]
