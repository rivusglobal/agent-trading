"""Venue order-size rules shared by backtest, paper and live.

Zero-dependency leaf (``dataclasses`` / ``decimal`` / ``enum``) so ``RivusConfig``
and ``EngineConfig`` can both import it without a cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Mapping, Optional

from rivus.core.infra.storage.block_field import enum_value
from rivus.core.infra.wire_adapter import JsonObject


class SubMinimumExitDisposition(StrEnum):
    """What the engine does when a position cannot be exited because the whole
    of it is below the venue minimum order size."""

    # Refuse the exit, log at ERROR and record the residual as UNRESOLVED.
    ALERT_ONLY = "alert_only"
    # Refuse the exit, log at WARNING and record the residual as ACCEPTED dust.
    REFUSED_ACCEPT_RESIDUAL = "refused_accept_residual"
    # Buy one venue-minimum lot then sell the whole position. Live-order
    # behaviour: opt-in, bounded by ``max_topup_cost_usd``.
    TOP_UP_AND_SELL = "top_up_and_sell"


class ResidualOutcome(StrEnum):
    UNRESOLVED_ALERTED = "unresolved_alerted"
    ACCEPTED = "accepted"
    TOP_UP_QUEUED = "top_up_queued"
    TOP_UP_OVER_CAP = "top_up_over_cap"


@dataclass(frozen=True)
class VenueOrderConstraints:
    """Smallest order size (base units, e.g. shares) the venue accepts."""

    min_size: Decimal
    whole_share_only: bool = False

    def __post_init__(self) -> None:
        if not self.min_size.is_finite() or self.min_size <= 0:
            raise ValueError(f"min_size must be a positive finite Decimal, got {self.min_size!r}")


@dataclass(frozen=True)
class VenueOrderRules:
    """Per-run venue order-size configuration.

    ``min_order_size`` None models no minimum, and must be None for live (read from the venue).
    For a prediction venue it is the market's CLOB ``min_order_size``. ``max_topup_cost_usd`` has no
    default: ``TOP_UP_AND_SELL`` without a cap is a configuration error, never unbounded spend.
    """

    min_order_size: Optional[Decimal] = None
    sub_minimum_exit: SubMinimumExitDisposition = SubMinimumExitDisposition.ALERT_ONLY
    max_topup_cost_usd: Optional[Decimal] = None

    def __post_init__(self) -> None:
        if self.min_order_size is not None:
            VenueOrderConstraints(self.min_order_size)
        if self.max_topup_cost_usd is not None and (
            not self.max_topup_cost_usd.is_finite() or self.max_topup_cost_usd <= 0
        ):
            raise ValueError(
                f"max_topup_cost_usd must be a positive finite Decimal, got "
                f"{self.max_topup_cost_usd!r}"
            )
        if (
            self.sub_minimum_exit is SubMinimumExitDisposition.TOP_UP_AND_SELL
            and self.max_topup_cost_usd is None
        ):
            raise ValueError("TOP_UP_AND_SELL requires an explicit max_topup_cost_usd")
        if (
            self.sub_minimum_exit is not SubMinimumExitDisposition.TOP_UP_AND_SELL
            and self.max_topup_cost_usd is not None
        ):
            raise ValueError("max_topup_cost_usd is only valid with TOP_UP_AND_SELL")

    def to_dict(self) -> JsonObject:
        return {
            "min_order_size": None if self.min_order_size is None else str(self.min_order_size),
            "sub_minimum_exit": self.sub_minimum_exit.value,
            "max_topup_cost_usd": (
                None if self.max_topup_cost_usd is None else str(self.max_topup_cost_usd)
            ),
        }


def venue_order_rules_from_dict(
    data: Mapping[str, object],
) -> VenueOrderRules:  # dict coercion boundary
    """Reconstruct ``VenueOrderRules`` at the config boundary; malformed input
    raises (``ValueError``/``KeyError``), never defaults."""
    minimum = data["min_order_size"]
    cap = data["max_topup_cost_usd"]
    return VenueOrderRules(
        min_order_size=None if minimum is None else Decimal(str(minimum)),
        sub_minimum_exit=enum_value(SubMinimumExitDisposition)(data["sub_minimum_exit"]),
        max_topup_cost_usd=None if cap is None else Decimal(str(cap)),
    )
