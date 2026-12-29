"""``PriceDomain`` — the one predicate deciding whether a price is a shape the
venue could ever produce.

A simulated fill (backtest or paper) must never accept a price a real venue would reject.
A zero-dependency leaf, so ``EngineConfig`` and ``RivusConfig`` can both import it.

``tick_size`` is optional and dormant: the divisibility check it enables applies only when
supplied, and nothing in the backtest path supplies it (no deterministic tick-size data there).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Mapping, Optional

from rivus.core.infra.wire_adapter import JsonObject


@dataclass(frozen=True)
class PriceDomain:
    """Immutable ``(min_price, max_price)`` open-interval price domain.

    Both bounds are exclusive: a price exactly equal to either bound is not
    admitted. ``tick_size``, when supplied, additionally requires the price to
    land on a tick boundary above ``min_price``; when ``None`` (the default)
    the tick check is dormant.
    """

    min_price: Decimal
    max_price: Decimal
    tick_size: Optional[Decimal] = None

    def __post_init__(self) -> None:
        if not self.min_price.is_finite() or not self.max_price.is_finite():
            raise ValueError(
                f"PriceDomain bounds must be finite, got min_price={self.min_price!r}, "
                f"max_price={self.max_price!r}"
            )
        if not self.min_price < self.max_price:
            raise ValueError(
                f"PriceDomain requires min_price < max_price, got "
                f"min_price={self.min_price!r}, max_price={self.max_price!r}"
            )
        if self.tick_size is not None and not self.tick_size > 0:
            raise ValueError(f"PriceDomain.tick_size must be > 0, got {self.tick_size!r}")

    @staticmethod
    def probability_scaled() -> "PriceDomain":
        """Binary prediction-market domain: open interval ``(0, 1)``."""
        return PriceDomain(min_price=Decimal("0"), max_price=Decimal("1"))

    def to_dict(self) -> JsonObject:
        """Serialize to a JSON-safe dict for the ``RivusConfig`` config boundary."""
        return {
            "min_price": str(self.min_price),
            "max_price": str(self.max_price),
            "tick_size": str(self.tick_size) if self.tick_size is not None else None,
        }


def price_domain_from_dict(
    data: Mapping[str, object],
) -> PriceDomain:  # dict coercion boundary
    """Reconstruct a ``PriceDomain`` from a serialized dict (config boundary).

    Raises ``KeyError`` / ``ValueError`` on malformed input; only ``tick_size`` is optional
    (``None``: tick check dormant).
    """
    tick_size = data.get("tick_size")
    return PriceDomain(
        min_price=Decimal(str(data["min_price"])),
        max_price=Decimal(str(data["max_price"])),
        tick_size=Decimal(str(tick_size)) if tick_size is not None else None,
    )


def is_price_admitted(domain: PriceDomain, price: Decimal) -> bool:
    """Return whether ``price`` is one ``domain``'s venue could actually quote.

    ``True`` exactly when ``domain.min_price < price < domain.max_price`` and,
    when ``domain.tick_size`` is supplied, ``price`` also lands on a tick
    boundary above ``domain.min_price``. The tick check is dormant (never
    applied) while ``domain.tick_size is None``.
    """
    if not (domain.min_price < price < domain.max_price):
        return False
    if domain.tick_size is not None:
        offset = price - domain.min_price
        if offset % domain.tick_size != 0:
            return False
    return True
