"""``TargetWeightDomain``: the structural bound on a signed target weight, and the
notional-to-weight conversion.

Lives under ``contracts/`` because ``Signal.__post_init__`` enforces the bound and
``contracts/`` never imports ``engine/`` (a one-way layering rule).
"""

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class TargetWeightDomain:
    """Immutable structural bound on a signed target weight (fraction of gross
    exposure): |weight| <= max_abs_weight. Closed interval -- a weight exactly
    equal to the bound IS admitted (mirrors Signal.__post_init__'s pre-existing
    `> 1.0` check, unchanged). Equity-free and config-free: this is the shape
    the engine can admit at all, not a policy preference."""

    max_abs_weight: Decimal = Decimal("1")

    def __post_init__(self) -> None:
        if self.max_abs_weight.is_nan() or not self.max_abs_weight.is_finite():
            raise ValueError(
                f"TargetWeightDomain.max_abs_weight must be finite, got {self.max_abs_weight!r}"
            )
        if not self.max_abs_weight > 0:
            raise ValueError(
                f"TargetWeightDomain.max_abs_weight must be > 0, got {self.max_abs_weight!r}"
            )


STRUCTURAL_TARGET_WEIGHT_DOMAIN = TargetWeightDomain()


def is_target_weight_admitted(domain: TargetWeightDomain, weight: Decimal) -> bool:
    """Return whether abs(weight) <= domain.max_abs_weight."""
    return abs(weight) <= domain.max_abs_weight


def notional_to_target_weight(notional: Decimal, equity: Decimal) -> Decimal:
    """Signed target weight = signed notional (USD) / equity. ``equity`` must be strictly
    positive, else raises.
    """

    if equity <= 0:
        raise ValueError(
            f"notional_to_target_weight requires equity > 0, got equity={equity!r} "
            f"(notional={notional!r}); weight = notional / equity is undefined for "
            "non-positive equity"
        )
    return notional / equity
