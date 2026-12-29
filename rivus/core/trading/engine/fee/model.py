"""``FeeModelKind`` / ``FeeModelConfig`` / ``compute_fee`` — pluggable execution
fee model.

Zero-dependency leaf module (only ``dataclasses`` / ``decimal`` / ``enum``), so
both ``EngineConfig`` (``rivus.core.trading.engine.config``) and
``RivusConfig`` (``rivus.core.infra.config.rivus_config``) can import it without circular-import
risk.

A maker rebate is a distinct ``maker_rebate_rate`` field that returns a
**negative** ``Decimal`` credit — never a negative ``maker_rate`` (rate
validation forbids negatives). A maker is charged OR rebated on a given fill,
never both.
``FLAT_BPS``: ``notional * rate / 10000``, rates in basis points. ``PROBABILITY_SCALED``: ``shares *
rate * p * (1 - p)``, rates dimensionless in [0, 1). ``VENUE_SCHEDULE``: each market's own schedule.
No silent fallback between them.
"""

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Mapping

from rivus.core.infra.numeric_coerce import to_float
from rivus.core.infra.wire_adapter import JsonObject


class FeeModelKind(str, Enum):
    """Which fee formula ``compute_fee`` applies."""

    FLAT_BPS = "flat_bps"
    PROBABILITY_SCALED = "probability_scaled"
    VENUE_SCHEDULE = "venue_schedule"


_BPS_DIVISOR = Decimal("10000")
_ONE = Decimal("1")


@dataclass(frozen=True)
class FeeModelConfig:
    """Immutable fee-model selection + rates."""

    kind: FeeModelKind
    taker_rate: float
    maker_rate: float = 0.0
    maker_rebate_rate: float = 0.0

    def __post_init__(self) -> None:
        # Coerce a raw string ``kind`` (dict-boundary reconstruction); frozen
        # dataclass requires object.__setattr__.
        object.__setattr__(self, "kind", FeeModelKind(self.kind))

        for field_name in ("taker_rate", "maker_rate", "maker_rebate_rate"):
            value = getattr(self, field_name)
            if self.kind == FeeModelKind.VENUE_SCHEDULE and value != 0:
                raise ValueError(
                    f"{field_name} must be 0 for VENUE_SCHEDULE (rates come from each "
                    f"market's schedule), got {value}"
                )
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative, got {value}")
            if self.kind == FeeModelKind.PROBABILITY_SCALED and value >= 1:
                raise ValueError(
                    f"{field_name} must be < 1 for PROBABILITY_SCALED "
                    f"(dimensionless rate), got {value}"
                )

    def to_dict(self) -> JsonObject:
        """Serialize to a JSON-safe dict for the ``RivusConfig`` config boundary."""
        return {
            "kind": self.kind.value,
            "taker_rate": self.taker_rate,
            "maker_rate": self.maker_rate,
            "maker_rebate_rate": self.maker_rebate_rate,
        }


def fee_model_from_dict(
    data: Mapping[str, object],
) -> FeeModelConfig:  # dict coercion boundary
    return FeeModelConfig(
        kind=FeeModelKind(data["kind"]),
        taker_rate=to_float(data["taker_rate"]),
        maker_rate=to_float(data.get("maker_rate", 0.0)),  # dict coercion boundary
        maker_rebate_rate=to_float(data.get("maker_rebate_rate", 0.0)),  # dict coercion boundary
    )


def _rate_factor(model: FeeModelConfig, rate: float) -> Decimal:
    """Convert a rate field to the notional multiplier for ``model.kind``."""
    rate_dec = Decimal(str(rate))
    if model.kind == FeeModelKind.FLAT_BPS:
        return rate_dec / _BPS_DIVISOR
    return rate_dec


def compute_fee(
    model: FeeModelConfig,
    notional: Decimal,
    price: Decimal,
    is_maker: bool,
) -> Decimal:
    """Return the fee (``Decimal``) for a fill of ``notional`` at ``price``."""
    if model.kind == FeeModelKind.VENUE_SCHEDULE:
        raise ValueError("VENUE_SCHEDULE fees come from VenueFeeSchedule.fee, not compute_fee")

    # Rebate branch first: a rebated maker is never also charged maker_rate.
    if is_maker and model.maker_rebate_rate > 0:
        return -(notional * _rate_factor(model, model.maker_rebate_rate))

    rate = model.maker_rate if is_maker else model.taker_rate

    if model.kind == FeeModelKind.FLAT_BPS:
        return notional * _rate_factor(model, rate)

    # PROBABILITY_SCALED: fee = shares * rate * p * (1 - p) with shares =
    # notional / price. Evaluated here in the algebraically equivalent
    # (identical up to Decimal rounding noise many orders of magnitude below
    # currency materiality — see test_fee_model.py), division-free form
    # notional * rate * (1 - p) so that p == 0 — a legitimate clamped limit price
    # from a strategy's stop-loss chase — is an ordinary input rather than
    # an undefined 0/0 division.
    return notional * Decimal(str(rate)) * (_ONE - price)
