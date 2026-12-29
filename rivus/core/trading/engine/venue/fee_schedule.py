"""One prediction market's taker-fee schedule, as the venue's Gamma API reports it.

``fee = shares * rate * (p * (1 - p)) ** exponent``, takers only, rounded to ``FEE_DECIMALS`` with a
floor of ``MIN_FEE``; ``feesEnabled`` false or rate 0 pays nothing.
"""

from dataclasses import dataclass, fields
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Mapping, Optional

from rivus.core.infra.storage.block_field import (
    bounded_str,
    finite_decimal,
    optional_bounded_str,
    read_block_field,
    require_mapping,
)
from rivus.core.infra.wire_adapter import JsonObject
from rivus.core.trading.engine.fee.errors import FeeScheduleUnsupportedError

FEE_QUANTUM = Decimal("0.00001")
MIN_FEE = FEE_QUANTUM
_ZERO = Decimal("0")
_ONE = Decimal("1")
# Sanity bound, not a safety need: Gamma reports exponent 1, and a larger value is far more
# likely a corrupt row than a real schedule (Decimal powers with huge exponents return cheaply).
MAX_FEE_EXPONENT = 16
# These three strings are copied into every stored batch parent (up to MAX_FEE_MODELS rows), so
# their caps are part of the parent-size proof in require_independent_backtest_batch_parent_
# lifecycle_budget. Real values are far shorter (a 66-char condition id, a 24-char host).
MAX_CONDITION_ID_CHARS = 80
MAX_SOURCE_HOST_CHARS = 48
MAX_FEE_TYPE_CHARS = 32


def _condition_id(raw: object) -> str:
    return bounded_str(raw, MAX_CONDITION_ID_CHARS)


def _source_host(raw: object) -> str:
    return bounded_str(raw, MAX_SOURCE_HOST_CHARS)


def _fee_type(raw: object) -> str | None:
    return optional_bounded_str(raw, MAX_FEE_TYPE_CHARS)


def _stored_int(raw: object) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise TypeError("not an integer")
    return raw


def _stored_bool(raw: object) -> bool:
    if not isinstance(raw, bool):
        raise TypeError("not a bool")
    return raw


@dataclass(frozen=True)
class VenueFeeSchedule:
    """Gamma ``feesEnabled`` / ``feeType`` / ``feeSchedule`` of one condition.

    ``fees_enabled`` false is Gamma's "no fee schedule": ``rate`` is 0 and ``fee_type`` ``None``.
    """

    condition_id: str
    captured_at: datetime
    source_host: str
    fee_type: Optional[str]
    fees_enabled: bool
    rate: Decimal
    exponent: int
    taker_only: bool
    rebate_rate: Decimal

    def __post_init__(self) -> None:
        for field_name, value, check in (
            ("condition_id", self.condition_id, _condition_id),
            ("source_host", self.source_host, _source_host),
            ("fee_type", self.fee_type, _fee_type),
        ):
            try:
                check(value)
            except ValueError:
                raise ValueError(
                    f"{field_name} must be a non-empty string within its length cap"
                ) from None
        if self.captured_at.tzinfo is None:
            raise ValueError("captured_at must be timezone-aware")
        if not _ZERO <= self.rate < _ONE:
            raise ValueError("rate must be in [0, 1)")
        if not _ZERO <= self.rebate_rate < _ONE:
            raise ValueError("rebate_rate must be in [0, 1)")
        if not 1 <= self.exponent <= MAX_FEE_EXPONENT:
            raise ValueError(f"exponent must be in [1, {MAX_FEE_EXPONENT}]")
        if not self.fees_enabled and (self.rate != _ZERO or self.fee_type is not None):
            raise ValueError("fees_enabled is false but a fee_type or non-zero rate is set")

    def to_dict(self) -> JsonObject:
        """JSON-safe form for a stored result; ``Decimal`` as exact strings."""
        return {
            "condition_id": self.condition_id,
            "captured_at": self.captured_at.isoformat(),
            "source_host": self.source_host,
            "fee_type": self.fee_type,
            "fees_enabled": self.fees_enabled,
            "rate": str(self.rate),
            "exponent": self.exponent,
            "taker_only": self.taker_only,
            "rebate_rate": str(self.rebate_rate),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "VenueFeeSchedule":  # summary-row boundary
        """Strict inverse of :meth:`to_dict`: an unknown key, or a missing or malformed field,
        raises ``ValueError`` naming it."""
        name = "venue_fee_schedule"
        require_mapping(data, name)
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"{name} has {len(unknown)} unknown keys")
        return cls(
            condition_id=read_block_field(data, "condition_id", name, _condition_id),
            captured_at=read_block_field(data, "captured_at", name, datetime.fromisoformat),
            source_host=read_block_field(data, "source_host", name, _source_host),
            fee_type=read_block_field(data, "fee_type", name, _fee_type),
            fees_enabled=read_block_field(data, "fees_enabled", name, _stored_bool),
            rate=read_block_field(data, "rate", name, finite_decimal),
            exponent=read_block_field(data, "exponent", name, _stored_int),
            taker_only=read_block_field(data, "taker_only", name, _stored_bool),
            rebate_rate=read_block_field(data, "rebate_rate", name, finite_decimal),
        )

    def fee(self, shares: Decimal, price: Decimal, is_maker: bool) -> Decimal:
        """Fee in USDC for ``shares`` filled at ``price`` (a probability)."""
        if not _ZERO <= price <= _ONE:
            raise ValueError(f"price must be in [0, 1], got {price}")
        if self.rate == _ZERO:
            return _ZERO
        if not self.taker_only:
            raise FeeScheduleUnsupportedError(
                f"{self.condition_id} ({self.fee_type}) is not taker_only; maker fees are not "
                f"modeled"
            )
        if is_maker:
            return _ZERO
        raw = abs(shares) * self.rate * (price * (_ONE - price)) ** self.exponent
        if raw == _ZERO:
            return _ZERO
        return max(raw.quantize(FEE_QUANTUM, rounding=ROUND_HALF_UP), MIN_FEE)
