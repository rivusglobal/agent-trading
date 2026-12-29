"""Small value types and enums of ``rivus.core.trading.engine.unresolved``."""

from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import Decimal
from enum import Enum, StrEnum
from typing import Dict, Optional

from rivus.core.infra.storage.block_field import (
    enum_value,
    read_block_field,
    stored_money,
    stored_text,
)


class UnresolvedOrderCause(StrEnum):
    """The closed vocabulary of ``UnresolvedOrderStateError`` causes.

    The value is the fixed phrase a HALT reason is built from. A halt reason is
    persisted, rendered on engine rows and emailed, so it never carries
    exception text or a venue response (which can embed request URLs with a
    wallet address): only this phrase, ids, and the raising exception's type
    and frame (``UnresolvedOrderStateError.halt_reason``).
    """

    MAPPING_OCCUPIED = "venue order mapping still occupied"
    WRONG_INSTRUMENT = "resting order belongs to another instrument"
    FILLS_EXCEED_STATUS_READ_FAILED = (
        "fills exceed the order quantity and the order status read failed"
    )
    FILLS_EXCEED_STATUS_DISAGREE = (
        "fills exceed the order quantity and disagree with the order status"
    )
    FILL_POLL_FAILED = "fill state unknown at fill-timeout: get_fills failed"
    POST_CANCEL_FILLS_READ_FAILED = "post-cancel get_fills failed"
    FILLS_STATUS_DISAGREE = "fills and order status disagree"
    CANCEL_UNCONFIRMED = "cancel unconfirmed and no terminal order status"
    NO_POSITION_BASELINE = "no position baseline to cross-check"
    POSITION_READ_FAILED = "position read failed"
    POSITION_MOVED = "venue position moved by other than the fills total"


@dataclass(frozen=True)
class UnresolvedOrderForensics:
    """The safe numbers a raise site saw, for the CRITICAL halt log ONLY.

    Quantities and the cancel outcome; nothing venue-text-bearing. They go on
    the ``live_adapter_halted_unresolved_order`` log line as structured
    ``extra`` keys and never into the persisted/emailed halt reason. Each raise
    site sets the fields it observed; ``None`` means "not observed at this
    site", never zero.
    """

    order_quantity: Optional[Decimal] = None
    filled_quantity: Optional[Decimal] = None
    venue_filled_quantity: Optional[Decimal] = None
    position_baseline: Optional[Decimal] = None
    position_current: Optional[Decimal] = None
    position_expected: Optional[Decimal] = None
    cancel_confirmed: Optional[bool] = None

    def log_extra(self) -> dict[str, Optional[str]]:
        """Every field as a string (or ``None``), keyed by field name."""
        return {
            field.name: None if (value := getattr(self, field.name)) is None else str(value)
            for field in fields(self)
        }


@dataclass(frozen=True)
class UnresolvedOrder:
    """The venue order whose state could not be resolved, why, and in which step
    (``context``)."""

    cause: UnresolvedOrderCause
    venue_order_id: str
    instrument_id: str
    context: str
    forensics: UnresolvedOrderForensics


class UnresolvedReason(str, Enum):
    NO_VENUE_RESOLUTION = "no_venue_resolution"
    GAME_SPEC_MISSING = "game_spec_missing"
    RESOLUTION_RECORD_UNUSABLE = "resolution_record_unusable"


@dataclass(frozen=True)
class UnresolvedPosition:
    """Left open at the last mark. Its ``unrealized_pnl`` is a mark, not a realised outcome."""

    instrument_id: str
    quantity: Decimal
    last_mark: Decimal
    unrealized_pnl: Decimal
    reason: UnresolvedReason

    def to_dict(self) -> Dict[str, str]:
        return {
            "instrument_id": self.instrument_id,
            "quantity": str(self.quantity),
            "last_mark": str(self.last_mark),
            "unrealized_pnl": str(self.unrealized_pnl),
            "reason": self.reason.value,
        }

    @classmethod
    def from_dict(cls, row: object) -> UnresolvedPosition:
        """Inverse of ``to_dict`` over a stored row; a missing or malformed field is a
        ValueError."""
        name = "unresolved_position"
        return cls(
            instrument_id=read_block_field(row, "instrument_id", name, stored_text),
            quantity=read_block_field(row, "quantity", name, stored_money),
            last_mark=read_block_field(row, "last_mark", name, stored_money),
            unrealized_pnl=read_block_field(row, "unrealized_pnl", name, stored_money),
            reason=read_block_field(row, "reason", name, enum_value(UnresolvedReason)),
        )
