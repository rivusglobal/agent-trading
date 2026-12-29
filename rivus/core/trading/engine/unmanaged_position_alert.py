"""A skipped item whose instrument still has an open position or order."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from rivus.core.trading.engine.constant import (
    SKIPPED_ITEM_ID_MAX_CHARS,
    UNMANAGED_ALERT_MAX_ORDER_IDS,
)
from rivus.core.trading.engine.skipped.item import escape_text
from rivus.core.trading.engine.skipped.types import SkippedItemKind


@dataclass(frozen=True)
class UnmanagedPositionAlert:
    """An instrument the engine skipped while exposure on it is still open.

    The engine takes no action on its own (no automatic close, no order cancel): the
    alert is the operator's instruction to look. ``position_size`` is the signed open
    quantity (``0`` when only an order is pending). Resting orders are listed by id
    (bounded, escaped), not cancelled. ``quarantined_since`` is when the skip was first
    recorded; ``escalated`` turns True once it has outlasted
    ``UNMANAGED_ALERT_ESCALATION_RECHECKS`` recheck windows with exposure still open.
    """

    kind: SkippedItemKind
    instrument_id: str
    reason: str
    position_size: Decimal
    pending_order_count: int
    pending_order_ids: tuple[str, ...]
    quarantined_since: datetime
    escalated: bool

    def to_record(self) -> dict[str, object]:
        """The JSON shape published on the engine run record."""
        return {
            "kind": self.kind.value,
            "instrument_id": escape_text(self.instrument_id, SKIPPED_ITEM_ID_MAX_CHARS),
            "reason": self.reason,
            "position_size": str(self.position_size),
            "pending_order_count": self.pending_order_count,
            "pending_order_ids": [
                escape_text(order_id, SKIPPED_ITEM_ID_MAX_CHARS)
                for order_id in self.pending_order_ids[:UNMANAGED_ALERT_MAX_ORDER_IDS]
            ],
            "quarantined_since": self.quarantined_since.isoformat(),
            "escalated": self.escalated,
        }
