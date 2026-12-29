"""Small value types and enums of ``rivus.core.trading.engine.unreconciled``."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Optional


@dataclass(frozen=True)
class UnreconciledOrder:
    """A venue order whose fills the ledger may not account for, and the venue
    evidence gathered about it so far.

    ``marked_at`` (monotonic seconds)
    is when it was first held; an "absent" read counts toward clearing it only once it
    is ``ADAPTER_RECONCILE_MIN_ORDER_AGE_SECONDS`` old. ``confirmations`` is the
    number of consecutive counted reads that agreed it can be cleared, ``misses``
    the number of consecutive reads with no evidence (it sets the backoff), and
    ``next_read_at`` (monotonic) is the earliest time the reconcile pass reads
    it again.
    """

    venue_order_id: str
    marked_at: float
    confirmations: int
    misses: int
    next_read_at: float


@dataclass(frozen=True)
class UnreconciledInstrument:
    """Why an instrument is UNRECONCILED, and which venue orders must be resolved first.

    ``LiveAdapter`` keeps one per instrument and derives its HALT from them; an
    instrument with no record is reconciled. ``reason`` and ``since`` are this
    instrument's halt (the first unresolved order's closed-shape reason);
    ``diagnostics`` are log-only key/value pairs for the blocked-entry line.

    ``orders`` are those venue orders (all still mapped, possibly live). Each leaves only by
    its own resolution or, for an ambiguous post, repeated "absent" lookups.
    """

    reason: str
    since: datetime
    diagnostics: tuple[tuple[str, Optional[str]], ...]
    orders: tuple[UnreconciledOrder, ...]

    @property
    def reconciled(self) -> bool:
        """Nothing about this instrument is unaccounted for any more."""
        return not self.orders

    def order(self, venue_order_id: str) -> Optional[UnreconciledOrder]:
        for order in self.orders:
            if order.venue_order_id == venue_order_id:
                return order
        return None

    def with_order(self, order: UnreconciledOrder) -> UnreconciledInstrument:
        """This record with ``order`` added, or replacing the one with its id."""
        kept = tuple(o for o in self.orders if o.venue_order_id != order.venue_order_id)
        return replace(self, orders=(*kept, order))

    def without_order(self, venue_order_id: str) -> UnreconciledInstrument:
        kept = tuple(o for o in self.orders if o.venue_order_id != venue_order_id)
        return replace(self, orders=kept)
