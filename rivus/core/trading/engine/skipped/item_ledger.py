"""The engine's thread-safe record of skipped items (standing order 13)."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Callable

from rivus.core.trading.engine.constant import SKIPPED_ITEM_ID_MAX_CHARS
from rivus.core.trading.engine.skipped.item import SkippedItem, escape_text
from rivus.core.trading.engine.skipped.types import SkippedItemKind

logger = logging.getLogger(__name__)

# Kinds whose instrument may not open new exposure while the entry is on the ledger:
# the instrument has no warmup history, or an unreconciled gap in its bars.
ENTRY_BLOCKING_KINDS: frozenset[SkippedItemKind] = frozenset(
    {
        SkippedItemKind.WARMUP,
        SkippedItemKind.RECONCILE_GAP,
        SkippedItemKind.STALE_MARKET_DATA,
    }
)


# Kinds reported at WARNING, not ERROR, on first sight: an expected, retried venue-size limit
# (D2 r4 N1), not a failed unit.
_WARNING_KINDS: frozenset[SkippedItemKind] = frozenset(
    {SkippedItemKind.COPIED_EXIT_BELOW_VENUE_MIN}
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class SkippedItemLedger:
    """Skipped items keyed by ``(kind, item_id)``: counted once, logged on first sight.

    A unit that is retried every tick (a corrupt resolution record) is recorded
    on each failure but logged at error level only when new or when its reason
    changed, and counts once. ``since`` is when the key was first recorded.
    """

    def __init__(self, clock: Callable[[], datetime] = _utc_now) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._items: dict[tuple[SkippedItemKind, str], SkippedItem] = {}
        self._since: dict[tuple[SkippedItemKind, str], datetime] = {}
        self._alerts_logged: set[tuple[SkippedItemKind, str, bool]] = set()

    def record(self, item: SkippedItem) -> bool:
        """Record ``item``; returns True when it is new (or its reason changed)."""
        key = (item.kind, item.item_id)
        with self._lock:
            changed = key not in self._items or self._items[key] != item
            self._items[key] = item
            if key not in self._since:
                self._since[key] = self._clock()
        if changed:
            log = logger.warning if item.kind in _WARNING_KINDS else logger.error
            log(
                "engine_item_skipped",
                extra={"event": "engine_item_skipped", **item.to_record()},
            )
        return changed

    def clear(self, kind: SkippedItemKind, item_id: str) -> None:
        """Forget a skipped item that has since succeeded."""
        with self._lock:
            removed = self._items.pop((kind, item_id), None)
            self._since.pop((kind, item_id), None)
            self._alerts_logged = {k for k in self._alerts_logged if k[:2] != (kind, item_id)}
        if removed is not None:
            logger.warning(
                "engine_item_skip_cleared",
                extra={
                    "event": "engine_item_skip_cleared",
                    "kind": kind.value,
                    "item_id": escape_text(item_id, SKIPPED_ITEM_ID_MAX_CHARS),
                },
            )

    def clear_instrument(self, instrument_id: str, kinds: frozenset[SkippedItemKind]) -> None:
        """Forget every item of ``kinds`` for a retired instrument."""
        for item in self.items():
            if item.instrument_id == instrument_id and item.kind in kinds:
                self.clear(item.kind, item.item_id)

    def now(self) -> datetime:
        return self._clock()

    def items(self) -> tuple[SkippedItem, ...]:
        with self._lock:
            return tuple(self._items.values())

    def since(self, item: SkippedItem) -> datetime | None:
        """When the item was first recorded; None if it was cleared meanwhile."""
        with self._lock:
            return self._since.get((item.kind, item.item_id))

    def entry_blocked_instruments(self) -> frozenset[str]:
        """Instruments that may not open new exposure (reduce-only exits stay allowed)."""
        with self._lock:
            return frozenset(
                item.instrument_id
                for item in self._items.values()
                if item.kind in ENTRY_BLOCKING_KINDS
            )

    def is_first_report(self, item: SkippedItem, escalated: bool) -> bool:
        """True once per (item, escalated) so alerts log on appearance and escalation only."""
        key = (item.kind, item.item_id, escalated)
        with self._lock:
            if key in self._alerts_logged:
                return False
            self._alerts_logged.add(key)
            return True
