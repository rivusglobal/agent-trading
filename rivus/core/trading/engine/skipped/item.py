"""One unit a paper/live engine skipped loudly instead of failing the whole run."""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.trading.engine.constant import (
    SKIPPED_ITEM_ID_MAX_CHARS,
    SKIPPED_ITEM_REASON_MAX_CHARS,
)
from rivus.core.trading.engine.skipped.types import SkippedItemKind


def escape_text(text: str, max_chars: int) -> str:
    """Escape control characters and both quote kinds, then cap: safe in a log or status.

    Escaped per character so a quote is never escaped twice, and the cap falls on an
    escape-sequence boundary (an escape is never cut in half).
    """
    # Every character escapes to at least one char, so only the first max_chars
    # source characters can reach the output: slice BEFORE escaping, O(max_chars).
    pieces = [f"\\x{ord(ch):02x}" if ch in "'\"" else ascii(ch)[1:-1] for ch in text[:max_chars]]
    out: list[str] = []
    used = 0
    for piece in pieces:
        if used + len(piece) > max_chars:
            break
        out.append(piece)
        used += len(piece)
    return "".join(out)


@dataclass(frozen=True)
class SkippedItem:
    """A skipped warmup fetch, gap reconciliation or resolution record.

    ``item_id`` is the unit's identity within its kind (``instrument`` or
    ``instrument@frequency``); ``(kind, item_id)`` is the dedup key, so a unit
    that fails on every tick is counted once. ``instrument_id`` and ``item_id``
    stay RAW (the entry gate matches on them); every published or printed form
    (``to_record``, ``label``) is escaped and capped. ``reason`` is escaped at
    ``create``.
    """

    kind: SkippedItemKind
    instrument_id: str
    item_id: str
    reason: str

    @classmethod
    def create(
        cls, kind: SkippedItemKind, instrument_id: str, item_id: str, reason: str
    ) -> "SkippedItem":
        """Build an item. Callers pass a fixed typed reason, never exception text."""
        return cls(kind, instrument_id, item_id, escape_text(reason, SKIPPED_ITEM_REASON_MAX_CHARS))

    def label(self) -> str:
        """``item_id: reason`` with the id escaped and capped, for error messages."""
        return f"{escape_text(self.item_id, SKIPPED_ITEM_ID_MAX_CHARS)}: {self.reason}"

    def to_record(self) -> dict[str, str]:
        """The JSON shape published on the engine run record."""
        return {
            "kind": self.kind.value,
            "instrument_id": escape_text(self.instrument_id, SKIPPED_ITEM_ID_MAX_CHARS),
            "item_id": escape_text(self.item_id, SKIPPED_ITEM_ID_MAX_CHARS),
            "reason": self.reason,
        }
