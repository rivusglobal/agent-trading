"""Why, and since when, a ``LiveAdapter`` refuses new entries."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from rivus.core.trading.engine.constant import ADAPTER_HALT_REASON_MAX_CHARS

_TRUNCATION_MARK = "..."


def bounded_ascii_line(text: str, max_chars: int) -> str:
    """``text`` as one line of printable ASCII, at most ``max_chars`` long.

    A cut is marked with ``...``. Every other character becomes ``?``: invisible
    fillers (U+3164, U+2800, ...), combining-mark floods and homoglyphs never reach
    a row or an owner email, and a non-ASCII id (``<venue>:Ñandú-2026``) is
    visibly altered rather than silently shortened.
    """
    ascii_only = "".join(ch if " " <= ch <= "~" or ch in "\t\n\r" else "?" for ch in text)
    flat = " ".join(ascii_only.split())
    if len(flat) <= max_chars:
        return flat
    return flat[: max_chars - len(_TRUNCATION_MARK)] + _TRUNCATION_MARK


def bounded_halt_reason(reason: str) -> str:
    """``reason`` bounded to ``ADAPTER_HALT_REASON_MAX_CHARS`` by :func:`bounded_ascii_line`.

    Reasons are ASCII; the parent's run-record mirror rejects a non-ASCII one.
    """
    return bounded_ascii_line(reason, ADAPTER_HALT_REASON_MAX_CHARS)


@dataclass(frozen=True)
class AdapterHalt:
    """The adapter's HALT latch: an order's venue outcome is unaccounted for.

    ``reason`` is the earliest UNRECONCILED instrument's reason (its first
    unresolved order's), built from a closed shape (``UnresolvedOrderStateError.
    halt_reason``: cause phrase first, ids last) and bounded here by
    :func:`bounded_halt_reason`, so no caller can publish an unbounded value.
    ``since`` is when the latch engaged, UTC. Published on the engine's run
    record as ``adapter_halt_reason`` / ``adapter_halted_since`` and cleared
    (``None``) when the latch lifts.
    """

    reason: str
    since: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "reason", bounded_halt_reason(self.reason))
