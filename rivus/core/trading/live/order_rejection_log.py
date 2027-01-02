"""Process-local record of orders that were refused: by the venue (live), or by the engine
for asking more than the account's equity (paper and live).

Without this sink a rejected live order is observable only as a log line.
``ExecutionEngine.submit_order`` (``rivus.core.trading.live.execution_engine``)
records here once per failed submission: an unclassified failure, just before it
raises ``OrderStateUnknownError``; an ``ExecutionError`` an adapter raised to end the
run; a typed ``VENUE_REJECTED`` (a venue's clean 4xx)
when it is returned as a decline, not raised, so a persistently refused order would
otherwise look like "not filled yet" to the queue that re-submits it. The engine child holds
ZERO AWS credentials and no SMTP config
(``rivus.application.backtesting.bounded.strategy_backtest``'s env allowlist),
so it cannot notify anyone itself — it can only publish the fact into its
``status.json`` run-record for the trusted parent to mirror and alert on.

Only the latest rejection per instrument and a monotonic count are kept, and the
published ``summary`` is the most recently recorded active rejection ALONE — no
count. That is deliberate: the alerting scan
(``rivus.application.trading.engines.alerting``) pages once per distinct ``summary``
and remembers what it paged on the durable engine meta, so a burst of identical
rejections (a refused order re-queued every bar) is one email while a
genuinely new rejection pages again. A count in the summary would make every
refused order a "new" value and page per bar. Calling :meth:`clear` removes a
resolved instrument's entry so ``summary`` and ``latest_at`` fall back to the
most recently recorded remaining rejection (or ``None`` when none remain).

Besides that engine refusal, only venue refusals belong here. Every other
``OrderDeclineReason`` (e.g. ``PRICE_UNAVAILABLE``: no resting liquidity to cross)
is a pre-send decline, nothing was submitted, and it is never recorded.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final, Optional

# Venue error bodies are unbounded free text and this string is persisted into
# the durable engine meta (a stored item with an overflow ceiling) on every
# sealed bar, so the reason is capped at the source rather than at each reader.
MAX_REJECTION_REASON_CHARS: Final[int] = 360


@dataclass(frozen=True)
class _RejectionEntry:
    summary: str
    at: datetime


def _truncate_at_word_boundary(text: str, max_chars: int) -> str:
    """Cap flattened single-line text at ``max_chars`` on a word boundary with ``…``."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rfind(" ")
    if cut <= 0:
        return f"{text[: max_chars - 1]}\u2026"
    return f"{text[:cut]}\u2026"


class OrderRejectionLog:
    """Per-instrument latest order rejection plus monotonic count, shared by paper and live."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0
        self._by_instrument: dict[str, _RejectionEntry] = {}

    def record(
        self,
        *,
        instrument_id: str,
        reason: str,
        at: Optional[datetime] = None,
    ) -> None:
        """Record one rejection. Newlines are stripped (this string ends
        up in an email body and a status surface, both single-line contexts)."""
        if at is None:
            recorded_at = datetime.now(timezone.utc)
        else:
            if at.tzinfo is None:
                raise ValueError("rejection timestamp must be timezone-aware")
            recorded_at = at.astimezone(timezone.utc)
        flattened = " ".join(f"{instrument_id}: {reason}".split())
        entry = _RejectionEntry(
            summary=_truncate_at_word_boundary(flattened, MAX_REJECTION_REASON_CHARS),
            at=recorded_at,
        )
        with self._lock:
            self._count += 1
            self._by_instrument.pop(instrument_id, None)
            self._by_instrument[instrument_id] = entry

    def clear(self, instrument_id: str) -> bool:
        """Clear the active rejection entry for ``instrument_id``, if present.

        Returns ``True`` when an entry was removed and ``False`` otherwise.
        ``summary`` and ``latest_at`` fall back to the most recently recorded
        remaining rejection (or ``None`` when none remain). ``count`` remains
        monotonic.
        """
        with self._lock:
            return self._by_instrument.pop(instrument_id, None) is not None

    def _latest_entry(self) -> Optional[_RejectionEntry]:
        with self._lock:
            if not self._by_instrument:
                return None
            return next(reversed(self._by_instrument.values()))

    @property
    def count(self) -> int:
        """Number of rejections recorded since this engine started."""
        with self._lock:
            return self._count

    @property
    def summary(self) -> Optional[str]:
        """The latest active rejection (``"<instrument>: <reason>"``), or ``None`` when
        no active rejection remains.

        ``None`` is a real published value — the run-record field must be able
        to say "no rejections" rather than being omitted.
        """
        latest = self._latest_entry()
        return None if latest is None else latest.summary

    @property
    def latest_at(self) -> Optional[datetime]:
        """UTC timestamp of :attr:`summary`, or ``None`` when no active rejection remains."""
        latest = self._latest_entry()
        return None if latest is None else latest.at
