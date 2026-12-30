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

Only the latest rejection and a monotonic count are kept, and the published
``summary`` is the latest rejection ALONE — no count. That is deliberate: the
alerting scan (``rivus.application.trading.engines.alerting``) pages once per distinct ``summary``
and remembers what it paged on the durable engine meta, so a burst of identical
rejections (a refused order re-queued every bar) is one email while a
genuinely new rejection pages again. A count in the summary would make every
refused order a "new" value and page per bar.

Besides that engine refusal, only venue refusals belong here. Every other
``OrderDeclineReason`` (e.g. ``PRICE_UNAVAILABLE``: no resting liquidity to cross)
is a pre-send decline, nothing was submitted, and it is never recorded.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Final, Optional

# Venue error bodies are unbounded free text and this string is persisted into
# the durable engine meta (a stored item with an overflow ceiling) on every
# sealed bar, so the reason is capped at the source rather than at each reader.
MAX_REJECTION_REASON_CHARS: Final[int] = 360


def _truncate_at_word_boundary(text: str, max_chars: int) -> str:
    """Cap flattened single-line text at ``max_chars`` on a word boundary with ``…``."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rfind(" ")
    if cut <= 0:
        return f"{text[: max_chars - 1]}\u2026"
    return f"{text[:cut]}\u2026"


class OrderRejectionLog:
    """Latest order rejection plus timestamp and count, shared by the paper and live paths."""

    def __init__(self) -> None:
        self._count = 0
        self._latest: Optional[str] = None
        self._latest_at: Optional[datetime] = None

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
        self._count += 1
        flattened = " ".join(f"{instrument_id}: {reason}".split())
        self._latest = _truncate_at_word_boundary(flattened, MAX_REJECTION_REASON_CHARS)
        self._latest_at = recorded_at

    @property
    def count(self) -> int:
        """Number of rejections recorded since this engine started."""
        return self._count

    @property
    def summary(self) -> Optional[str]:
        """The latest rejection (``"<instrument>: <reason>"``), or ``None`` when
        no order has been rejected.

        ``None`` is a real published value — the run-record field must be able
        to say "no rejections" rather than being omitted.
        """
        return self._latest

    @property
    def latest_at(self) -> Optional[datetime]:
        """UTC timestamp of :attr:`summary`, or ``None`` when no order has been rejected."""
        return self._latest_at
