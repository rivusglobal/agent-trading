"""How a run's MARKET and LIMIT orders ended, as summable counts.

A taker-side fill basis (``FillVolumeBasis``) can leave an order that never fills at all, which
reads in a summary as a quiet strategy with few trades. These counts say how many orders were
submitted and how each ended, so a run can be compared with one under another basis.

Protective STOP orders are not counted in ``submitted``/``cancelled``: they are re-issued and
lapse unfilled by design, so counting them there would bury the entry and exit orders this block
is about. ``stop_limit_submitted`` tracks stop-limit orders separately (both queued ``STOP``
orders with a limit price and simulated protective stop-limits) without subtracting from
``submitted`` or ``cancelled``.

``expired`` is a TTL or ``valid_for`` lapse; ``pending_at_end`` is still queued when the run
ended. ``cancelled`` is derived: every other order that left the queue unfilled (superseded by a
new signal, or released with its position). A partial fill is an order that ended with some, but
not all, of its size filled: under DROP the unfilled remainder is abandoned at the first fill,
under REST it rests until the order is cancelled, expires or the run ends. An order that rests
and later fills whole is fully filled.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from rivus.core.infra.storage.block_field import bounded_count, read_block_field


@dataclass(frozen=True)
class OrderLifecycleCounts:
    submitted: int = 0
    fully_filled: int = 0
    partially_filled: int = 0
    expired: int = 0
    pending_at_end: int = 0
    # Orders not filled because cash did not cover the fill price (part of ``cancelled``).
    # None: the run predates this count, which is not the same as zero.
    refused_for_cash: int | None = 0
    # Stop-limit orders submitted (queued STOP with limit_price and simulated protective stops).
    # None: the run predates this count, which is not the same as zero.
    stop_limit_submitted: int | None = 0

    def __post_init__(self) -> None:
        if (
            min(
                self.submitted,
                self.fully_filled,
                self.partially_filled,
                self.expired,
                self.pending_at_end,
                0 if self.refused_for_cash is None else self.refused_for_cash,
                0 if self.stop_limit_submitted is None else self.stop_limit_submitted,
            )
            < 0
        ):
            raise ValueError("order lifecycle counts must be >= 0")

    @property
    def cancelled(self) -> int:
        return (
            self.submitted
            - self.fully_filled
            - self.partially_filled
            - self.expired
            - self.pending_at_end
        )

    def __add__(self, other: OrderLifecycleCounts) -> OrderLifecycleCounts:
        return OrderLifecycleCounts(
            submitted=self.submitted + other.submitted,
            fully_filled=self.fully_filled + other.fully_filled,
            partially_filled=self.partially_filled + other.partially_filled,
            expired=self.expired + other.expired,
            pending_at_end=self.pending_at_end + other.pending_at_end,
            refused_for_cash=(
                None
                if self.refused_for_cash is None or other.refused_for_cash is None
                else self.refused_for_cash + other.refused_for_cash
            ),
            stop_limit_submitted=(
                None
                if self.stop_limit_submitted is None or other.stop_limit_submitted is None
                else self.stop_limit_submitted + other.stop_limit_submitted
            ),
        )

    def _require_outcomes_within_submitted(self) -> None:
        # Not in ``__post_init__``: the queue adds one-event deltas (``submitted=0``) to its total.
        if self.cancelled < 0:
            raise ValueError("order lifecycle outcomes exceed the submitted orders")

    def to_block(self) -> dict[str, int]:  # backtest summary boundary
        self._require_outcomes_within_submitted()
        refused = (
            {} if self.refused_for_cash is None else {"refused_for_cash": self.refused_for_cash}
        )
        stop_limit = (
            {}
            if self.stop_limit_submitted is None
            else {"stop_limit_submitted": self.stop_limit_submitted}
        )
        return {
            **refused,
            **stop_limit,
            "submitted": self.submitted,
            "fully_filled": self.fully_filled,
            "partially_filled": self.partially_filled,
            "expired": self.expired,
            "pending_at_end": self.pending_at_end,
            "cancelled": self.cancelled,
        }

    @classmethod
    def from_block(
        cls,
        block: Mapping[str, object],  # backtest summary boundary
    ) -> OrderLifecycleCounts:
        """Parse :meth:`to_block` output; a missing or non-integer count raises ``ValueError``
        naming it. ``cancelled`` is re-derived."""
        counts = {
            name: read_block_field(block, name, "order_lifecycle", bounded_count)
            for name in (
                "submitted",
                "fully_filled",
                "partially_filled",
                "expired",
                "pending_at_end",
            )
        }
        refused = (
            read_block_field(block, "refused_for_cash", "order_lifecycle", bounded_count)
            if "refused_for_cash" in block
            else None
        )
        stop_limit = (
            read_block_field(block, "stop_limit_submitted", "order_lifecycle", bounded_count)
            if "stop_limit_submitted" in block
            else None
        )
        parsed = cls(**counts, refused_for_cash=refused, stop_limit_submitted=stop_limit)
        parsed._require_outcomes_within_submitted()
        return parsed
