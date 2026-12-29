"""Exits a real venue has not completed yet. Simulated runs never have one."""

import time
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from typing import Optional, Sequence

from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.trading.engine.constant import PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS
from rivus.core.trading.engine.execution.adapter import FillResult
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.orders.types import SettledOrder
from rivus.core.trading.exchange import Order

EXIT_RETRY_SECONDS = 5.0
# From the third try that traded nothing on, a price tries again only once a minute: venues limit
# the requests of an account, and the other instruments' stops need them too.
FAST_EXIT_TRIES = 3
SLOW_EXIT_RETRY_SECONDS = 60.0
# How long an exit may be blocked by the customer's own order, or be without an answer, before the
# owner hears of it.
BLOCKED_EXIT_SECONDS = 60.0

# Trying the same again cannot help: the rest is too small, the approval gate takes no stops, or
# the order did its part before a restart.
NOT_KEPT = frozenset(
    {
        OrderDeclineReason.BELOW_VENUE_MINIMUM,
        OrderDeclineReason.ORDER_KIND_UNSUPPORTED,
        OrderDeclineReason.ZERO_QUANTITY,
    }
)

_ZERO = Decimal("0")


@dataclass(frozen=True)
class OpenExit:
    """``request.quantity`` is what the exit still has to trade.

    ``refusals`` counts the tries that traded nothing. A try whose answer was lost is not one.
    ``due_now``: the next step may try at once, nothing was refused since the last try.
    """

    request: StopFillRequest
    since: datetime
    declined: OrderDeclineReason
    refusals: int
    tried_at: datetime
    tried_clock: float
    since_clock: float
    blocked_by: Optional[Order] = None
    due_now: bool = False

    @property
    def unclear(self) -> bool:
        """The answer to the last try was lost: it may still fill, so nothing else is sent."""
        return self.declined is OrderDeclineReason.ORDER_STATE_UNRESOLVED

    @property
    def pause(self) -> float:
        """Seconds between two tries on a price."""
        return EXIT_RETRY_SECONDS if self.refusals < FAST_EXIT_TRIES else SLOW_EXIT_RETRY_SECONDS

    @property
    def unprotected(self) -> bool:
        """Whether the owner must hear of this exit: it was refused three times, or the customer's
        own order blocks it and nothing can be sent, or for a minute that order has kept it from
        filling or its answer has been missing."""
        return (
            self.refusals >= PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS
            or self.declined is OrderDeclineReason.OPPOSITE_ORDER_OPEN
            or (
                self.blocked_by is not None
                and time.monotonic() - self.since_clock >= BLOCKED_EXIT_SECONDS
            )
            or (self.unclear and time.monotonic() - self.tried_clock >= BLOCKED_EXIT_SECONDS)
        )


class OpenExits:
    """At most one open exit per instrument. It ends when it has traded its quantity or when the
    position is gone, never because the strategy sends its stop again."""

    def __init__(self) -> None:
        self._open: dict[str, OpenExit] = {}
        # Exits that traded all they had to, until the limits they ended are booked.
        self._completed: dict[str, tuple[StopFillRequest, datetime]] = {}

    def __contains__(self, instrument_id: str) -> bool:
        return instrument_id in self._open

    def get(self, instrument_id: str) -> Optional[OpenExit]:
        return self._open.get(instrument_id)

    def sends(self, order: PendingOrder) -> bool:
        """Whether the open exit of the instrument is this order."""
        item = self._open.get(order.instrument_id)
        return item is not None and item.request.order_id == order.order_id

    def unclear(self, order: PendingOrder) -> bool:
        """Whether the venue still owes the answer to this order."""
        return self.sends(order) and self._open[order.instrument_id].unclear

    @property
    def any(self) -> bool:
        return bool(self._open)

    @property
    def any_unclear(self) -> bool:
        return any(item.unclear for item in tuple(self._open.values()))

    def covers(self, instrument_id: str, quantity: Decimal, limit_price: Optional[Decimal]) -> bool:
        """Whether an exit of ``quantity`` would only repeat the open one, or must wait for it."""
        item = self._open.get(instrument_id)
        if item is None:
            return False
        due = item.request
        return item.unclear or (
            due.quantity * quantity > 0
            and abs(due.quantity) >= abs(quantity)
            and (due.limit_price is None or limit_price is not None)
        )

    def note(self, request: StopFillRequest, result: FillResult, at: datetime) -> None:
        """Record what the venue made of one try."""
        instrument_id = request.instrument_id
        previous = self._open.pop(instrument_id, None)
        self._completed.pop(instrument_id, None)
        waits = result.stop_triggered
        if (waits and result.blocked_by is None) or result.declined in NOT_KEPT:
            return
        traded = _ZERO if result.trade is None else result.trade.quantity
        due = request.quantity if result.exit_left is None else result.exit_left
        left = due - traded
        if left * request.quantity <= 0:
            self._completed[instrument_id] = (request, at)
            return
        declined = result.declined or OrderDeclineReason.STOP_NOT_FILLED
        unclear = declined is OrderDeclineReason.ORDER_STATE_UNRESOLVED
        refused = not (traded or waits or unclear)
        now = tried = time.monotonic()
        if unclear and previous is not None and previous.unclear:
            # Nothing is sent while an answer is missing, so this is still the same try.
            tried = previous.tried_clock
        self._open[instrument_id] = OpenExit(
            replace(request, quantity=left),
            since=at if previous is None else previous.since,
            declined=declined,
            refusals=(0 if previous is None else previous.refusals) + refused,
            tried_at=at,
            tried_clock=tried,
            since_clock=now if previous is None else previous.since_clock,
            blocked_by=result.blocked_by,
        )

    def settle(self, orders: Sequence[SettledOrder]) -> None:
        """Take in what held orders turned out to have done: the exit itself, or a limit that
        added units before the exit ended it. Those units are part of the exit."""
        for order in orders:
            self._settle(order)
        self._completed.clear()

    def _settle(self, order: SettledOrder) -> None:
        instrument_id, trade = order.instrument_id, order.trade
        item = self._open.get(instrument_id)
        traded = _ZERO if trade is None else trade.quantity
        if item is not None and order.order_id == item.request.order_id:
            left = item.request.quantity - traded
            if left * item.request.quantity <= 0:
                del self._open[instrument_id]
                return
            refusals = item.refusals + (not traded)
            self._open[instrument_id] = replace(
                item,
                request=replace(item.request, quantity=left),
                declined=OrderDeclineReason.STOP_NOT_FILLED,
                refusals=refusals,
                due_now=bool(traded) or refusals < FAST_EXIT_TRIES,
            )
            return
        if item is not None and item.request.quantity * traded < 0:
            due = replace(item.request, quantity=item.request.quantity - traded)
            self._open[instrument_id] = replace(item, request=due, due_now=True)
        elif item is not None:
            # The order that ended may have held the units the slow tries were refused for.
            slow = item.refusals >= FAST_EXIT_TRIES
            self._open[instrument_id] = replace(item, due_now=item.unclear or item.due_now or slow)
        elif instrument_id in self._completed:
            request, at = self._completed[instrument_id]
            if request.quantity * traded < 0:
                now = time.monotonic()
                self._open[instrument_id] = OpenExit(
                    replace(request, quantity=-traded),
                    since=at,
                    declined=OrderDeclineReason.STOP_NOT_FILLED,
                    refusals=0,
                    tried_at=at,
                    tried_clock=now,
                    since_clock=now,
                    due_now=True,
                )

    def due(
        self, instrument_id: str, held: Decimal, at: datetime, *, finished_bar: bool
    ) -> Optional[StopFillRequest]:
        """The next try, if it is time for one: at every finished bar, and on a price once
        ``EXIT_RETRY_SECONDS`` have passed since the last, or ``SLOW_EXIT_RETRY_SECONDS`` after
        ``FAST_EXIT_TRIES`` tries that traded nothing."""
        item = self._open.get(instrument_id)
        if item is None:
            return None
        quantity = item.request.quantity
        if held * quantity >= 0:
            del self._open[instrument_id]
            return None
        if not item.due_now:
            if finished_bar:
                if item.tried_at >= at:
                    return None
            elif item.unclear or time.monotonic() - item.tried_clock < item.pause:
                return None
        size = min(abs(quantity), abs(held))
        return replace(
            item.request, quantity=size if quantity > 0 else -size, triggered_at=item.since
        )
