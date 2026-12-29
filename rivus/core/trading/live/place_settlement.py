"""One rule for what became of a place-order, shared by every live venue.

A venue adapter reads its wire answer into a ``PlaceAnswer`` and supplies a ``PlacementListing``;
``settle_place`` alone decides. A decline (``VENUE_REJECTED``) needs proof the order is not at the
venue: a definite 4xx, the venue's own record of a FAILED order, or an explicit refusal with the
order absent from every listing read. Anything else unclear raises ``OrderStateUnknownError``, so
the order is held and never re-sent under a new client id.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Protocol

from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.trading.exchange import Order
from rivus.core.trading.live.constant import (
    PLACE_SETTLE_DEADLINE_SECONDS,
    PLACE_SETTLE_PAUSE_SECONDS,
    PLACE_SETTLE_READS,
    UNCLEAR_CLIENT_STATUSES,
)
from rivus.core.trading.live.execution_engine import (
    ExecutionError,
    OrderStateUnknownError,
    OrderSubmission,
)

logger = logging.getLogger(__name__)


def _success_status(http_status: int | None) -> bool:
    return http_status is None or 200 <= http_status < 300


def _blank(venue_order_id: str) -> bool:
    return not venue_order_id.strip()


def definite_refusal_status(http_status: int | None) -> bool:
    """A 4xx that proves the venue placed nothing (not one of ``UNCLEAR_CLIENT_STATUSES``)."""
    return (
        http_status is not None
        and 400 <= http_status < 500
        and http_status not in UNCLEAR_CLIENT_STATUSES
    )


@dataclass(frozen=True)
class PlaceAnswer:
    """What one place POST's answer proves, as the venue adapter read it.

    ``venue_order_id``: the venue accepted the order and named it. ``http_status``: ``None`` when
    no status was read (timeout, reset, or an SDK or MCP that hides it). ``refusal``: the venue's
    own explicit refusal in a body with no HTTP status or a 2xx one, never text the adapter made
    up; a venue rate-limit or no-verdict code inside a 200 body is never a refusal. An error status
    carries no refusal: a definite 4xx already declines, and any other may hide a placed order.
    ``cause``: the answer, for the log.
    """

    venue_order_id: str | None
    http_status: int | None
    refusal: str | None
    cause: str

    def __post_init__(self) -> None:
        if self.refusal is not None and not _success_status(self.http_status):
            raise ValueError(f"a refusal cannot come with HTTP {self.http_status}")
        if self.venue_order_id is None:
            return
        if _blank(self.venue_order_id):
            raise ValueError(f"venue order id {self.venue_order_id!r} is blank")
        if self.refusal is not None or not _success_status(self.http_status):
            raise ValueError(
                f"a place answer naming venue order {self.venue_order_id!r} cannot also carry "
                f"HTTP {self.http_status} or a refusal ({self.refusal!r})"
            )


@dataclass(frozen=True)
class ListedPlacement:
    """A venue order a listing read attributes to the submission.

    ``venue_failed``: the venue's own record says FAILED or REJECTED, so nothing executed. Only a
    row matched by our client order id or by the venue order id may set it; a fingerprint match
    (Robinhood) may be another order, so it always reports ``False``.
    """

    venue_order_id: str
    venue_failed: bool

    def __post_init__(self) -> None:
        if _blank(self.venue_order_id):
            raise ValueError(f"venue order id {self.venue_order_id!r} is blank")


class PlacementListing(Protocol):
    def find_placed(
        self, order: Order, *, sent_at: datetime, deadline: float
    ) -> Sequence[ListedPlacement]:
        """Every venue order one complete read attributes to this submission (by client id, or by
        fingerprint created since ``sent_at`` and not already tracked). The whole read, including
        any rate-limiter wait before or inside it, ends by ``deadline`` (a ``time.monotonic``
        value). A failed, partial or late read raises. ``venue_failed`` is set only on a row
        matched by client order id or venue order id."""
        ...


class SettleClock(Protocol):
    """The ``time`` module's shape; a test passes a fake."""

    def monotonic(self) -> float: ...

    def sleep(self, seconds: float, /) -> None: ...


def settle_place(
    order: Order,
    answer: PlaceAnswer,
    listing: PlacementListing,
    *,
    sent_at: datetime,
    clock: SettleClock,
) -> OrderSubmission:
    """The submission ``answer`` proves, or the one the venue's listing proves.

    Up to ``PLACE_SETTLE_READS`` listing reads, ``PLACE_SETTLE_PAUSE_SECONDS`` apart, all within
    ``PLACE_SETTLE_DEADLINE_SECONDS``.

    Raises:
        OrderStateUnknownError: The order may be live: a read raised it or a run-ending
            ``ExecutionError``, several orders match, none is listed and the answer carried no
            refusal, or the deadline passed before a read. Any other read failure propagates
            unchanged, and ``ExecutionEngine.submit_order`` holds it as unknown.
    """
    if answer.venue_order_id is not None:
        return _accepted(order, answer.venue_order_id, sent_at=sent_at)
    if definite_refusal_status(answer.http_status):
        return _declined(order, f"HTTP {answer.http_status}: {answer.cause}", sent_at=sent_at)
    logger.error(
        "place_outcome_unclear",
        extra={
            "order_id": order.order_id,
            "instrument_id": order.instrument_id,
            "cause": answer.cause,
            "http_status": answer.http_status,
            "refusal": answer.refusal,
        },
    )
    deadline = clock.monotonic() + PLACE_SETTLE_DEADLINE_SECONDS
    for read in range(PLACE_SETTLE_READS):
        if read:
            clock.sleep(max(0.0, min(PLACE_SETTLE_PAUSE_SECONDS, deadline - clock.monotonic())))
        if clock.monotonic() >= deadline:
            raise _unknown(order, answer, "the settle deadline passed before a listing read")
        try:
            listed = listing.find_placed(order, sent_at=sent_at, deadline=deadline)
        except OrderStateUnknownError:
            raise
        except ExecutionError as exc:
            raise _unknown(order, answer, f"a listing read failed ({type(exc).__name__})") from exc
        if len(listed) > 1:
            raise _unknown(order, answer, f"{len(listed)} venue orders match the submission")
        if listed:
            placed = listed[0]
            if placed.venue_failed:
                return _declined(order, "the venue records the order as failed", sent_at=sent_at)
            logger.warning(
                "place_outcome_adopted",
                extra={"order_id": order.order_id, "venue_order_id": placed.venue_order_id},
            )
            return replace(
                _accepted(order, placed.venue_order_id, sent_at=sent_at),
                number_from_listing=True,
            )
    if answer.refusal is not None:
        return _declined(order, answer.refusal, sent_at=sent_at)
    raise _unknown(order, answer, "no order was listed, but it may still land late")


def _utc_or_none(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _accepted(order: Order, venue_order_id: str, *, sent_at: datetime) -> OrderSubmission:
    confirmed_at = datetime.now(timezone.utc)
    return OrderSubmission(
        order_id=order.order_id,
        success=True,
        exchange_order_id=venue_order_id,
        timestamp=confirmed_at,
        sent_at=_utc_or_none(sent_at),
        confirmed_at=confirmed_at,
    )


def _declined(order: Order, refusal: str, *, sent_at: datetime) -> OrderSubmission:
    confirmed_at = datetime.now(timezone.utc)
    return OrderSubmission(
        order_id=order.order_id,
        success=False,
        error_message=refusal,
        timestamp=confirmed_at,
        decline_reason=OrderDeclineReason.VENUE_REJECTED,
        sent_at=_utc_or_none(sent_at),
        confirmed_at=confirmed_at,
    )


def _unknown(order: Order, answer: PlaceAnswer, why: str) -> OrderStateUnknownError:
    return OrderStateUnknownError(
        f"order {order.order_id} on {order.instrument_id}: place outcome unknown "
        f"({answer.cause}); {why}"
    )
