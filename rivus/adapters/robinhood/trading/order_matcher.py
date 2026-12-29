"""Pairs a confirm send back to Robinhood's listing when no id links them.

``place_equity_order`` takes no client order id, so a send whose answer was lost is found by what
the request stated: symbol, side, quantity, order type and limit price, created at or after the
moment the send was recorded less a clock-skew tolerance (Robinhood's clock is not the
database's; an order stamped slightly early must still be found, or a live order would be
failed). An order that states no creation time is never a match: if it
agrees field for field with the send it makes the answer UNDATED (unknown), and if several dated
orders agree the answer is MANY. Either way the caller settles nothing.
"""

from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime, timedelta

from rivus.adapters.robinhood.market_data_exchange import ORDER_TYPE_LIMIT
from rivus.adapters.robinhood.trading.constant import VENUE_CONFIRM_CLOCK_SKEW_SECONDS
from rivus.adapters.robinhood.trading.listed_order import RobinhoodListedOrder
from rivus.adapters.robinhood.trading.types import RobinhoodOrderMatchKind, RobinhoodSentOrder


@dataclass(frozen=True)
class RobinhoodOrderMatch:
    """``order`` is set only for ``ONE``."""

    kind: RobinhoodOrderMatchKind
    order: RobinhoodListedOrder | None
    candidates: int


_SKEW = timedelta(seconds=VENUE_CONFIRM_CLOCK_SKEW_SECONDS)


class RobinhoodOrderMatcher:
    @staticmethod
    def find(
        listing: Collection[RobinhoodListedOrder],
        sent: RobinhoodSentOrder,
        *,
        submit_started_at: datetime,
        excluded_order_ids: Collection[str],
    ) -> RobinhoodOrderMatch:
        """``excluded_order_ids`` are orders already bound to some proposal."""
        alike = [
            order
            for order in listing
            if order.order_id not in excluded_order_ids
            and order.symbol == sent.symbol.upper()
            and order.side == sent.side.lower()
            and order.quantity == sent.quantity
            and order.order_type == ORDER_TYPE_LIMIT
            and order.limit_price == sent.limit_price
        ]
        if any(order.created_at is None for order in alike):
            return RobinhoodOrderMatch(RobinhoodOrderMatchKind.UNDATED, None, len(alike))
        dated = [
            order
            for order in alike
            if order.created_at is not None and order.created_at >= submit_started_at - _SKEW
        ]
        if not dated:
            return RobinhoodOrderMatch(RobinhoodOrderMatchKind.NONE, None, 0)
        if len(dated) > 1:
            return RobinhoodOrderMatch(RobinhoodOrderMatchKind.MANY, None, len(dated))
        return RobinhoodOrderMatch(RobinhoodOrderMatchKind.ONE, dated[0], 1)
