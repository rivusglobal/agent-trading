"""``LimitRequest`` -- the limit order an engine wants resting at the venue."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from rivus.core.market_data.bars.bar_builder import Bar


@dataclass(frozen=True)
class LimitFillRequest:
    """``order_id`` is the engine-assigned ``PendingOrder.order_id``.

    ``reduce_only`` is required, never defaulted.
    ``post_only`` declines an order that the market already accepted when it was sent.
    ``reference_bar`` is the instrument's bar before the one that is offered.
    ``is_marketable`` is :attr:`PendingOrder.is_marketable`; None for an order that is sent for the
    offered bar, when the close of ``reference_bar`` decides.
    """

    instrument_id: str
    order_id: str
    quantity: Decimal
    limit_price: Decimal
    reduce_only: bool
    post_only: bool = False
    reference_bar: Optional[Bar] = None
    is_marketable: Optional[bool] = None


@dataclass(frozen=True)
class LimitRequest:
    """``side`` (``"buy"``/``"sell"``) ``quantity`` of ``instrument_id`` at ``limit_price``."""

    instrument_id: str
    side: str
    quantity: Decimal
    limit_price: Decimal
    reduce_only: bool
