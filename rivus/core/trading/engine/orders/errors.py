"""Errors of ``rivus.core.trading.engine.order``."""

from __future__ import annotations

from decimal import Decimal
from typing import ClassVar

from rivus.core.market_data.errors.code import CodedError


class OrderCancelHeldError(CodedError):
    """The order's venue state is unresolved, so its cancel cannot be confirmed.

    Raised ONLY by ``LiveAdapter.cancel_order`` for an unknown-state entry (an
    ambiguous post) the venue could not resolve: the adapter holds it (HALTED,
    nothing re-sent for it) and has already logged the rate-limited ERROR
    ``live_order_state_unknown_held``. Callers keep the order's record, place no
    replacement and retry the cancel on a later bar; the run does not end.

    Every other unconfirmed cancel is still ``cancel_order() is False``, which
    ``TradingEngine`` turns into a fail-loud ``RuntimeError``. Not an
    ``ExecutionError``/``RuntimeError`` subclass, so no broader handler absorbs it.
    """

    code: ClassVar[str] = "OrderCancelHeld"

    def __init__(self, order_id: str, instrument_id: str, quantity: Decimal) -> None:
        super().__init__(f"cancel of {order_id} on {instrument_id} held: venue state unresolved")
        self.order_id = order_id
        self.instrument_id = instrument_id
        self.quantity = quantity
