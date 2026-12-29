"""Pre-trade admission: clip an order's exposure-increasing part to the book's room.

Pure function of the order and the book. Only the part of an order that grows
|position| is limited; the closing leg of a reduce or of a sign flip is never
clipped. The allowed increase is ``min(leverage_room, cash_room, cost_room)``
(each floored at 0). Clipping is order-dependent within a step: the caller
admits legs against the book as it stands, MARKET reductions first, then in signal order.

Conservative choices: the cash room treats the opening leg of a short as
consuming cash and counts no sale proceeds or in-flight sells as credit, except
the closing leg of the same order. A
stale in-flight MARKET order on the same instrument survives a clip to zero
(the order is suppressed, so nothing supersedes it).
"""

import logging
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal, localcontext
from typing import List, Optional, Tuple

from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.strategies.pipeline.constraint_resolver import (
    AdjustmentLayer,
    ConstraintAdjustment,
)
from rivus.core.trading.engine.collateral_mode import CollateralMode
from rivus.core.trading.engine.constant import (
    ADMISSION_NOTIONAL_TOLERANCE,
    ADMISSION_PRECISION,
    ADMISSION_QUANTITY_QUANTUM,
    PRE_TRADE_LIMIT_CLAMP_CODE,
)
from rivus.core.trading.engine.risk.pre_trade_limits import PreTradeLimits
from rivus.core.trading.engine.types import AdmissionVerdict

logger = logging.getLogger(__name__)

ZERO = Decimal("0")
ONE = Decimal("1")


def is_binary_prediction_instrument(instrument_id: str) -> bool:
    """A binary that settles at 0 or 1, so a short's worst loss per share is ``1 - price``
    (YES -> 1), not ``price``."""
    return require_venue_descriptors().is_binary_settlement(instrument_id)


def exposure_unit(quantity: Decimal, price: Decimal, binary: bool) -> Decimal:
    """Per-share exposure of a position of the sign of ``quantity``: the worst-case
    collateral for a binary short, the mark price otherwise. A binary price outside
    [0, 1] is a bad mark, not a tradable quote: it would make the short's collateral
    negative and admit it unclipped, so it is refused loudly."""
    if binary and not (price.is_finite() and ZERO <= price <= ONE):
        raise BinaryPriceOutOfRangeError(f"binary instrument price {price} is outside [0, 1]")
    return ONE - price if binary and quantity < 0 else price


class BinaryPriceOutOfRangeError(ValueError):
    """A binary instrument's price is non-finite or outside [0, 1]."""


def _text(value: Decimal) -> str:
    return format(value.normalize(), "f")


def _cost_basis(
    settled_quantity: Decimal,
    entry_price: Optional[Decimal],
    in_flight_quantity: Decimal,
    price: Decimal,
    binary: bool = False,
) -> Decimal:
    """Cost of the same-side holding an increase would add to: settled quantity at
    its average entry price plus same-side in-flight notional at the sizing price
    (an opposing in-flight order reduces it at the entry price)."""
    if settled_quantity == 0:
        return abs(in_flight_quantity) * exposure_unit(in_flight_quantity, price, binary)
    if entry_price is None:
        raise ValueError("entry_price is required when settled_quantity is non-zero")
    entry_unit = exposure_unit(settled_quantity, entry_price, binary)
    settled_cost = abs(settled_quantity) * entry_unit
    if in_flight_quantity * settled_quantity >= 0:
        return settled_cost + abs(in_flight_quantity) * exposure_unit(
            settled_quantity, price, binary
        )
    return max(settled_cost - abs(in_flight_quantity) * entry_unit, ZERO)


@dataclass(frozen=True)
class AdmissionOrder:
    """The order being admitted: ``quantity`` is signed, ``price`` the sizing price."""

    instrument_id: str
    quantity: Decimal
    price: Decimal


@dataclass(frozen=True)
class AdmissionBook:
    """The book an order is admitted against (see :func:`admit_order` for each field)."""

    equity: Decimal
    cash: Decimal
    settled_quantity: Decimal
    entry_price: Optional[Decimal]
    in_flight_quantity: Decimal
    other_gross: Decimal
    other_in_flight_buy_notional: Decimal
    cost_rate: Decimal


def _admit_long_only_sell(order: AdmissionOrder, book: AdmissionBook) -> AdmissionVerdict:
    """Enforce ``allow_short=False`` on a sell order using settled shares only.

    Unfilled in-flight buys cannot back a sell when shorting is disallowed, while
    already in-flight sells consume part of the settled long room.
    """
    sellable_long = max(book.settled_quantity - max(-book.in_flight_quantity, ZERO), ZERO)
    short_closing = min(abs(order.quantity), sellable_long)
    short_opening = abs(order.quantity) - short_closing
    if short_opening <= 0:
        return AdmissionVerdict(order.quantity, None)
    binary = is_binary_prediction_instrument(order.instrument_id)
    open_unit = exposure_unit(order.quantity, order.price, binary)
    requested_notional = short_opening * open_unit
    admitted_quantity = ZERO if short_closing == 0 else -short_closing
    adjustment = ConstraintAdjustment(
        code=PRE_TRADE_LIMIT_CLAMP_CODE,
        constraint="pre_trade_limits.allow_short",
        requested=_text(requested_notional),
        applied=_text(ZERO),
        reason=(
            f"{order.instrument_id}: short opening of {_text(requested_notional)} "
            "blocked (allow_short=False)"
        ),
        layer=AdjustmentLayer.ENGINE,
    )
    logger.warning(
        "pre_trade_limit_clipped",
        extra={
            "instrument_id": order.instrument_id,
            "binding_limit": "allow_short",
            "requested_quantity": _text(order.quantity),
            "admitted_quantity": _text(admitted_quantity),
            "requested_increase_notional": _text(requested_notional),
            "admitted_increase_notional": _text(ZERO),
        },
    )
    return AdmissionVerdict(admitted_quantity, adjustment)


def admit_order(
    limits: Optional[PreTradeLimits],
    order: AdmissionOrder,
    book: AdmissionBook,
    position_cap_usd: Optional[Decimal] = None,
) -> AdmissionVerdict:
    """Clip ``quantity`` (signed) so its increasing part fits the book's room.

    ``equity`` is decision-time equity. ``other_gross`` is the gross notional of
    every other instrument (settled plus in-flight MARKET), and
    ``other_in_flight_buy_notional`` their in-flight buy debits not yet in
    ``cash``. In-flight credits are never counted. ``cost_rate`` is the estimated
    fee plus slippage fraction reserved inside available cash.

    ``limits`` None applies only ``position_cap_usd`` (``max_position_usd``): the
    instrument's cost basis, in quote currency, may not exceed it.
    A short on a 0/1 binary is valued at its worst-case loss ``(1 - price)`` per share.
    """
    if limits is not None and not limits.allow_short and order.quantity < 0:
        return _admit_long_only_sell(order, book)

    committed = book.settled_quantity + book.in_flight_quantity

    opposing = committed * order.quantity < 0
    closing_quantity = min(abs(order.quantity), abs(committed)) if opposing else ZERO
    increase_quantity = abs(order.quantity) - closing_quantity
    if increase_quantity == 0:
        return AdmissionVerdict(order.quantity, None)

    binary = is_binary_prediction_instrument(order.instrument_id)
    held_unit = exposure_unit(committed, order.price, binary)
    open_unit = exposure_unit(order.quantity, order.price, binary)
    gross_after_closing = book.other_gross + (abs(committed) - closing_quantity) * held_unit
    rooms: List[Tuple[str, Decimal]] = []
    if limits is not None:
        if limits.collateral is CollateralMode.FULLY_COLLATERALIZED:
            # What the closing leg of a flip frees (selling a long) or spends (covering a
            # short), net of costs, is there for the opening leg of the same order.
            closing_notional = closing_quantity * order.price
            closing_cash = -closing_notional.copy_sign(order.quantity) if closing_quantity else ZERO
            available = (
                book.cash
                + closing_cash
                - closing_notional * book.cost_rate
                - limits.cash_floor
                - book.other_in_flight_buy_notional
                - max(book.in_flight_quantity, ZERO) * order.price
            )  # in-flight buys only: a binary short's collateral is the opening leg's own
            rooms.append(("cash_floor", available / (ONE + book.cost_rate)))
        # After cash: an exact tie between the two rooms is named as cash.
        rooms.append(
            ("max_gross_leverage", limits.max_gross_leverage * book.equity - gross_after_closing)
        )
    if (
        limits is not None
        and limits.instrument_loss_bound_pct is not None
        and closing_quantity == 0
        and book.settled_quantity != 0
        and book.entry_price is not None
    ):
        # Opt-in averaging-down bound: unrealised pnl is linear in price for a long and a short.
        unrealised_loss = -(order.price - book.entry_price) * book.settled_quantity
        if unrealised_loss > limits.instrument_loss_bound_pct * book.equity:
            rooms.append(("instrument_loss_bound_pct", ZERO))
    caps: List[Tuple[str, Decimal]] = []
    if limits is not None and limits.instrument_cost_cap_pct is not None:
        caps.append(("instrument_cost_cap_pct", limits.instrument_cost_cap_pct * book.equity))
    if position_cap_usd is not None:
        caps.append(("max_position_usd", position_cap_usd))
    if caps:
        cost_now = (
            ZERO
            if closing_quantity > 0
            else _cost_basis(
                book.settled_quantity,
                book.entry_price,
                book.in_flight_quantity,
                order.price,
                binary,
            )
        )
        rooms.extend((name, cap - cost_now) for name, cap in caps)

    binding, allowed = min(rooms, key=lambda named: named[1])
    allowed = max(allowed, ZERO)
    requested_notional = increase_quantity * open_unit
    if requested_notional <= allowed + ADMISSION_NOTIONAL_TOLERANCE:
        return AdmissionVerdict(order.quantity, None)

    with localcontext() as context:
        context.prec = ADMISSION_PRECISION
        admitted_increase = (allowed / open_unit).quantize(
            ADMISSION_QUANTITY_QUANTUM, rounding=ROUND_DOWN
        )
    admitted_notional = admitted_increase * open_unit
    admitted_abs = closing_quantity + admitted_increase
    admitted_quantity = admitted_abs if order.quantity > 0 else -admitted_abs
    adjustment = ConstraintAdjustment(
        code=PRE_TRADE_LIMIT_CLAMP_CODE,
        constraint=f"pre_trade_limits.{binding}",
        requested=_text(requested_notional),
        applied=_text(admitted_notional),
        reason=(
            f"{order.instrument_id}: increase of {_text(requested_notional)} exceeds {binding} room"
        ),
        layer=AdjustmentLayer.ENGINE,
    )
    logger.warning(
        "pre_trade_limit_clipped",
        extra={
            "instrument_id": order.instrument_id,
            "binding_limit": binding,
            "requested_quantity": _text(order.quantity),
            "admitted_quantity": _text(admitted_quantity),
            "requested_increase_notional": _text(requested_notional),
            "admitted_increase_notional": _text(admitted_notional),
        },
    )
    return AdmissionVerdict(admitted_quantity, adjustment)
