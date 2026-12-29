"""Read-only views over a book of resting orders (exchange-client refactor, stage 2)."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from typing import Callable, Dict, Optional, Sequence, Tuple

from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import PositionBasis


def matches_cancel(
    order: PendingOrder,
    instrument_id: str,
    order_type: Optional[SignalOrderType],
    direction_positive: Optional[bool],
) -> bool:
    """Check if an order matches cancel criteria."""
    if order.instrument_id != instrument_id:
        return False
    if order_type is not None and order.order_type != order_type:
        return False
    if direction_positive is not None:
        if direction_positive and order.quantity <= 0:
            return False
        if not direction_positive and order.quantity >= 0:
            return False
    return True


def find_for_cancel(
    orders: Sequence[PendingOrder],
    instrument_id: str,
    order_type: Optional[SignalOrderType] = None,
    direction_positive: Optional[bool] = None,
    order_filter: Optional[Callable[[PendingOrder], bool]] = None,
) -> list[PendingOrder]:
    """Return orders matching cancel criteria."""
    return [
        o
        for o in orders
        if matches_cancel(o, instrument_id, order_type, direction_positive)
        and (order_filter is None or order_filter(o))
    ]


def position_basis(
    orders: Sequence[PendingOrder],
    instrument_id: str,
    portfolio: Portfolio,
    as_of: datetime,
    *,
    exclude_predicates: Sequence[Tuple[SignalOrderType, Optional[bool]]] = (),
) -> PositionBasis:
    """Build the authoritative ``PositionBasis``, fresh at call time (never cached).

    ``in_flight_quantity`` counts ONLY unconditional commitments (MARKET orders): netting a
    price-contingent LIMIT or STOP would size for a fill that may never happen.
    ``exclude_predicates`` ``(order_type, direction_positive)``, evaluated with the same
    ``matches_cancel`` as the real cancels, drop a stale MARKET order this signal is about to
    supersede. The ``reduce_only`` check is a second guard.
    """
    position = portfolio.get_position(instrument_id)
    settled_quantity = position.quantity if position is not None else Decimal("0")
    in_flight_quantity = Decimal("0")
    for order in orders:
        if (
            order.instrument_id != instrument_id
            or order.reduce_only
            or order.order_type != SignalOrderType.MARKET
        ):
            continue
        if any(
            matches_cancel(order, instrument_id, order_type, direction_positive)
            for order_type, direction_positive in exclude_predicates
        ):
            continue
        in_flight_quantity += order.quantity
    committed_quantity = settled_quantity + in_flight_quantity
    return PositionBasis(
        instrument_id=instrument_id,
        settled_quantity=settled_quantity,
        in_flight_quantity=in_flight_quantity,
        committed_quantity=committed_quantity,
        equity=portfolio.total_equity,
        as_of=as_of,
    )


def enters_before_stop(order: PendingOrder, stop_price: Decimal) -> bool:
    """Whether ``order`` is an entry limit that a price going to ``stop_price`` meets before
    the stop that would exit it. At one price the stop goes first."""
    if order.order_type is not SignalOrderType.LIMIT or order.limit_price is None:
        return False
    if order.quantity > 0:
        return order.limit_price > stop_price
    return order.limit_price < stop_price


def _turning_limit_quantity(
    basis: PositionBasis,
    orders: Sequence[PendingOrder],
    stop_price: Decimal,
    last_price: Decimal,
) -> Optional[Decimal]:
    """Signed quantity of waiting non-reduce-only LIMIT orders that turn ``basis.settled_quantity``
    to the opposite side, when ``stop_price`` protects that post-turn side."""
    settled = basis.settled_quantity
    if (
        settled == 0
        or settled * basis.committed_quantity <= 0
        or (last_price - stop_price) * settled >= 0
    ):
        return None
    turning = sum(
        (
            order.quantity
            for order in orders
            if order.instrument_id == basis.instrument_id
            and order.order_type is SignalOrderType.LIMIT
            and not order.reduce_only
            and order.quantity * settled < 0
        ),
        Decimal("0"),
    )
    if (settled + turning) * settled >= 0:
        return None
    return turning


def stop_waits_for_limit_turn(
    basis: PositionBasis,
    orders: Sequence[PendingOrder],
    stop_price: Decimal,
    last_price: Decimal,
) -> bool:
    """Whether ``stop_price`` protects the post-turn side of a waiting LIMIT turn."""
    return _turning_limit_quantity(basis, orders, stop_price, last_price) is not None


def stop_basis(
    basis: PositionBasis,
    orders: Sequence[PendingOrder],
    stop_price: Decimal,
    last_price: Decimal,
    *,
    to_flat: bool = True,
) -> PositionBasis:
    """``basis`` as a stop needs it: when ``to_flat`` is set, waiting entry limits in ``orders``
    count as in flight at any price because the open may fill one beyond the stop. The stop still
    exits no more than is held when it triggers.

    A market order that reduces or turns the position does not make an old-side stop smaller (or
    flip its sign); at a price that protects the side after a turn, the stop is sized for the
    post-turn position, including any waiting turning LIMIT in ``orders``."""
    reduces = basis.settled_quantity * basis.in_flight_quantity < 0
    keeps_side = basis.settled_quantity * basis.committed_quantity > 0
    on_old_side = (last_price - stop_price) * basis.settled_quantity > 0
    if reduces and ((on_old_side and not keeps_side) or (to_flat and (keeps_side or on_old_side))):
        basis = replace(
            basis, in_flight_quantity=Decimal("0"), committed_quantity=basis.settled_quantity
        )
    turning = _turning_limit_quantity(basis, orders, stop_price, last_price)
    if turning is not None:
        return replace(
            basis,
            in_flight_quantity=turning,
            committed_quantity=basis.settled_quantity + turning,
        )
    if not to_flat:
        return basis
    side = basis.committed_quantity or last_price - stop_price
    entering = sum(
        (
            order.quantity
            for order in orders
            if order.instrument_id == basis.instrument_id
            and order.order_type is SignalOrderType.LIMIT
            and not order.reduce_only
            and order.quantity * side > 0
        ),
        Decimal("0"),
    )
    return replace(
        basis,
        in_flight_quantity=basis.in_flight_quantity + entering,
        committed_quantity=basis.committed_quantity + entering,
    )


def in_flight_market_quantities(
    orders: Sequence[PendingOrder], *, excluding_instrument: str
) -> Dict[str, Decimal]:
    """Signed in-flight MARKET quantity per instrument other than
    ``excluding_instrument`` (the same orders ``position_basis`` counts), for
    book-wide pre-trade admission."""
    quantities: Dict[str, Decimal] = {}
    for order in orders:
        if (
            order.instrument_id == excluding_instrument
            or order.reduce_only
            or order.order_type != SignalOrderType.MARKET
        ):
            continue
        quantities[order.instrument_id] = (
            quantities.get(order.instrument_id, Decimal("0")) + order.quantity
        )
    return quantities


def in_flight_limit_entries(
    orders: Sequence[PendingOrder], *, excluding_instrument: str
) -> Dict[str, Tuple[Decimal, Decimal]]:
    """Resting non-reduce-only LIMIT quantity per other instrument as
    ``(long_quantity, short_quantity)``. Admission-only: a LIMIT may fill, so
    it counts as exposure for the book-wide caps; ``position_basis`` (sizing)
    deliberately ignores LIMIT orders."""
    entries: Dict[str, Tuple[Decimal, Decimal]] = {}
    for order in orders:
        if (
            order.instrument_id == excluding_instrument
            or order.reduce_only
            or order.order_type != SignalOrderType.LIMIT
        ):
            continue
        long_qty, short_qty = entries.get(order.instrument_id, (Decimal("0"), Decimal("0")))
        if order.quantity > 0:
            long_qty += order.quantity
        else:
            short_qty -= order.quantity
        entries[order.instrument_id] = (long_qty, short_qty)
    return entries
