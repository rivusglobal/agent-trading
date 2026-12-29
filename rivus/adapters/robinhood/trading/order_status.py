"""What a Robinhood order answer means (interpretation only, no network;
``mcp_adapter.py`` owns the wire format). Misreading it books fills that never happened.

1. A rejection can arrive inside a 200 (state ``rejected`` / ``failed``, or ``error`` /
   ``reject_reason`` beside a normal-looking order).
2. ``{"accepted": true}`` from cancel is not a cancellation: the order is live until a later
   read says otherwise (``RobinhoodExchangeAdapter.cancel_order`` reads back against
   ``TERMINAL_STATUSES``).
3. An unrecognised state is UNKNOWN, never SUBMITTED; the caller reads the order back.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Any, Final, Mapping, Optional


class RobinhoodOrderStatus(StrEnum):
    """Lifecycle state of one Robinhood order, as this repo reads it."""

    # Taken by the broker, not yet working at the venue.
    SUBMITTED = "submitted"
    # Live at the venue, nothing filled.
    WORKING = "working"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    # The vendor said something this module does not recognise. Never treated
    # as a benign state: the caller must read the order back.
    UNKNOWN = "unknown"


# The vendor's own state vocabulary. Equity, option and exercise states overlap
# and none of them spells a state the others read differently, so one table
# covers them; only the equity subset is reachable from this repo today.
_VENDOR_STATES: Final[Mapping[str, RobinhoodOrderStatus]] = {
    "new": RobinhoodOrderStatus.SUBMITTED,
    "queued": RobinhoodOrderStatus.SUBMITTED,
    "unconfirmed": RobinhoodOrderStatus.SUBMITTED,
    "locating": RobinhoodOrderStatus.SUBMITTED,
    "confirmed": RobinhoodOrderStatus.WORKING,
    "pending_cancelled": RobinhoodOrderStatus.WORKING,
    "partially_filled": RobinhoodOrderStatus.PARTIALLY_FILLED,
    # Terminal at the vendor: the fill it got stays on the row and the rest
    # will never fill, so the lifecycle ends cancelled rather than resting in
    # an open state a reconciler would read forever.
    "partially_filled_rest_cancelled": RobinhoodOrderStatus.CANCELLED,
    "filled": RobinhoodOrderStatus.FILLED,
    "cancelled": RobinhoodOrderStatus.CANCELLED,
    "canceled": RobinhoodOrderStatus.CANCELLED,
    "voided": RobinhoodOrderStatus.CANCELLED,
    "reversed": RobinhoodOrderStatus.CANCELLED,
    "rejected": RobinhoodOrderStatus.REJECTED,
    "locate_failed": RobinhoodOrderStatus.REJECTED,
    # The venue turned the order down and the vendor said so — a venue
    # rejection, not a transport failure.
    "failed": RobinhoodOrderStatus.REJECTED,
}

# States from which nothing further will happen at the venue.
TERMINAL_STATUSES: Final[frozenset[RobinhoodOrderStatus]] = frozenset(
    {
        RobinhoodOrderStatus.FILLED,
        RobinhoodOrderStatus.CANCELLED,
        RobinhoodOrderStatus.REJECTED,
    }
)

_STATE_KEYS: Final[tuple[str, ...]] = ("state", "status")
_ORDER_ID_KEYS: Final[tuple[str, ...]] = ("id", "order_id")
_FILLED_QTY_KEYS: Final[tuple[str, ...]] = ("cumulative_quantity", "processed_quantity")
_FILL_PRICE_KEYS: Final[tuple[str, ...]] = ("average_price", "average_fill_price")
_FEE_KEYS: Final[tuple[str, ...]] = ("fees", "total_fees", "fee")
_FAILURE_KEYS: Final[tuple[str, ...]] = ("error", "detail", "reject_reason", "cancel_reason")


@dataclass(frozen=True)
class RobinhoodOrderRecord:
    """One Robinhood order, as both a placement answer and a listed row spell it."""

    status: RobinhoodOrderStatus
    raw_status: Optional[str]
    vendor_order_id: Optional[str]
    filled_quantity: Decimal
    average_fill_price: Optional[Decimal]
    # Robinhood equities are commission-free and omit the field when nothing
    # was charged, so ``None`` means "the vendor named no fee", which this
    # repo books as zero at the Trade boundary — not a substituted default.
    fees: Optional[Decimal]
    failure_message: Optional[str]


def _first(payload: Mapping[str, Any], keys: tuple[str, ...]) -> object:
    for key in keys:
        value = payload.get(key)
        if value is not None:
            return value
    return None


def _text(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _decimal(value: object) -> Optional[Decimal]:
    """Parse a vendor number, or ``None`` when the vendor named none.

    A value the vendor DID name but that will not parse raises: silently
    reading an unparseable price as "no price" is how a fill gets booked at the
    wrong number.
    """
    if value is None:
        return None
    if isinstance(value, Mapping):
        value = _first(value, ("amount", "total_fee", "total_fees"))
        if value is None:
            return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Robinhood returned an unparseable number: {value!r}") from exc


def _failure_message(payload: Mapping[str, Any]) -> Optional[str]:
    """The vendor's own words for a turned-down order, or None if it took it."""
    error = payload.get("error")
    if isinstance(error, Mapping):
        return _text(error.get("message") or error.get("detail") or error.get("code"))
    errors = payload.get("errors")
    if isinstance(errors, list) and errors:
        first = errors[0]
        if isinstance(first, Mapping):
            return _text(first.get("message") or first.get("detail"))
        return _text(first)
    for key in _FAILURE_KEYS:
        text = _text(payload.get(key))
        if text:
            return text
    return None


def normalize_order_response(payload: Mapping[str, object]) -> RobinhoodOrderRecord:
    """Read one Robinhood order object into a typed record.

    A rejection buried in an otherwise successful body is caught three ways,
    because Robinhood uses all three: an explicit ``success: false``, a state
    the vendor spells ``rejected``/``failed``, and an ``error``/``reject_reason``
    sitting beside a stateless body. The last one is why a missing state plus a
    failure message is REJECTED rather than UNKNOWN.
    Takes the order object itself, with the MCP ``result`` / ``data`` envelope already unwrapped.
    """
    filled = _decimal(_first(payload, _FILLED_QTY_KEYS))
    return RobinhoodOrderRecord(
        status=order_status(payload),
        raw_status=_text(_first(payload, _STATE_KEYS)),
        vendor_order_id=_text(_first(payload, _ORDER_ID_KEYS)),
        filled_quantity=filled if filled is not None else Decimal("0"),
        average_fill_price=_decimal(_first(payload, _FILL_PRICE_KEYS)),
        fees=_decimal(_first(payload, _FEE_KEYS)),
        failure_message=_failure_message(payload),
    )


def order_status(payload: Mapping[str, object]) -> RobinhoodOrderStatus:
    """The order's status alone, read without parsing any number (see
    ``normalize_order_response``)."""
    raw_status = _text(_first(payload, _STATE_KEYS))
    mapped = _VENDOR_STATES.get(raw_status.casefold()) if raw_status else None
    if payload.get("success") is False:
        return RobinhoodOrderStatus.REJECTED
    if mapped is not None:
        return mapped
    if _failure_message(payload) is not None:
        return RobinhoodOrderStatus.REJECTED
    # Either a state nobody here recognises, or no state at all. Both
    # settle nothing — the caller reads the order back.
    return RobinhoodOrderStatus.UNKNOWN


def order_fingerprint(
    *,
    symbol: str,
    side: str,
    quantity: int,
    order_type: str,
    limit_price: Optional[Decimal],
) -> str:
    """What a submitted order and a listed one share when no id links them.

    Robinhood returns no client order id, so an attempt whose response was lost
    is paired back to a broker record by the fields the REQUEST stated and the
    LISTING repeats — and only those. Fields the vendor fills in itself (time in
    force, session, the price it takes from the last trade for a market order)
    are excluded: one side names them and the other does not, so they say
    nothing about whether the two are the same order.

    Two orders alike in every one of these fields are indistinguishable here on
    purpose — the caller settles nothing on an ambiguous pair.
    """
    price = "none" if order_type == "market" or limit_price is None else f"{limit_price:f}"
    return f"{symbol.upper()}|{side.lower()}|{quantity}|{order_type.lower()}|{price}"


def listed_order_fingerprint(row: Mapping[str, object]) -> Optional[str]:
    """The same fingerprint, read off a row of ``get_equity_orders``.

    ``None`` when the row does not state all four of the fields the comparison
    needs — an incomparable row must not be matched, only skipped.

    The request and the answer use two vocabularies for the same fact: a
    request says ``type`` alone, while the order that comes back splits it
    across ``type`` and ``trigger`` (``trigger="immediate"`` for a plain order).
    Only ``market`` and ``limit`` are reachable here, since those are the only
    types ``place_equity_order`` accepts.
    """
    symbol = _text(row.get("symbol"))
    side = _text(row.get("side"))
    quantity = _decimal(_first(row, ("quantity", "asset_quantity")))
    order_type = _text(row.get("type"))
    if symbol is None or side is None or quantity is None or order_type is None:
        return None
    return order_fingerprint(
        symbol=symbol,
        side=side,
        quantity=int(quantity),
        order_type=order_type,
        limit_price=_decimal(_first(row, ("price", "limit_price"))),
    )
