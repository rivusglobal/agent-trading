"""Ingest screen for the bar stream producer: what may reach the fold, in one numeric kind.

Everything an event carries is untrusted until it passes here. Types are checked FIRST and
exactly (a subclass or a bool is refused, and no method of an untrusted object is called),
then converted once to the producer's numeric kind, then bounded. A trade that comes out
as a ``(price, size)`` pair carries numeric values, a timestamp and an instrument that the
bar builder and ``SealedBarRecord`` accept (the timestamp is an exact stdlib fixed-offset
datetime no earlier than ``MIN_TRADE_TIMESTAMP`` UTC, so bucketing it cannot overflow, and
within ``MAX_TRADE_PAST_SKEW_SECONDS`` behind and ``MAX_TRADE_FUTURE_SKEW_SECONDS`` ahead of
the producer clock); it is not a guarantee about every other exception the fold could raise.

The event id is not trusted either: it must equal ``MarketEvent.compute_event_id`` of the print's
own instrument, timestamp, type and raw payload (the 16-hex content hash; the payload as the
adapter built it, so ``side`` and ``trade_id`` are inputs and ``100`` is not ``100.0``), else the
print is ``malformed_payload``. The producer dedupes on that id, so a forged id can neither
suppress a different real print nor let one print in under many ids. Only a payload of ``str``
keys and ``str``/``int``/``float``/``Decimal``/``bool``/``None`` values is hashed, so no foreign
``__str__`` runs on the ingest path; any other payload, one with more than
``MAX_TRADE_PAYLOAD_KEYS`` keys, an over-long string, an over-wide int or a non-finite number is
refused, so hashing cannot raise.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Container, Final

from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.market_data.bar_stream.safe_log_text import safe_log_text as safe_log_text
from rivus.core.market_data.bar_stream.shared.bar_producer_constant import (
    MAX_TRADE_DECIMAL_DIGITS,
    MAX_TRADE_FUTURE_SKEW_SECONDS,
    MAX_TRADE_INTEGER_BITS,
    MAX_TRADE_PAST_SKEW_SECONDS,
    MAX_TRADE_PAYLOAD_KEYS,
    MAX_TRADE_PAYLOAD_TEXT_CHARS,
    MAX_TRADE_PRICE,
    MAX_TRADE_SIZE,
    MIN_TRADE_PRICE,
    MIN_TRADE_SIZE,
    MIN_TRADE_TIMESTAMP,
)
from rivus.core.market_data.bar_stream.types import NumericKind, PrintQuarantineReason
from rivus.core.market_data.bars.bar_builder import Numeric

# Exact types only: ``bool`` is not ``int`` here, and a subclass could override anything.
_NUMBER_TYPES: Final = (int, float, Decimal)
# The payload value types ``compute_event_id`` may serialise here (``default=str`` is then inert).
_DECIMAL_PAYLOAD_KEYS: Final = ("price", "size")
_ID_PAYLOAD_VALUE_TYPES: Final = (str, int, float, Decimal, bool, type(None))

_R = PrintQuarantineReason
_PRICE_FAULTS: Final = (_R.PRICE_NOT_A_NUMBER_TYPE, _R.PRICE_NOT_FINITE, _R.PRICE_OUT_OF_RANGE)
_SIZE_FAULTS: Final = (_R.SIZE_NOT_A_NUMBER_TYPE, _R.SIZE_NOT_FINITE, _R.SIZE_OUT_OF_RANGE)


def _bounds(low: float, high: float) -> dict[NumericKind, tuple[Numeric, Numeric]]:
    """The inclusive bounds in each kind, so a Decimal is compared with Decimals exactly."""
    return {
        NumericKind.FLOAT: (low, high),
        NumericKind.DECIMAL: (Decimal(str(low)), Decimal(str(high))),
    }


_PRICE_BOUNDS: Final = _bounds(MIN_TRADE_PRICE, MAX_TRADE_PRICE)
_SIZE_BOUNDS: Final = _bounds(MIN_TRADE_SIZE, MAX_TRADE_SIZE)


def _coerce(
    value: object, kind: NumericKind, faults: tuple[_R, _R, _R]
) -> Numeric | PrintQuarantineReason:
    """Convert once, at the ingest boundary, to the stream's numeric kind.

    ``int -> float/Decimal`` and ``float <-> Decimal`` are legitimate boundary
    conversions: a JSON-decoded feed sends ``100`` for ``100.0``. After this no bucket can
    mix kinds. A Decimal carrying more than ``MAX_TRADE_DECIMAL_DIGITS`` digits is refused
    (not rounded), so an arbitrarily long in-range Decimal is never stored.
    """
    not_a_number, not_finite, out_of_range = faults
    if not isinstance(value, _NUMBER_TYPES) or type(value) not in _NUMBER_TYPES:
        return not_a_number
    if type(value) is int and value.bit_length() > MAX_TRADE_INTEGER_BITS:
        return out_of_range
    if isinstance(value, Decimal):
        if not value.is_finite():
            return not_finite
        if len(value.as_tuple().digits) > MAX_TRADE_DECIMAL_DIGITS:
            return out_of_range
    elif not math.isfinite(value):
        return not_finite
    if kind is NumericKind.FLOAT:
        as_float = float(value)
        underflow = as_float == 0 and value != 0
        return as_float if math.isfinite(as_float) and not underflow else out_of_range
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _hashable_field(key: object, value: object) -> bool:
    """True when ``compute_event_id`` can serialise this payload entry without raising.

    Exact types and bounds are checked first, so the hash never sees a foreign object, an int
    wider than ``MAX_TRADE_INTEGER_BITS`` (``json.dumps`` raises past the int-to-str digit limit),
    a Decimal beyond ``MAX_TRADE_DECIMAL_DIGITS``, a non-finite number or an oversized string.
    """
    if type(key) is not str or len(key) > MAX_TRADE_PAYLOAD_TEXT_CHARS:
        return False
    if type(value) not in _ID_PAYLOAD_VALUE_TYPES:
        return False
    if type(value) is str:
        return len(value) <= MAX_TRADE_PAYLOAD_TEXT_CHARS
    if type(value) is int:
        return value.bit_length() <= MAX_TRADE_INTEGER_BITS
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is Decimal:
        # Only price and size may be Decimal (real feeds send them so). ``default=str`` hashes a
        # Decimal as its text, so in any other field Decimal("1") and "1" would share one id.
        return (
            key in _DECIMAL_PAYLOAD_KEYS
            and value.is_finite()
            and len(value.as_tuple().digits) <= MAX_TRADE_DECIMAL_DIGITS
        )
    return True


def _event_id_matches_content(event: MarketEvent) -> bool:
    """True when ``event.event_id`` is exactly the content hash of the (already screened) print.

    Every payload entry is validated by ``_hashable_field`` before hashing, so
    ``compute_event_id`` cannot raise on the validated shape and no exception is caught.
    """
    payload = event.payload
    if len(payload) > MAX_TRADE_PAYLOAD_KEYS:
        return False
    if not all(_hashable_field(key, value) for key, value in payload.items()):
        return False
    if type(event.event_id) is not str:
        return False
    expected = MarketEvent.compute_event_id(
        event.instrument_id, event.timestamp, event.event_type, payload
    )
    return event.event_id == expected


def _screen_envelope(
    event: MarketEvent, declared_instruments: Container[str], now: datetime
) -> PrintQuarantineReason | None:
    """The reason the event's envelope (instrument, type, payload keys, timestamp) is refused, else
    ``None``."""
    if type(event.instrument_id) is not str:
        return _R.MALFORMED_PAYLOAD
    if event.instrument_id not in declared_instruments:
        return _R.UNKNOWN_INSTRUMENT
    # Exact type first: ``EventType`` is a str Enum, so a plain "trade" or a str subclass with a
    # forged ``__eq__`` would pass ``!=`` and then crash ``compute_event_id`` (``.value``). It is
    # EVENT_TYPE_NOT_TRADE, the same reason a hostile str subclass already got.
    if type(event.event_type) is not EventType or event.event_type != EventType.TRADE:
        return _R.EVENT_TYPE_NOT_TRADE
    payload = event.payload
    if type(payload) is not dict or "price" not in payload or "size" not in payload:
        return _R.MALFORMED_PAYLOAD
    if type(event.timestamp) is not datetime or type(event.timestamp.tzinfo) is not timezone:
        return _R.TIMESTAMP_NOT_AWARE
    if event.timestamp - MIN_TRADE_TIMESTAMP < timedelta(0):  # a timedelta cannot overflow here
        return _R.TIMESTAMP_TOO_FAR_BEHIND
    if event.timestamp < now - timedelta(seconds=MAX_TRADE_PAST_SKEW_SECONDS):
        return _R.TIMESTAMP_TOO_FAR_BEHIND
    if event.timestamp > now + timedelta(seconds=MAX_TRADE_FUTURE_SKEW_SECONDS):
        return _R.TIMESTAMP_TOO_FAR_AHEAD
    return None


def _screen_price(raw: object, kind: NumericKind) -> Numeric | PrintQuarantineReason:
    """The coerced, positive, in-bounds price, else the reason it is refused."""
    price = _coerce(raw, kind, _PRICE_FAULTS)
    if isinstance(price, PrintQuarantineReason):
        return price
    if price <= 0:
        return _R.PRICE_NOT_POSITIVE
    low, high = _PRICE_BOUNDS[kind]
    if not low <= price <= high:
        return _R.PRICE_OUT_OF_RANGE
    return price


def _screen_size(raw: object, kind: NumericKind) -> Numeric | PrintQuarantineReason:
    """The coerced, strictly positive, in-bounds size, else the reason it is refused."""
    size = _coerce(raw, kind, _SIZE_FAULTS)
    if isinstance(size, PrintQuarantineReason):
        return size
    if size < 0:
        return _R.SIZE_NEGATIVE
    if size == 0:
        return _R.SIZE_ZERO
    low, high = _SIZE_BOUNDS[kind]
    if not low <= size <= high:
        return _R.SIZE_OUT_OF_RANGE
    return size


def screen_trade(
    event: MarketEvent,
    declared_instruments: Container[str],
    kind: NumericKind,
    now: datetime,
) -> tuple[Numeric, Numeric] | PrintQuarantineReason:
    """``(price, size)`` in ``kind`` when the event may be folded, else the reason it may not.

    ``now`` is the producer's clock. A trade stamped more than
    ``MAX_TRADE_FUTURE_SKEW_SECONDS`` ahead of it is refused: one such trade would move the
    bar builder's watermark and make every later legitimate trade look late. A trade far in
    the PAST (more than ``MAX_TRADE_PAST_SKEW_SECONDS`` behind it) is refused too: on a fresh
    fold it would open a bogus bucket the next clock seal publishes. A print inside that
    window which the builder rejects as late is counted in
    ``BarDataProducer.late_trades_rejected``. ``now`` must be timezone-aware: a naive
    clock is a configuration error and raises.
    """
    if now.tzinfo is None:
        raise ValueError("the producer clock must be timezone-aware")
    rejected = _screen_envelope(event, declared_instruments, now)
    if rejected is not None:
        return rejected
    payload = event.payload
    price = _screen_price(payload["price"], kind)
    if isinstance(price, PrintQuarantineReason):
        return price
    size = _screen_size(payload["size"], kind)
    if isinstance(size, PrintQuarantineReason):
        return size
    if not _event_id_matches_content(event):
        return _R.MALFORMED_PAYLOAD
    return price, size
