"""Persisted-state records: the errors, serialization and validation shared by the state store
and its callers, with no file I/O. The file-backed ``StateManager`` lives in ``state_manager``."""

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Dict, Optional, Union, cast

from rivus.core.contracts.portfolio import Portfolio, Position, Trade, TradeFillType
from rivus.core.contracts.types import TimestampSemantic
from rivus.core.trading.live.constant import (
    TRADE_FILL_TYPES,
    WAL_DECIMAL_MAX_ABS_ADJUSTED_EXPONENT,
    WAL_DECIMAL_MAX_DIGITS,
    WAL_TRADE_REASON_MAX_CHARS,
)

logger = logging.getLogger(__name__)


# Custom exceptions for StateManager
class StateManagerError(Exception):
    """Base exception for StateManager errors."""

    pass


class StateManagerLockError(StateManagerError):
    """Raised when another instance holds the lock."""

    pass


class DiskSpaceError(StateManagerError):
    """Raised when disk space is insufficient."""

    pass


class WalCorruptionError(StateManagerError):
    """Raised when WAL corruption exceeds threshold."""

    pass


class UnpersistableValueError(StateManagerError, ValueError):
    """Raised when a value cannot be persisted or accepted as a fill: outside the bound the
    readers accept, or a malformed number/timestamp in a stored fill record.

    Refusing at the writer keeps a file the readers would reject (a fill skipped on replay, a
    snapshot that blocks startup) from ever being written. A ``ValueError`` as well, so callers
    that already treat a refused value as ``ValueError`` keep working. ``field`` names the
    offending field; the message never carries its value.
    """

    def __init__(self, field: str, problem: str = "is outside the magnitude that can be persisted"):
        super().__init__(f"Field {field!r} {problem}")
        self.field = field


class StateCorruptionError(StateManagerError):
    """Raised when a persisted state file exists but cannot be parsed.

    Distinct from "file absent" (the normal, silent, nothing-to-recover
    case): a *present* file that fails to parse as valid JSON, or does not
    match the expected schema, means data was lost to disk corruption. That
    must fail startup loudly rather than silently proceed as if the file had
    never been written.
    """

    pass


def _decimal_to_str(value: Decimal) -> str:
    """Convert Decimal to string with consistent formatting."""
    # Normalize and convert to tuple to get sign, digits, exponent
    sign, digits, raw_exp = value.as_tuple()
    exp = cast(int, raw_exp)  # finite only (guarded by _is_replayable)

    # Build the string representation without scientific notation
    if exp >= 0:
        # No decimal point needed, or trailing zeros
        int_part = "".join(str(d) for d in digits) + "0" * exp
        result = int_part if int_part else "0"
    else:
        # Need decimal point
        digits_str = "".join(str(d) for d in digits)
        # Pad with leading zeros if necessary
        if len(digits_str) <= -exp:
            digits_str = "0" * (-exp - len(digits_str) + 1) + digits_str
        # Insert decimal point
        decimal_pos = len(digits_str) + exp
        if decimal_pos <= 0:
            result = "0." + "0" * (-decimal_pos) + digits_str
        else:
            result = digits_str[:decimal_pos] + "." + digits_str[decimal_pos:]

    if sign:
        result = "-" + result

    return result


class DecimalEncoder(json.JSONEncoder):
    """JSON encoder that handles Decimal types with full precision."""

    def default(self, obj: object) -> object:
        if isinstance(obj, Decimal):
            return _decimal_to_str(obj)
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)


def _is_replayable(value: Decimal) -> bool:
    """The ONE bound on a persisted Decimal: finite, bounded exponent, bounded digit count.

    The WAL and snapshot writers and the reader guard share it, so what a writer accepts a reader
    accepts.
    """
    return (
        value.is_finite()
        and abs(value.adjusted()) <= WAL_DECIMAL_MAX_ABS_ADJUSTED_EXPONENT
        and len(value.as_tuple().digits) <= WAL_DECIMAL_MAX_DIGITS
    )


def _normalized_zero(value: Decimal) -> Decimal:
    """A zero carries no magnitude, so ``0E-109`` (a product of float-built zeros) is just 0."""
    return Decimal(0) if value.is_finite() and value == 0 else value


def parse_fill_decimal(raw: object, field: str) -> Decimal:
    """The ONE parser for a number a fill report or stored fill record carries.

    Accepts an int, a float, a Decimal, or an ASCII string ``Decimal`` reads (optional sign and
    surrounding whitespace, a fraction such as ``.5``, an exponent such as ``1e2``); raises
    ``UnpersistableValueError`` (field name only, never the value) for anything else, including
    a bool or container, an underscore string (``0_5`` is 5 to ``Decimal``), a non-ASCII digit
    (``Decimal`` reads Arabic-Indic or fullwidth digits as numbers), a non-finite value, or one
    outside the persistable bound. A zero is normalised. An int is bounded by bit length BEFORE
    ``str()``, which raises past 4300 digits.
    """
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float, Decimal)):
        raise UnpersistableValueError(field, "is not a number")
    if isinstance(raw, int) and raw.bit_length() > WAL_DECIMAL_MAX_DIGITS * 4:
        raise UnpersistableValueError(field)
    text = str(raw).strip()
    if "_" in text or not text.isascii():
        raise UnpersistableValueError(field, "is not a plain decimal number")
    try:
        value = _normalized_zero(Decimal(text))
    except InvalidOperation:
        raise UnpersistableValueError(field, "is not a number") from None
    if not _is_replayable(value):
        raise UnpersistableValueError(field)
    return value


def validate_cash_effect(quantity: Decimal, price: Decimal, fees: Decimal) -> None:
    """Raise unless the notional and the cash it moves are inside the persistable bound.

    Each Decimal of a fill can be in bound while the book value they produce (``-notional -
    fees``, the cash change) is not: ``price`` 1E+100 x ``quantity`` 10 would make a cash the
    snapshot writer refuses. No venue price cap: only the shared bound applies.
    """
    notional = quantity * price
    persisted_decimal(notional, "notional")
    persisted_decimal(-notional - fees, "cash_change")


# The Trade Decimals ``serialize_trade`` refuses on (the non-optional ones); a test pins this
# tuple to the contract so a new core Decimal field cannot be forgotten by the early validation.
CORE_TRADE_DECIMAL_FIELDS: tuple[str, ...] = ("quantity", "price", "fees")


def validate_persistable_trade(trade: Trade) -> None:
    """Raise ``UnpersistableValueError`` if ``save_trade`` would refuse this fill, or if applying
    it would give the book a cash the snapshot writer would refuse."""
    for field in CORE_TRADE_DECIMAL_FIELDS:
        persisted_decimal(getattr(trade, field), field)
    validate_cash_effect(trade.quantity, trade.price, trade.fees)


def persisted_decimal(value: Decimal, field: str) -> str:
    """A Decimal as the persisted string; raises when the readers would reject it.

    A value the writer accepts but a reader refuses is lost (WAL) or blocks startup (snapshot)
    without the caller having been told, so the writer refuses it up front, before any file is
    touched. A zero is normalised first so only a genuinely absurd magnitude can raise.
    """
    value = _normalized_zero(value)
    if not _is_replayable(value):
        raise UnpersistableValueError(field)
    return _decimal_to_str(value)


def _writable_optional_decimal(value: Optional[Decimal], field: str) -> Optional[str]:
    """An optional Trade Decimal as the WAL string, or None (logged) when replay would drop it.

    Metadata must never stop a fill, and an off-contract value must not make replay drop the
    whole fill either, so it is written as absent and the loss is logged.
    """
    if value is None:
        return None
    value = _normalized_zero(value)
    if not _is_replayable(value):
        logger.warning("wal_trade_metadata_dropped", extra={"field": field})
        return None
    return _decimal_to_str(value)


def _writable_fill_type(value: Optional[str]) -> Optional[str]:
    """The Trade's fill_type, or None (logged) when it is off-contract and replay would drop it."""
    if value is not None and value not in TRADE_FILL_TYPES:
        logger.warning("wal_trade_metadata_dropped", extra={"field": "fill_type"})
        return None
    return value


def serialize_trade(trade: Trade) -> Dict[str, object]:
    """Serialize a Trade to a JSON-serializable dict.

    Everything written here replays: a core field the replay would reject raises, optional
    metadata the replay would reject is written as absent (logged).
    """
    return {
        "trade_id": trade.trade_id,
        "instrument_id": trade.instrument_id,
        "timestamp": trade.timestamp.isoformat(),
        "quantity": persisted_decimal(trade.quantity, "quantity"),
        "price": persisted_decimal(trade.price, "price"),
        "fees": persisted_decimal(trade.fees, "fees"),
        # ``is not None``, never truthiness: Decimal("0") is falsy and a real zero must survive.
        "requested_price": _writable_optional_decimal(trade.requested_price, "requested_price"),
        "slippage_bps": _writable_optional_decimal(trade.slippage_bps, "slippage_bps"),
        # Metadata must never stop the append of a real fill: a non-str label (strategy code can
        # set anything) is coerced, and the label is capped here, at the writer, never on replay.
        # ``str.__getitem__``, not ``[:n]``: a str subclass can override __getitem__ and defeat it.
        "reason": (
            str.__getitem__(str(trade.reason), slice(0, WAL_TRADE_REASON_MAX_CHARS))
            if trade.reason is not None
            else None
        ),
        "fill_proportion": _writable_optional_decimal(trade.fill_proportion, "fill_proportion"),
        "fill_type": _writable_fill_type(trade.fill_type),
        "timestamp_semantic": (
            trade.timestamp_semantic.value if trade.timestamp_semantic is not None else None
        ),
        "is_maker": trade.is_maker if type(trade.is_maker) is bool else None,
        "ordered_quantity": _writable_optional_decimal(trade.ordered_quantity, "ordered_quantity"),
    }


def _wal_decimal(data: Mapping[str, object], field: str) -> Decimal:
    """A finite Decimal from a WAL field. The writer emits Decimals as strings only.

    A JSON bool/int/float is corruption (``Decimal(True) == 1``, ``Decimal(1.5)`` is its
    binary expansion) and so is ``NaN``/``Infinity`` (a valid Decimal that poisons the replayed
    book). Both raise a member of ``WAL_LINE_CORRUPTION_ERRORS`` so the line is skipped and
    counted. The messages name the field only, never its value.
    """
    return _checked_decimal(data, field, "WAL")


def _checked_decimal(data: Mapping[str, object], field: str, source: str) -> Decimal:
    """The one guard for a persisted Decimal: a string, finite, bounded exponent and digits.

    ``source`` names where it was read; messages carry the field only.
    """
    raw = data[field]
    if not isinstance(raw, str):
        raise TypeError(f"{source} field {field!r} is not a string")
    if "_" in raw or not raw.isascii():
        raise ValueError(f"{source} field {field!r} is not a plain decimal string")
    value = _normalized_zero(Decimal(raw))
    if not value.is_finite():
        raise ValueError(f"{source} field {field!r} is not finite")
    if not _is_replayable(value):
        raise ValueError(f"{source} field {field!r} is outside the supported magnitude")
    return value


def _persisted_timestamp(data: Mapping[str, object], source: str) -> datetime:
    """The record's ISO timestamp; the message names the field, never ``fromisoformat``'s echo
    of the offending value."""
    raw = data["timestamp"]
    if not isinstance(raw, str):
        raise TypeError(f"{source} field 'timestamp' is not a string")
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        raise ValueError(f"{source} field 'timestamp' is not an ISO timestamp") from None


def _wal_optional_decimal(data: Mapping[str, object], field: str) -> Optional[Decimal]:
    """``None`` when the field is absent or null, else :func:`_wal_decimal`."""
    if data.get(field) is None:
        return None
    return _wal_decimal(data, field)


def _wal_optional_str(data: Mapping[str, object], field: str) -> Optional[str]:
    """``None`` when the field is absent or null, else a string (anything else is corruption)."""
    value = data.get(field)
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"WAL field {field!r} is not a string")
    return value


def _wal_reason(data: Mapping[str, object]) -> Optional[str]:
    """The Trade's label, capped at the writer's limit: the writer never emits more, and a long
    one is truncated rather than rejected so a real fill is never dropped for its label."""
    value = _wal_optional_str(data, "reason")
    return None if value is None else value[:WAL_TRADE_REASON_MAX_CHARS]


def _wal_fill_type(data: Mapping[str, object]) -> Optional[TradeFillType]:
    """The Trade's order path, from the closed set the contract declares."""
    value = _wal_optional_str(data, "fill_type")
    if value is None:
        return None
    if value not in TRADE_FILL_TYPES:
        raise ValueError("WAL field 'fill_type' is not a known fill type")
    return cast(TradeFillType, value)


def _wal_timestamp_semantic(data: Mapping[str, object]) -> Optional[TimestampSemantic]:
    """The Trade's timestamp interpretation; names the field, never the offending value."""
    value = _wal_optional_str(data, "timestamp_semantic")
    if value is None:
        return None
    try:
        return TimestampSemantic(value)
    except ValueError:
        raise ValueError("WAL field 'timestamp_semantic' is not a known semantic") from None


def _wal_optional_bool(data: Mapping[str, object], field: str) -> Optional[bool]:
    """``None`` when the field is absent or null, else a bool (anything else is corruption)."""
    value = data.get(field)
    if value is None:
        return None
    if type(value) is not bool:
        raise TypeError(f"WAL field {field!r} is not a bool")
    return value


def deserialize_trade(data: Mapping[str, object]) -> Trade:
    """Deserialize a dict to a Trade object.

    A line without ``reason`` / ``fill_proportion`` / ``fill_type`` / ``timestamp_semantic`` /
    ``is_maker`` / ``ordered_quantity`` replays with them ``None``.
    """
    return Trade(
        trade_id=str(data["trade_id"]),
        instrument_id=str(data["instrument_id"]),
        timestamp=_persisted_timestamp(data, "WAL"),
        quantity=_wal_decimal(data, "quantity"),
        price=_wal_decimal(data, "price"),
        fees=_wal_decimal(data, "fees") if "fees" in data else Decimal("0"),
        requested_price=_wal_optional_decimal(data, "requested_price"),
        slippage_bps=_wal_optional_decimal(data, "slippage_bps"),
        reason=_wal_reason(data),
        fill_proportion=_wal_optional_decimal(data, "fill_proportion"),
        fill_type=_wal_fill_type(data),
        timestamp_semantic=_wal_timestamp_semantic(data),
        is_maker=_wal_optional_bool(data, "is_maker"),
        ordered_quantity=_wal_optional_decimal(data, "ordered_quantity"),
    )


@dataclass(frozen=True)
class WalSplitEvent:
    """A stock-split adjustment persisted chronologically in ``trades.wal``."""

    instrument_id: str
    ratio: Decimal
    timestamp: datetime


def serialize_split(instrument_id: str, ratio: Decimal, timestamp: datetime) -> Dict[str, object]:
    """Serialize a stock-split event to a JSON-serializable WAL dict."""
    if not isinstance(instrument_id, str) or not instrument_id:
        raise ValueError("split instrument_id must be a non-empty string")
    if not ratio.is_finite() or ratio <= 0:
        raise UnpersistableValueError("ratio", "must be positive and finite")
    return {
        "event_type": "split",
        "instrument_id": instrument_id,
        "ratio": persisted_decimal(ratio, "ratio"),
        "timestamp": timestamp.isoformat(),
    }


def deserialize_wal_event(data: Mapping[str, object]) -> Union[Trade, WalSplitEvent]:
    """Deserialize one ``trades.wal`` line into either a ``Trade`` or ``WalSplitEvent``."""
    if not isinstance(data, Mapping):
        raise TypeError(f"WAL event must be a mapping, got {type(data).__name__}")
    event_type = data.get("event_type")
    if event_type is None:
        return deserialize_trade(data)
    if event_type == "split":
        raw_instrument = data["instrument_id"]
        if not isinstance(raw_instrument, str) or not raw_instrument:
            raise TypeError("WAL field 'instrument_id' must be a non-empty string")
        ratio = _wal_decimal(data, "ratio")
        if ratio <= 0:
            raise ValueError("WAL field 'ratio' must be positive")
        return WalSplitEvent(
            instrument_id=raw_instrument,
            ratio=ratio,
            timestamp=_persisted_timestamp(data, "WAL"),
        )
    raise ValueError(f"WAL field 'event_type' is unknown: {event_type!r}")


def _serialize_position(position: Position) -> Dict[str, object]:
    """Serialize a Position to a JSON-serializable dict."""
    return {
        "instrument_id": position.instrument_id,
        "quantity": persisted_decimal(position.quantity, "quantity"),
        "entry_price": persisted_decimal(position.entry_price, "entry_price"),
        "current_price": persisted_decimal(position.current_price, "current_price"),
        "unrealized_pnl": persisted_decimal(position.unrealized_pnl, "unrealized_pnl"),
        "realized_pnl": persisted_decimal(position.realized_pnl, "realized_pnl"),
    }


def serialize_portfolio(portfolio: Portfolio) -> Dict[str, object]:
    """Serialize a Portfolio to a JSON-serializable dict."""
    return {
        "timestamp": portfolio.timestamp.isoformat(),
        "cash": persisted_decimal(portfolio.cash, "cash"),
        "positions": {k: _serialize_position(v) for k, v in portfolio.positions.items()},
        "account_id": portfolio.account_id,
    }


@dataclass(frozen=True)
class InFlightOrder:
    """A venue submission recorded before it was known to have landed
    (WORKSTREAM F5): persisted so a restarted process can recover the
    (engine_order_id -> client_order_id) link a crash between "sent" and
    "acknowledged" would otherwise lose, and look the order up at the venue
    before the strategy is given the chance to submit a duplicate.

    There is one record per exchange order. ``limit_price`` is ``None`` for a market order,
    ``attempt`` is the sequence number inside the client order id, ``position_before`` is the
    venue position read just before the send, ``exchange_order_id`` is the exchange's own number
    once the answer to the send (or the signed order itself) gave it, and ``engine_order_id`` is
    set on the record of an earlier order that a later one of the same engine order followed.
    ``outside_book`` is what the account held beyond the bot's book when a limit was sent.
    Records of older versions carry none of these."""

    client_order_id: str
    instrument_id: str
    side: str
    quantity: Decimal
    reduce_only: bool
    is_stop_exit: bool = False
    sent_at: Optional[datetime] = None
    limit_price: Optional[Decimal] = None
    attempt: int = 0
    position_before: Optional[Decimal] = None
    exchange_order_id: Optional[str] = None
    engine_order_id: Optional[str] = None
    outside_book: Optional[Decimal] = None


@dataclass(frozen=True)
class SkippedWalLine:
    """One ``trades.wal`` line the replay skipped as corrupt (standing order 13).

    ``raw`` is the line's exact bytes without its newline, kept so ``checkpoint`` can quarantine it
    before the WAL rewrite drops it.
    """

    line_number: int
    exception_class: str
    raw: bytes
