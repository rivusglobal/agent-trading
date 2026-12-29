"""Explicit JSON codec allowlist for backtest continuation state."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import fields, is_dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from enum import Enum
from typing import Any, Final

from rivus.core.backtesting.bar_snapshot import (
    BarSnapshot,
    PendingOrderSnapshot,
    ProtectiveStopSnapshot,
)
from rivus.core.backtesting.run.errors import BacktestCheckpointInvalidError
from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Portfolio, Position, Trade
from rivus.core.contracts.protective_exit import ProtectiveExitParams, ProtectiveExitState
from rivus.core.contracts.signal import CancelSide, Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import TimestampSemantic
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.book_plugins import book_snapshot_type
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.types import LifeEndSource
from rivus.core.prediction_markets.discovery.prediction_contract_serialization import (
    EVENT_URL_COLUMN,
)

# Bar fields added after checkpoint schema 2, per dataclass.
# Decoding an older checkpoint fills them with NaN; any other field-set mismatch still raises.
_FIELDS_ADDED_WITH_NAN_DEFAULT = {
    "Bar": frozenset({"buy_volume", "sell_volume", "price_scale_factor"})
}
# Fields added after checkpoint schema 2 with plain JSON defaults (kept readable across rollouts).
_FIELDS_ADDED_WITH_DEFAULT: Final[dict[str, dict[str, object]]] = {
    "BarSnapshot": {"protective_stops": []},
    "Signal": {"post_only": False, "cancel_side": None},
    "PendingOrder": {
        "post_only": False,
        "triggered_at": None,
        "is_marketable": None,
        "target": None,
        "signal_bar_price": None,
    },
    "ProtectiveExitState": {"decided_exit": None},
    "Trade": {"is_maker": None, "ordered_quantity": None},
}

_LAZY_DATACLASS_LOADERS: Final[dict[str, Callable[[], type[Any]]]] = {
    "L2Snapshot": book_snapshot_type,
}

_DATACLASS_NAMES = frozenset(
    {
        "Bar",
        "BarSnapshot",
        "L2Snapshot",
        "PendingOrder",
        "PendingOrderSnapshot",
        "Portfolio",
        "Position",
        "PredictionContractSpec",
        "ProtectiveExitParams",
        "ProtectiveExitState",
        "ProtectiveStopSnapshot",
        "Signal",
        "Trade",
    }
)
_ENUM_NAMES = frozenset(
    {
        "CancelSide",
        "Frequency",
        "LifeEndSource",
        "SignalOrderType",
        "SignalType",
        "TimestampSemantic",
    }
)

# (dataclass, field, stored key): a field renamed in memory whose checkpoints keep the stored key.
_STORED_FIELD_KEYS: Final = (("PredictionContractSpec", "event_url", EVENT_URL_COLUMN),)

_UNHANDLED = object()


def _stored_key(type_name: str, field_name: str) -> str:
    for owner, name, stored in _STORED_FIELD_KEYS:
        if (owner, name) == (type_name, field_name):
            return stored
    return field_name


def _field_name(type_name: str, stored_key: str) -> str:
    for owner, name, stored in _STORED_FIELD_KEYS:
        if (owner, stored) == (type_name, stored_key):
            return name
    return stored_key


def _encode_atom(value: object) -> object:
    """Encode enums, scalars and temporal/decimal values; ``_UNHANDLED`` for anything else."""
    # Enum must be checked BEFORE the plain-type shortcut below: every enum in
    # this codebase is declared `(str, Enum)`, so an enum member also passes
    # `isinstance(value, str)`. Checking the plain-type branch first would
    # silently encode it as a bare string, losing the "$enum" tag -- decode
    # would then hand back a raw `str` instead of the enum singleton, which
    # compares `==` (still true, since the enum subclasses `str`) but not
    # `is` -- any restored-from-checkpoint code path doing an identity check
    # against an enum member would then always take its `else` branch.
    if isinstance(value, Enum):
        name = type(value).__name__
        if name not in _ENUM_NAMES:
            raise TypeError(f"checkpoint enum type {name!r} is not allowlisted")
        return {"$enum": name, "value": value.value}
    if isinstance(value, float) and not math.isfinite(value):
        # NaN is a legitimate Bar.quote_volume/base_volume/vwap value (meaning
        # "source did not carry it"), but raw non-finite floats are not JSON-safe.
        return {"$float": repr(value)}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise TypeError("checkpoint Decimal values must be finite")
        return {"$decimal": str(value)}
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise TypeError("checkpoint datetimes must be timezone-aware")
        return {"$datetime": value.isoformat()}
    if isinstance(value, date):
        return {"$date": value.isoformat()}
    if isinstance(value, timedelta):
        return {"$timedelta_us": value // timedelta(microseconds=1)}
    return _UNHANDLED


def _encode_container(value: object) -> object:
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("checkpoint mappings must have string keys")
        return {key: encode_checkpoint_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [encode_checkpoint_value(item) for item in value]
    if isinstance(value, tuple):
        return {"$tuple": [encode_checkpoint_value(item) for item in value]}
    if isinstance(value, (set, frozenset)):
        encoded = [encode_checkpoint_value(item) for item in value]
        return {"$set": sorted(encoded, key=repr)}
    raise TypeError(f"checkpoint value type {type(value).__name__!r} is not supported")


def encode_checkpoint_value(value: object) -> object:
    encoded = _encode_atom(value)
    if encoded is not _UNHANDLED:
        return encoded
    if is_dataclass(value) and not isinstance(value, type):
        name = type(value).__name__
        if name not in _DATACLASS_NAMES:
            raise TypeError(f"checkpoint dataclass type {name!r} is not allowlisted")
        defaults = _FIELDS_ADDED_WITH_DEFAULT.get(name)
        encoded_fields: dict[str, object] = {}
        for item in fields(value):
            field_val = getattr(value, item.name)
            if defaults is not None and item.name in defaults:
                default = defaults[item.name]
                if type(field_val) is type(default) and field_val == default:
                    continue
            encoded_fields[_stored_key(name, item.name)] = encode_checkpoint_value(field_val)
        return {"$type": name, "fields": encoded_fields}
    return _encode_container(value)


def _registries() -> tuple[dict[str, type[Any]], dict[str, type[Enum]]]:

    dataclasses: dict[str, type[Any]] = {}
    for cls in (
        Bar,
        BarSnapshot,
        PendingOrder,
        PendingOrderSnapshot,
        Portfolio,
        Position,
        PredictionContractSpec,
        ProtectiveExitParams,
        ProtectiveExitState,
        ProtectiveStopSnapshot,
        Signal,
        Trade,
    ):
        dataclasses[cls.__name__] = cls
    enums: dict[str, type[Enum]] = {}
    for enum_cls in (
        CancelSide,
        Frequency,
        LifeEndSource,
        SignalOrderType,
        SignalType,
        TimestampSemantic,
    ):
        enums[enum_cls.__name__] = enum_cls
    return dataclasses, enums


def _decode_float(value: dict[str, Any]) -> object:
    if set(value) != {"$float"} or value["$float"] not in ("nan", "inf", "-inf"):
        raise ValueError("invalid non-finite float checkpoint encoding")
    return float(value["$float"])


def _decode_decimal(value: dict[str, Any]) -> object:
    if set(value) != {"$decimal"}:
        raise ValueError("invalid Decimal checkpoint encoding")
    try:
        decimal_result = Decimal(value["$decimal"])
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise ValueError("invalid Decimal checkpoint encoding") from exc
    if not decimal_result.is_finite():
        raise ValueError("checkpoint Decimal values must be finite")
    return decimal_result


def _decode_datetime(value: dict[str, Any]) -> object:
    if set(value) != {"$datetime"}:
        raise ValueError("invalid datetime checkpoint encoding")
    result = datetime.fromisoformat(value["$datetime"])
    if result.tzinfo is None:
        raise ValueError("checkpoint datetime must be timezone-aware")
    return result


def _decode_date(value: dict[str, Any]) -> object:
    if set(value) != {"$date"}:
        raise ValueError("invalid date checkpoint encoding")
    return date.fromisoformat(value["$date"])


def _decode_timedelta(value: dict[str, Any]) -> object:
    if set(value) != {"$timedelta_us"} or type(value["$timedelta_us"]) is not int:
        raise ValueError("invalid timedelta checkpoint encoding")
    return timedelta(microseconds=value["$timedelta_us"])


def _decode_tuple(value: dict[str, Any]) -> object:
    if set(value) != {"$tuple"} or not isinstance(value["$tuple"], list):
        raise ValueError("invalid tuple checkpoint encoding")
    return tuple(decode_checkpoint_value(item) for item in value["$tuple"])


def _decode_set(value: dict[str, Any]) -> object:
    if set(value) != {"$set"} or not isinstance(value["$set"], list):
        raise ValueError("invalid set checkpoint encoding")
    return set(decode_checkpoint_value(item) for item in value["$set"])


def _decode_enum(value: dict[str, Any]) -> object:
    _, enums = _registries()
    if set(value) != {"$enum", "value"} or value["$enum"] not in enums:
        raise ValueError("invalid or unknown checkpoint enum encoding")
    return enums[value["$enum"]](value["value"])


def _decode_dataclass(value: dict[str, Any]) -> object:
    dataclasses, _ = _registries()
    if set(value) != {"$type", "fields"}:
        raise ValueError("invalid or unknown checkpoint dataclass encoding")
    type_name = value["$type"]
    if type_name in dataclasses:
        cls = dataclasses[type_name]
    elif type_name in _LAZY_DATACLASS_LOADERS:
        cls = _LAZY_DATACLASS_LOADERS[type_name]()
    else:
        raise ValueError("invalid or unknown checkpoint dataclass encoding")
    raw_fields = value["fields"]
    if isinstance(raw_fields, dict):
        return _build_dataclass(type_name, cls, raw_fields)
    raise ValueError("checkpoint dataclass fields must be an object")


def _build_dataclass(type_name: str, cls: type[Any], raw_fields: dict[str, Any]) -> object:
    expected = {item.name for item in fields(cls)}
    raw_fields = {_field_name(type_name, key): item for key, item in raw_fields.items()}
    # A checkpoint written before these fields existed lacks them; they were added with a
    # NaN "not carried" default, which is exactly what such a checkpoint's bars held.
    absent_new = _FIELDS_ADDED_WITH_NAN_DEFAULT.get(cls.__name__, frozenset()) - set(raw_fields)
    raw_fields = raw_fields | {name: {"$float": "nan"} for name in absent_new}
    defaults = _FIELDS_ADDED_WITH_DEFAULT.get(cls.__name__)
    if defaults is not None:
        raw_fields = {
            **{name: val for name, val in defaults.items() if name not in raw_fields},
            **raw_fields,
        }
    if set(raw_fields) != expected:
        raise ValueError(f"checkpoint {type_name} fields do not match schema")
    return cls(**{key: decode_checkpoint_value(item) for key, item in raw_fields.items()})


# Tag precedence is the order of this table: the first tag present in a mapping decides.
_TAG_DECODERS: tuple[tuple[str, Callable[[dict[str, Any]], object]], ...] = (
    ("$float", _decode_float),
    ("$decimal", _decode_decimal),
    ("$datetime", _decode_datetime),
    ("$date", _decode_date),
    ("$timedelta_us", _decode_timedelta),
    ("$tuple", _decode_tuple),
    ("$set", _decode_set),
    ("$enum", _decode_enum),
    ("$type", _decode_dataclass),
)


def decode_checkpoint_value(value: object) -> object:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, list):
        return [decode_checkpoint_value(item) for item in value]
    if not isinstance(value, dict):
        raise BacktestCheckpointInvalidError("checkpoint value must be JSON-safe")
    for tag, decoder in _TAG_DECODERS:
        if tag in value:
            return decoder(value)
    _registries()
    return {key: decode_checkpoint_value(item) for key, item in value.items()}
