"""Strategy runtime state capture, typed JSON codec, and restart restoration.

Persists a strategy's own schedule and mutable memory (for example ``_last_rebalance_ts``,
bar counters like ``_bar``, chosen picks, nested user-module state dataclasses, or explicit
``RuntimeStatePersisting`` / ``StrategyBase`` continuation state) across paper and live
restarts without using ``pickle`` or dynamic cross-module imports.

For strategies without explicit export/restore hooks, only attributes that mutated relative to
the freshly constructed ``__init__`` baseline (plus attributes added or deleted after
``__init__``) are persisted. That keeps updated ``strategy_params`` effective across a restart
while preserving schedule/counter/memory mutations.
"""

from __future__ import annotations

import io
import json
import logging
import math
import sys
import types
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from enum import Enum, StrEnum
from typing import Callable, Final, Optional

import numpy as np

from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.signal import CancelSide, SignalOrderType, SignalType
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.strategies.pipeline.alpha.scoring import AlphaScoring
from rivus.core.strategies.pipeline.combination_method import CombinationMethod
from rivus.core.strategies.pipeline.order_type import OrderType
from rivus.core.strategies.pipeline.runtime_state import RuntimeStatePersisting
from rivus.core.strategies.pipeline.score_sign import ScoreSign
from rivus.core.strategies.pipeline.side import Side
from rivus.core.trading.live.constant import (
    STRATEGY_STATE_SCHEMA_VERSION,
    WAL_DECIMAL_MAX_ABS_ADJUSTED_EXPONENT,
    WAL_DECIMAL_MAX_DIGITS,
)
from rivus.core.trading.live.state_records import StateCorruptionError

logger = logging.getLogger(__name__)

_MAX_NESTING_DEPTH: Final[int] = 16
_MAX_DEQUE_MAXLEN: Final[int] = 1_000_000
_STRATEGY_BASE_SKIP_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "_evaluation_diagnostics",
        "_signal_cache_buffer",
        "_signal_recording_enabled",
    }
)
_NON_STATE_TYPES: Final[tuple[type[object], ...]] = (
    types.ModuleType,
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
    types.BuiltinMethodType,
    type,
    logging.Logger,
    io.IOBase,
)
_METHOD_DESCRIPTOR_TYPES: Final[tuple[type[object], ...]] = (
    types.FunctionType,
    classmethod,
    staticmethod,
    types.MethodDescriptorType,
    types.BuiltinFunctionType,
)
_SDK_ENUMS: Final[dict[str, type[Enum]]] = {
    cls.__name__: cls
    for cls in (
        AlphaScoring,
        CancelSide,
        CombinationMethod,
        Frequency,
        OrderType,
        ScoreSign,
        Side,
        SignalOrderType,
        SignalType,
    )
}
_UNENCODABLE: Final[object] = object()


class StrategyStateKind(StrEnum):
    """How one strategy instance exports and restores its runtime state."""

    EXPLICIT_RUNTIME = "explicit_runtime"
    EXPLICIT_BACKTEST = "explicit_backtest"
    ATTRIBUTES = "attributes"
    NOOP = "noop"


class _UnencodableValueError(TypeError):
    """Internal signal that a value cannot be serialized into strategy state JSON."""


@dataclass(frozen=True)
class _StrategyModuleScope:
    """The already-loaded module defining the strategy class (never imported dynamically)."""

    module_name: str
    namespace: Mapping[str, object]

    @classmethod
    def for_strategy(cls, strategy: object) -> _StrategyModuleScope:
        module_name = type(strategy).__module__
        module = sys.modules.get(module_name)
        namespace: Mapping[str, object] = vars(module) if module is not None else {}
        return cls(module_name=module_name, namespace=namespace)

    def owns_class(self, candidate: type[object]) -> bool:
        return (
            candidate.__module__ == self.module_name
            and self.namespace.get(candidate.__name__) is candidate
        )

    def resolve_class(self, name: str) -> type[object]:
        candidate = self.namespace.get(name)
        if not isinstance(candidate, type) or not self.owns_class(candidate):
            raise StateCorruptionError(
                f"strategy state references unknown class {name!r} outside module "
                f"{self.module_name!r}"
            )
        if issubclass(candidate, BaseException):
            raise StateCorruptionError(f"strategy state refuses exception class {name!r}")
        return candidate


def _is_mock_object(value: object) -> bool:
    return type(value).__module__ == "unittest.mock"


def _is_non_state_object(value: object) -> bool:
    if isinstance(value, _NON_STATE_TYPES) or _is_mock_object(value):
        return True
    module_name = type(value).__module__
    return module_name in ("_thread", "threading", "multiprocessing", "asyncio")


def _is_explicit_runtime_object(value: object) -> bool:
    return not _is_mock_object(value) and isinstance(value, RuntimeStatePersisting)


def _is_dunder_name(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _validate_attr_name(name: object, *, skip: frozenset[str] = frozenset()) -> str:
    """Reject non-string, non-identifier, dunder, and engine-managed attribute names."""
    if type(name) is not str or not name.isidentifier():
        raise StateCorruptionError(f"invalid strategy state attribute name {name!r}")
    if _is_dunder_name(name):
        raise StateCorruptionError(f"strategy state refuses dunder attribute {name!r}")
    if name in skip:
        raise StateCorruptionError(f"strategy state refuses engine-managed attribute {name!r}")
    return name


def _check_writable_descriptor(target: object, attr_name: str) -> None:
    """Refuse overwriting methods or read-only properties on ``target``."""
    for base in type(target).__mro__:
        if attr_name not in base.__dict__:
            continue
        desc = base.__dict__[attr_name]
        if isinstance(desc, property) and desc.fset is None:
            raise StateCorruptionError(
                f"strategy state cannot restore read-only property {attr_name!r}"
            )
        if isinstance(desc, _METHOD_DESCRIPTOR_TYPES):
            raise StateCorruptionError(
                f"strategy state cannot overwrite method attribute {attr_name!r}"
            )
        break


def _set_validated_attr(
    target: object, name: object, value: object, *, skip: frozenset[str] = frozenset()
) -> None:
    valid = _validate_attr_name(name, skip=skip)
    _check_writable_descriptor(target, valid)
    try:
        setattr(target, valid, value)
    except (AttributeError, TypeError) as exc:
        raise StateCorruptionError(
            f"strategy state cannot set attribute {valid!r} on {type(target).__name__!r}: {exc}"
        ) from exc


def _del_validated_attr(
    target: object, name: object, *, skip: frozenset[str] = frozenset()
) -> None:
    valid = _validate_attr_name(name, skip=skip)
    _check_writable_descriptor(target, valid)
    if valid not in _object_attributes(target, skip=skip):
        return
    try:
        delattr(target, valid)
    except (AttributeError, TypeError) as exc:
        raise StateCorruptionError(
            f"strategy state cannot delete attribute {valid!r} on {type(target).__name__!r}: {exc}"
        ) from exc


def _validate_decimal_bounds(value: Decimal, *, on_decode: bool) -> None:
    err_cls: type[Exception] = StateCorruptionError if on_decode else _UnencodableValueError
    if not value.is_finite():
        raise err_cls("non-finite Decimal in strategy state")
    if abs(value.adjusted()) > WAL_DECIMAL_MAX_ABS_ADJUSTED_EXPONENT:
        raise err_cls("Decimal magnitude exceeds strategy state bound")
    if len(value.as_tuple().digits) > WAL_DECIMAL_MAX_DIGITS:
        raise err_cls("Decimal digit count exceeds strategy state bound")


def _object_attributes(obj: object, *, skip: frozenset[str] = frozenset()) -> dict[str, object]:
    """Read an object's instance attributes (``__dict__`` and ``__slots__``) without probes."""
    attrs: dict[str, object] = {}
    cls = type(obj)
    has_dict = False
    slot_names: list[str] = []
    for base in cls.__mro__:
        base_dict = base.__dict__
        if "__dict__" in base_dict:
            has_dict = True
        raw_slots = base_dict.get("__slots__")
        if isinstance(raw_slots, str):
            slot_names.append(raw_slots)
        elif isinstance(raw_slots, tuple):
            slot_names.extend(item for item in raw_slots if isinstance(item, str))
    if has_dict:
        for name, value in vars(obj).items():
            if not _is_dunder_name(name) and name not in skip:
                attrs[name] = value
    unset_slots: set[str] = set()
    for slot in slot_names:
        if slot in ("__dict__", "__weakref__") or slot in attrs or slot in skip:
            continue
        if _is_dunder_name(slot):
            continue
        try:
            attrs[slot] = getattr(obj, slot)
        except AttributeError:
            unset_slots.add(slot)
    return attrs


def _encode_numpy_scalar(
    value: np.generic,
    scope: _StrategyModuleScope,
    *,
    depth: int,
    seen: frozenset[int],
) -> object:
    if isinstance(value, (np.datetime64, np.timedelta64)) and bool(np.isnat(value)):
        raise _UnencodableValueError("NaT numpy scalar is not serializable")
    return _encode_value(value.item(), scope, depth=depth + 1, seen=seen)


def _encode_datetime_atom(value: datetime) -> dict[str, str]:
    # ``pd.NaT`` subclasses ``datetime`` and satisfies ``value != value``.
    if value != value:
        raise _UnencodableValueError("NaT datetime is not serializable")
    iso = value.isoformat()
    if type(value) is not datetime:
        try:
            datetime.fromisoformat(iso)
        except ValueError as exc:
            raise _UnencodableValueError(f"datetime subclass {type(value).__name__!r}") from exc
    return {"$datetime": iso}


def _encode_timedelta_atom(value: timedelta) -> dict[str, int]:
    if value != value:
        raise _UnencodableValueError("NaT timedelta is not serializable")
    try:
        us = value // timedelta(microseconds=1)
        if type(us) is not int:
            raise _UnencodableValueError("timedelta microseconds must be int")
        timedelta(microseconds=us)
    except (OverflowError, TypeError, ValueError) as exc:
        raise _UnencodableValueError(f"unserializable timedelta: {exc}") from exc
    return {"$timedelta_us": us}


def _encode_atom(
    value: object,
    scope: _StrategyModuleScope,
    *,
    depth: int,
    seen: frozenset[int],
) -> object:
    """Encode primitives, numpy scalars, enums, Decimal and temporal values."""
    # Enum must precede str/int (StrEnum/IntEnum) and np.generic must precede float (np.float64).
    if isinstance(value, Enum):
        return _encode_enum(value, scope, depth=depth + 1, seen=seen)
    if isinstance(value, np.generic):
        return _encode_numpy_scalar(value, scope, depth=depth, seen=seen)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        raw = float(value)
        return {"$float": repr(raw)} if not math.isfinite(raw) else raw
    if isinstance(value, Decimal):
        _validate_decimal_bounds(value, on_decode=False)
        return {"$decimal": str(value)}
    if isinstance(value, datetime):
        return _encode_datetime_atom(value)
    if type(value) is date:
        return {"$date": value.isoformat()}
    if isinstance(value, timedelta):
        return _encode_timedelta_atom(value)
    return _UNENCODABLE


def _encode_enum(
    value: Enum,
    scope: _StrategyModuleScope,
    *,
    depth: int,
    seen: frozenset[int],
) -> dict[str, object]:
    enum_cls = type(value)
    if enum_cls.__name__ in _SDK_ENUMS and _SDK_ENUMS[enum_cls.__name__] is enum_cls:
        return {"$enum": enum_cls.__name__, "value": value.value}
    if scope.owns_class(enum_cls):
        return {
            "$strategy_enum": enum_cls.__name__,
            "value": _encode_value(value.value, scope, depth=depth, seen=seen),
        }
    raise _UnencodableValueError(f"enum {enum_cls.__name__!r} is not serializable")


def _encode_container(
    value: object,
    scope: _StrategyModuleScope,
    *,
    depth: int,
    seen: frozenset[int],
) -> object:
    if isinstance(value, list):
        return [_encode_value(item, scope, depth=depth, seen=seen) for item in value]
    if isinstance(value, tuple):
        return {"$tuple": [_encode_value(item, scope, depth=depth, seen=seen) for item in value]}
    if isinstance(value, set):
        encoded = [_encode_value(item, scope, depth=depth, seen=seen) for item in value]
        return {"$set": sorted(encoded, key=repr)}
    if isinstance(value, frozenset):
        encoded = [_encode_value(item, scope, depth=depth, seen=seen) for item in value]
        return {"$frozenset": sorted(encoded, key=repr)}
    if isinstance(value, deque):
        return {
            "$deque": [_encode_value(item, scope, depth=depth, seen=seen) for item in value],
            "maxlen": value.maxlen,
        }
    if isinstance(value, dict):
        if all(isinstance(k, str) and not k.startswith("$") for k in value):
            return {k: _encode_value(v, scope, depth=depth, seen=seen) for k, v in value.items()}
        return {
            "$dict": [
                [
                    _encode_value(k, scope, depth=depth, seen=seen),
                    _encode_value(v, scope, depth=depth, seen=seen),
                ]
                for k, v in value.items()
            ]
        }
    return _UNENCODABLE


def _encode_strategy_object(
    value: object,
    scope: _StrategyModuleScope,
    *,
    depth: int,
    seen: frozenset[int],
) -> object:
    if _is_non_state_object(value) or isinstance(value, type):
        raise _UnencodableValueError(f"unsupported strategy state type {type(value).__name__!r}")
    cls = type(value)
    if not scope.owns_class(cls):
        raise _UnencodableValueError(f"unsupported strategy state type {cls.__name__!r}")
    if is_dataclass(value):
        encoded_fields = {
            item.name: _encode_value(getattr(value, item.name), scope, depth=depth, seen=seen)
            for item in fields(value)
        }
        return {"$strategy_dataclass": cls.__name__, "fields": encoded_fields}
    encoded_attrs = {
        k: _encode_value(v, scope, depth=depth, seen=seen)
        for k, v in _object_attributes(value).items()
    }
    return {"$strategy_instance": cls.__name__, "attrs": encoded_attrs}


def _encode_value(
    value: object,
    scope: _StrategyModuleScope,
    *,
    depth: int = 0,
    seen: frozenset[int] = frozenset(),
) -> object:
    """Encode a runtime value into strict JSON primitives with explicit type tags."""
    if depth > _MAX_NESTING_DEPTH:
        raise _UnencodableValueError("maximum nesting depth exceeded")
    atom = _encode_atom(value, scope, depth=depth, seen=seen)
    if atom is not _UNENCODABLE:
        return atom
    obj_id = id(value)
    if obj_id in seen:
        raise _UnencodableValueError("cyclic reference in strategy state")
    next_seen = seen | {obj_id}
    next_depth = depth + 1
    container = _encode_container(value, scope, depth=next_depth, seen=next_seen)
    if container is not _UNENCODABLE:
        return container
    return _encode_strategy_object(value, scope, depth=next_depth, seen=next_seen)


def _decode_float(raw: Mapping[str, object], _scope: _StrategyModuleScope, _depth: int) -> object:
    if set(raw) != {"$float"} or raw["$float"] not in ("nan", "inf", "-inf"):
        raise StateCorruptionError("invalid non-finite float in strategy state")
    return float(str(raw["$float"]))


def _decode_decimal(raw: Mapping[str, object], _scope: _StrategyModuleScope, _depth: int) -> object:
    if set(raw) != {"$decimal"} or not isinstance(raw["$decimal"], str):
        raise StateCorruptionError("invalid Decimal in strategy state")
    try:
        result = Decimal(raw["$decimal"])
    except (InvalidOperation, ValueError) as exc:
        raise StateCorruptionError("invalid Decimal in strategy state") from exc
    _validate_decimal_bounds(result, on_decode=True)
    return result


def _decode_datetime(
    raw: Mapping[str, object], _scope: _StrategyModuleScope, _depth: int
) -> object:
    if set(raw) != {"$datetime"} or not isinstance(raw["$datetime"], str):
        raise StateCorruptionError("invalid datetime in strategy state")
    try:
        return datetime.fromisoformat(raw["$datetime"])
    except ValueError as exc:
        raise StateCorruptionError("invalid datetime in strategy state") from exc


def _decode_date(raw: Mapping[str, object], _scope: _StrategyModuleScope, _depth: int) -> object:
    if set(raw) != {"$date"} or not isinstance(raw["$date"], str):
        raise StateCorruptionError("invalid date in strategy state")
    try:
        return date.fromisoformat(raw["$date"])
    except ValueError as exc:
        raise StateCorruptionError("invalid date in strategy state") from exc


def _decode_timedelta(
    raw: Mapping[str, object], _scope: _StrategyModuleScope, _depth: int
) -> object:
    us = raw.get("$timedelta_us")
    if set(raw) != {"$timedelta_us"} or type(us) is not int:
        raise StateCorruptionError("invalid timedelta in strategy state")
    try:
        return timedelta(microseconds=us)
    except OverflowError as exc:
        raise StateCorruptionError("timedelta out of range in strategy state") from exc


def _decode_tuple(raw: Mapping[str, object], scope: _StrategyModuleScope, depth: int) -> object:
    items = raw.get("$tuple")
    if set(raw) != {"$tuple"} or not isinstance(items, list):
        raise StateCorruptionError("invalid tuple in strategy state")
    return tuple(_decode_value(item, scope, depth=depth + 1) for item in items)


def _decode_set(raw: Mapping[str, object], scope: _StrategyModuleScope, depth: int) -> object:
    items = raw.get("$set")
    if set(raw) != {"$set"} or not isinstance(items, list):
        raise StateCorruptionError("invalid set in strategy state")
    try:
        return {_decode_value(item, scope, depth=depth + 1) for item in items}
    except TypeError as exc:
        raise StateCorruptionError("unhashable element in strategy state set") from exc


def _decode_frozenset(raw: Mapping[str, object], scope: _StrategyModuleScope, depth: int) -> object:
    items = raw.get("$frozenset")
    if set(raw) != {"$frozenset"} or not isinstance(items, list):
        raise StateCorruptionError("invalid frozenset in strategy state")
    try:
        return frozenset(_decode_value(item, scope, depth=depth + 1) for item in items)
    except TypeError as exc:
        raise StateCorruptionError("unhashable element in strategy state frozenset") from exc


def _decode_deque(raw: Mapping[str, object], scope: _StrategyModuleScope, depth: int) -> object:
    items = raw.get("$deque")
    maxlen = raw.get("maxlen")
    if set(raw) != {"$deque", "maxlen"} or not isinstance(items, list):
        raise StateCorruptionError("invalid deque in strategy state")
    if maxlen is not None and (type(maxlen) is not int or maxlen < 0 or maxlen > _MAX_DEQUE_MAXLEN):
        raise StateCorruptionError(f"invalid deque maxlen {maxlen!r} in strategy state")
    try:
        return deque((_decode_value(item, scope, depth=depth + 1) for item in items), maxlen=maxlen)
    except (OverflowError, ValueError) as exc:
        raise StateCorruptionError("invalid deque in strategy state") from exc


def _decode_dict(raw: Mapping[str, object], scope: _StrategyModuleScope, depth: int) -> object:
    pairs = raw.get("$dict")
    if set(raw) != {"$dict"} or not isinstance(pairs, list):
        raise StateCorruptionError("invalid dict in strategy state")
    result: dict[object, object] = {}
    for entry in pairs:
        if not isinstance(entry, list) or len(entry) != 2:
            raise StateCorruptionError("invalid dict entry in strategy state")
        key = _decode_value(entry[0], scope, depth=depth + 1)
        val = _decode_value(entry[1], scope, depth=depth + 1)
        try:
            result[key] = val
        except TypeError as exc:
            raise StateCorruptionError("unhashable key in strategy state dict") from exc
    return result


def _decode_sdk_enum(
    raw: Mapping[str, object], _scope: _StrategyModuleScope, _depth: int
) -> object:
    name = raw.get("$enum")
    if set(raw) != {"$enum", "value"} or not isinstance(name, str) or name not in _SDK_ENUMS:
        raise StateCorruptionError(f"unknown SDK enum {name!r} in strategy state")
    try:
        return _SDK_ENUMS[name](raw["value"])
    except (TypeError, ValueError) as exc:
        raise StateCorruptionError(f"invalid enum value for {name!r} in strategy state") from exc


def _decode_strategy_enum(
    raw: Mapping[str, object], scope: _StrategyModuleScope, depth: int
) -> object:
    name = raw.get("$strategy_enum")
    if set(raw) != {"$strategy_enum", "value"} or not isinstance(name, str):
        raise StateCorruptionError("invalid strategy enum in strategy state")
    enum_cls = scope.resolve_class(name)
    if not issubclass(enum_cls, Enum):
        raise StateCorruptionError(f"{name!r} is not an Enum in strategy state")
    try:
        return enum_cls(_decode_value(raw["value"], scope, depth=depth + 1))
    except (TypeError, ValueError) as exc:
        raise StateCorruptionError(f"invalid enum value for {name!r} in strategy state") from exc


def _decode_strategy_dataclass(
    raw: Mapping[str, object], scope: _StrategyModuleScope, depth: int
) -> object:
    name = raw.get("$strategy_dataclass")
    raw_fields = raw.get("fields")
    if (
        set(raw) != {"$strategy_dataclass", "fields"}
        or not isinstance(name, str)
        or not isinstance(raw_fields, dict)
    ):
        raise StateCorruptionError("invalid strategy dataclass in strategy state")
    cls = scope.resolve_class(name)
    if not is_dataclass(cls):
        raise StateCorruptionError(f"{name!r} is not a dataclass in strategy state")
    init_fields = {item.name for item in fields(cls) if item.init}
    decoded_fields: dict[str, object] = {}
    for key, val in raw_fields.items():
        valid = _validate_attr_name(key)
        if valid not in init_fields:
            raise StateCorruptionError(f"unknown field {valid!r} for strategy dataclass {name!r}")
        decoded_fields[valid] = _decode_value(val, scope, depth=depth + 1)
    try:
        return cls(**decoded_fields)
    except (TypeError, ValueError) as exc:
        raise StateCorruptionError(
            f"cannot reconstruct strategy dataclass {name!r}: {exc}"
        ) from exc


def _decode_strategy_instance(
    raw: Mapping[str, object], scope: _StrategyModuleScope, depth: int
) -> object:
    name = raw.get("$strategy_instance")
    raw_attrs = raw.get("attrs")
    if (
        set(raw) != {"$strategy_instance", "attrs"}
        or not isinstance(name, str)
        or not isinstance(raw_attrs, dict)
    ):
        raise StateCorruptionError("invalid strategy object in strategy state")
    cls = scope.resolve_class(name)
    if issubclass(cls, Enum):
        raise StateCorruptionError(f"enum class {name!r} must use $strategy_enum encoding")
    try:
        instance = object.__new__(cls)
    except TypeError as exc:
        raise StateCorruptionError(f"cannot allocate strategy object {name!r}: {exc}") from exc
    for key, val in raw_attrs.items():
        _set_validated_attr(instance, key, _decode_value(val, scope, depth=depth + 1))
    return instance


_TagDecoder = Callable[[Mapping[str, object], _StrategyModuleScope, int], object]
_TAG_DECODERS: Final[tuple[tuple[str, _TagDecoder], ...]] = (
    ("$float", _decode_float),
    ("$decimal", _decode_decimal),
    ("$datetime", _decode_datetime),
    ("$date", _decode_date),
    ("$timedelta_us", _decode_timedelta),
    ("$tuple", _decode_tuple),
    ("$set", _decode_set),
    ("$frozenset", _decode_frozenset),
    ("$deque", _decode_deque),
    ("$dict", _decode_dict),
    ("$enum", _decode_sdk_enum),
    ("$strategy_enum", _decode_strategy_enum),
    ("$strategy_dataclass", _decode_strategy_dataclass),
    ("$strategy_instance", _decode_strategy_instance),
)


def _decode_value(value: object, scope: _StrategyModuleScope, *, depth: int = 0) -> object:
    if depth > _MAX_NESTING_DEPTH:
        raise StateCorruptionError("strategy state exceeds maximum nesting depth")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return [_decode_value(item, scope, depth=depth + 1) for item in value]
    if not isinstance(value, Mapping):
        raise StateCorruptionError("strategy state value must be JSON-safe")
    for tag, decoder in _TAG_DECODERS:
        if tag in value:
            return decoder(value, scope, depth)
    return {str(k): _decode_value(v, scope, depth=depth + 1) for k, v in value.items()}


@dataclass(frozen=True)
class _NestedBaseline:
    """Initial snapshot of one nested collaborator created in ``__init__``."""

    kind: StrategyStateKind
    object_id: int
    class_name: str
    explicit_state: Optional[dict[str, object]] = None
    attrs: Optional[dict[str, object]] = None


@dataclass(frozen=True)
class _AttributesBaseline:
    """Initial snapshot of a strategy's directly encodable attrs and tracked nested helpers."""

    attrs: dict[str, object]
    nested: dict[str, _NestedBaseline]


def _capture_attributes_baseline(
    strategy: object, scope: _StrategyModuleScope
) -> _AttributesBaseline:
    skip = _STRATEGY_BASE_SKIP_ATTRS if isinstance(strategy, StrategyBase) else frozenset()
    attrs: dict[str, object] = {}
    nested: dict[str, _NestedBaseline] = {}
    for name, value in _object_attributes(strategy, skip=skip).items():
        if _is_explicit_runtime_object(value):
            assert isinstance(value, RuntimeStatePersisting)
            encoded = _encode_explicit_mapping(value.export_runtime_state(), scope)
            nested[name] = _NestedBaseline(
                kind=StrategyStateKind.EXPLICIT_RUNTIME,
                object_id=id(value),
                class_name=type(value).__name__,
                explicit_state=encoded,
            )
            continue
        encoded_val = _try_encode_value(value, scope)
        if encoded_val is not _UNENCODABLE:
            attrs[name] = encoded_val
            continue
        if not _is_non_state_object(value) and scope.owns_class(type(value)):
            child_attrs: dict[str, object] = {}
            for child_name, child_val in _object_attributes(value).items():
                child_encoded = _try_encode_value(child_val, scope)
                if child_encoded is not _UNENCODABLE:
                    child_attrs[child_name] = child_encoded
            nested[name] = _NestedBaseline(
                kind=StrategyStateKind.ATTRIBUTES,
                object_id=id(value),
                class_name=type(value).__name__,
                attrs=child_attrs,
            )
    return _AttributesBaseline(attrs=attrs, nested=nested)


def _try_encode_value(value: object, scope: _StrategyModuleScope) -> object:
    try:
        return _encode_value(value, scope)
    except _UnencodableValueError:
        return _UNENCODABLE


def _encode_explicit_mapping(
    mapping: Mapping[str, object], scope: _StrategyModuleScope
) -> dict[str, object]:
    if not isinstance(mapping, Mapping):
        raise TypeError("exported runtime strategy state must be a mapping")
    return {str(k): _encode_value(v, scope) for k, v in mapping.items()}


def _json_equal(left: object, right: object) -> bool:
    """Compare encoded JSON payloads without Python's ``0 == False`` / ``1 == True`` conflation."""
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


class StrategyStateTracker:
    """Tracks and serializes one strategy's runtime state for paper/live restart persistence."""

    def __init__(self, strategy: object) -> None:
        self._strategy = strategy
        self._scope = _StrategyModuleScope.for_strategy(strategy)
        self._strategy_class = type(strategy).__name__
        self._warned_unserializable: set[tuple[str, str]] = set()
        self._last_persisted: Optional[dict[str, object]] = None
        self._attrs_baseline: Optional[_AttributesBaseline] = None
        self._initial_payload: Optional[dict[str, object]] = None

        if _is_mock_object(strategy):
            self._kind = StrategyStateKind.NOOP
        elif isinstance(strategy, RuntimeStatePersisting):
            self._kind = StrategyStateKind.EXPLICIT_RUNTIME
            self._initial_payload = self._build_payload()
        elif isinstance(strategy, StrategyBase) and strategy.supports_backtest_continuation():
            self._kind = StrategyStateKind.EXPLICIT_BACKTEST
            self._initial_payload = self._build_payload()
        else:
            self._kind = StrategyStateKind.ATTRIBUTES
            self._attrs_baseline = _capture_attributes_baseline(strategy, self._scope)
            self._initial_payload = self._build_payload()

    @property
    def kind(self) -> StrategyStateKind:
        return self._kind

    def export_if_changed(self) -> Optional[dict[str, object]]:
        """Current state payload if mutated since the last persisted snapshot, else ``None``."""
        if self._kind is StrategyStateKind.NOOP:
            return None
        payload = self._build_payload()
        if self._last_persisted is None:
            if _json_equal(payload, self._initial_payload):
                return None
            return payload
        if _json_equal(payload, self._last_persisted):
            return None
        return payload

    def mark_persisted(self, payload: Mapping[str, object]) -> None:
        """Record that ``payload`` was durably saved to the state store."""
        self._last_persisted = dict(payload)

    def restore(self, snapshot: Mapping[str, object]) -> None:
        """Validate and apply a persisted strategy state snapshot onto the strategy."""
        if self._kind is StrategyStateKind.NOOP:
            return
        if not isinstance(snapshot, Mapping):
            raise StateCorruptionError("strategy state snapshot must be a JSON object")
        version = snapshot.get("schema_version")
        if version != STRATEGY_STATE_SCHEMA_VERSION:
            raise StateCorruptionError(
                f"unsupported strategy state schema_version {version!r}; "
                f"expected {STRATEGY_STATE_SCHEMA_VERSION}"
            )
        saved_class = snapshot.get("strategy_class")
        if saved_class != self._strategy_class:
            raise StateCorruptionError(
                f"strategy state class mismatch: saved {saved_class!r}, "
                f"running {self._strategy_class!r}"
            )
        saved_kind = snapshot.get("kind")
        if saved_kind != self._kind.value:
            raise StateCorruptionError(
                f"strategy state kind mismatch: saved {saved_kind!r}, running {self._kind.value!r}"
            )

        if self._kind is StrategyStateKind.EXPLICIT_RUNTIME:
            assert isinstance(self._strategy, RuntimeStatePersisting)
            raw_state = self._require_mapping(snapshot, "state")
            decoded = {str(k): _decode_value(v, self._scope) for k, v in raw_state.items()}
            try:
                self._strategy.restore_runtime_state(decoded)
            except (KeyError, TypeError, ValueError) as exc:
                raise StateCorruptionError(
                    f"failed to restore runtime state for {self._strategy_class!r}: {exc}"
                ) from exc
        elif self._kind is StrategyStateKind.EXPLICIT_BACKTEST:
            assert isinstance(self._strategy, StrategyBase)
            raw_state = self._require_mapping(snapshot, "state")
            decoded = {str(k): _decode_value(v, self._scope) for k, v in raw_state.items()}
            try:
                self._strategy.restore_backtest_state(decoded)
            except (KeyError, TypeError, ValueError) as exc:
                raise StateCorruptionError(
                    f"failed to restore backtest state for {self._strategy_class!r}: {exc}"
                ) from exc
        elif self._kind is StrategyStateKind.ATTRIBUTES:
            self._restore_attributes(snapshot)

        self._last_persisted = dict(snapshot)

    def _build_payload(self) -> dict[str, object]:
        if self._kind is StrategyStateKind.EXPLICIT_RUNTIME:
            assert isinstance(self._strategy, RuntimeStatePersisting)
            return {
                "schema_version": STRATEGY_STATE_SCHEMA_VERSION,
                "strategy_class": self._strategy_class,
                "kind": self._kind.value,
                "state": _encode_explicit_mapping(
                    self._strategy.export_runtime_state(), self._scope
                ),
            }
        if self._kind is StrategyStateKind.EXPLICIT_BACKTEST:
            assert isinstance(self._strategy, StrategyBase)
            return {
                "schema_version": STRATEGY_STATE_SCHEMA_VERSION,
                "strategy_class": self._strategy_class,
                "kind": self._kind.value,
                "state": _encode_explicit_mapping(
                    self._strategy.export_backtest_state(), self._scope
                ),
            }
        assert self._attrs_baseline is not None
        attrs_diff, nested_diff, deleted = self._diff_attributes(self._attrs_baseline)
        return {
            "schema_version": STRATEGY_STATE_SCHEMA_VERSION,
            "strategy_class": self._strategy_class,
            "kind": self._kind.value,
            "attrs": attrs_diff,
            "nested": nested_diff,
            "deleted": deleted,
        }

    def _diff_attributes(
        self, baseline: _AttributesBaseline
    ) -> tuple[dict[str, object], dict[str, object], list[str]]:
        skip = (
            _STRATEGY_BASE_SKIP_ATTRS if isinstance(self._strategy, StrategyBase) else frozenset()
        )
        current = _object_attributes(self._strategy, skip=skip)
        attrs_diff: dict[str, object] = {}
        nested_diff: dict[str, object] = {}

        for name, value in current.items():
            if name in baseline.nested:
                nested_base = baseline.nested[name]
                if (
                    nested_base.kind is StrategyStateKind.EXPLICIT_RUNTIME
                    and _is_explicit_runtime_object(value)
                    and type(value).__name__ == nested_base.class_name
                ):
                    assert isinstance(value, RuntimeStatePersisting)
                    encoded_nested = _encode_explicit_mapping(
                        value.export_runtime_state(), self._scope
                    )
                    if not _json_equal(encoded_nested, nested_base.explicit_state):
                        nested_diff[name] = {
                            "kind": StrategyStateKind.EXPLICIT_RUNTIME.value,
                            "class_name": nested_base.class_name,
                            "state": encoded_nested,
                        }
                    continue
                if (
                    nested_base.kind is StrategyStateKind.ATTRIBUTES
                    and id(value) == nested_base.object_id
                    and nested_base.attrs is not None
                ):
                    child_diff = self._diff_nested_attributes(name, value, nested_base.attrs)
                    if child_diff:
                        nested_diff[name] = {
                            "kind": StrategyStateKind.ATTRIBUTES.value,
                            "class_name": nested_base.class_name,
                            "attrs": child_diff,
                        }
                    continue

            encoded_val = _try_encode_value(value, self._scope)
            if encoded_val is _UNENCODABLE:
                if name in baseline.attrs:
                    self._warn_unserializable(self._strategy_class, name, value)
                continue
            if name not in baseline.attrs or not _json_equal(encoded_val, baseline.attrs[name]):
                attrs_diff[name] = encoded_val

        deleted = sorted(name for name in baseline.attrs if name not in current)
        return attrs_diff, nested_diff, deleted

    def _diff_nested_attributes(
        self, owner_attr: str, obj: object, baseline_attrs: Mapping[str, object]
    ) -> dict[str, object]:
        diff: dict[str, object] = {}
        for name, value in _object_attributes(obj).items():
            encoded_val = _try_encode_value(value, self._scope)
            if encoded_val is _UNENCODABLE:
                if name in baseline_attrs:
                    self._warn_unserializable(owner_attr, name, value)
                continue
            if name not in baseline_attrs or not _json_equal(encoded_val, baseline_attrs[name]):
                diff[name] = encoded_val
        return diff

    def _restore_attributes(self, snapshot: Mapping[str, object]) -> None:
        skip = (
            _STRATEGY_BASE_SKIP_ATTRS if isinstance(self._strategy, StrategyBase) else frozenset()
        )
        raw_attrs = self._require_mapping(snapshot, "attrs")
        raw_nested = self._require_mapping(snapshot, "nested")
        raw_deleted = snapshot.get("deleted")
        if not isinstance(raw_deleted, list) or not all(
            isinstance(item, str) for item in raw_deleted
        ):
            raise StateCorruptionError("strategy state 'deleted' must be a list of attribute names")
        for attr_name, encoded_val in raw_attrs.items():
            decoded = _decode_value(encoded_val, self._scope)
            _set_validated_attr(self._strategy, attr_name, decoded, skip=skip)
        current_attrs = _object_attributes(self._strategy, skip=skip)
        for attr_name, raw_entry in raw_nested.items():
            valid_name = _validate_attr_name(attr_name, skip=skip)
            self._restore_nested_entry(valid_name, raw_entry, current_attrs)
        for attr_name in raw_deleted:
            _del_validated_attr(self._strategy, attr_name, skip=skip)

    def _restore_nested_entry(
        self, attr_name: str, raw_entry: object, current_attrs: Mapping[str, object]
    ) -> None:
        if not isinstance(raw_entry, Mapping):
            raise StateCorruptionError(
                f"strategy state nested entry {attr_name!r} must be a JSON object"
            )
        if attr_name not in current_attrs:
            raise StateCorruptionError(
                f"strategy state nested attribute {attr_name!r} missing on {self._strategy_class!r}"
            )
        child = current_attrs[attr_name]
        entry_kind = raw_entry.get("kind")
        if entry_kind == StrategyStateKind.EXPLICIT_RUNTIME.value:
            if not _is_explicit_runtime_object(child):
                raise StateCorruptionError(
                    f"nested attribute {attr_name!r} does not implement RuntimeStatePersisting"
                )
            assert isinstance(child, RuntimeStatePersisting)
            child_state = self._require_mapping(raw_entry, "state")
            decoded_child = {str(k): _decode_value(v, self._scope) for k, v in child_state.items()}
            try:
                child.restore_runtime_state(decoded_child)
            except (KeyError, TypeError, ValueError) as exc:
                raise StateCorruptionError(
                    f"failed to restore nested runtime state {attr_name!r}: {exc}"
                ) from exc
        elif entry_kind == StrategyStateKind.ATTRIBUTES.value:
            child_attrs = self._require_mapping(raw_entry, "attrs")
            for child_key, child_val in child_attrs.items():
                decoded = _decode_value(child_val, self._scope)
                _set_validated_attr(child, child_key, decoded)
        else:
            raise StateCorruptionError(
                f"unknown nested strategy state kind {entry_kind!r} for {attr_name!r}"
            )

    def _warn_unserializable(self, owner: str, attr_name: str, value: object) -> None:
        key = (owner, attr_name)
        if key in self._warned_unserializable:
            return
        self._warned_unserializable.add(key)
        logger.warning(
            "strategy_state_attribute_unserializable",
            extra={
                "strategy_class": self._strategy_class,
                "owner": owner,
                "attribute": attr_name,
                "value_type": type(value).__name__,
            },
        )

    @staticmethod
    def _require_mapping(parent: Mapping[str, object], key: str) -> Mapping[str, object]:
        value = parent.get(key)
        if not isinstance(value, Mapping):
            raise StateCorruptionError(f"strategy state field {key!r} must be a JSON object")
        return value
