"""Bounded, immutable diagnostics emitted by one strategy evaluation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping, TypeAlias

from rivus.core.backtesting.constant import MAX_BACKTEST_DIAGNOSTICS_BYTES

if TYPE_CHECKING:
    from rivus.core.contracts.signal import Signal
    from rivus.core.market_data.bars.bar_builder import Bar
    from rivus.core.trading.engine.structured_logger import StrategyExecutionState

JSONValue: TypeAlias = None | bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"]
FrozenJSONValue: TypeAlias = (
    None
    | bool
    | int
    | float
    | str
    | tuple["FrozenJSONValue", ...]
    | Mapping[str, "FrozenJSONValue"]
)

MAX_STRATEGY_DIAGNOSTIC_MESSAGE_BYTES = 1_000
MAX_STRATEGY_DIAGNOSTIC_STRING_BYTES = 4 * 1024
MAX_STRATEGY_DIAGNOSTIC_KEY_BYTES = 128
MAX_STRATEGY_DIAGNOSTIC_FIELDS = 64
MAX_STRATEGY_DIAGNOSTIC_DEPTH = 8
MAX_STRATEGY_DIAGNOSTIC_NODES = 1_024
MAX_STRATEGY_DIAGNOSTIC_CONTAINERS = 256
MAX_STRATEGY_DIAGNOSTIC_SERIALIZED_BYTES = 16 * 1024


class _Budget:
    """Incremental resource accounting before canonical serialization."""

    def __init__(self) -> None:
        self.nodes = 0
        self.containers = 0
        self.estimated_bytes = 0

    def add_node(self) -> None:
        self.nodes += 1
        if self.nodes > MAX_STRATEGY_DIAGNOSTIC_NODES:
            raise ValueError(
                f"strategy diagnostics exceed {MAX_STRATEGY_DIAGNOSTIC_NODES} JSON nodes"
            )
        # Quotes, delimiters, and separators are bounded per JSON node.
        self.add_bytes(2)

    def add_container(self) -> None:
        self.containers += 1
        if self.containers > MAX_STRATEGY_DIAGNOSTIC_CONTAINERS:
            raise ValueError(
                f"strategy diagnostics exceed {MAX_STRATEGY_DIAGNOSTIC_CONTAINERS} JSON containers"
            )

    def add_bytes(self, size: int) -> None:
        self.estimated_bytes += size
        if self.estimated_bytes > MAX_STRATEGY_DIAGNOSTIC_SERIALIZED_BYTES:
            raise ValueError(
                "strategy diagnostics exceed "
                f"{MAX_STRATEGY_DIAGNOSTIC_SERIALIZED_BYTES} serialized bytes"
            )


def _json_string_sizes(value: str, maximum: int, path: str) -> tuple[int, int]:
    """Count raw UTF-8 and encoded JSON bytes without copying an untrusted string."""
    utf8_size = 0
    json_size = 2  # opening and closing JSON quotes
    for character in value:
        character_size = len(character.encode("utf-8"))
        utf8_size += character_size
        if utf8_size > maximum:
            raise ValueError(f"{path} exceeds {maximum} UTF-8 bytes")
        if character in {'"', "\\"}:
            json_size += 2
        elif ord(character) < 0x20:
            json_size += 6
        else:
            json_size += character_size
    return utf8_size, json_size


def _copy_value(value: object, path: str, depth: int, budget: _Budget) -> JSONValue:
    if depth > MAX_STRATEGY_DIAGNOSTIC_DEPTH:
        raise ValueError(f"{path} exceeds maximum diagnostic depth {MAX_STRATEGY_DIAGNOSTIC_DEPTH}")
    budget.add_node()
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        # Decimal digits are bounded before ``json.dumps`` can create an
        # arbitrarily large intermediate string for a pathological integer.
        estimated_digits = max(1, (value.bit_length() * 30103) // 100000 + 1)
        budget.add_bytes(estimated_digits)
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must not contain a non-finite float")
        budget.add_bytes(24)
        return value
    if isinstance(value, str):
        _, json_size = _json_string_sizes(value, MAX_STRATEGY_DIAGNOSTIC_STRING_BYTES, path)
        budget.add_bytes(json_size)
        return value
    if isinstance(value, list):
        budget.add_container()
        return [
            _copy_value(item, f"{path}[{index}]", depth + 1, budget)
            for index, item in enumerate(value)
        ]
    if isinstance(value, dict):
        budget.add_container()
        copied: dict[str, JSONValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} object keys must be strings")
            _, json_size = _json_string_sizes(key, MAX_STRATEGY_DIAGNOSTIC_KEY_BYTES, f"{path} key")
            budget.add_bytes(json_size)
            copied[key] = _copy_value(item, f"{path}.{key}", depth + 1, budget)
        return copied
    raise TypeError(
        f"{path} must contain only JSON null, bool, int, finite float, str, list, or dict; "
        f"got {type(value).__name__}"
    )


def _freeze(value: JSONValue) -> FrozenJSONValue:
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    return value


def _canonical_json_bytes(value: dict[str, JSONValue]) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


@dataclass(frozen=True, init=False)
class StrategyEvaluationDiagnostics:
    """Immutable, JSON-safe custom data from one ``StrategyBase`` evaluation."""

    message: str
    _serialized: bytes

    def __init__(self, message: str, fields: Mapping[str, JSONValue]) -> None:
        if not isinstance(message, str):
            raise TypeError("strategy diagnostic message must be a string")
        if not isinstance(fields, Mapping):
            raise TypeError("strategy diagnostic fields must be a mapping")

        budget = _Budget()
        _, message_json_size = _json_string_sizes(
            message, MAX_STRATEGY_DIAGNOSTIC_MESSAGE_BYTES, "message"
        )
        budget.add_bytes(message_json_size)
        budget.add_container()
        copied_fields: dict[str, JSONValue] = {}
        for index, (key, value) in enumerate(fields.items(), start=1):
            if index > MAX_STRATEGY_DIAGNOSTIC_FIELDS:
                raise ValueError(
                    f"strategy diagnostic fields exceed {MAX_STRATEGY_DIAGNOSTIC_FIELDS} entries"
                )
            if not isinstance(key, str):
                raise TypeError("strategy diagnostic field keys must be strings")
            _, key_json_size = _json_string_sizes(
                key, MAX_STRATEGY_DIAGNOSTIC_KEY_BYTES, "field key"
            )
            budget.add_bytes(key_json_size)
            copied_fields[key] = _copy_value(value, f"fields.{key}", 1, budget)

        record: dict[str, JSONValue] = {"message": message, "fields": copied_fields}
        serialized = _canonical_json_bytes(record)
        if len(serialized) > MAX_STRATEGY_DIAGNOSTIC_SERIALIZED_BYTES:
            raise ValueError(
                "strategy diagnostics exceed "
                f"{MAX_STRATEGY_DIAGNOSTIC_SERIALIZED_BYTES} serialized bytes"
            )
        object.__setattr__(self, "message", message)
        object.__setattr__(self, "_serialized", serialized)

    @property
    def fields(self) -> Mapping[str, FrozenJSONValue]:
        """Return a recursively immutable view of the canonical field snapshot."""
        record = json.loads(self._serialized)
        return MappingProxyType({key: _freeze(value) for key, value in record["fields"].items()})

    def to_record(self) -> dict[str, JSONValue]:
        """Return a fresh, mutable JSON-native record suitable for the ledger."""
        return json.loads(self._serialized)


class EvaluationDiagnosticsLog:
    """One backtest's strategy diagnostics: the earliest rows that fit the byte cap."""

    # shortcut: a chunked stateful run keeps only its final segment's rows; carry them in the
    # checkpoint if a chunked run ever needs them.
    def __init__(self) -> None:
        self._rows: list[str] = []
        self._bytes = 0
        self.omitted = 0

    @property
    def recorded(self) -> int:
        return len(self._rows)

    def record(
        self,
        bar: Bar,
        signals: list[Signal],
        execution_state: StrategyExecutionState,
        diagnostics: StrategyEvaluationDiagnostics | None,
    ) -> None:
        """The engine's ``on_strategy_evaluation_diagnostics`` attachment."""
        if diagnostics is None:
            return
        row = json.dumps(
            {
                "bar_timestamp": bar.timestamp.isoformat(),
                "instrument_id": bar.instrument_id,
                "execution_state": execution_state.value,
                **diagnostics.to_record(),
            },
            allow_nan=False,
        )
        size = len(row.encode())
        if self.omitted or self._bytes + size > MAX_BACKTEST_DIAGNOSTICS_BYTES:
            self.omitted += 1
            return
        self._rows.append(row)
        self._bytes += size

    def to_json(self) -> bytes:
        return f"[{','.join(self._rows)}]".encode()
