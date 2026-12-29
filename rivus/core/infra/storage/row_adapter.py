"""Typed boundary over one JSON object read back from the store."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.infra.wire_adapter import JsonObject


@runtime_checkable
class _OwnerPartitioned(Protocol):
    @property
    def owner_pk(self) -> str: ...


class StoredRowFieldError(KeyError):
    """Raised by ``StoredRow`` accessors for a missing field."""


class StoredRowShapeError(TypeError):
    """Raised by ``stored_object`` when a key that holds a JSON object holds other JSON."""


def stored_object(value: JsonValue, key: str) -> JsonObject | None:
    """The JSON object stored at ``key``; ``None`` when the key is absent.

    Any other stored JSON (a list, text, a number) is a corrupt row, never treated as absent, so a
    caller does not overwrite it: ``StoredRowShapeError`` naming the key and the value's type only.
    """
    if value is None or isinstance(value, dict):
        return value
    raise StoredRowShapeError(
        f"stored row {key!r} is {type(value).__name__}, expected a JSON object"
    )


def stored_text(value: object) -> str | None:
    """``value`` when it is text (``str`` or a subclass), ``None`` for anything else."""
    return value if isinstance(value, str) else None


def is_nested_container(value: object) -> bool:
    """Whether ``value`` is a JSON-serializable collection (dict, list, or tuple)."""
    return isinstance(value, (dict, list, tuple))


def backend_owner_pk(backend: object) -> str | None:
    """Partition key of ``backend`` when it exposes ``owner_pk`` (``PostgresBackend``)."""
    if isinstance(backend, _OwnerPartitioned) and isinstance(backend.owner_pk, str):
        return backend.owner_pk or None
    return None


@dataclass(frozen=True)
class StoredRow:
    fields: Mapping[str, JsonValue]

    @classmethod
    def of(cls, value: object) -> StoredRow | None:
        """The row for a stored JSON object; ``None`` when the value is absent or not an object."""
        return cls(value) if isinstance(value, dict) else None

    def has(self, key: str) -> bool:
        return key in self.fields

    def text(self, key: str) -> str:
        value = self._required(key)
        if not isinstance(value, str):
            raise TypeError(f"stored field {key!r} is {type(value).__name__}, expected str")
        return value

    def present_text(self, key: str) -> str | None:
        """The text field ``key``; ``None`` when it is absent or falsy (``None``, ``""``, ``0``...).

        A truthy value that is not text is a corrupt row: ``TypeError`` naming only the key and the
        value's type, never the value (credential rows go through this).
        """
        value = self.fields.get(key)
        if not value:
            return None
        if not isinstance(value, str):
            raise TypeError(f"stored field {key!r} is {type(value).__name__}, expected str")
        return value

    def with_field(self, key: str, value: JsonValue) -> dict[str, JsonValue]:
        """A copy of the row's fields with ``key`` set, ready to write back."""
        return {**self.fields, key: value}

    def _required(self, key: str) -> JsonValue:
        if key not in self.fields:
            raise StoredRowFieldError(key)
        return self.fields[key]
