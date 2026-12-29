"""The store-transaction handle surface ``CachingTransaction`` forwards to."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager
from typing import Any, Protocol, Sequence


class StoreTransactionHandle(Protocol):
    """What a backend's ``transaction()`` yields: the five store calls, deletes and a cursor."""

    def cursor(self) -> AbstractContextManager[Any]: ...

    def write(self, key: str, data: object) -> None: ...

    def batch_write(self, items: Mapping[str, object]) -> None: ...

    def write_if_absent_with_attrs(
        self, key: str, data: object, extra_attrs: Mapping[str, str | int]
    ) -> bool: ...

    def conditional_replace_json(
        self,
        key: str,
        data: Mapping[str, object] | Sequence[object],
        extra_attrs: dict[str, str],
        expected_fields: Mapping[str, object],
    ) -> bool: ...

    def delete(self, key: str) -> None: ...

    def delete_prefix(self, prefix: str) -> list[str]: ...
