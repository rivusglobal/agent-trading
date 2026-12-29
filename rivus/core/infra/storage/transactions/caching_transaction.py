"""Recording view over a store transaction handle.

``CachingBackend.transaction()`` records touched and deleted keys so the cache
discards them AFTER commit (earlier would let a read re-cache the old value). Raw
``cursor()`` statements are not recorded.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager
from typing import Any, Sequence

from rivus.core.infra.storage.delete_prefix_guard import check_delete_prefix
from rivus.core.infra.storage.transactions.handle import StoreTransactionHandle


class CachingTransaction:
    def __init__(self, inner: StoreTransactionHandle, touched: set[str], deleted: set[str]) -> None:
        self._inner = inner
        self._touched = touched
        self._deleted = deleted

    def cursor(self) -> AbstractContextManager[Any]:
        return self._inner.cursor()

    def write(self, key: str, data: object) -> None:
        self._touched.add(key)
        self._inner.write(key, data)

    def batch_write(self, items: Mapping[str, object]) -> None:
        self._touched.update(items)
        self._inner.batch_write(items)

    def write_if_absent_with_attrs(
        self, key: str, data: object, extra_attrs: Mapping[str, str | int]
    ) -> bool:
        self._touched.add(key)
        return bool(self._inner.write_if_absent_with_attrs(key, data, extra_attrs))

    def conditional_replace_json(
        self,
        key: str,
        data: Mapping[str, object] | Sequence[object],
        extra_attrs: dict[str, str],
        expected_fields: Mapping[str, object],
    ) -> bool:
        self._touched.add(key)
        return bool(self._inner.conditional_replace_json(key, data, extra_attrs, expected_fields))

    def delete(self, key: str) -> None:
        self._touched.add(key)
        self._deleted.add(key)
        self._inner.delete(key)

    def delete_prefix(self, prefix: str) -> list[str]:
        """Forward and record what the inner handle returned (database rows only, no blobs)."""
        check_delete_prefix(prefix)
        keys: list[str] = self._inner.delete_prefix(prefix)
        self._touched.update(keys)
        self._deleted.update(keys)
        return keys
