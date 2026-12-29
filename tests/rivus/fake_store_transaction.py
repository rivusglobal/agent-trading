"""One shared ``transaction()`` for dict-backed test fakes.

``PostgresBackend.transaction()`` is all-or-nothing, so code written against it (the strategy
registry's head + version writers) fails on a fake without it. A fake gains one by returning
``snapshot_transaction(self, lock, items)`` from ``transaction()``: the body runs under the
fake's lock, and an exception in it restores the ``items`` dict as it was at entry. The handle
forwards the five store calls to the fake, so the fake's own key and CAS semantics apply;
``delete_prefix`` works on ``items`` directly. Like the real handle it has no reads, and
``read_only=True`` (which ``CachingBackend.transaction`` always passes down) makes every
write raise ``RuntimeError``, as ``LocalFileTransaction`` does, and ``{"__raw__": body}`` on a
dict row is a whole-body compare, as in ``PostgresStoreTransaction``.
"""

from __future__ import annotations

import contextlib
import copy
import threading
from collections.abc import Iterator, Mapping
from typing import Any, Protocol

from rivus.core.infra.storage.delete_prefix_guard import check_delete_prefix


class TransactionBackend(Protocol):
    """The backend surface a fake transaction forwards to."""

    def read(self, key: str) -> object: ...

    def write(self, key: str, data: object) -> None: ...

    def write_if_absent_with_attrs(
        self, key: str, data: object, extra_attrs: dict[str, Any]
    ) -> bool: ...

    def conditional_replace_json(
        self,
        key: str,
        data: dict[str, Any],
        extra_attrs: dict[str, str],
        expected_fields: dict[str, Any],
    ) -> bool: ...

    def delete(self, key: str) -> None: ...


class FakeStoreTransaction:
    def __init__(
        self, backend: TransactionBackend, items: dict[str, Any], *, read_only: bool = False
    ) -> None:
        self._backend = backend
        self._items = items
        self._read_only = read_only

    def _require_writable(self) -> None:
        if self._read_only:
            raise RuntimeError("store transaction is read-only")

    def write(self, key: str, data: object) -> None:
        self._require_writable()
        self._backend.write(key, data)

    def batch_write(self, items: Mapping[str, Any]) -> None:
        self._require_writable()
        for key, data in items.items():
            self._backend.write(key, data)

    def write_if_absent_with_attrs(
        self, key: str, data: object, extra_attrs: Mapping[str, str | int]
    ) -> bool:
        self._require_writable()
        return bool(self._backend.write_if_absent_with_attrs(key, data, dict(extra_attrs)))

    def conditional_replace_json(
        self,
        key: str,
        data: dict[str, Any],
        extra_attrs: dict[str, str],
        expected_fields: dict[str, Any],
    ) -> bool:
        self._require_writable()
        if "__raw__" in expected_fields:
            # The Postgres and file handles compare the WHOLE body for ``{"__raw__": body}`` on
            # a dict row too (the fake's own CAS only does that for a list
            # row): a field ADDED since the read is a miss. The swap itself needs no
            # expectation once the whole body matched.
            current = self._backend.read(key)
            if isinstance(current, dict):
                if expected_fields != {"__raw__": current}:
                    return False
                expected_fields = {}
        return bool(self._backend.conditional_replace_json(key, data, extra_attrs, expected_fields))

    def delete(self, key: str) -> None:
        self._require_writable()
        self._backend.delete(key)

    def delete_prefix(self, prefix: str) -> list[str]:
        """Delete every item whose key starts with ``prefix``; return those keys, sorted.

        Prefix validation is the real handle's (``check_delete_prefix``), so a prefix the
        real store refuses raises here too.
        """
        check_delete_prefix(prefix)
        self._require_writable()
        keys = sorted(key for key in self._items if key.startswith(prefix))
        for key in keys:
            del self._items[key]
        return keys


@contextlib.contextmanager
def snapshot_transaction(
    backend: TransactionBackend,
    lock: threading.RLock,
    items: dict[str, Any],
    *,
    read_only: bool = False,
) -> Iterator[FakeStoreTransaction]:
    with lock:
        snapshot = copy.deepcopy(items)
        committed = False
        try:
            yield FakeStoreTransaction(backend, items, read_only=read_only)
            committed = True
        finally:
            if not committed:
                items.clear()
                items.update(snapshot)
