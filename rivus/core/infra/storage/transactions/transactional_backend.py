"""A storage backend that offers ``transaction()`` (not part of ``StorageBackend``)."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Protocol, runtime_checkable

from rivus.core.infra.storage.transactions.handle import StoreTransactionHandle


@runtime_checkable
class TransactionalBackend(Protocol):
    def transaction(
        self, *, read_only: bool = False
    ) -> AbstractContextManager[StoreTransactionHandle]: ...
