"""The two coordination-store calls a field-producer lease uses.

Structural type of ``rivus.application.infra.storage.factory.backend_for_partition(pk)``'s result
(``PostgresBackend``), so the lease is typed without
importing the store.
"""

from __future__ import annotations

from typing import Protocol


class CoordinationClaims(Protocol):
    def try_claim(self, key: str, *, owner: str, ttl_seconds: int) -> bool: ...

    def release_claim(self, key: str, *, owner: str) -> None: ...
