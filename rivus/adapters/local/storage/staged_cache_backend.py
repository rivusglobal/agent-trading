"""A filesystem store over a directory the trusted parent staged; a miss names the
staging contract.

Only the two read primitives differ from the local backend. It is a
:class:`~rivus.core.infra.storage.backend_factory.StagedCache`, so framework code
recognises it without importing this adapter.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from rivus.adapters.local.storage.local_backend import LocalStorageBackend


class StagedCacheBackend(LocalStorageBackend):
    def __init__(self, root_dir: Path, staged_miss: Callable[[str], Exception]) -> None:
        super().__init__(root_dir=root_dir)
        self._staged_miss = staged_miss

    def staged_miss(self, key: str) -> Exception:
        return self._staged_miss(key)

    def read_bytes(self, key: str) -> bytes:
        try:
            return super().read_bytes(key)
        except FileNotFoundError as exc:
            raise self._staged_miss(key) from exc

    def read_bytes_with_version(self, key: str) -> tuple[bytes, str]:
        try:
            return super().read_bytes_with_version(key)
        except FileNotFoundError as exc:
            raise self._staged_miss(key) from exc
