"""KeyedStore and BaseStore: shared helpers for backend-keyed stores."""

from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING, ClassVar, Optional

import pandas as pd

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend
    from rivus.core.infra.storage.json_value import JsonValue


class KeyedStore:
    """Shared helpers for backend-keyed stores. Subclasses set ``PREFIX`` and define ``_key``."""

    PREFIX: ClassVar[str] = ""
    _prefix_override: str | None = None

    def __init__(self, backend: "StorageBackend") -> None:
        self._backend = backend

    @property
    def _resolved_prefix(self) -> str:
        """The instance ``_prefix_override`` when set, else the class ``PREFIX``."""
        return self.PREFIX if self._prefix_override is None else self._prefix_override

    def _join_key(self, *parts: str) -> str:
        """Build a backend key from ``parts``, prepended by ``PREFIX`` (or
        ``_prefix_override`` when an instance has set one).
        """
        for part in parts:
            if ".." in part.split("/"):
                raise ValueError(f"Key part must not contain '..': {part!r}")
        prefix = self._resolved_prefix
        all_parts = [p for p in [prefix, *parts] if p]
        return "/".join(all_parts)

    def _exists(self, key: str) -> bool:
        return self._backend.exists(key)

    def _read_json(self, key: str) -> JsonValue:
        if not self._backend.exists(key):
            raise FileNotFoundError(f"Key not found: {key}")
        return json.loads(self._backend.read_bytes(key).decode("utf-8"))

    def _write_json(self, key: str, payload: object, *, indent: Optional[int] = 2) -> None:
        data = json.dumps(payload, indent=indent, default=str).encode("utf-8")
        self._backend.write_bytes(key, data)

    def _read_parquet(self, key: str) -> pd.DataFrame:
        if not self._backend.exists(key):
            raise FileNotFoundError(f"Key not found: {key}")
        return pd.read_parquet(io.BytesIO(self._backend.read_bytes(key)))

    def _write_parquet(self, key: str, df: pd.DataFrame) -> None:
        buf = io.BytesIO()
        df.to_parquet(buf)
        self._backend.write_bytes(key, buf.getvalue())


class BaseStore(KeyedStore):
    """Shared helpers for backend-keyed stores. Subclasses set ``PREFIX``."""

    def _key(self, *parts: str) -> str:
        """``PREFIX`` (or ``_prefix_override``) joined with ``parts``; see ``_join_key``."""
        return self._join_key(*parts)
