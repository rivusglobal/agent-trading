"""File-backed ``StorageBackend`` for test isolation, with a snapshot-undo transaction.

``LocalFileTransaction`` mirrors the store calls of ``PostgresStoreTransaction``:
lock plus undo, every mutated key restored when the body raises. No reads, no
``cursor()``.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import tempfile
import threading
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeAlias

from rivus.core.infra.storage.delete_prefix_guard import check_delete_prefix
from rivus.core.infra.storage.errors import StoreAppendTargetError
from rivus.core.infra.storage.store import validate_store_key
from rivus.core.infra.storage.types import PrefixRow

logger = logging.getLogger(__name__)

# Boundary type: a stored document is raw JSON, the same ``Any`` ``StorageBackend.read`` returns.
StoredDocument: TypeAlias = Any


class LocalFileTransaction:
    def __init__(self, backend: "LocalFileBackend", *, read_only: bool = False) -> None:
        self._backend = backend
        self._read_only = read_only
        self._undo: dict[str, str | None] = {}
        self._text_undo: dict[str, str] = {}

    def _remember(self, key: str) -> None:
        if self._read_only:
            raise RuntimeError("store transaction is read-only")
        if key not in self._undo:
            self._undo[key] = self._backend._json_text_or_none(key)

    def rollback(self) -> None:
        for key, text in self._undo.items():
            if text is None:
                self._backend._unlink_json(key)
            else:
                self._backend._atomic_write(self._backend._json_path(key), text)
        for key, text in self._text_undo.items():
            self._backend._atomic_write(self._backend._text_path(key), text)

    def write(self, key: str, data: object) -> None:
        self._remember(key)
        self._backend.write(key, data)

    def batch_write(self, items: Mapping[str, object]) -> None:
        for key, data in items.items():
            self.write(key, data)

    def write_if_absent_with_attrs(
        self, key: str, data: object, extra_attrs: Mapping[str, str | int]
    ) -> bool:
        self._remember(key)
        return self._backend.write_if_absent_with_attrs(key, data, extra_attrs)

    def conditional_replace_json(
        self,
        key: str,
        data: Mapping[str, object] | Sequence[object],
        extra_attrs: dict[str, str],
        expected_fields: Mapping[str, object],
    ) -> bool:
        self._remember(key)
        return self._backend.conditional_replace_json(key, data, extra_attrs, expected_fields)

    def delete(self, key: str) -> None:
        self._remember(key)
        self._backend.delete_or_raise(key)

    def delete_prefix(self, prefix: str) -> list[str]:
        """Delete every JSON and text file under ``prefix``."""
        check_delete_prefix(prefix)
        if self._read_only:
            raise RuntimeError("store transaction is read-only")
        keys = set(self._backend.query_keys(prefix))
        for key in keys:
            self.delete(key)
        keys.update(self._backend._take_text_files(prefix, self._text_undo))
        return sorted(keys)


class LocalFileBackend:
    """File-system backend mapping each key to a file under ``base_dir``.

    FOR TEST ISOLATION ONLY: production uses Postgres/S3.

    - JSON keys at ``<key>.json``, text at ``<key>.tsv``; writes are atomic.
    - Reads return ``None`` for missing or malformed content; a corrupt file is never
      silently overwritten.
    - ``append`` to a non-list raises ``ValueError``.
    """

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir).resolve()
        self._transaction_lock = threading.Lock()
        self._transaction_owner: int | None = None

    def _validate_key(self, key: str) -> None:
        """Raise ValueError if key contains traversal sequences or disallowed chars."""
        validate_store_key(key)
        # OS-level traversal check after normalization
        resolved = (self.base_dir / f"{key}.json").resolve()
        if not str(resolved).startswith(str(self.base_dir)):
            raise ValueError(f"Store key {key!r} escapes the database directory")

    def _json_path(self, key: str) -> Path:
        self._validate_key(key)
        return self.base_dir / f"{key}.json"

    def _text_path(self, key: str) -> Path:
        self._validate_key(key)
        return self.base_dir / f"{key}.tsv"

    def read(self, key: str, *, consistent: bool = True) -> StoredDocument | None:
        # `consistent` is accepted for Protocol parity — a single-process,
        # unreplicated local file is always strongly consistent.
        path = self._json_path(key)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            # Match worldviews.load_worldviews policy: log and surface None,
            # but do NOT overwrite — the file may be recoverable by hand.
            logger.warning("LocalFileBackend.read failed for key '%s': %s", key, exc)
            return None

    def batch_write(self, items: Mapping[str, object]) -> None:
        for key, data in items.items():
            self.write(key, data)

    def write(self, key: str, data: object) -> None:
        path = self._json_path(key)
        self._atomic_write(path, json.dumps(data, indent=2, default=str))

    def write_if_absent_with_attrs(
        self, key: str, data: object, extra_attrs: Mapping[str, str | int]
    ) -> bool:
        """Create ``key`` iff its file does not exist. Returns True only for the creator.

        ``extra_attrs`` is accepted for protocol parity and not stored; the ``O_CREAT | O_EXCL``
        open is the single-use guard.
        """
        path = self._json_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        body = json.dumps(data, indent=2, default=str)
        fd, tmp_str = tempfile.mkstemp(
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".create",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(body)
            try:
                os.link(tmp_str, path)
            except FileExistsError:
                return False
            return True
        finally:
            Path(tmp_str).unlink(missing_ok=True)

    def conditional_replace_json(
        self,
        key: str,
        data: Mapping[str, object] | Sequence[object],
        extra_attrs: dict[str, str],
        expected_fields: Mapping[str, object],
    ) -> bool:
        """Replace one JSON file iff its current top-level fields still match.

        ``flock`` on the adjacent lock file spans read/compare/replace (cross-process CAS).
        ``extra_attrs`` has no separate representation in a flat JSON file.
        """

        del extra_attrs
        path = self._json_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = path.with_name(f".{path.name}.lock")
        with lock_path.open("a", encoding="utf-8") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                if not path.is_file():
                    return False
                current = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(current, list) or "__raw__" in expected_fields:
                    if expected_fields != {"__raw__": current}:
                        return False
                elif not isinstance(current, dict) or any(
                    current.get(field) != expected for field, expected in expected_fields.items()
                ):
                    return False
                self._atomic_write(path, json.dumps(data, indent=2, default=str))
                return True
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    @contextlib.contextmanager
    def transaction(self, *, read_only: bool = False) -> Iterator[LocalFileTransaction]:
        """Serialised all-or-nothing body over this store (lock plus snapshot undo).

        Test-only stand-in for ``PostgresBackend.transaction()``. Writers that bypass the
        handle are not excluded; a nested call on this thread raises ``RuntimeError``
        instead of hanging.
        """
        if self._transaction_owner == threading.get_ident():
            raise RuntimeError("store transactions do not nest")
        with self._transaction_lock:
            self._transaction_owner = threading.get_ident()
            txn = LocalFileTransaction(self, read_only=read_only)
            committed = False
            try:
                yield txn
                committed = True
            finally:
                self._transaction_owner = None
                if not committed:
                    txn.rollback()

    def append(self, key: str, item: object) -> None:
        """Read-modify-write append. Unlike the production backends this has no
        version CAS, so it is safe only within a single process (test fixtures).
        """
        current = self.read(key)
        if current is None:
            current = []
        if not isinstance(current, list):
            raise StoreAppendTargetError(
                f"Cannot append to non-list at key '{key}'; "
                "use read+mutate+write for wrapper-dict files."
            )
        current.append(item)
        self.write(key, current)

    def exists(self, key: str) -> bool:
        # _json_path and _text_path both call _validate_key; checking json first
        # is sufficient since the key is the same for both.
        json_p = self._json_path(key)
        text_p = self.base_dir / f"{key}.tsv"
        return json_p.is_file() or text_p.is_file()

    def batch_exists(self, keys: list[str]) -> set[str]:
        """The subset of ``keys`` that exist, whether or not their body decodes."""
        return {key for key in keys if self.exists(key)}

    def read_text(self, key: str, *, consistent: bool = True) -> str | None:
        # `consistent` is accepted for Protocol parity — a single-process,
        # unreplicated local file is always strongly consistent.
        path = self._text_path(key)
        if not path.is_file():
            return None
        try:
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("LocalFileBackend.read_text failed for key '%s': %s", key, exc)
            return None

    def write_text(self, key: str, content: str) -> None:
        self._atomic_write(self._text_path(key), content)

    def invalidate_cache(self, key: str) -> None:
        # The file-backed layer has no cache — protocol method is a no-op.
        return None

    def delete(self, key: str) -> None:
        """Delete the JSON file for ``key``. No-op when the key does not exist."""
        path = self._json_path(key)
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("LocalFileBackend.delete failed for key '%s': %s", key, exc)

    def delete_or_raise(self, key: str) -> None:
        """Strict variant of :meth:`delete` — an ``OSError`` RAISES.

        Absence is still success (``missing_ok=True``); a failed unlink is not.
        """
        self._json_path(key).unlink(missing_ok=True)

    def query_prefix(
        self, prefix: str, *, consistent: bool = True, key_suffix: str | None = None
    ) -> list[PrefixRow]:
        """Return all JSON keys under ``prefix`` as ``[{key, content, content_type}]``."""
        if "/" in prefix:
            prefix_dir = self.base_dir / prefix.rstrip("/")
        else:
            prefix_dir = self.base_dir / prefix
        results: list[PrefixRow] = []
        if prefix_dir.is_dir():
            for p in sorted(prefix_dir.rglob("*.json")):
                if p.name.startswith("."):
                    continue
                logical_key = str(p.relative_to(self.base_dir).with_suffix(""))
                if key_suffix is not None and not logical_key.endswith(key_suffix):
                    continue
                try:
                    content = p.read_text(encoding="utf-8")
                except FileNotFoundError:
                    continue
                results.append({"key": logical_key, "content": content, "content_type": "json"})
        return results

    def query_keys(self, prefix: str, *, consistent: bool = True) -> list[str]:
        """Logical keys under ``prefix`` (same rows as :meth:`query_prefix`, no bodies)."""
        return [row["key"] for row in self.query_prefix(prefix, consistent=consistent)]

    def query_prefixes(
        self,
        prefixes: Sequence[str],
        *,
        consistent: bool = True,
        key_suffix: str | None = None,
    ) -> list[PrefixRow]:
        """Concatenated :meth:`query_prefix` over ``prefixes`` (parity with Postgres)."""
        results: list[PrefixRow] = []
        for prefix in dict.fromkeys(prefixes):
            results.extend(self.query_prefix(prefix, consistent=consistent, key_suffix=key_suffix))
        return results

    def batch_read(self, keys: list[str], *, consistent: bool = True) -> dict[str, Any | None]:
        """Read many JSON keys; missing or malformed entries are ``None``, in input order."""
        return {key: self.read(key, consistent=consistent) for key in keys}

    def _json_text_or_none(self, key: str) -> str | None:
        """The key's JSON file text, or ``None`` when the file is absent."""
        path = self._json_path(key)
        return path.read_text(encoding="utf-8") if path.is_file() else None

    def _unlink_json(self, key: str) -> None:
        self._json_path(key).unlink(missing_ok=True)

    def _take_text_files(self, prefix: str, undo: dict[str, str]) -> list[str]:
        """Delete every ``.tsv`` file under ``prefix`` (hidden files kept), recording each
        file's text in ``undo`` before its unlink; returns the deleted keys, sorted by path."""
        directory = self.base_dir / prefix.rstrip("/")
        keys: list[str] = []
        for path in sorted(directory.rglob("*.tsv")) if directory.is_dir() else []:
            if path.name.startswith("."):
                continue
            key = str(path.relative_to(self.base_dir).with_suffix(""))
            undo.setdefault(key, path.read_text(encoding="utf-8"))
            path.unlink()
            keys.append(key)
        return keys

    def _atomic_write(self, path: Path, content: str) -> None:
        """Atomically write ``content`` to ``path``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_str = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(content)
            os.replace(tmp_str, path)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp_str)
