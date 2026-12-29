"""LocalStorageBackend: filesystem ``StorageBackend`` with atomic writes.

The conditional writes use ``fcntl.flock`` (POSIX only).
"""

from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import stat
import tempfile
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

from rivus.core.infra.storage.base import (
    ABSENT_VERSION,
    ConditionalWriteBackend,
    LastModifiedBackend,
    StorageBackend,
    StorageWriteConflictError,
)
from rivus.core.market_data.bars.market_mirror import is_mirror_link

logger = logging.getLogger(__name__)


def _append_regular_file(
    collected: list[tuple[str, float]],
    root_prefix: str,
    prefix: str,
    path: str,
    entry: os.DirEntry[str] | None = None,
) -> None:
    rel = path.removeprefix(root_prefix)
    if not rel.startswith(prefix) or rel.endswith(".lock"):
        return
    try:
        info = entry.stat() if entry is not None else os.stat(path)
    except FileNotFoundError:
        logger.debug("local_storage_list_entry_vanished", extra={"path": path})
        return
    if stat.S_ISREG(info.st_mode):
        collected.append((rel, info.st_mtime))


class LocalStorageBackend(StorageBackend):
    """
    Local filesystem storage backend.

    Keys are mapped to paths under root_dir using forward-slash separators.
    Writes use atomic temp-file + os.replace pattern.
    Path-traversal is blocked (keys with '..' raise ValueError).
    """

    prefers_prefix_bucketing: bool = True

    def __init__(self, root_dir: Path | str) -> None:
        self._root = Path(root_dir).resolve()
        self._list_lock = threading.Lock()
        self._cas_stat_tokens: OrderedDict[tuple[str, str], str] = OrderedDict()

    def __repr__(self) -> str:
        return f"LocalStorageBackend(root={self._root})"

    @property
    def locator(self) -> str:
        return self._root.as_uri()

    def _resolve_key(self, key: str) -> Path:
        """Resolve key to an absolute path, with traversal protection."""
        if ".." in key.split("/"):
            raise ValueError(f"Key must not contain '..': {key}")
        path = (self._root / key).resolve()
        if is_mirror_link(self._root / key):
            # A staged shard linked from the read-only market mirror: keep the link's own path,
            # so a write or delete replaces the link and never reaches for the mirror.
            path = (self._root / key).parent.resolve() / Path(key).name
        root_str = str(self._root)
        if not (str(path).startswith(root_str + "/") or path == self._root):
            raise ValueError(f"Key '{key}' resolves to {path} which escapes root {self._root}")
        return path

    def read_bytes(self, key: str) -> bytes:
        path = self._resolve_key(key)
        if not path.exists():
            raise FileNotFoundError(f"Key not found: {key} (path: {path})")
        return path.read_bytes()

    def write_bytes(self, key: str, data: bytes) -> None:
        path = self._resolve_key(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(suffix=".tmp", dir=str(path.parent))
        fd_closed = False
        try:
            os.write(fd, data)
            os.fsync(fd)
            os.close(fd)
            fd_closed = True
            os.replace(tmp_path, str(path))
            # Fsync parent directory so the rename itself is durable across crash.
            # Without this, the temp file contents are on-disk but the directory
            # entry (pointing at the final name) may still be in the page cache.
            dir_fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except Exception:
            if not fd_closed:
                os.close(fd)
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise

    def exists(self, key: str) -> bool:
        path = self._resolve_key(key)
        return path.exists()

    def list_keys(self, prefix: str) -> List[str]:
        """String-prefix match on the relative key path, matching S3/Blob semantics.

        ``prefix`` need not end at a separator (``"bar/foo_1d_"``). A prefix naming a real
        directory walks exactly that directory; otherwise the parent is walked and filtered
        by the literal string.
        """
        return list(self.list_entries(prefix))

    def list_entries(self, prefix: str) -> dict[str, float]:
        """Listing plus each file's mtime (``ListEntriesBackend``), at no extra cost; prefix
        semantics as in :meth:`list_keys`.
        """
        whole = self._resolve_key(prefix.rstrip("/") or ".")
        if whole.is_dir():
            base_dir, leaf = whole, ""
        else:
            dir_part, _, leaf = prefix.rpartition("/")
            base_dir = self._resolve_key(dir_part) if dir_part else self._root
        if not base_dir.is_dir():
            return {}
        root_prefix = f"{self._root}{os.sep}"
        collected: list[tuple[str, float]] = []
        # Serialize local scandir calls: concurrent threads on one directory thrash Darwin's
        # APFS vnode mutex (~18x slower than sequential).
        with self._list_lock, os.scandir(base_dir) as entries:
            for entry in entries:
                if not entry.name.startswith(leaf):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    for d, _, names in os.walk(entry.path):
                        for name in names:
                            _append_regular_file(
                                collected, root_prefix, prefix, os.path.join(d, name)
                            )
                else:
                    _append_regular_file(collected, root_prefix, prefix, entry.path, entry)
        collected.sort(key=lambda item: item[0].split("/"))
        return dict(collected)

    def delete(self, key: str) -> None:
        path = self._resolve_key(key)
        path.unlink(missing_ok=True)

    def last_modified(self, key: str) -> datetime:
        """Filesystem mtime of ``key`` as a tz-aware UTC datetime."""
        path = self._resolve_key(key)
        if not path.exists():
            raise FileNotFoundError(f"Key not found: {key} (path: {path})")
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)

    def version_token(self, key: str) -> str | None:
        """Atomic stat-based version token immune to same-second mtime ties and inode reuse."""
        if (reader := self.range_reader()) is not None:
            return reader.stat(key).version
        path = self._resolve_key(key)
        try:
            info = os.stat(path)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Key not found: {key} (path: {path})") from exc
        return f"{info.st_mtime_ns}:{info.st_ctime_ns}:{info.st_size}:{info.st_ino}"

    def version_token_for_cas_write(self, key: str, cas_version: str | None) -> str | None:
        if cas_version is None:
            return None
        if self.range_reader() is not None:
            return cas_version
        with self._list_lock:
            return self._cas_stat_tokens.pop((key, cas_version), None)

    def _version_for(self, path: Path) -> str:
        if not path.exists():
            return ABSENT_VERSION
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def cas_writer(self) -> ConditionalWriteBackend:
        return self

    def last_modified_reader(self) -> LastModifiedBackend:
        return self

    def read_bytes_with_version(self, key: str) -> Tuple[bytes, str]:
        """Read bytes plus a content-hash version token. Raises FileNotFoundError."""
        data = self.read_bytes(key)
        return data, hashlib.sha256(data).hexdigest()

    def write_bytes_if_match(self, key: str, data: bytes, expected_version: str) -> str:
        """Write iff the on-disk content hash still equals ``expected_version``.

        An exclusive ``flock`` on a sidecar ``.lock`` file spans check and write, so it is
        cross-process safe.
        """
        path = self._resolve_key(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = path.with_name(path.name + ".lock")
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            current_version = self._version_for(path)
            if current_version != expected_version:
                raise StorageWriteConflictError(
                    f"local conditional write conflict on {key}: expected version "
                    f"{expected_version!r}, current is {current_version!r}"
                )
            self.write_bytes(key, data)
            new_sha = hashlib.sha256(data).hexdigest()
            info = os.stat(path)
            stat_token = f"{info.st_mtime_ns}:{info.st_ctime_ns}:{info.st_size}:{info.st_ino}"
            with self._list_lock:
                self._cas_stat_tokens[(key, new_sha)] = stat_token
                while len(self._cas_stat_tokens) > 256:
                    self._cas_stat_tokens.popitem(last=False)
            return new_sha
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
