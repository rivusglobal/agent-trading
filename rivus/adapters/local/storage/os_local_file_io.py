"""The operating-system implementation of :class:`LocalFileIo`."""

import fcntl
import logging
import os
import shutil
import stat
import tempfile
import time
import uuid
from pathlib import Path
from typing import Callable

from rivus.core.market_data.local_file_io import LocalFileIo, UntrustedFileError

logger = logging.getLogger(__name__)


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _make_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _remove_file(path: Path) -> None:
    path.unlink(missing_ok=True)


def _remove_tree(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def _read_bytes(path: Path) -> bytes:
    return path.read_bytes()


def _write_bytes(path: Path, data: bytes) -> None:
    path.write_bytes(data)


def _write_synced_temp(path: Path, data: bytes, tag: str) -> Path:
    """Write ``data`` to a uniquely named fsynced sibling of ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.{tag}")
    try:
        with open(tmp, "xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def _fsync_dir(directory: Path) -> None:
    dir_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = _write_synced_temp(path, data, "tmp")
    try:
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_dir(path.parent)


def _create_bytes_if_absent(path: Path, data: bytes) -> bool:
    tmp = _write_synced_temp(path, data, "claim")
    try:
        os.link(tmp, path)
    except FileExistsError:
        return False
    finally:
        tmp.unlink(missing_ok=True)
    _fsync_dir(path.parent)
    return True


def _glob(directory: Path, pattern: str) -> list[Path]:
    return sorted(directory.glob(pattern))


def _with_file_lock(path: Path, body: Callable[[], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            body()
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _modified_at(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except FileNotFoundError:
        logger.info("local_file_gone", extra={"path": str(path), "operation": "modified_at"})
        return None


def _rename_if_present(source: Path, target: Path) -> bool:
    try:
        source.replace(target)
    except FileNotFoundError:
        logger.info("local_file_gone", extra={"path": str(source), "operation": "rename"})
        return False
    return True


def _file_token(path: Path) -> tuple[int, int, int] | None:
    try:
        info = path.stat()
    except FileNotFoundError:
        logger.info("local_file_gone", extra={"path": str(path), "operation": "file_token"})
        return None
    return (info.st_ino, info.st_mtime_ns, info.st_size)


def _make_private_dir(prefix: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))


def _replace_private_bytes(path: Path, data: bytes) -> None:
    descriptor, scratch = tempfile.mkstemp(dir=path.parent)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
    os.replace(scratch, path)


def _read_trusted_bytes(path: Path, owner_uid: int) -> bytes:
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise UntrustedFileError(str(exc.strerror)) from exc
    # Judged on the raw descriptor before any file object wraps it: wrapping a directory's
    # descriptor raises IsADirectoryError, which is not the refusal callers catch.
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise UntrustedFileError("not a regular file")
        if info.st_uid not in (os.getuid(), owner_uid):
            raise UntrustedFileError(f"owned by uid {info.st_uid}")
        if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise UntrustedFileError("writable by group or other")
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            try:
                return handle.read()
            except OSError as exc:
                raise UntrustedFileError(str(exc.strerror)) from exc
    finally:
        os.close(descriptor)


OS_LOCAL_FILE_IO = LocalFileIo(
    sleep=_sleep,
    make_parent_dir=_make_parent_dir,
    remove_file=_remove_file,
    remove_tree=_remove_tree,
    read_bytes=_read_bytes,
    write_bytes=_write_bytes,
    atomic_write_bytes=_atomic_write_bytes,
    glob=_glob,
    with_file_lock=_with_file_lock,
    create_bytes_if_absent=_create_bytes_if_absent,
    modified_at=_modified_at,
    rename_if_present=_rename_if_present,
    file_token=_file_token,
    make_private_dir=_make_private_dir,
    replace_private_bytes=_replace_private_bytes,
    read_trusted_bytes=_read_trusted_bytes,
)
