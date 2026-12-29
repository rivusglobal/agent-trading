"""Small local-filesystem effects the framework names, installed by the process entry
point (``set_local_file_io``); ``require_local_file_io`` raises if never installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable


class UntrustedFileError(Exception):
    """``read_trusted_bytes`` refused the file; the message says why."""


@dataclass(frozen=True)
class LocalFileIo:
    """``sleep`` in seconds; ``make_parent_dir``/``remove_file`` ignore already-present or
    absent; ``remove_tree`` ignores errors. ``atomic_write_bytes`` fsyncs a temp file,
    replaces (creating parents) and fsyncs the directory; ``create_bytes_if_absent``
    does the same exclusively (``False`` if present); ``glob`` is sorted;
    ``with_file_lock(path, body)`` runs ``body`` under an exclusive ``flock``.
    ``modified_at`` (epoch seconds) is ``None`` and ``rename_if_present`` is ``False`` for a
    file that is gone: another process may rename or delete a listed file at any time.
    ``file_token`` is ``(inode, mtime_ns, size)``, ``None`` for a file that is gone.
    ``make_private_dir`` creates a fresh directory (mode 0700, this uid) named from ``prefix``;
    ``replace_private_bytes`` replaces ``path`` atomically through a mode-0600 sibling.
    ``read_trusted_bytes`` opens ``path`` without following a symlink and judges the open
    file itself: a regular file, owned by this uid or ``owner_uid``, with no group or other
    write bit; anything else raises ``UntrustedFileError``.
    """

    sleep: Callable[[float], None]
    make_parent_dir: Callable[[Path], None]
    remove_file: Callable[[Path], None]
    remove_tree: Callable[[Path], None]
    read_bytes: Callable[[Path], bytes]
    write_bytes: Callable[[Path, bytes], None]
    atomic_write_bytes: Callable[[Path, bytes], None]
    glob: Callable[[Path, str], list[Path]]
    with_file_lock: Callable[[Path, Callable[[], None]], None]
    create_bytes_if_absent: Callable[[Path, bytes], bool]
    modified_at: Callable[[Path], float | None]
    rename_if_present: Callable[[Path, Path], bool]
    file_token: Callable[[Path], tuple[int, int, int] | None]
    make_private_dir: Callable[[str], Path]
    replace_private_bytes: Callable[[Path, bytes], None]
    read_trusted_bytes: Callable[[Path, int], bytes]


_local_file_io: LocalFileIo | None = None


def set_local_file_io(local_file_io: LocalFileIo) -> None:
    """Install this process's local file effects."""
    global _local_file_io
    _local_file_io = local_file_io


def require_local_file_io() -> LocalFileIo:
    """The installed local file effects; raises when this process never installed them."""
    if _local_file_io is None:
        raise RuntimeError(
            "local file effects are not installed; "
            "the program's start-up code must install them "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _local_file_io
