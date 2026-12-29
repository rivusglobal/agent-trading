"""Whether this process may change the canonical series files the shared catalog describes."""

from __future__ import annotations

from pathlib import Path

from rivus.core.infra.process.env_hook import read_process_env
from rivus.core.market_data.fields.constant import (
    MOUNT_TABLE_PATH,
    NODE_LOCAL_DATA_ROOT_ENV,
    SHARED_SHARE_FILESYSTEM_PREFIX,
)
from rivus.core.market_data.hooks.cloud_probe_hook import require_cloud_may_be_azure
from rivus.core.market_data.local_file_io import require_local_file_io


def series_root_is_shared(root: Path) -> bool:
    """True when every process reading the catalog sees the files written under ``root``.

    Proven from the mount table, not declared per app: an app, job or pool that lost (or never
    had) the share still has a writable ``/data``, which looks the same to every other check.
    """
    if read_process_env(NODE_LOCAL_DATA_ROOT_ENV) == "1":
        return False
    # Azure's catalog is shared by many hosts. Local and validate profiles declare another
    # cloud (one host, one disk); an undeclared cloud proves nothing, so it is checked.
    if not require_cloud_may_be_azure():
        return True
    return _filesystem_type(root.resolve()).startswith(SHARED_SHARE_FILESYSTEM_PREFIX)


def _filesystem_type(path: Path) -> str:
    """Type of the filesystem ``path`` is on: the deepest, latest mount that contains it."""
    table = Path(MOUNT_TABLE_PATH)
    if not table.exists():
        return ""  # no mount table (macOS): nothing proves a share
    deepest, fs_type = "", ""
    file_port = require_local_file_io()
    for line in file_port.read_bytes(table).decode("utf-8").splitlines():
        _, mount_point, mount_type, *_ = line.split()
        if path.is_relative_to(mount_point) and len(mount_point) >= len(deepest):
            deepest, fs_type = mount_point, mount_type
    return fs_type
