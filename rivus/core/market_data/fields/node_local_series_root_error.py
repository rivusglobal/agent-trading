"""Raised when a process without the shared data share would write a canonical series."""

from __future__ import annotations

from pathlib import Path


class NodeLocalSeriesRootError(RuntimeError):
    """The field root of this process is not the shared data share.

    Writing here would put the series on the task's own disk, where it disappears with the task
    while the shared catalog goes on describing it. Not retryable: ingest the series through a
    job that mounts the shared data share.
    """

    retryable = False

    def __init__(self, root: Path, field_name: str, instrument_id: str) -> None:
        self.root = root
        self.field_name = field_name
        self.instrument_id = instrument_id
        super().__init__(
            f"Refusing to write canonical series {field_name}:{instrument_id} under {root}: "
            "this process's data root is not the shared data share (node-local task, or the share "
            "is not mounted), so the series would be lost with it while the shared catalog "
            "describes it. A one-disk local run must set RIVUS_CLOUD_BACKEND=aws (unset or blank "
            "is checked like azure)."
        )
