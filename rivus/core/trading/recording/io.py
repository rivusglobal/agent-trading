"""The local-filesystem effects a run's recording needs, installed by the process entry point.

The framework only names the spill directory lifecycle, the part listing and the timeline file
writer. The entry point installs them once through ``set_recording_io`` (from
``rivus.entry.compose.compose``); a recorder that needs one calls
``require_recording_io`` and raises when the process never installed it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pyarrow as pa

from rivus.core.trading.recording.timeline_writer import SnapshotTableBuilder, TimelineWriter


@dataclass(frozen=True)
class RecordingIo:
    """``new_run_dir(root)`` creates this run's spill directory; ``sweep_dead_run_dirs(root,
    keep)`` reclaims dead runs' siblings and returns how many; ``remove_run_dir`` deletes one;
    ``list_parts(directory, codec_filename)`` lists a stream's parts in write order;
    ``open_timeline_writer(schema, build, path)`` opens a temp-file-and-rename timeline writer."""

    new_run_dir: Callable[[Path], Path]
    sweep_dead_run_dirs: Callable[[Path, Path], int]
    remove_run_dir: Callable[[Path], None]
    list_parts: Callable[[Path, str], list[Path]]
    open_timeline_writer: Callable[[pa.Schema, SnapshotTableBuilder, Path], TimelineWriter]


_recording_io: RecordingIo | None = None


def set_recording_io(recording_io: RecordingIo) -> None:
    """Install this process's recording effects."""
    global _recording_io
    _recording_io = recording_io


def require_recording_io() -> RecordingIo:
    """The installed recording effects; raises when this process never installed them."""
    if _recording_io is None:
        raise RuntimeError(
            "recording effects are not installed; "
            "the program's start-up code must install them "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _recording_io
