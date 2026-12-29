"""Local-filesystem implementation of :class:`RecordingIo`: spill directories, part listing and
the temp-file-plus-atomic-rename timeline writer."""

import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from rivus.core.backtesting.bar_snapshot import BarSnapshot
from rivus.core.trading.recording.constant import RUN_DIR_PREFIX
from rivus.core.trading.recording.io import RecordingIo
from rivus.core.trading.recording.parquet_stream_source import PART_SUFFIX, part_stem
from rivus.core.trading.recording.spill_root import owning_pid, process_is_alive
from rivus.core.trading.recording.timeline_writer import SnapshotTableBuilder

logger = logging.getLogger(__name__)


class PathTimelineWriter:
    """Streams row groups into a sibling temp file; ``commit`` renames it into place."""

    def __init__(self, schema: pa.Schema, build: SnapshotTableBuilder, path: Path) -> None:
        self._build = build
        self._path = path
        self._closed = False
        self._committed = False
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, self._tmp_path = tempfile.mkstemp(
            prefix=path.name + ".", suffix=".tmp", dir=path.parent
        )
        os.close(fd)
        opened = False
        try:
            self._writer = pq.ParquetWriter(self._tmp_path, schema)
            opened = True
        finally:
            if not opened:
                Path(self._tmp_path).unlink(missing_ok=True)

    def write_chunk(self, chunk: Sequence[BarSnapshot]) -> None:
        table = self._build(chunk)
        if table.num_rows:
            self._writer.write_table(table)
        # Drop this chunk's table before the next is built: keeps the transient O(chunk).
        del table

    def close(self) -> None:
        self._closed = True
        self._writer.close()

    def commit(self) -> None:
        os.replace(self._tmp_path, self._path)
        self._committed = True

    def abort(self) -> None:
        try:
            if not self._closed:
                self._closed = True
                self._writer.close()
        finally:
            Path(self._tmp_path).unlink(missing_ok=True)
            if self._committed:
                self._path.unlink(missing_ok=True)


def new_run_dir(root: Path) -> Path:
    """Create and return this run's own spill directory under ``root``.

    The name embeds the owning pid, which a later run reads to decide whether a sibling still has a
    live owner.
    """
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / f"{RUN_DIR_PREFIX}{os.getpid()}_{os.urandom(8).hex()}"
    run_dir.mkdir()
    return run_dir


def sweep_dead_run_dirs(root: Path, keep: Path) -> int:
    """Remove sibling run directories whose owning process no longer exists.

    Reclaims SIGKILLed runs. Removes only when the owner is provably gone; a name
    without a parseable pid is left alone (the root is shared). A dead run's parts are
    readable and still deleted, since nothing resumes them and disk would grow without
    bound; the log records how many complete parts were destroyed.
    """
    if not root.is_dir():
        return 0

    removed = 0
    for candidate in root.iterdir():
        if candidate == keep or not candidate.is_dir():
            continue
        pid = owning_pid(candidate.name)
        if pid is None or process_is_alive(pid):
            continue
        readable_parts = len(list(candidate.glob("*.parquet")))
        try:
            shutil.rmtree(candidate)
        except FileNotFoundError:
            # A concurrent sweeper (another xdist worker, or another session on
            # this shared machine) reclaimed the same dead directory between our
            # liveness check and the rmtree. That is the outcome we wanted, not a
            # failure of THIS process's engine construction: skip and carry on.
            # Only the vanished-directory case is tolerated -- a genuine failure
            # (permissions, a file that survives the delete) still raises.
            continue
        removed += 1
        logger.info(
            "recording_spill_reclaimed",
            extra={
                "run_dir": str(candidate),
                "dead_pid": pid,
                "discarded_readable_parts": readable_parts,
            },
        )
    return removed


def remove_run_dir(run_dir: Path) -> None:
    shutil.rmtree(run_dir, ignore_errors=False)


def sorted_parts(directory: Path, codec_filename: str) -> list[Path]:
    """Every complete part for one stream, in written order (by parsed integer index, not
    by name).
    """
    stem = part_stem(codec_filename)
    parts = list(directory.glob(f"{stem}_*{PART_SUFFIX}"))
    return sorted(parts, key=lambda path: int(path.name[len(stem) + 1 : -len(PART_SUFFIX)]))


LOCAL_RECORDING_IO = RecordingIo(
    new_run_dir=new_run_dir,
    sweep_dead_run_dirs=sweep_dead_run_dirs,
    remove_run_dir=remove_run_dir,
    list_parts=sorted_parts,
    open_timeline_writer=PathTimelineWriter,
)
