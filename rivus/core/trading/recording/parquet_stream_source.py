"""Parquet-backed stream source for ``RecordingMode.SPILL``."""

from pathlib import Path
from typing import Iterator, List, Optional, TypeVar

import pyarrow.parquet as pq

from rivus.core.trading.recording.codec import RecordingCodec
from rivus.core.trading.recording.io import require_recording_io
from rivus.core.trading.recording.recorded_stream_source import RecordedStreamSource

T = TypeVar("T")

PART_SUFFIX = ".parquet"
# In-flight parts carry this extra suffix so they do NOT match the readable
# glob. A part is renamed onto its final name only after its writer closed and
# wrote a footer, so every file the reader picks up is complete -- including
# after a SIGKILL, which is the whole point of rotating per flush.
IN_FLIGHT_SUFFIX = ".partial"


def part_stem(codec_filename: str) -> str:
    """Shared filename stem for one stream's rotated parts."""
    if not codec_filename.endswith(PART_SUFFIX):
        raise ValueError(f"recording codec filename must end with {PART_SUFFIX}: {codec_filename}")
    return codec_filename[: -len(PART_SUFFIX)]


def part_name(codec_filename: str, index: int) -> str:
    """Name of rotation part ``index``: ``<stem>_000000.parquet``."""
    return f"{part_stem(codec_filename)}_{index:06d}{PART_SUFFIX}"


class ParquetStreamSource(RecordedStreamSource[T]):
    """Reads rows back one Parquet row group at a time, across rotated parts.

    ``pq.read_table`` is never used -- it materializes the whole file, which is
    exactly the residency this package removes. ``iter_batches`` is not used
    either: it coalesces across row-group boundaries (a 2-row group followed by
    a 0-row and a 1-row group arrives as a single 3-row batch), so it does not
    bound one allocation to one group.

    Each part is complete: a Parquet file has no readable footer until its
    writer is closed, and :class:`ParquetRecordingSink` publishes a part under
    its final name only after closing it. A crashed run therefore leaves every
    already-flushed part readable, which is why this reads a directory rather
    than a single file handed over by a closed sink.
    """

    def __init__(self, directory: Path, codec: RecordingCodec[T]) -> None:
        self._directory = directory
        self._codec = codec
        self._parts: Optional[List[Path]] = None
        self._row_count: Optional[int] = None

    def _part_paths(self) -> List[Path]:
        # Cached: parts are immutable once published, and both ``row_count``
        # and every evaluation pass need the list.
        if self._parts is None:
            self._parts = require_recording_io().list_parts(self._directory, self._codec.filename)
        return self._parts

    def row_count(self) -> int:
        if self._row_count is None:
            self._row_count = sum(
                pq.ParquetFile(path).metadata.num_rows for path in self._part_paths()
            )
        return self._row_count

    def iter_rows(self) -> Iterator[T]:
        for path in self._part_paths():
            parquet_file = pq.ParquetFile(path)
            for group_index in range(parquet_file.num_row_groups):
                yield from self._codec.decode(parquet_file.read_row_group(group_index))
