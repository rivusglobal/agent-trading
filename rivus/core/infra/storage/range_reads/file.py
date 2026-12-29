"""A seekable binary file over one object of a ``RangeReadBackend``."""

from __future__ import annotations

import bisect
import io
import struct
from collections.abc import Buffer, Callable, Collection
from dataclasses import dataclass
from typing import TypeVar

import pyarrow as pa
import pyarrow.parquet as pq

from rivus.core.infra.storage.base import RangeReadBackend, RangeReadStat, StorageBackend
from rivus.core.infra.storage.range_reads.errors import RangeReadVersionChangedError

_MIN_FOOTER_TAIL_BYTES = 65_536
_MAX_FOOTER_TAIL_BYTES = 131_072
_DEFAULT_RANGE_GAP_BYTES = 65_536


def _merge_spans(spans: Collection[tuple[int, bytes]]) -> list[tuple[int, bytes]]:
    merged: list[tuple[int, bytes]] = []
    for offset, data in sorted(spans, key=lambda span: span[0]):
        if not data:
            continue
        end = offset + len(data)
        if merged:
            prev_off, prev_data = merged[-1]
            prev_end = prev_off + len(prev_data)
            if offset <= prev_end:
                if end > prev_end:
                    merged[-1] = (prev_off, prev_data + data[prev_end - offset :])
                continue
        merged.append((offset, data))
    return merged


@dataclass(frozen=True)
class SparseParquetSource:
    """Pinned Parquet object metadata and footer bytes for coalesced row-group reads."""

    backend: RangeReadBackend
    key: str
    stat: RangeReadStat
    tail_span: tuple[int, bytes]
    metadata: pq.FileMetaData


class RangeReadFile(io.RawIOBase):
    """Seekable read-only file whose every ``readinto`` is one ranged read.

    Wrap in ``io.BufferedReader`` so small footer reads coalesce; peak memory is the read size.
    """

    def __init__(self, backend: RangeReadBackend, key: str) -> None:
        self._backend = backend
        self._key = key
        stat = backend.stat(key)
        self._size = stat.size
        self._version = stat.version
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self._pos + offset
        elif whence == io.SEEK_END:
            target = self._size + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        if target < 0:
            raise ValueError(f"negative seek position: {target}")
        self._pos = target
        return self._pos

    def read(self, size: int = -1) -> bytes:
        """Up to ``size`` bytes (all that remain when negative), never allocating past the end."""
        remaining = max(self._size - self._pos, 0)
        wanted = remaining if size < 0 else min(size, remaining)
        if wanted == 0:
            return b""
        return self._fetch(wanted)

    def readinto(self, buffer: Buffer) -> int:
        view = memoryview(buffer)
        wanted = min(len(view), self._size - self._pos)
        if wanted <= 0:
            return 0
        view[:wanted] = self._fetch(wanted)
        return wanted

    def _fetch(self, wanted: int) -> bytes:
        """The next ``wanted`` bytes as the one ranged read's own buffer, advancing the position."""
        data = self._backend.read_range(self._key, self._pos, wanted, self._version)
        if len(data) != wanted:
            raise OSError(
                f"short ranged read of {self._key}: wanted {wanted} bytes at {self._pos}, "
                f"got {len(data)}"
            )
        self._pos += wanted
        return data


def as_range_read_backend(backend: StorageBackend) -> RangeReadBackend | None:
    """Return ``backend`` when it supports byte-range reads, else ``None``."""
    return backend if isinstance(backend, RangeReadBackend) else None


def open_parquet_file(backend: StorageBackend, key: str) -> pq.ParquetFile:
    """A lazy ``ParquetFile`` over ``key``: footer and only the column chunks later read.

    A range-capable backend never materialises the object; any other downloads it whole.
    Raises ``FileNotFoundError`` when the object is absent.
    """
    range_backend = as_range_read_backend(backend)
    if range_backend is not None:
        return pq.ParquetFile(io.BufferedReader(RangeReadFile(range_backend, key)))
    return pq.ParquetFile(pa.BufferReader(backend.read_bytes(key)))


class SparseRangeFile(io.RawIOBase):
    """Seekable read-only file backed by pre-fetched ``(offset, data)`` byte spans.

    Serves reads contained in pre-fetched spans from memory with zero extra I/O, and
    only issues ``backend.read_range`` if a reader accesses an uncached byte range.
    """

    def __init__(
        self,
        backend: RangeReadBackend,
        key: str,
        size: int,
        version: str,
        spans: Collection[tuple[int, bytes]],
    ) -> None:
        self._backend = backend
        self._key = key
        self._size = size
        self._version = version
        self._spans = _merge_spans(spans)
        self._starts = [span[0] for span in self._spans]
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self._pos + offset
        elif whence == io.SEEK_END:
            target = self._size + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        if target < 0:
            raise ValueError(f"negative seek position: {target}")
        self._pos = target
        return self._pos

    def read(self, size: int = -1) -> bytes:
        remaining = max(self._size - self._pos, 0)
        wanted = remaining if size < 0 else min(size, remaining)
        if wanted == 0:
            return b""
        idx = bisect.bisect_right(self._starts, self._pos) - 1
        if idx >= 0:
            span_offset, span_bytes = self._spans[idx]
            rel = self._pos - span_offset
            if 0 <= rel and rel + wanted <= len(span_bytes):
                self._pos += wanted
                return span_bytes[rel : rel + wanted]
        data = self._backend.read_range(self._key, self._pos, wanted, self._version)
        if len(data) != wanted:
            raise OSError(
                f"short ranged read of {self._key}: wanted {wanted} bytes at {self._pos}, "
                f"got {len(data)}"
            )
        self._pos += wanted
        return data

    def readinto(self, buffer: Buffer) -> int:
        view = memoryview(buffer)
        wanted = min(len(view), self._size - self._pos)
        if wanted <= 0:
            return 0
        view[:wanted] = self.read(wanted)
        return wanted


def open_sparse_parquet_footer(
    backend: RangeReadBackend,
    key: str,
    *,
    stat: RangeReadStat | None = None,
) -> SparseParquetSource:
    """Read a Parquet file's footer in 1-2 range reads without reading any row group."""
    resolved_stat = backend.stat(key) if stat is None else stat
    tail_len = min(
        resolved_stat.size,
        max(_MIN_FOOTER_TAIL_BYTES, min(_MAX_FOOTER_TAIL_BYTES, resolved_stat.size // 32)),
    )
    tail_offset = resolved_stat.size - tail_len
    tail_bytes = backend.read_range(key, tail_offset, tail_len, resolved_stat.version)
    if len(tail_bytes) != tail_len:
        raise OSError(
            f"short ranged read of {key}: wanted {tail_len} bytes at {tail_offset}, "
            f"got {len(tail_bytes)}"
        )
    if len(tail_bytes) >= 8:
        footer_len = struct.unpack("<I", tail_bytes[-8:-4])[0]
        needed_start = resolved_stat.size - footer_len - 8
        if 0 <= needed_start < tail_offset:
            prefix_len = tail_offset - needed_start
            prefix_bytes = backend.read_range(key, needed_start, prefix_len, resolved_stat.version)
            if len(prefix_bytes) != prefix_len:
                raise OSError(
                    f"short ranged read of {key}: wanted {prefix_len} bytes at {needed_start}, "
                    f"got {len(prefix_bytes)}"
                )
            tail_offset = needed_start
            tail_bytes = prefix_bytes + tail_bytes
    tail_span = (tail_offset, tail_bytes)
    pf = pq.ParquetFile(
        SparseRangeFile(backend, key, resolved_stat.size, resolved_stat.version, [tail_span])
    )
    return SparseParquetSource(
        backend=backend,
        key=key,
        stat=resolved_stat,
        tail_span=tail_span,
        metadata=pf.metadata,
    )


def read_parquet_row_group_projected(
    source: SparseParquetSource,
    row_group_index: int,
    columns: Collection[str],
    *,
    gap_bytes: int = _DEFAULT_RANGE_GAP_BYTES,
) -> pa.Table:
    """Read ``columns`` of one row group using coalesced ``read_range`` requests."""
    col_set = set(columns)
    rg = source.metadata.row_group(row_group_index)
    ranges: list[tuple[int, int]] = []
    for col_idx in range(rg.num_columns):
        col_meta = rg.column(col_idx)
        if col_meta.path_in_schema not in col_set:
            continue
        offsets = [
            off
            for off in (col_meta.dictionary_page_offset, col_meta.data_page_offset)
            if off is not None and off > 0
        ]
        if not offsets:
            continue
        start = min(offsets)
        ranges.append((start, start + col_meta.total_compressed_size))
    ranges.sort()
    merged: list[tuple[int, int]] = []
    for start, end in ranges:
        if merged and start - merged[-1][1] <= gap_bytes:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    spans: list[tuple[int, bytes]] = [source.tail_span]
    for start, end in merged:
        length = end - start
        data = source.backend.read_range(source.key, start, length, source.stat.version)
        if len(data) != length:
            raise OSError(
                f"short ranged read of {source.key}: wanted {length} bytes at {start}, "
                f"got {len(data)}"
            )
        spans.append((start, data))
    pf = pq.ParquetFile(
        SparseRangeFile(
            source.backend,
            source.key,
            source.stat.size,
            source.stat.version,
            spans,
        )
    )
    return pf.read_row_group(row_group_index, columns=list(columns), use_threads=False)


_T = TypeVar("_T")


def read_from_current_version(read: Callable[[], _T]) -> _T:
    """``read()``, run once more if the object was rewritten mid-read.

    ``read`` must open the object itself, so the second attempt pins the new version; a
    second rewrite raises ``RangeReadVersionChangedError`` rather than loop.
    """
    try:
        return read()
    except RangeReadVersionChangedError:
        return read()
