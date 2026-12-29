"""One file that holds a series' settled monthly shards: ``{sid}_{freq}_{YYYYMM}-{YYYYMM}_R``.

The monthly shards stay the source. A compact file records each shard it was built from, so a
reader can tell it is stale and the data fingerprint can name the same bytes either way.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from enum import StrEnum

import pyarrow as pa
import pyarrow.feather as pa_feather

from rivus.core.market_data.bars.timestamp_convention import (
    CONVENTION_METADATA_KEY,
    SERIES_EPOCH_METADATA_KEY,
)
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.market_data.series.types import SeriesFamily

BAR_COMPACT_PREFIX = "bar/compact/"
_SOURCES_KEY = b"rivus.compact_sources"
_EPOCH_TOKEN = re.compile(r"^e(\d+)_")
_RANGE_TOKEN = re.compile(r"(?:e\d+_)?(\d{4})(\d{2})-(\d{4})(\d{2})_R")
_MONTHLY_TOKEN = re.compile(r"(?:e\d+_)?(\d{4})(\d{2})_M\.feather")
# The last month a shard of any layout holds: monthly, consolidated or compact range.
_LAST_MONTH_TOKEN = re.compile(r"(?:e\d+_)?(?:\d{6}-)?(\d{4})(\d{2})(?:_M|_R)?\.feather")
# Not 1m: its month is already ~2 MB, decoding rows is the cost there, and one file per series
# made a three-month read twice as slow.
COMPACTED_FREQUENCIES = ("1d", "1h")
# The newest months still take daily top-ups and corrections; a compact file holding them would
# go stale every day.
COMPACT_MONTHS_LEFT_AS_SHARDS = 2


class CompactReconcileStatus(StrEnum):
    NOT_COMPACTABLE = "not_compactable"
    NO_COLD_STORE = "no_cold_store"
    CURRENT = "current"
    MISSING_CURRENT_SHARDS = "missing_current_shards"
    WOULD_REBUILD = "would_rebuild"
    WOULD_REMOVE = "would_remove"
    REBUILT = "rebuilt"
    REMOVED = "removed"


@dataclass(frozen=True)
class CompactReconcileReport:
    instrument_id: str
    frequency: str
    epoch: int
    status: CompactReconcileStatus
    stale_keys: tuple[str, ...] = ()
    current_monthly_shards: int = 0
    rebuilt_key: str | None = None
    removed_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class MonthlyShardRef:
    month: tuple[int, int]
    key: str
    modified: float


@dataclass(frozen=True)
class CompactSource:
    """One monthly shard inside a compact file: its name, listed mtime and bytes."""

    name: str
    modified: float
    size: int
    sha256: str


@dataclass(frozen=True)
class SourceShard:
    name: str
    modified: float
    data: bytes


def compactable(series: SeriesId) -> bool:
    """Whether a compact file of ``series`` is ever staged.

    Never for prediction markets: jobs write 100k+ of their contracts into one directory, and
    looking for a compact file lists that directory.
    """
    return (
        series.frequency in COMPACTED_FREQUENCIES
        and series.family is not SeriesFamily.PREDICTION_MARKET
    )


def strip_epoch_token(token: str) -> str:
    """Remove an optional leading ``e<epoch>_`` token from a shard period token."""
    return _EPOCH_TOKEN.sub("", token, count=1)


def parse_shard_epoch_token(name: str, shard_prefix: str) -> int | None:
    """The integer epoch encoded in ``{shard_prefix}e<N>_...``, or ``None`` if un-prefixed."""
    if not name.startswith(shard_prefix):
        return None
    match = _EPOCH_TOKEN.match(name.removeprefix(shard_prefix))
    return int(match.group(1)) if match is not None else None


def parse_monthly_shard_month(name: str, shard_prefix: str) -> tuple[int, int] | None:
    """``(year, month)`` of a ``{shard_prefix}[e<N>_]YYYYMM_M.feather`` filename, else ``None``."""
    if not name.startswith(shard_prefix):
        return None
    match = _MONTHLY_TOKEN.fullmatch(name.removeprefix(shard_prefix))
    if match is None:
        return None
    year, month = int(match.group(1)), int(match.group(2))
    if not 1 <= month <= 12:
        return None
    return (year, month)


def shard_ends_before(name: str, shard_prefix: str, day: date) -> bool:
    """True when ``name`` says it holds only months before ``day``'s; an unread name is False."""
    if not name.startswith(shard_prefix):
        return False
    match = _LAST_MONTH_TOKEN.fullmatch(name.removeprefix(shard_prefix))
    if match is None:
        return False
    year, month = int(match.group(1)), int(match.group(2))
    if not 1 <= month <= 12:
        return False
    return (year, month) < (day.year, day.month)


def settled_monthly_run(shards: Sequence[MonthlyShardRef]) -> list[MonthlyShardRef]:
    """The unbroken run of settled months ending just before the newest shards left uncompacted."""
    settled = sorted(shards, key=lambda shard: shard.month)[:-COMPACT_MONTHS_LEFT_AS_SHARDS]
    if not settled:
        return []
    first = len(settled) - 1
    while first > 0 and next_month(*settled[first - 1].month) == settled[first].month:
        first -= 1
    return settled[first:]


def compact_shard_key(
    shard_prefix: str, first: tuple[int, int], last: tuple[int, int], *, epoch: int = 0
) -> str:
    """Cold-store key for a compact file spanning ``first`` through ``last`` inclusive."""
    epoch_part = f"e{epoch}_" if epoch > 0 else ""
    return (
        f"{BAR_COMPACT_PREFIX}{shard_prefix}{epoch_part}"
        f"{first[0]}{first[1]:02d}-{last[0]}{last[1]:02d}_R.feather"
    )


def range_months(token: str) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """First and last ``(year, month)`` of a ``YYYYMM-YYYYMM_R`` token, else ``None``."""
    match = _RANGE_TOKEN.fullmatch(token)
    if match is None:
        return None
    first_year, first_month, last_year, last_month = (int(group) for group in match.groups())
    return (first_year, first_month), (last_year, last_month)


def month_start(year: int, month: int) -> datetime:
    return datetime(year, month, 1, tzinfo=timezone.utc)


def next_month(year: int, month: int) -> tuple[int, int]:
    return (year + 1, 1) if month == 12 else (year, month + 1)


def _rows_belong(table: pa.Table, year: int, month: int) -> bool:
    stamps = table.column("timestamp")
    if not pa.types.is_timestamp(stamps.type) or stamps.type.tz is None or table.num_rows == 0:
        return False
    values = stamps.to_pylist()
    return month_start(year, month) <= min(values) and max(values) < month_start(
        *next_month(year, month)
    )


def compact_bytes(shards: Sequence[SourceShard]) -> bytes | None:
    """The compact file of consecutive monthly shards, oldest first.

    ``None`` when one file could not hold exactly what the shards hold: mixed convention or
    epoch, a column with two types, or a row outside its shard's month.
    """
    tables: list[pa.Table] = []
    stamps: set[tuple[bytes | None, bytes | None]] = set()
    types: dict[str, pa.DataType] = {}
    for shard in shards:
        table = pa_feather.read_table(pa.BufferReader(shard.data))
        month = shard.name.removesuffix("_M.feather")[-6:]
        if not _rows_belong(table, int(month[:4]), int(month[4:])):
            return None
        if any(types.setdefault(f.name, f.type) != f.type for f in table.schema):
            return None
        metadata = table.schema.metadata or {}
        stamps.add((metadata.get(CONVENTION_METADATA_KEY), metadata.get(SERIES_EPOCH_METADATA_KEY)))
        tables.append(table.replace_schema_metadata(None))
    if len(stamps) != 1:
        return None
    ((convention, epoch),) = stamps
    sources = [
        asdict(CompactSource(s.name, s.modified, len(s.data), hashlib.sha256(s.data).hexdigest()))
        for s in shards
    ]
    metadata = {_SOURCES_KEY: json.dumps(sources).encode()}
    if convention is not None:
        metadata[CONVENTION_METADATA_KEY] = convention
    if epoch is not None:
        metadata[SERIES_EPOCH_METADATA_KEY] = epoch
    merged = pa.concat_tables(tables, promote_options="default").combine_chunks()
    buffer = io.BytesIO()
    pa_feather.write_feather(merged.replace_schema_metadata(metadata), buffer)
    return buffer.getvalue()


def compacted_month(compact: bytes, name: str) -> bytes | None:
    """Monthly shard ``name`` as the compact file holds it, ``None`` when it does not."""
    if name not in {source.name for source in compact_sources(compact)}:
        return None
    table = pa_feather.read_table(pa.BufferReader(compact))
    month = name.removesuffix("_M.feather")[-6:]
    first = month_start(int(month[:4]), int(month[4:]))
    after = month_start(*next_month(first.year, first.month))
    held = pa.array([first <= stamp < after for stamp in table.column("timestamp").to_pylist()])
    buffer = io.BytesIO()
    pa_feather.write_feather(table.filter(held), buffer)
    return buffer.getvalue()


def compact_sources(compact: bytes) -> tuple[CompactSource, ...]:
    """The shards a compact file was built from (reads its schema only)."""
    with pa.ipc.open_file(pa.BufferReader(compact)) as reader:
        recorded = (reader.schema.metadata or {})[_SOURCES_KEY]
    return tuple(CompactSource(**entry) for entry in json.loads(recorded))
