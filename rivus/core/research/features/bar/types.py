"""Small value types and enums of ``rivus.core.research.features.bar``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from typing import Mapping


@dataclass(frozen=True)
class BarPrewarmRequest:
    """``window`` is the job's explicit UTC ``(start, end)`` span, or ``None`` for the legacy
    lazy/live/paper path; ``delisting_dates`` maps every instrument to its delisting date (or
    ``None``), and optional ``listing_dates`` maps every instrument to its listing date (or
    ``None``). See :func:`rivus.core.market_data.bars.provider.prewarm_bar_cache`.
    """

    instruments: list[str]
    frequency: str
    window: tuple[datetime, datetime] | None
    delisting_dates: Mapping[str, date | None]
    listing_dates: Mapping[str, date | None] | None = None
    materialize_hot_cache: bool = True
    parallel_under_ledger: bool = False


@dataclass(frozen=True)
class BarShardTarget:
    """Whose bars (``instrument_id``/``frequency``), which month and where the shard lives.

    A month shard's window is half-open.
    """

    instrument_id: str
    frequency: str
    month_key: str
    shard_key: str
    epoch: int
    # Stored rows outside the month are dropped by default; hole repair keeps them (some are the
    # only copy of their bar).
    keep_out_of_window_rows: bool = False


class BarWriteStatus(StrEnum):
    WRITTEN = "written"  # at least one absent bar was inserted
    ALREADY_STORED = "already_stored"  # every fetched bar was already stored identically
    ALL_TAIL = "all_tail"  # every fetched bar is inside the mutable tail: nothing to store
    NO_COLD_STORE = "no_cold_store"  # no durable store configured (local dev)
    SERIES_CONFLICT = (
        "series_conflict"  # the fetched closes are on another price basis; nothing written
    )
    VENDOR_MISMATCH = "vendor_mismatch"  # the series records another vendor
    CONVENTION_REFUSED = "convention_refused"  # bar stamp-convention marker / stamp-class refusal
    CAS_LOST = "cas_lost"  # a shard changed under the claim; that month was not written
    WRITE_FAILED = "write_failed"  # the durable store raised; the read is unaffected


@dataclass(frozen=True)
class BarWriteReport:
    """``bars_inserted`` counts bars newly stored; ``bars_already_stored`` bars found identical in
    the store; ``tail_excluded`` bars newer than the immutability horizon (never stored);
    ``differing_bars`` fetched bars that differ from the stored one (the stored one is kept);
    ``detail`` names them, or the cause of a status that left the bars unstored."""

    instrument_id: str
    frequency: str
    status: BarWriteStatus
    shards_written: int
    bars_inserted: int
    bars_already_stored: int
    tail_excluded: int
    differing_bars: int
    detail: str

    @classmethod
    def nothing_written(
        cls, instrument_id: str, frequency: str, status: BarWriteStatus, detail: str
    ) -> "BarWriteReport":
        return cls(instrument_id, frequency, status, 0, 0, 0, 0, 0, detail)
