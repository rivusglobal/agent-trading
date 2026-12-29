"""TickArchiveStore: Parquet tick/depth/gap archive, one file per instrument x UTC day x
record kind: ``tick_archive/{trade,book_l2,gap}/<token>/<YYYY-MM-DD>.parquet``.

Appends rewrite only the affected day. Decimals are stored as strings (exact).
"""

from __future__ import annotations

import io
from datetime import date, datetime, timedelta
from decimal import Decimal
from itertools import groupby
from typing import TYPE_CHECKING, Iterable

import pandas as pd

from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.market_data.ticks.records import (
    BookL2Tick,
    GapRecord,
    TickChannel,
    TickRecordKind,
    TradeTick,
    utc_day_str,
)

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend

_ARCHIVE_PREFIX = "tick_archive"

# An OKX swap/futures partition written from the base-unit conversion on carries this column.
# Earlier partitions hold raw contract sizes and have no such column; merging new rows into one
# would keep the contract rows (dedup keeps the first) under a base-unit label.
SIZE_UNIT_COLUMN = "size_unit"
BASE_UNITS = "base"


class TickArchiveUnitError(ValueError):
    """A tick partition written before derivative contract sizes were converted to base units."""


def _is_contract_unit_derivative(instrument_id: str) -> bool:
    prefix = instrument_id.split(":", 1)[0]
    return prefix in require_venue_descriptors().contract_unit_prefixes()


def _encode_instrument(instrument_id: str) -> str:
    """Encode an instrument id into a single directory-safe path token."""
    if ".." in instrument_id:
        raise ValueError(f"instrument_id must not contain '..': {instrument_id!r}")
    return instrument_id.replace(":", "__")


class TickArchiveStore:
    """Reads and writes the per instrument x day tick archive."""

    def __init__(self, backend: "StorageBackend") -> None:
        self._backend = backend

    def _key(self, kind: TickRecordKind, instrument_id: str, day: str) -> str:
        return f"{_ARCHIVE_PREFIX}/{kind.value}/{_encode_instrument(instrument_id)}/{day}.parquet"

    def trade_key(self, instrument_id: str, day: str) -> str:
        return self._key(TickRecordKind.TRADE, instrument_id, day)

    def book_key(self, instrument_id: str, day: str) -> str:
        return self._key(TickRecordKind.BOOK_L2, instrument_id, day)

    def gap_key(self, instrument_id: str, day: str) -> str:
        return self._key(TickRecordKind.GAP, instrument_id, day)

    def _read_df(self, key: str) -> pd.DataFrame:
        return pd.read_parquet(io.BytesIO(self._backend.read_bytes(key)))

    def _write_df(self, key: str, df: pd.DataFrame) -> None:
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        self._backend.write_bytes(key, buf.getvalue())

    def _merge_existing(
        self, key: str, new_df: pd.DataFrame, instrument_id: str, *, sized: bool
    ) -> pd.DataFrame:
        marked = sized and _is_contract_unit_derivative(instrument_id)
        if marked:
            new_df[SIZE_UNIT_COLUMN] = BASE_UNITS
        if self._backend.exists(key):
            existing = self._read_df(key)
            if marked and SIZE_UNIT_COLUMN not in existing.columns:
                raise TickArchiveUnitError(
                    f"{key} predates the OKX base-unit size conversion (no {SIZE_UNIT_COLUMN} "
                    "column): its sizes are raw contracts. Delete the partition and re-fetch it "
                    "before appending."
                )
            return pd.concat([existing, new_df], ignore_index=True)
        return new_df

    def append_trades(self, ticks: Iterable[TradeTick]) -> None:
        """Append trades into their (instrument, day) partitions, sorted by
        ``(timestamp, sequence)``.

        De-duplicated on ``trade_id`` alone: live capture and backfill give one trade
        different ``sequence`` values, and keying on it would double volume.
        """
        rows = sorted(
            ticks,
            key=lambda t: (t.instrument_id, t.utc_day()),
        )
        for (instrument_id, day), group in groupby(
            rows, key=lambda t: (t.instrument_id, t.utc_day())
        ):
            group_list = list(group)
            new_df = pd.DataFrame(
                [
                    {
                        "timestamp": t.timestamp,
                        "sequence": t.sequence,
                        "price": str(t.price),
                        "size": str(t.size),
                        "side": t.side,
                        "trade_id": t.trade_id,
                    }
                    for t in group_list
                ]
            )
            key = self.trade_key(instrument_id, day)
            merged = self._merge_existing(key, new_df, instrument_id, sized=True)
            merged = merged.drop_duplicates(subset=["trade_id"], keep="first")
            merged = merged.sort_values(["timestamp", "sequence"]).reset_index(drop=True)
            self._write_df(key, merged)

    def has_trades(self, instrument_id: str, day: str) -> bool:
        return self._backend.exists(self.trade_key(instrument_id, day))

    def load_trades(self, instrument_id: str, day: str) -> list[TradeTick]:
        key = self.trade_key(instrument_id, day)
        if not self._backend.exists(key):
            raise FileNotFoundError(f"No trade archive for {instrument_id} on {day} (key: {key})")
        df = self._read_df(key).sort_values(["timestamp", "sequence"])
        return [
            TradeTick(
                instrument_id=instrument_id,
                timestamp=pd.Timestamp(row.timestamp).to_pydatetime(),
                sequence=int(row.sequence),
                price=Decimal(str(row.price)),
                size=Decimal(str(row.size)),
                side=str(row.side),
                trade_id=str(row.trade_id),
            )
            for row in df.itertuples(index=False)
        ]

    def append_books(self, books: Iterable[BookL2Tick]) -> None:
        rows = sorted(books, key=lambda b: (b.instrument_id, b.utc_day()))
        for (instrument_id, day), group in groupby(
            rows, key=lambda b: (b.instrument_id, b.utc_day())
        ):
            group_list = list(group)
            new_df = pd.DataFrame(
                [
                    {
                        "timestamp": b.timestamp,
                        "sequence": b.sequence,
                        "bids": [[str(p), str(s)] for p, s in b.bids],
                        "asks": [[str(p), str(s)] for p, s in b.asks],
                        "checksum": b.checksum,
                    }
                    for b in group_list
                ]
            )
            key = self.book_key(instrument_id, day)
            merged = self._merge_existing(key, new_df, instrument_id, sized=True)
            merged = merged.drop_duplicates(subset=["sequence"], keep="first")
            merged = merged.sort_values(["timestamp", "sequence"]).reset_index(drop=True)
            self._write_df(key, merged)

    def load_books(self, instrument_id: str, day: str) -> list[BookL2Tick]:
        key = self.book_key(instrument_id, day)
        if not self._backend.exists(key):
            raise FileNotFoundError(f"No book_l2 archive for {instrument_id} on {day} (key: {key})")
        df = self._read_df(key).sort_values(["timestamp", "sequence"])
        return [
            BookL2Tick(
                instrument_id=instrument_id,
                timestamp=pd.Timestamp(row.timestamp).to_pydatetime(),
                sequence=int(row.sequence),
                bids=[(Decimal(p), Decimal(s)) for p, s in row.bids],
                asks=[(Decimal(p), Decimal(s)) for p, s in row.asks],
                checksum=None if row.checksum is None else str(row.checksum),
            )
            for row in df.itertuples(index=False)
        ]

    def append_gaps(self, gaps: Iterable[GapRecord]) -> None:
        rows = sorted(gaps, key=lambda g: (g.instrument_id, g.utc_day()))
        for (instrument_id, day), group in groupby(
            rows, key=lambda g: (g.instrument_id, g.utc_day())
        ):
            group_list = list(group)
            new_df = pd.DataFrame(
                [
                    {
                        "channel": g.channel.value,
                        "gap_start": g.gap_start,
                        "gap_end": g.gap_end,
                        "reason": g.reason,
                    }
                    for g in group_list
                ]
            )
            key = self.gap_key(instrument_id, day)
            merged = self._merge_existing(key, new_df, instrument_id, sized=False)
            merged = merged.drop_duplicates(
                subset=["channel", "gap_start", "gap_end"], keep="first"
            )
            merged = merged.sort_values(["gap_start"]).reset_index(drop=True)
            self._write_df(key, merged)

    def load_gaps(self, instrument_id: str, day: str) -> list[GapRecord]:
        key = self.gap_key(instrument_id, day)
        if not self._backend.exists(key):
            raise FileNotFoundError(f"No gap archive for {instrument_id} on {day} (key: {key})")
        df = self._read_df(key).sort_values(["gap_start"])
        return [
            GapRecord(
                instrument_id=instrument_id,
                channel=TickChannel(str(row.channel)),
                gap_start=pd.Timestamp(row.gap_start).to_pydatetime(),
                gap_end=pd.Timestamp(row.gap_end).to_pydatetime(),
                reason=str(row.reason),
            )
            for row in df.itertuples(index=False)
        ]

    def has_gap(
        self,
        instrument_id: str,
        channel: TickChannel,
        window_start: datetime,
        window_end: datetime,
    ) -> bool:
        """True if any recorded gap for ``channel`` overlaps ``[window_start, window_end)``.

        Checks every UTC day spanned plus the day before (gaps are filed by their start day
        and may cross midnight).
        """
        start_day = date.fromisoformat(utc_day_str(window_start))
        end_day = date.fromisoformat(utc_day_str(window_end))
        # One day before start_day covers a boundary-spanning gap filed on the
        # prior day; then every day through end_day inclusive.
        cur = start_day - timedelta(days=1)
        while cur <= end_day:
            day = cur.isoformat()
            cur += timedelta(days=1)
            key = self.gap_key(instrument_id, day)
            if not self._backend.exists(key):
                continue
            for gap in self.load_gaps(instrument_id, day):
                if gap.channel != channel:
                    continue
                if gap.gap_start < window_end and gap.gap_end > window_start:
                    return True
        return False
