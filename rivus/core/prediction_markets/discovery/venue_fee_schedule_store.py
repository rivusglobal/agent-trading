"""VenueFeeScheduleStore -- append-only per-condition fee schedule history.

Deliberately NOT columns on the spec catalog: ``merge_new_specs`` never
overwrites an existing spec, so a fee stored there could never be corrected.
Rows are only appended; the latest row per ``condition_id`` is the schedule in
force. Storage key: ``prediction_markets/fee_schedules.parquet``.
"""

from __future__ import annotations

import io
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from typing import Iterable

import pandas as pd

from rivus.core.infra.numeric_coerce import to_int
from rivus.core.infra.storage.base import (
    ABSENT_VERSION,
    StorageBackend,
    StorageWriteConflictError,
)
from rivus.core.prediction_markets.discovery.historical_spec_catalog import (
    MERGE_MAX_ATTEMPTS,
    require_cas_backend,
)
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule

_KEY = "prediction_markets/fee_schedules.parquet"


def _to_row(s: VenueFeeSchedule) -> dict[str, object]:  # parquet boundary
    return {
        "condition_id": s.condition_id,
        "captured_at": s.captured_at.isoformat(),
        "source_host": s.source_host,
        "fee_type": s.fee_type,
        "fees_enabled": s.fees_enabled,
        "rate": str(s.rate),
        "exponent": s.exponent,
        "taker_only": s.taker_only,
        "rebate_rate": str(s.rebate_rate),
    }


def _from_row(row: dict[str, object]) -> VenueFeeSchedule:  # parquet boundary
    fee_type = row["fee_type"]
    return VenueFeeSchedule(
        condition_id=str(row["condition_id"]),
        captured_at=datetime.fromisoformat(str(row["captured_at"])),
        source_host=str(row["source_host"]),
        fee_type=None if pd.isna(fee_type) else str(fee_type),
        fees_enabled=bool(row["fees_enabled"]),
        rate=Decimal(str(row["rate"])),
        exponent=to_int(row["exponent"]),
        taker_only=bool(row["taker_only"]),
        rebate_rate=Decimal(str(row["rebate_rate"])),
    )


def _rows_from_parquet(data: bytes) -> list[VenueFeeSchedule]:
    df = pd.read_parquet(io.BytesIO(data), engine="pyarrow")
    return [_from_row(r) for r in df.to_dict(orient="records")]


def _latest(rows: Iterable[VenueFeeSchedule]) -> dict[str, VenueFeeSchedule]:
    """The newest row per condition id (``captured_at``; later append wins a tie)."""
    return {s.condition_id: s for s in sorted(rows, key=lambda s: s.captured_at)}


def _same_terms(a: VenueFeeSchedule, b: VenueFeeSchedule) -> bool:
    return replace(a, captured_at=b.captured_at) == b


class VenueFeeScheduleStore:
    def __init__(self, storage_backend: StorageBackend) -> None:
        self._storage = storage_backend

    def load_all(self) -> list[VenueFeeSchedule]:
        """Every captured row, oldest first; ``[]`` when nothing was ever captured."""
        if not self._storage.exists(_KEY):
            return []
        return _rows_from_parquet(self._storage.read_bytes(_KEY))

    def load_latest(self) -> dict[str, VenueFeeSchedule]:
        """The newest row per condition id (``captured_at``; later append wins a tie)."""
        return _latest(self.load_all())

    def append(self, schedules: Iterable[VenueFeeSchedule]) -> int:
        """Append rows whose terms differ from the condition's latest row; returns the count.

        A compare-and-swap on the stored version: a concurrent append is re-read, never dropped.
        """
        cas = require_cas_backend(self._storage, "the fee schedule store")
        incoming = list(schedules)
        for attempt in range(MERGE_MAX_ATTEMPTS):
            try:
                data, version = cas.read_bytes_with_version(_KEY)
                existing = _rows_from_parquet(data)
            except FileNotFoundError:
                existing, version = [], ABSENT_VERSION
            latest = _latest(existing)
            new: list[VenueFeeSchedule] = []
            for s in incoming:
                current = latest.get(s.condition_id)
                if current is not None and _same_terms(current, s):
                    continue
                latest[s.condition_id] = s
                new.append(s)
            if not new:
                return 0
            df = pd.DataFrame([_to_row(s) for s in existing + new])
            buf = io.BytesIO()
            df.to_parquet(buf, engine="pyarrow", index=False)
            try:
                cas.write_bytes_if_match(_KEY, buf.getvalue(), version)
            except StorageWriteConflictError:
                if attempt == MERGE_MAX_ATTEMPTS - 1:
                    raise
                continue
            return len(new)
        raise AssertionError("unreachable: the last attempt returns or raises")
