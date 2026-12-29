"""Parquet store of captured windows, one immutable object per (kind, asset, window, flush).

Layout: ``polymarket_clob_capture/<kind>/<asset>/<YYYY-MM-DD>/<window_start>-<flush_ms>.parquet``.
Open windows flush periodic partial parts and seal after closing; a shutdown flushes open windows
early and the restarted process writes further parts, so a reader concatenates every part of a
window.
"""

from __future__ import annotations

import io
import json
import re
from collections.abc import Sequence
from dataclasses import asdict
from datetime import date, datetime, timezone

import pandas as pd

from rivus.core.infra.storage.base import StorageBackend
from rivus.core.prediction_markets.clob_capture.records import (
    CaptureGap,
    CaptureKind,
    CaptureStatus,
    L1Quote,
    TradePrint,
    WindowKey,
)

_PREFIX = "polymarket_clob_capture"
STATUS_KEY = f"{_PREFIX}/status.json"
_ASSET_RE = re.compile(r"[a-z0-9]+")
_DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")

_COLUMNS: dict[CaptureKind, tuple[str, ...]] = {
    CaptureKind.L1: ("ts_ms", "recv_ms", "token_id", "outcome", "bid", "bid_sz", "ask", "ask_sz"),
    CaptureKind.TRADE: ("ts_ms", "recv_ms", "token_id", "outcome", "price", "size", "side"),
    CaptureKind.GAP: ("start_ms", "end_ms", "reason"),
}


def _utc_day(epoch_seconds: int) -> str:
    return datetime.fromtimestamp(epoch_seconds, tz=timezone.utc).strftime("%Y-%m-%d")


def _window_prefix(kind: CaptureKind, key: WindowKey) -> str:
    return f"{_PREFIX}/{kind.value}/{key.asset}/{_utc_day(key.window_start)}/{key.window_start}-"


class ClobCaptureStore:
    """Writes and reads captured windows through a ``StorageBackend``."""

    def __init__(self, backend: StorageBackend) -> None:
        self._backend = backend

    def write_part(
        self,
        kind: CaptureKind,
        key: WindowKey,
        rows: Sequence[L1Quote | TradePrint | CaptureGap],
        flush_ms: int,
    ) -> str:
        if not rows:
            raise ValueError(f"refusing to write an empty {kind.value} part for {key}")
        frame = pd.DataFrame([asdict(row) for row in rows], columns=list(_COLUMNS[kind]))
        if "outcome" in frame:
            frame["outcome"] = frame["outcome"].astype(str)
        buffer = io.BytesIO()
        frame.to_parquet(buffer, index=False)
        object_key = f"{_window_prefix(kind, key)}{flush_ms}.parquet"
        self._backend.write_bytes(object_key, buffer.getvalue())
        return object_key

    def read_window(self, kind: CaptureKind, key: WindowKey) -> pd.DataFrame:
        """Every part of one window, oldest event first; empty when nothing was captured."""
        parts = sorted(self._backend.list_keys(_window_prefix(kind, key)))
        if not parts:
            return pd.DataFrame(columns=list(_COLUMNS[kind]))
        frames = [pd.read_parquet(io.BytesIO(self._backend.read_bytes(part))) for part in parts]
        merged = pd.concat(frames, ignore_index=True)
        order = "start_ms" if kind is CaptureKind.GAP else "ts_ms"
        return merged.sort_values(order, kind="stable").reset_index(drop=True)

    def window_starts(self, kind: CaptureKind, asset: str, day: str) -> list[int]:
        """Window starts that have at least one part of ``kind`` for ``asset`` on UTC ``day``."""
        if not _ASSET_RE.fullmatch(asset):
            raise ValueError(f"asset must be a lowercase alphanumeric slug, got {asset!r}")
        if not _DAY_RE.fullmatch(day):
            raise ValueError(f"day must be YYYY-MM-DD, got {day!r}")
        date.fromisoformat(day)
        prefix = f"{_PREFIX}/{kind.value}/{asset}/{day}/"
        starts = {int(k[len(prefix) :].split("-", 1)[0]) for k in self._backend.list_keys(prefix)}
        return sorted(starts)

    def write_status(self, status: CaptureStatus) -> None:
        self._backend.write_bytes(STATUS_KEY, json.dumps(asdict(status)).encode())

    def read_status(self) -> CaptureStatus | None:
        if not self._backend.exists(STATUS_KEY):
            return None
        return CaptureStatus(**json.loads(self._backend.read_bytes(STATUS_KEY)))
