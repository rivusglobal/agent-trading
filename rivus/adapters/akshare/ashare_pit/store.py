"""Parquet store + resumable manifest + skips ledger for the PIT A-share pilot."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from rivus.adapters.akshare.ashare_pit.constant import (
    DATASET_SOURCE,
    LICENSE,
    PIT_QUALITY,
    VINTAGE_KEYS,
    VINTAGED,
)

_STAMPS = frozenset({"source", "license", "ingested_at", "last_seen", "pit_quality"})


class Store:
    """
    ``<root>/<dataset>/<symbol>.parquet`` (+ ``_all.parquet``), ``manifest.jsonl``,
    ``skips.jsonl``.
    """

    def __init__(self, root: Path, clock: Callable[[], str] | None = None) -> None:
        self.root = Path(root)
        self._clock = clock or (lambda: datetime.now(timezone.utc).isoformat())
        self.root.mkdir(parents=True, exist_ok=True)
        self._manifest = self.root / "manifest.jsonl"
        self._skips = self.root / "skips.jsonl"
        self._done: set[tuple[str, str]] = set()
        if self._manifest.exists():
            for line in self._manifest.read_text().splitlines():
                entry = json.loads(line)
                self._done.add((entry["dataset"], entry["key"]))

    def path(self, dataset: str, key: str) -> Path:
        return self.root / dataset / f"{key}.parquet"

    def is_done(self, dataset: str, key: str) -> bool:
        return (dataset, key) in self._done

    def done_keys(self, dataset: str) -> set[str]:
        return {k for d, k in self._done if d == dataset}

    def write(self, dataset: str, key: str, frame: pd.DataFrame) -> int:
        """Stamp provenance, persist, mark the chunk done."""
        out = frame.copy()
        out["source"] = DATASET_SOURCE[dataset]
        out["license"] = LICENSE
        now = self._clock()
        out["ingested_at"] = now
        if dataset in PIT_QUALITY:
            out["pit_quality"] = PIT_QUALITY[dataset]
        path = self.path(dataset, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        if dataset in VINTAGED:
            out["last_seen"] = now
        if dataset in VINTAGED and path.exists():
            out = self._append_snapshots(dataset, pd.read_parquet(path), out, now)
        out.to_parquet(path, index=False)
        with self._manifest.open("a") as handle:
            handle.write(json.dumps({"dataset": dataset, "key": key, "rows": len(frame)}) + "\n")
        self._done.add((dataset, key))
        return len(frame)

    def _append_snapshots(
        self, dataset: str, before: pd.DataFrame, incoming: pd.DataFrame, now: str
    ) -> pd.DataFrame:
        """Append-only vintages, one full snapshot per report period per changing ingest.

        A period whose incoming rows equal (as a multiset, over the vendor columns) its
        latest snapshot appends nothing and moves that snapshot's ``last_seen`` to
        ``now``; otherwise the whole incoming row set is a new snapshot. Periods the
        vendor omitted stay as stored. Readers select one snapshot per period as of a date
        (``visibility.visible_by``), so an identical re-ingest never changes a past answer.
        """
        if "last_seen" not in before:
            before["last_seen"] = before["ingested_at"]
        cols = [c for c in incoming.columns if c in before.columns and c not in _STAMPS]
        period_col = VINTAGE_KEYS[dataset][0]

        def period_of(frame: pd.DataFrame) -> pd.Series:
            if period_col not in frame:
                return pd.Series("", index=frame.index)
            return frame[period_col].astype(object).where(frame[period_col].notna(), "").astype(str)

        old_periods, new_periods = period_of(before), period_of(incoming)
        newest = before["ingested_at"].groupby(old_periods).transform("max")
        latest = before[before["ingested_at"] == newest]
        latest_periods = old_periods[latest.index]
        appended: list[pd.DataFrame] = []
        for period, rows in incoming.groupby(new_periods, sort=False):
            snapshot = latest[latest_periods == period]
            same = sorted(self._signatures(rows, cols)) == sorted(self._signatures(snapshot, cols))
            if same and not snapshot.empty:
                before.loc[snapshot.index, "last_seen"] = now
            else:
                appended.append(rows)
        return pd.concat([before, *appended], ignore_index=True)

    @staticmethod
    def _signatures(frame: pd.DataFrame, cols: list[str]) -> list[str]:
        """One comparable string per row over ``cols`` (nulls normalised)."""
        cells = frame[cols].astype(object).where(frame[cols].notna(), "").astype(str)
        return ["|".join(row) for row in cells.itertuples(index=False)]

    def skip(self, dataset: str, key: str, reason: str, error: str = "") -> None:
        with self._skips.open("a") as handle:
            handle.write(
                json.dumps({"dataset": dataset, "key": key, "reason": reason, "error": error})
                + "\n"
            )

    def read(self, dataset: str, key: str) -> pd.DataFrame:
        path = self.path(dataset, key)
        return pd.read_parquet(path) if path.exists() else pd.DataFrame()

    def skips(self) -> list[dict]:
        if not self._skips.exists():
            return []
        return [json.loads(line) for line in self._skips.read_text().splitlines()]

    def open_skips(self) -> dict[tuple[str, str], dict]:
        """The LATEST skip per (dataset, key), only while that key is not done in the manifest."""
        latest = {(s["dataset"], s["key"]): s for s in self.skips()}
        return {k: s for k, s in latest.items() if k not in self._done}
