"""
Resumable research-only PIT A-share ingest CLI (SO-13: a chunk failure is skipped loudly, never
raised).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
from collections import Counter
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, TypedDict, TypeVar

import pandas as pd

from rivus.adapters.akshare.ashare_pit.constant import (
    ALL_KEY,
    DAILY,
    DATASET_SOURCE,
    DEFAULT_DATASETS,
    EM_NO_DELISTED,
    EXCHANGE_PREFIX,
    MARKET_WIDE,
    ROOT_ENV,
    SKIP_EMPTY,
    SKIP_NO_DELISTED_HISTORY,
    SKIP_SCHEMA,
    SKIP_TIMEOUT,
    SKIP_UNSUPPORTED,
    SKIP_VENDOR_ERROR,
    THROTTLE_CALL_TIMEOUT_S,
)
from rivus.adapters.akshare.ashare_pit.errors import VendorTimeoutError
from rivus.adapters.akshare.ashare_pit.sessions import sessions_in_range
from rivus.adapters.akshare.ashare_pit.store import Store
from rivus.adapters.akshare.ashare_pit.throttle import Throttle
from rivus.adapters.akshare.ashare_pit.vendor_fetcher import VendorFetcher
from rivus.adapters.akshare.ashare_pit.vendors import Vendors
from rivus.core.infra.failures.closed import capture_failure
from rivus.core.infra.failures.lens import FailureLens, no_emit


@dataclass(frozen=True)
class IngestWindow:
    universe: Path
    start: str
    end: str
    root: Path


logger = logging.getLogger(__name__)

T = TypeVar("T")


def _failure_detail(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


_CHUNK_FAILURE_LENS: FailureLens[None] = FailureLens(
    _failure_detail, lambda _exc: None, no_emit, propagate=(VendorTimeoutError,)
)


def _guarded(site: str, call: Callable[[], T]) -> tuple[T | None, str | None]:
    """``(call(), None)``, or ``(None, "<Type>: <message>")`` when it raises (SO-13)."""
    return capture_failure(
        site,
        lambda: (call(), None),
        lens=_CHUNK_FAILURE_LENS,
        otherwise=lambda record: (None, record.summary),
    )


class IngestSummary(TypedDict):
    calls: int
    seconds: float
    rows: int
    chunks_resumed: int
    non_session_rows_dropped: int
    skips_by_reason: dict[str, int]
    sources: list[str]


def read_universe(path: Path) -> list[str]:
    with Path(path).open(newline="") as handle:
        return [row["symbol"].strip() for row in csv.DictReader(handle)]


def _delisted(store: Store) -> set[str]:
    """Symbols in the SSE/SZSE delist tables already stored (empty before those are ingested)."""
    frames = [store.read(d, ALL_KEY) for d in ("delist_sh", "delist_sz")]
    return {s for frame in frames if not frame.empty for s in frame["symbol"]}


def _plan(dataset: str, symbols: list[str], start: str, end: str) -> list[str]:
    if dataset in MARKET_WIDE:
        return [ALL_KEY]
    if dataset == "names_sh":
        return [s for s in symbols if s.endswith(".SH")]
    return symbols


def run_ingest(
    window: IngestWindow,
    vendors: VendorFetcher | None = None,
    datasets: list[str] | None = None,
    max_chunks: int | None = None,
) -> IngestSummary:
    start, end = window.start, window.end
    vendors = vendors or Vendors()
    store = Store(window.root)
    symbols = read_universe(window.universe)
    sessions = set(sessions_in_range(start, end))
    skips: Counter[str] = Counter()
    stats: Counter[str] = Counter()
    began = time.monotonic()

    def skip(dataset: str, key: str, reason: str, error: str = "") -> None:
        store.skip(dataset, key, reason, error)
        skips[reason] += 1
        logger.warning(
            "ashare_pit_chunk_skipped", extra={"dataset": dataset, "key": key, "reason": reason}
        )

    def store_chunk(dataset: str, key: str, frame: pd.DataFrame) -> None:
        if dataset in DAILY and not frame.empty:
            keep = frame["date"].isin(sessions)
            stats["non_session_rows_dropped"] += int((~keep).sum())
            frame = frame[keep]
        if frame.empty:
            no_history = dataset in EM_NO_DELISTED and key in _delisted(store)
            skip(dataset, key, SKIP_NO_DELISTED_HISTORY if no_history else SKIP_EMPTY)
            return
        stats["rows"] += store.write(dataset, key, frame.reset_index(drop=True))

    for dataset in datasets or list(DEFAULT_DATASETS):
        for key in _plan(dataset, symbols, start, end):
            if store.is_done(dataset, key):
                stats["chunks_resumed"] += 1
                continue
            if max_chunks is not None and stats["calls"] >= max_chunks:
                break
            if dataset not in MARKET_WIDE and key.split(".")[-1] not in EXCHANGE_PREFIX:
                skip(dataset, key, SKIP_UNSUPPORTED)
                continue
            stats["calls"] += 1
            try:
                fetched, fetch_error = _guarded(
                    "ashare_pit.ingest.fetch", partial(vendors.fetch, dataset, key, start, end)
                )
            except VendorTimeoutError as exc:  # SO-13: a hung call is abandoned, the batch goes on
                skip(dataset, key, SKIP_TIMEOUT, str(exc))
                continue
            if fetch_error is not None:  # SO-13: one vendor failure must not stop the batch
                skip(dataset, key, SKIP_VENDOR_ERROR, fetch_error)
                continue
            _, store_error = _guarded(
                "ashare_pit.ingest.store", partial(store_chunk, dataset, key, fetched)
            )
            if store_error is not None:  # SO-13: a malformed frame is a schema skip, not a crash
                skip(dataset, key, SKIP_SCHEMA, store_error)
    summary: IngestSummary = {
        "calls": stats["calls"],
        "seconds": round(time.monotonic() - began, 2),
        "rows": stats["rows"],
        "chunks_resumed": stats["chunks_resumed"],
        "non_session_rows_dropped": stats["non_session_rows_dropped"],
        "skips_by_reason": dict(skips),
        "sources": sorted(set(DATASET_SOURCE.values())),
    }
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Research-only PIT A-share ingest (akshare/EM/Sina)."
    )
    parser.add_argument(
        "--universe", required=True, type=Path, help="CSV with symbol (000001.SZ), bucket"
    )
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--root", type=Path, default=None, help=f"default: ${ROOT_ENV}")
    parser.add_argument("--datasets", nargs="*", default=None, choices=list(DEFAULT_DATASETS))
    parser.add_argument("--max-chunks", type=int, default=None, help="max vendor calls this run")
    parser.add_argument(
        "--call-timeout",
        type=float,
        default=THROTTLE_CALL_TIMEOUT_S,
        help="hard seconds per vendor call",
    )
    args = parser.parse_args(argv)
    root = args.root or os.environ.get(ROOT_ENV)
    if not root:
        raise SystemExit(f"pass --root or set {ROOT_ENV}")
    logging.basicConfig(level=logging.INFO)
    vendors = Vendors(Throttle(timeout=args.call_timeout))
    summary = run_ingest(
        IngestWindow(args.universe, args.start, args.end, Path(root)),
        vendors,
        args.datasets,
        args.max_chunks,
    )
    logger.info("ashare_pit_ingest_summary %s", json.dumps(summary, indent=2))
