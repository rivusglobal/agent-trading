"""Coverage report: expected vs got per dataset, plus skips by reason."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import Counter
from pathlib import Path
from typing import NotRequired, TypedDict

from rivus.adapters.akshare.ashare_pit.constant import (
    ALL_KEY,
    DAILY,
    DEFAULT_DATASETS,
    MARKET_WIDE,
    STATUS_NOT_INGESTED,
    STATUS_OK,
    VINTAGED,
)
from rivus.adapters.akshare.ashare_pit.ingest import read_universe
from rivus.adapters.akshare.ashare_pit.pit import PitReader
from rivus.adapters.akshare.ashare_pit.sessions import sessions_in_range
from rivus.adapters.akshare.ashare_pit.store import Store

logger = logging.getLogger(__name__)


class DatasetCoverage(TypedDict):
    expected: int
    got: int
    pct: float | None
    suspended_excluded: int
    skips_by_reason: dict[str, int]
    status_counts: NotRequired[dict[str, int]]  # per-symbol datasets
    missing_notice: NotRequired[int]  # vintaged datasets


class CoverageReport(TypedDict):
    """The ``coverage.json`` document."""

    start: str
    end: str
    datasets: dict[str, DatasetCoverage]
    flags: dict[str, list[str]]


def _status(store: Store, open_skips: dict, dataset: str, symbol: str) -> str:
    """ok when data exists, else the latest unresolved skip reason, else not_ingested."""
    if not store.read(dataset, symbol).empty:
        return STATUS_OK
    skip = open_skips.get((dataset, symbol))
    return skip["reason"] if skip else STATUS_NOT_INGESTED


def _symbols_for(dataset: str, symbols: list[str]) -> list[str]:
    return [s for s in symbols if dataset != "names_sh" or s.endswith(".SH")]


def status_rows(root: Path, universe: Path) -> list[dict[str, str]]:
    """One (symbol, dataset, status) row per universe name and per-symbol dataset."""
    store = Store(root)
    symbols, open_skips = read_universe(universe), store.open_skips()
    return [
        {"symbol": s, "dataset": d, "status": _status(store, open_skips, d, s)}
        for d in DEFAULT_DATASETS
        if d not in MARKET_WIDE
        for s in _symbols_for(d, symbols)
    ]


def _sh_delist_flags(store: Store, reader: PitReader, symbols: list[str]) -> list[str]:
    """SH names with a raw bar on/after their delist date (it is really 暂停上市日期)."""
    flagged = []
    for symbol in symbols:
        delist_date = reader.listing_window(symbol)[1]
        bars = store.read("raw_price", symbol)
        if symbol.endswith(".SH") and delist_date and not bars.empty:
            if bars["date"].max() >= delist_date:
                flagged.append(symbol)
    return flagged


def build_coverage(root: Path, universe: Path, start: str, end: str) -> CoverageReport:
    store, reader = Store(root), PitReader(root)
    symbols = read_universe(universe)
    sessions = sessions_in_range(start, end)
    open_skips = store.open_skips()  # latest skip per key, none once the key is done
    flags = {"sh_delist_date_before_last_bar": _sh_delist_flags(store, reader, symbols)}
    report: CoverageReport = {"start": start, "end": end, "datasets": {}, "flags": flags}
    for dataset in DEFAULT_DATASETS:
        excluded = 0
        if dataset in MARKET_WIDE:
            expected, got = 1, int(not store.read(dataset, ALL_KEY).empty)
        elif dataset in DAILY:
            expected = got = 0
            for symbol in symbols:
                list_date, delist_date = reader.listing_window(symbol)
                lo, hi = max(start, list_date or start), min(end, delist_date or end)
                window = {
                    s for s in sessions if lo <= s < hi or (delist_date is None and lo <= s <= hi)
                }
                off = window & reader.suspended_sessions(symbol, start, end)
                window -= off  # a suspended session has no bar to expect
                excluded += len(off)
                frame = store.read(dataset, symbol)
                expected += len(window)
                got += int(frame["date"].isin(window).sum()) if not frame.empty else 0
        else:
            names = _symbols_for(dataset, symbols)
            expected = len(names)
            got = sum(not store.read(dataset, s).empty for s in names)
        by_reason = Counter(s["reason"] for s in open_skips.values() if s["dataset"] == dataset)
        row: DatasetCoverage = {
            "expected": expected,
            "got": got,
            "pct": round(100.0 * got / expected, 2) if expected else None,
            "suspended_excluded": excluded,
            "skips_by_reason": dict(by_reason),
        }
        if dataset not in MARKET_WIDE:
            row["status_counts"] = dict(
                Counter(
                    _status(store, open_skips, dataset, s) for s in _symbols_for(dataset, symbols)
                )
            )
        if dataset in VINTAGED:  # rows with no announcement date are never usable: count them
            row["missing_notice"] = sum(
                int(
                    store.read(dataset, s)["notice_date"]
                    .map(lambda d: not isinstance(d, str))
                    .sum()
                )
                for s in symbols
                if not store.read(dataset, s).empty
            )
        report["datasets"][dataset] = row
    return report


def render_markdown(report: CoverageReport) -> str:
    lines = [
        f"# PIT A-share coverage {report['start']} .. {report['end']}",
        "",
        "| dataset | expected | got | % | skips |",
        "|---|---|---|---|---|",
    ]
    for name, row in report["datasets"].items():
        lines.append(
            f"| {name} | {row['expected']} | {row['got']} | {row['pct']} | "
            f"{row['skips_by_reason']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Coverage report for the PIT A-share store.")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--universe", required=True, type=Path)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    report = build_coverage(args.root, args.universe, args.start, args.end)
    (args.root / "coverage.json").write_text(json.dumps(report, indent=2))
    (args.root / "coverage.md").write_text(render_markdown(report))
    with (args.root / "coverage_status.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["symbol", "dataset", "status"])
        writer.writeheader()
        writer.writerows(status_rows(args.root, args.universe))
    logger.info("ashare_pit_coverage_report\n%s", render_markdown(report))
