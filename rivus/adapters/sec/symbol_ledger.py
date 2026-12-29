"""Dated ledger of which SEC filer (CIK) holds a ticker symbol.

EDGAR's ticker list carries only today's holders, so every fetch of it is recorded here
(cold store, conditional write). The packaged seed holds what was already gone when
recording started, and predecessor registrants (``successor_cik``). A symbol that changes
filer gets a new row, and each filer answers only for what was filed while it held it.
"""

from __future__ import annotations

import csv
import io
import logging
from collections.abc import Mapping
from dataclasses import astuple, dataclass, fields, replace
from datetime import date
from pathlib import Path

from rivus.core.infra.storage.base import (
    ABSENT_VERSION,
    ConditionalWriteBackend,
    StorageBackend,
    StorageWriteConflictError,
)

logger = logging.getLogger(__name__)

_WHEEL_PACKAGE_DATA: tuple[str, ...] = ("sec_symbol_ledger_seed.csv",)
SEED_PATH = Path(__file__).parent / "sec_symbol_ledger_seed.csv"
LEDGER_KEY = "crosswalk/sec_symbol_ledger.csv"
SOURCE_TICKER_LIST = "sec company_tickers.json"
# A write that loses the conditional write re-reads the winner and records again.
_WRITE_ATTEMPTS = 3


@dataclass(frozen=True)
class SymbolEntry:
    """One filer's hold on a symbol; ``first_seen`` is ``None`` when it predates recording."""

    symbol: str
    cik: int
    first_seen: date | None
    last_seen: date | None
    source: str
    successor_cik: int | None

    @property
    def key(self) -> tuple[str, int, date | None]:
        return self.symbol, self.cik, self.first_seen


@dataclass(frozen=True)
class FilerWindow:
    """A holder of a symbol: it answers for filings in ``[filed_from, filed_before)``."""

    cik: int
    predecessors: tuple[int, ...]
    filed_from: date | None
    filed_before: date | None

    @property
    def ciks(self) -> tuple[int, ...]:
        """Every registrant whose filings this holder answers for, predecessors first."""
        return (*self.predecessors, self.cik)

    def covers(self, filed: date) -> bool:
        return (self.filed_from is None or filed >= self.filed_from) and (
            self.filed_before is None or filed < self.filed_before
        )


def _parse(text: str) -> dict[tuple[str, int, date | None], SymbolEntry]:
    entries = (
        SymbolEntry(
            symbol=row["symbol"],
            cik=int(row["cik"]),
            first_seen=date.fromisoformat(row["first_seen"]) if row["first_seen"] else None,
            last_seen=date.fromisoformat(row["last_seen"]) if row["last_seen"] else None,
            source=row["source"],
            successor_cik=int(row["successor_cik"]) if row["successor_cik"] else None,
        )
        for row in csv.DictReader(io.StringIO(text, newline=""))
    )
    return {entry.key: entry for entry in entries}


def _render(entries: Mapping[tuple[str, int, date | None], SymbolEntry]) -> bytes:
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(f.name for f in fields(SymbolEntry))
    for entry in sorted(entries.values(), key=lambda e: (e.symbol, e.first_seen or date.min)):
        writer.writerow("" if value is None else value for value in astuple(entry))
    return out.getvalue().encode("utf-8")


class SecSymbolLedger:
    """The packaged seed overlaid with the recorded rows in ``backend``."""

    def __init__(self, backend: StorageBackend) -> None:
        if not isinstance(backend, ConditionalWriteBackend):
            raise TypeError(f"{type(backend).__name__} has no conditional writes")
        self._backend = backend
        self._seed = _parse(SEED_PATH.read_text(encoding="utf-8"))
        # Read once per instance (one run): a lookup per instrument must not re-read the store.
        self._by_symbol: dict[str, list[SymbolEntry]] | None = None

    def _entries(self, symbol: str) -> list[SymbolEntry]:
        if self._by_symbol is None:
            by_symbol: dict[str, list[SymbolEntry]] = {}
            # Seed and recorded rows side by side: a recorded row must not hide a successor.
            for entry in sorted(
                (*self._seed.values(), *self._read()[0].values()),
                key=lambda e: e.first_seen or date.min,
            ):
                by_symbol.setdefault(entry.symbol, []).append(entry)
            self._by_symbol = by_symbol
        return self._by_symbol.get(symbol, [])

    def _read(self) -> tuple[dict[tuple[str, int, date | None], SymbolEntry], str]:
        if not self._backend.exists(LEDGER_KEY):
            return {}, ABSENT_VERSION
        data, version = self._backend.read_bytes_with_version(LEDGER_KEY)
        return _parse(data.decode("utf-8")), version

    def observe(self, listed: Mapping[str, int], today: date) -> None:
        """Record today's symbol -> CIK list."""
        for attempt in range(_WRITE_ATTEMPTS):
            recorded, version = self._read()
            stored = dict(recorded)
            current = {
                entry.symbol: entry
                for entry in sorted(
                    {**self._seed, **recorded}.values(), key=lambda e: e.first_seen or date.min
                )
                if entry.successor_cik is None
            }
            for symbol, cik in listed.items():
                held = current.get(symbol)
                if held is not None and held.cik == cik:
                    entry = replace(held, last_seen=today)
                else:
                    if held is not None:
                        logger.warning(
                            "sec_symbol_changed_filer",
                            extra={"symbol": symbol, "from_cik": held.cik, "to_cik": cik},
                        )
                    entry = SymbolEntry(symbol, cik, today, today, SOURCE_TICKER_LIST, None)
                recorded[entry.key] = entry
            # Nothing new: no write, so concurrent runs holding the same list cannot collide.
            if recorded == stored:
                self._by_symbol = None
                return
            try:
                self._backend.write_bytes_if_match(LEDGER_KEY, _render(recorded), version)
                self._by_symbol = None
                return
            except StorageWriteConflictError:
                if attempt == _WRITE_ATTEMPTS - 1:
                    raise

    def filers(self, symbol: str) -> tuple[FilerWindow, ...]:
        """Every holder of ``symbol``, oldest first; empty when none was ever recorded.

        A ``successor_cik`` joins a filer to its successor: one holder, from the earlier of
        their first sightings, once the successor itself has a row. Such a row states only the
        succession: it is undated, so it is never itself a sighting of the symbol.
        """
        entries = self._entries(symbol)
        ciks = {e.cik for e in entries}
        successors = {e.cik: e.successor_cik for e in entries if e.successor_cik in ciks}

        def latest(cik: int) -> int:
            seen = {cik}
            while (cik := successors.get(cik, cik)) not in seen:
                seen.add(cik)
            return cik

        holds: list[tuple[int, date | None]] = []
        for entry in entries:
            if entry.successor_cik is not None:
                continue
            holder = latest(entry.cik)
            if not holds or holds[-1][0] != holder:
                holds.append((holder, entry.first_seen))
        return tuple(
            FilerWindow(
                cik=cik,
                predecessors=tuple(sorted(c for c in successors if c != cik and latest(c) == cik)),
                filed_from=since if index else None,
                filed_before=holds[index + 1][1] if index + 1 < len(holds) else None,
            )
            for index, (cik, since) in enumerate(holds)
        )
