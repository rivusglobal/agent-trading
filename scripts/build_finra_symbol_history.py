"""Rebuild ``rivus/adapters/finra/finra_symbol_history.csv`` from FINRA's own snapshots.

FINRA keys short interest by the ticker of the day, so a reused ticker returns another
company. Each ticker is walked back from its latest report: across a ticker change to the
symbol that vanished (same issuer name, or its position equals the reported previous one),
and stopping where the symbol's earlier rows are another company's.

    python scripts/build_finra_symbol_history.py --cache <scratch dir> --end 2026-12-15
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from rivus.adapters.finra.short_interest_client import HttpFinraShortInterestClient
from rivus.adapters.finra.short_interest_job import fetch_with_probe, settlement_dates_in_window
from rivus.adapters.finra.symbol_history import HISTORY_PATH, SymbolHold, default_finra_symbol
from rivus.core.market_data.catalog.seed_data import load_us_equity_seed

# FINRA's first settlement date with listed (NYSE/Nasdaq) names.
_FIRST_SETTLEMENT = date(2017, 12, 29)
# Below this an exact position match between two symbols can be chance.
_MIN_LINK_POSITION = 10_000
_MIN_TAKEOVER_POSITION = 1_000_000
# FINRA restates the previous position by small amounts.
_MAX_REVISION = 0.01
# How many reports a replaced symbol must stay gone, or reused, to count as taken over.
_MAX_GAP_REPORTS = 4
# Whole words that start a share-class description, including FINRA's truncations of them.
_SHARE_CLASS_WORDS = frozenset(
    {"com", "comm", "commm", "commo", "common", "ord", "ordinar", "ordinary", "class", "cl"}
)
_LEGAL_WORDS = (
    "incorporated",
    "corporation",
    "company",
    "limited",
    "holdings",
    "group",
    "the",
    "inc",
    "ltd",
    "plc",
    "llc",
    "lp",
    "nv",
    "sa",
)


@dataclass(frozen=True)
class Row:
    name: str
    current: int
    previous: int


Snapshot = dict[str, Row]


@functools.cache
def name_key(name: str) -> str:
    """The issuer name without punctuation, legal form or share class (FINRA truncates these)."""
    tokens: list[str] = []
    spelled = name.lower().replace("-", " ").replace("international", "intl")
    words = re.sub(r"[^a-z0-9 ]", "", spelled).split()
    for token, following in zip(words, [*words[1:], ""], strict=True):
        # FINRA truncates "American Depositary" anywhere, down to a bare "American".
        depositary = token == "american" and "depositary".startswith(following)
        if tokens and (token in _SHARE_CLASS_WORDS or depositary):
            break
        if any(
            word == token or (len(token) > 3 and word.startswith(token)) for word in _LEGAL_WORDS
        ):
            continue
        tokens.append(token)
    return "".join(tokens)


def _similar(left: str, right: str) -> bool:
    a, b = name_key(left), name_key(right)
    return a[:5] == b[:5] or a.startswith(b) or b.startswith(a)


class _Index:
    """One snapshot's symbols by issuer name and by reported position."""

    def __init__(self, snap: Snapshot) -> None:
        self.by_name: dict[str, list[str]] = {}
        self.by_current: dict[int, list[str]] = {}
        for symbol, row in snap.items():
            self.by_name.setdefault(name_key(row.name), []).append(symbol)
            self.by_current.setdefault(row.current, []).append(symbol)


def _gone(snaps: list[Snapshot], i: int, symbol: str, name: str) -> bool:
    """``symbol`` stops reporting that issuer from ``i``: absent, or since reused."""
    later = (snap.get(symbol) for snap in snaps[i : i + _MAX_GAP_REPORTS])
    return not any(row is not None and _similar(row.name, name) for row in later)


def _revised(own: Row, row: Row) -> bool:
    return abs(own.current - row.previous) <= row.previous * _MAX_REVISION


def _predecessor(
    snaps: list[Snapshot], indexes: list[_Index], i: int, symbol: str
) -> tuple[str, int] | None:
    """The ``(symbol, index)`` that reported this security before it took ``symbol``."""
    row = snaps[i][symbol]
    own = snaps[i - 1].get(symbol)
    # A symbol whose last report carried a like name is still its own company.
    last = next((snap[symbol] for snap in reversed(snaps[:i]) if symbol in snap), None)
    continuing = last is not None and _similar(last.name, row.name)
    for j in (i - 1, i - 2) if own is None else (i - 1,):
        if j < 0:
            break

        def gone(candidates: list[str], before: Snapshot) -> list[str]:
            return [s for s in candidates if _gone(snaps, i, s, before[s].name)]

        if not continuing:
            named = gone(indexes[j].by_name.get(name_key(row.name), []), snaps[j])
            if len(named) == 1:
                return named[0], j
        # A symbol that keeps reporting is taken over only on a match too large to be chance.
        least = _MIN_TAKEOVER_POSITION if continuing or own else _MIN_LINK_POSITION
        if row.previous >= least and (own is None or not _revised(own, row)):
            linked = gone(indexes[j].by_current.get(row.previous, []), snaps[j])
            if len(linked) == 1:
                return linked[0], j
    return None


def _same_symbol_before(snaps: list[Snapshot], i: int, symbol: str) -> int | None:
    """The index of ``symbol``'s previous report when it is still the same company."""
    row = snaps[i][symbol]
    own = snaps[i - 1].get(symbol)
    if own is not None:
        return i - 1 if _revised(own, row) or _similar(own.name, row.name) else None
    # An absence is not a change of company; only another issuer's name is.
    for j in range(i - 2, -1, -1):
        earlier = snaps[j].get(symbol)
        if earlier is not None:
            return j if name_key(earlier.name) == name_key(row.name) else None
    return None


def build_history(dates: list[date], snaps: list[Snapshot]) -> list[SymbolHold]:
    """The holds of every ticker whose history is not simply its own symbol throughout."""
    first_seen: dict[str, int] = {}
    last_seen: dict[str, int] = {}
    for i, snap in enumerate(snaps):
        for symbol in snap:
            first_seen.setdefault(symbol, i)
            last_seen[symbol] = i

    indexes = [_Index(snap) for snap in snaps]
    holds: list[SymbolHold] = []
    for ticker, i in sorted(last_seen.items()):
        symbol, until = ticker, None
        chain: list[SymbolHold] = []
        while True:
            if i == 0:
                chain.append(SymbolHold(ticker, symbol, dates[0], until))
                break
            earlier = _predecessor(snaps, indexes, i, symbol)
            if earlier is not None:
                chain.append(SymbolHold(ticker, symbol, dates[i], until))
                symbol, i = earlier
                until = dates[i]
                continue
            j = _same_symbol_before(snaps, i, symbol)
            if j is None:
                chain.append(SymbolHold(ticker, symbol, dates[i], until))
                break
            i = j
        own_throughout = len(chain) == 1 and chain[0].settled_from == dates[first_seen[ticker]]
        if not own_throughout:
            holds.extend(reversed(chain))
    return holds


def _download(cache: Path, dates: list[date]) -> list[Snapshot]:
    def one(nominal: date) -> Snapshot:
        path = cache / f"{nominal.isoformat()}.json"
        if not path.exists():
            client = HttpFinraShortInterestClient()
            rows: list[dict[str, str]] = []

            def raw(day: date) -> list[dict[str, str]] | None:
                return client.fetch_settlement_rows(day) or None

            rows = fetch_with_probe(raw, nominal) or []
            keep = {
                r["symbolCode"]: [
                    r["issueName"],
                    int(float(r["currentShortPositionQuantity"] or 0)),
                    int(float(r["previousShortPositionQuantity"] or 0)),
                ]
                for r in rows
            }
            path.write_text(json.dumps(keep))
        return {s: Row(*v) for s, v in json.loads(path.read_text()).items()}

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(one, dates))


def catalog_holds_for(
    holds: list[SymbolHold],
    catalog: frozenset[str] | set[str],
) -> list[SymbolHold]:
    """Keep holds for catalog tickers, mapping FINRA class-share codes back to canonical form.

    Exact catalog matches take precedence over stripped class-share aliases so a literal ``XY``
    catalog symbol is never shadowed by ``X-Y``.
    """
    finra_to_catalog: dict[str, str] = {ticker: ticker for ticker in catalog}
    alias_owners: dict[str, list[str]] = {}
    for ticker in sorted(catalog):
        finra_sym = default_finra_symbol(ticker)
        if finra_sym != ticker and finra_sym not in finra_to_catalog:
            alias_owners.setdefault(finra_sym, []).append(ticker)
    for finra_sym, owners in alias_owners.items():
        if len(owners) == 1:
            finra_to_catalog[finra_sym] = owners[0]

    selected: list[SymbolHold] = []
    for hold in holds:
        canonical_ticker = finra_to_catalog.get(hold.ticker)
        if canonical_ticker is None:
            continue
        selected.append(
            SymbolHold(
                ticker=canonical_ticker,
                finra_symbol=hold.finra_symbol,
                settled_from=hold.settled_from,
                settled_to=hold.settled_to,
            )
            if canonical_ticker != hold.ticker
            else hold
        )
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    dates = settlement_dates_in_window(_FIRST_SETTLEMENT, args.end)
    pairs = [(d, s) for d, s in zip(dates, _download(args.cache, dates), strict=True) if s]
    catalog = {entry.symbol for entry in load_us_equity_seed()}
    holds = catalog_holds_for(
        build_history([d for d, _ in pairs], [s for _, s in pairs]),
        catalog,
    )
    with HISTORY_PATH.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("ticker", "finra_symbol", "settled_from", "settled_to"))
        for hold in holds:
            writer.writerow(
                (hold.ticker, hold.finra_symbol, hold.settled_from, hold.settled_to or "")
            )


if __name__ == "__main__":
    main()
