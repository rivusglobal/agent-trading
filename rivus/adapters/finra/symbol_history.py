"""Which FINRA symbol reported a ticker's company on each settlement date.

FINRA keys short interest by the ticker of the day, and tickers are reused. The packaged
table lists only tickers whose history is not their own symbol throughout; regenerate it
with ``scripts/build_finra_symbol_history.py``.
"""

from __future__ import annotations

import csv
import functools
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from rivus.core.infra.process.state import register_process_cache

_WHEEL_PACKAGE_DATA: tuple[str, ...] = ("finra_symbol_history.csv",)
HISTORY_PATH = Path(__file__).parent / "finra_symbol_history.csv"

# Canonical US equity class-share tickers use a single-letter hyphen suffix (``BRK-B``, ``BF-B``);
# FINRA's ``consolidatedShortInterest`` API strips the hyphen (``BRKB``, ``BFB``). Multi-character
# or multi-hyphen suffixes (``ATOM-EQ``, ``ANSS-DELISTED``, ``BAC-PA``, ``BAC-P-A``) do not match.
_CLASS_SHARE_SUFFIX_RE = re.compile(r"^([A-Z]+)-([A-Z])$")


@dataclass(frozen=True)
class SymbolHold:
    """``ticker``'s company reported as ``finra_symbol`` over these settlement dates."""

    ticker: str
    finra_symbol: str
    settled_from: date
    settled_to: date | None


@functools.cache
def _holds() -> dict[str, tuple[SymbolHold, ...]]:
    if not HISTORY_PATH.is_file():
        raise FileNotFoundError(
            f"{HISTORY_PATH.name} is not distributed with this package. Build it from FINRA's own "
            "snapshots for the tickers in us_equity_seed.csv: python "
            "scripts/build_finra_symbol_history.py --cache <scratch dir> --end <YYYY-MM-DD>"
        )
    holds: dict[str, tuple[SymbolHold, ...]] = {}
    with HISTORY_PATH.open(newline="", encoding="utf-8") as table:
        for row in csv.DictReader(table):
            hold = SymbolHold(
                ticker=row["ticker"],
                finra_symbol=row["finra_symbol"],
                settled_from=date.fromisoformat(row["settled_from"]),
                settled_to=date.fromisoformat(row["settled_to"]) if row["settled_to"] else None,
            )
            holds[hold.ticker] = (*holds.get(hold.ticker, ()), hold)
    return holds


register_process_cache("rivus.adapters.finra.symbol_history._holds", _holds.cache_clear)


def default_finra_symbol(ticker: str) -> str:
    """Default FINRA ``symbolCode`` for a canonical US equity ticker.

    FINRA's ``consolidatedShortInterest`` API omits separators on single-letter class-share
    tickers (``BRK-B`` -> ``BRKB``, ``BF-B`` -> ``BFB``). Multi-character or multi-hyphen
    suffixes (``ATOM-EQ``, ``ANSS-DELISTED``, ``BAC-PA``, ``BAC-P-A``) are left intact.
    """
    match = _CLASS_SHARE_SUFFIX_RE.fullmatch(ticker)
    return f"{match.group(1)}{match.group(2)}" if match is not None else ticker


def has_symbol_history(ticker: str) -> bool:
    """Return True when ``ticker`` has explicit hold rows in ``finra_symbol_history.csv``."""
    return ticker in _holds()


def _is_claimed_on(
    holds_by_ticker: dict[str, tuple[SymbolHold, ...]],
    finra_symbol: str,
    settlement_date: date,
) -> bool:
    for holds in holds_by_ticker.values():
        for hold in holds:
            if (
                hold.finra_symbol == finra_symbol
                and hold.settled_from <= settlement_date
                and (hold.settled_to is None or settlement_date <= hold.settled_to)
            ):
                return True
    return False


def finra_symbol_on(ticker: str, settlement_date: date) -> str | None:
    """The symbol to read for ``ticker``'s company, or ``None`` when it had no report.

    ``None`` covers the dates on which the same letters were another company's.
    """
    holds_by_ticker = _holds()
    holds = holds_by_ticker.get(ticker)
    if holds is None:
        mapped = default_finra_symbol(ticker)
        if mapped != ticker and (
            mapped in holds_by_ticker or _is_claimed_on(holds_by_ticker, mapped, settlement_date)
        ):
            return ticker
        return mapped
    for hold in holds:
        if hold.settled_from <= settlement_date and (
            hold.settled_to is None or settlement_date <= hold.settled_to
        ):
            return hold.finra_symbol
    return None
