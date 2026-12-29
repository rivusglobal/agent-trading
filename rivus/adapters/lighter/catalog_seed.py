"""Lighter's tokenized/pre-IPO equity catalog seed and canonical symbol mapping."""

from __future__ import annotations

import csv
import datetime as dt
import io
import pkgutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rivus.adapters.lighter.constant import (
    LIGHTER_EXCHANGE,
    LIGHTER_PERP_PREFIX,
    LIGHTER_SYMBOL_SUFFIX,
    LIGHTER_VENUE_ID,
)
from rivus.core.infra.process.state import ProcessCache
from rivus.core.market_data.catalog.seed_data import (
    VenueTokenizedEquitySeedEntry,
    validate_seed_header,
)

# Packaged CSV seed files read via pkgutil below.
_WHEEL_PACKAGE_DATA: tuple[str, ...] = ("data/lighter_tokenized_equity_seed.csv",)

_PACKAGE_DIR = Path(__file__).parent
_SEED_CSV = _PACKAGE_DIR / "data" / "lighter_tokenized_equity_seed.csv"
_SEED_HEADER = ("symbol", "market_symbol", "market_id", "name", "hint_start")

_SEED_CACHE: ProcessCache[str, tuple[LighterTokenizedEquitySeedEntry, ...]] = ProcessCache(
    "rivus.adapters.lighter.catalog_seed._SEED_CACHE"
)
_CACHE_KEY = "entries"


@dataclass(frozen=True)
class LighterTokenizedEquitySeedEntry:
    """One Lighter perpetual tokenized/pre-IPO equity seed row."""

    symbol: str
    market_symbol: str
    market_id: int
    name: str
    hint_start: str

    @property
    def fetch_instrument_id(self) -> str:
        return f"{LIGHTER_PERP_PREFIX}:{self.market_symbol}"


def _seed_text(csv_path: Path) -> io.StringIO:
    package = __package__
    if package is None:
        raise RuntimeError("lighter catalog_seed must be imported as a package module")
    data = pkgutil.get_data(package, csv_path.relative_to(_PACKAGE_DIR).as_posix())
    if data is None:
        raise FileNotFoundError(csv_path)
    return io.StringIO(data.decode("utf-8"), newline="")


def load_lighter_tokenized_equity_seed() -> tuple[LighterTokenizedEquitySeedEntry, ...]:
    """Load the checked-in Lighter tokenized/pre-IPO equity perpetual seed snapshot."""
    cached = _SEED_CACHE.get(_CACHE_KEY)
    if cached is not None:
        return cached
    with _seed_text(_SEED_CSV) as handle:
        reader = csv.DictReader(handle)
        validate_seed_header(reader.fieldnames, _SEED_HEADER, _SEED_CSV)
        rows = tuple(
            LighterTokenizedEquitySeedEntry(
                symbol=row["symbol"].strip(),
                market_symbol=row["market_symbol"].strip(),
                market_id=int(row["market_id"].strip()),
                name=row["name"].strip(),
                hint_start=row["hint_start"].strip(),
            )
            for row in reader
        )
    if not rows:
        raise ValueError(f"Lighter tokenized equity seed file is empty: {_SEED_CSV}")
    symbol_counts = Counter(entry.symbol for entry in rows)
    duplicate_symbols = sorted(sym for sym, count in symbol_counts.items() if count > 1)
    if duplicate_symbols:
        raise ValueError(f"Duplicate Lighter seed symbols: {duplicate_symbols}")
    market_symbol_counts = Counter(entry.market_symbol for entry in rows)
    duplicate_markets = sorted(m for m, count in market_symbol_counts.items() if count > 1)
    if duplicate_markets:
        raise ValueError(f"Duplicate Lighter seed market_symbols: {duplicate_markets}")
    market_id_counts = Counter(entry.market_id for entry in rows)
    duplicate_ids = sorted(mid for mid, count in market_id_counts.items() if count > 1)
    if duplicate_ids:
        raise ValueError(f"Duplicate Lighter seed market_ids: {duplicate_ids}")
    for entry in rows:
        if not entry.symbol.endswith(LIGHTER_SYMBOL_SUFFIX):
            raise ValueError(
                f"Lighter seed symbol {entry.symbol!r} must end with {LIGHTER_SYMBOL_SUFFIX!r} "
                "to stay distinct from other venues"
            )
        if entry.market_id < 0:
            raise ValueError(
                f"Lighter seed market_id for {entry.market_symbol!r} must be non-negative, "
                f"got {entry.market_id!r}"
            )
        dt.date.fromisoformat(entry.hint_start)
    _SEED_CACHE[_CACHE_KEY] = rows
    return rows


def load_lighter_venue_seed_entries() -> tuple[VenueTokenizedEquitySeedEntry, ...]:
    """Project Lighter's seed rows to the catalog's shared venue-tokenized-equity shape."""
    return tuple(
        VenueTokenizedEquitySeedEntry(
            symbol=entry.symbol,
            venue_id=str(LIGHTER_VENUE_ID),
            prefix=LIGHTER_PERP_PREFIX,
            native_id=entry.market_symbol,
            name=entry.name,
            exchange=LIGHTER_EXCHANGE,
            hint_start=entry.hint_start,
        )
        for entry in load_lighter_tokenized_equity_seed()
    )


def lighter_fetch_id_for_symbol(symbol: str) -> str | None:
    """Resolve a Lighter catalog symbol (e.g. ``OPENAI-LIGHTER``) to its fetch instrument id."""
    for entry in load_lighter_tokenized_equity_seed():
        if entry.symbol == symbol:
            return entry.fetch_instrument_id
    return None


def lighter_known_market_id(market_symbol: str) -> int | None:
    """Return the checked-in numeric ``market_id`` for ``market_symbol`` if seeded."""
    target = market_symbol.strip().upper()
    for entry in load_lighter_tokenized_equity_seed():
        if entry.market_symbol.upper() == target:
            return entry.market_id
    return None


def lighter_canonical_symbol_from_tail(market_symbol: str) -> str:
    """Resolve the tail after ``lighter_perp:`` (e.g. ``OPENAI``) to its canonical catalog
    symbol (``OPENAI-LIGHTER``)."""
    target = market_symbol.strip().upper()
    for entry in load_lighter_tokenized_equity_seed():
        if entry.market_symbol.upper() == target:
            return entry.symbol
    if not target:
        raise ValueError(
            f"cannot derive Lighter canonical symbol from market_symbol {market_symbol!r}"
        )
    return f"{target}{LIGHTER_SYMBOL_SUFFIX}"
