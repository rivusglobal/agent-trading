"""Hyperliquid's tokenized-equity and crypto perpetual catalog seeds and symbol mapping."""

from __future__ import annotations

import csv
import datetime as dt
import io
import pkgutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rivus.adapters.hyperliquid.constant import (
    HYPERLIQUID_EXCHANGE,
    HYPERLIQUID_PERP_PREFIX,
    HYPERLIQUID_SYMBOL_SUFFIX,
    HYPERLIQUID_VENUE_ID,
)
from rivus.core.infra.process.state import ProcessCache
from rivus.core.market_data.catalog.seed_data import (
    VenueCryptoPerpSeedEntry,
    VenueTokenizedEquitySeedEntry,
    validate_seed_header,
)

# Packaged CSV seed files read via pkgutil below.
_WHEEL_PACKAGE_DATA: tuple[str, ...] = (
    "data/hyperliquid_tokenized_equity_seed.csv",
    "data/hyperliquid_crypto_perp_seed.csv",
)

_PACKAGE_DIR = Path(__file__).parent
_SEED_CSV = _PACKAGE_DIR / "data" / "hyperliquid_tokenized_equity_seed.csv"
_CRYPTO_PERP_SEED_CSV = _PACKAGE_DIR / "data" / "hyperliquid_crypto_perp_seed.csv"
_SEED_HEADER = ("symbol", "coin", "name", "hint_start")
_CRYPTO_PERP_SEED_HEADER = ("symbol", "coin", "name", "hint_start", "unit_multiplier")

_SEED_CACHE: ProcessCache[str, tuple[HyperliquidTokenizedEquitySeedEntry, ...]] = ProcessCache(
    "rivus.adapters.hyperliquid.catalog_seed._SEED_CACHE"
)
_CRYPTO_PERP_SEED_CACHE: ProcessCache[str, tuple[HyperliquidCryptoPerpSeedEntry, ...]] = (
    ProcessCache("rivus.adapters.hyperliquid.catalog_seed._CRYPTO_PERP_SEED_CACHE")
)
_CACHE_KEY = "entries"


@dataclass(frozen=True)
class HyperliquidTokenizedEquitySeedEntry:
    """One Hyperliquid tokenized/pre-IPO equity perpetual seed row."""

    symbol: str
    coin: str
    name: str
    hint_start: str

    @property
    def fetch_instrument_id(self) -> str:
        return f"{HYPERLIQUID_PERP_PREFIX}:{self.coin}"


@dataclass(frozen=True)
class HyperliquidCryptoPerpSeedEntry:
    """One Hyperliquid crypto perpetual swap seed row (with explicit unit multiplier)."""

    symbol: str
    coin: str
    name: str
    hint_start: str
    unit_multiplier: int

    @property
    def fetch_instrument_id(self) -> str:
        return f"{HYPERLIQUID_PERP_PREFIX}:{self.coin}"


def _seed_text(csv_path: Path) -> io.StringIO:
    package = __package__
    if package is None:
        raise RuntimeError("hyperliquid catalog_seed must be imported as a package module")
    data = pkgutil.get_data(package, csv_path.relative_to(_PACKAGE_DIR).as_posix())
    if data is None:
        raise FileNotFoundError(csv_path)
    return io.StringIO(data.decode("utf-8"), newline="")


def _validate_unique_symbols_and_coins(
    entries: tuple[HyperliquidTokenizedEquitySeedEntry, ...]
    | tuple[HyperliquidCryptoPerpSeedEntry, ...],
    label: str,
) -> None:
    symbol_counts = Counter(entry.symbol for entry in entries)
    duplicate_symbols = sorted(sym for sym, count in symbol_counts.items() if count > 1)
    if duplicate_symbols:
        raise ValueError(f"Duplicate Hyperliquid {label} seed symbols: {duplicate_symbols}")
    coin_counts = Counter(entry.coin for entry in entries)
    duplicate_coins = sorted(coin for coin, count in coin_counts.items() if count > 1)
    if duplicate_coins:
        raise ValueError(f"Duplicate Hyperliquid {label} seed coins: {duplicate_coins}")
    for entry in entries:
        if not entry.symbol.endswith(HYPERLIQUID_SYMBOL_SUFFIX):
            raise ValueError(
                f"Hyperliquid seed symbol {entry.symbol!r} must end with "
                f"{HYPERLIQUID_SYMBOL_SUFFIX!r} to stay distinct from other venues"
            )
        dt.date.fromisoformat(entry.hint_start)


def load_hyperliquid_tokenized_equity_seed() -> tuple[HyperliquidTokenizedEquitySeedEntry, ...]:
    """Load the checked-in Hyperliquid tokenized/pre-IPO equity perpetual seed snapshot."""
    cached = _SEED_CACHE.get(_CACHE_KEY)
    if cached is not None:
        return cached
    with _seed_text(_SEED_CSV) as handle:
        reader = csv.DictReader(handle)
        validate_seed_header(reader.fieldnames, _SEED_HEADER, _SEED_CSV)
        rows = tuple(
            HyperliquidTokenizedEquitySeedEntry(
                symbol=row["symbol"].strip(),
                coin=row["coin"].strip(),
                name=row["name"].strip(),
                hint_start=row["hint_start"].strip(),
            )
            for row in reader
        )
    if not rows:
        raise ValueError(f"Hyperliquid tokenized equity seed file is empty: {_SEED_CSV}")
    _validate_unique_symbols_and_coins(rows, "tokenized equity")
    _SEED_CACHE[_CACHE_KEY] = rows
    return rows


def load_hyperliquid_crypto_perp_seed() -> tuple[HyperliquidCryptoPerpSeedEntry, ...]:
    """Load the checked-in Hyperliquid crypto perpetual swap seed snapshot."""
    cached = _CRYPTO_PERP_SEED_CACHE.get(_CACHE_KEY)
    if cached is not None:
        return cached
    with _seed_text(_CRYPTO_PERP_SEED_CSV) as handle:
        reader = csv.DictReader(handle)
        validate_seed_header(reader.fieldnames, _CRYPTO_PERP_SEED_HEADER, _CRYPTO_PERP_SEED_CSV)
        rows = tuple(
            HyperliquidCryptoPerpSeedEntry(
                symbol=row["symbol"].strip(),
                coin=row["coin"].strip(),
                name=row["name"].strip(),
                hint_start=row["hint_start"].strip(),
                unit_multiplier=int(row["unit_multiplier"].strip()),
            )
            for row in reader
        )
    if not rows:
        raise ValueError(f"Hyperliquid crypto perp seed file is empty: {_CRYPTO_PERP_SEED_CSV}")
    _validate_unique_symbols_and_coins(rows, "crypto perp")
    for entry in rows:
        if entry.unit_multiplier < 1:
            raise ValueError(
                f"Hyperliquid crypto perp {entry.symbol!r} unit_multiplier must be >= 1, "
                f"got {entry.unit_multiplier}"
            )
        if entry.coin.startswith("k") and entry.unit_multiplier != 1000:
            raise ValueError(
                f"Hyperliquid 1000x coin {entry.coin!r} ({entry.symbol}) must declare "
                f"unit_multiplier=1000, got {entry.unit_multiplier}"
            )
    tokenized = load_hyperliquid_tokenized_equity_seed()
    overlapping_symbols = sorted({e.symbol for e in rows} & {e.symbol for e in tokenized})
    if overlapping_symbols:
        raise ValueError(
            f"Hyperliquid crypto perp seed overlaps tokenized equity symbols: {overlapping_symbols}"
        )
    overlapping_coins = sorted({e.coin for e in rows} & {e.coin for e in tokenized})
    if overlapping_coins:
        raise ValueError(
            f"Hyperliquid crypto perp seed overlaps tokenized equity coins: {overlapping_coins}"
        )
    _CRYPTO_PERP_SEED_CACHE[_CACHE_KEY] = rows
    return rows


def load_hyperliquid_venue_seed_entries() -> tuple[VenueTokenizedEquitySeedEntry, ...]:
    """Project Hyperliquid's tokenized-equity seed rows to the shared catalog shape."""
    return tuple(
        VenueTokenizedEquitySeedEntry(
            symbol=entry.symbol,
            venue_id=str(HYPERLIQUID_VENUE_ID),
            prefix=HYPERLIQUID_PERP_PREFIX,
            native_id=entry.coin,
            name=entry.name,
            exchange=HYPERLIQUID_EXCHANGE,
            hint_start=entry.hint_start,
        )
        for entry in load_hyperliquid_tokenized_equity_seed()
    )


def load_hyperliquid_crypto_perp_venue_seed_entries() -> tuple[VenueCryptoPerpSeedEntry, ...]:
    """Project Hyperliquid's crypto-perp seed rows to the shared catalog shape."""
    return tuple(
        VenueCryptoPerpSeedEntry(
            symbol=entry.symbol,
            venue_id=str(HYPERLIQUID_VENUE_ID),
            prefix=HYPERLIQUID_PERP_PREFIX,
            native_id=entry.coin,
            name=entry.name,
            exchange=HYPERLIQUID_EXCHANGE,
            hint_start=entry.hint_start,
            unit_multiplier=entry.unit_multiplier,
        )
        for entry in load_hyperliquid_crypto_perp_seed()
    )


def hyperliquid_fetch_id_for_symbol(symbol: str) -> str | None:
    """Resolve a Hyperliquid catalog symbol (e.g. ``BTC-HL``, ``OPENAI-HL``) to its fetch id."""
    for entry in load_hyperliquid_tokenized_equity_seed():
        if entry.symbol == symbol:
            return entry.fetch_instrument_id
    for crypto_entry in load_hyperliquid_crypto_perp_seed():
        if crypto_entry.symbol == symbol:
            return crypto_entry.fetch_instrument_id
    return None


def hyperliquid_listing_date(instrument_id: str) -> dt.date | None:
    """Return the verified Hyperliquid listing date for a catalog symbol or prefixed fetch id."""
    for entry in load_hyperliquid_tokenized_equity_seed():
        if instrument_id in (entry.symbol, entry.fetch_instrument_id):
            return dt.date.fromisoformat(entry.hint_start)
    for crypto_entry in load_hyperliquid_crypto_perp_seed():
        if instrument_id in (crypto_entry.symbol, crypto_entry.fetch_instrument_id):
            return dt.date.fromisoformat(crypto_entry.hint_start)
    return None


def is_hyperliquid_crypto_perp(instrument_id: str) -> bool:
    """True when ``instrument_id`` (catalog symbol or fetch id) is a seeded HL crypto perp."""
    return any(
        instrument_id in (entry.symbol, entry.fetch_instrument_id)
        for entry in load_hyperliquid_crypto_perp_seed()
    )


def hyperliquid_canonical_symbol_from_tail(coin: str) -> str:
    """Resolve the tail after ``hyperliquid_perp:`` (e.g. ``io:OAI``, ``kSHIB``, ``BTC``) to its
    canonical catalog symbol (``OPENAI-HL``, ``KSHIB-HL``, ``BTC-HL``). Unseeded coins keep the
    ticker after the deployer prefix with ``-HL``.
    """
    for entry in load_hyperliquid_tokenized_equity_seed():
        if entry.coin == coin:
            return entry.symbol
    for crypto_entry in load_hyperliquid_crypto_perp_seed():
        if crypto_entry.coin == coin:
            return crypto_entry.symbol
    ticker = coin.rsplit(":", 1)[-1].split("-", 1)[0].strip().upper()
    if not ticker:
        raise ValueError(f"cannot derive Hyperliquid canonical symbol from coin {coin!r}")
    return f"{ticker}{HYPERLIQUID_SYMBOL_SUFFIX}"
