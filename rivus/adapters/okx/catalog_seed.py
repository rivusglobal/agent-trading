"""OKX's instrument catalog seed: the checked-in seed CSVs under ``data/`` and their readers."""

from __future__ import annotations

import csv
import datetime as dt
import io
import pkgutil
from collections import Counter
from pathlib import Path
from typing import Final

from rivus.adapters.okx.volume_units import OKX_INST_TYPE_SPOT
from rivus.core.infra.process.state import ProcessCache
from rivus.core.market_data.catalog.seed_data import (
    BroadCryptoPerpSeedEntry,
    CommodityPerpSeedEntry,
    CryptoCatalogSeed,
    CryptoSpotSeedEntry,
    PerpSeedEntry,
    TokenizedEquitySeedEntry,
    load_us_equity_seed,
    validate_seed_header,
)

# Packaged CSV seed files read via __file__-relative paths below.
_WHEEL_PACKAGE_DATA: tuple[str, ...] = (
    "data/okx_seed.csv",
    "data/okx_commodity_seed.csv",
    "data/okx_tokenized_equity_seed.csv",
    "data/okx_broad_crypto_seed.csv",
    "data/okx_crypto_spot_seed.csv",
)

_PACKAGE_DIR = Path(__file__).parent
_DATA_DIR = _PACKAGE_DIR / "data"
_OKX_SEED_CSV = _DATA_DIR / "okx_seed.csv"
_OKX_COMMODITY_SEED_CSV = _DATA_DIR / "okx_commodity_seed.csv"
_OKX_TOKENIZED_EQUITY_SEED_CSV = _DATA_DIR / "okx_tokenized_equity_seed.csv"
_OKX_BROAD_CRYPTO_SEED_CSV = _DATA_DIR / "okx_broad_crypto_seed.csv"
_OKX_CRYPTO_SPOT_SEED_CSV = _DATA_DIR / "okx_crypto_spot_seed.csv"
_OKX_SEED_HEADER = ("symbol", "hint_start")
_OKX_COMMODITY_SEED_HEADER = ("symbol", "inst_id", "hint_start")
_OKX_BROAD_CRYPTO_SEED_HEADER = ("symbol", "inst_id", "hint_start")
_OKX_CRYPTO_SPOT_SEED_HEADER = ("symbol", "inst_id", "hint_start")
_OKX_TOKENIZED_EQUITY_SEED_HEADER = ("symbol", "inst_id", "inst_type", "hint_start")

OKX_SPOT_PREFIX: Final[str] = "okx_spot"
OKX_SPOT_SUFFIX: Final[str] = "-SPOT"
_OKX_SPOT_QUOTE_SUFFIX: Final[str] = "-USDT"

_SPOT_SEED_CACHE: ProcessCache[str, tuple[CryptoSpotSeedEntry, ...]] = ProcessCache(
    "rivus.adapters.okx.catalog_seed._SPOT_SEED_CACHE"
)
_SPOT_SEED_KEY = "crypto_spots"


def _seed_text(csv_path: Path) -> io.StringIO:
    """The text of one seed CSV shipped inside this package (immutable, like the code itself)."""
    data = pkgutil.get_data(__package__, csv_path.relative_to(_PACKAGE_DIR).as_posix())
    if data is None:
        raise FileNotFoundError(csv_path)
    return io.StringIO(data.decode("utf-8"), newline="")


def load_okx_seed() -> tuple[PerpSeedEntry, ...]:
    """Load the checked-in OKX perpetual-swap seed snapshot.

    Row order is significant: it fixes the order in which OKX instruments are
    emitted by the catalog migration, so it must be preserved as written.
    """
    with _seed_text(_OKX_SEED_CSV) as handle:
        reader = csv.DictReader(handle)
        validate_seed_header(reader.fieldnames, _OKX_SEED_HEADER, _OKX_SEED_CSV)
        rows = tuple(
            PerpSeedEntry(
                symbol=row["symbol"].strip(),
                hint_start=row["hint_start"].strip(),
            )
            for row in reader
        )
    if not rows:
        raise ValueError(f"OKX seed file is empty: {_OKX_SEED_CSV}")
    symbols = [entry.symbol for entry in rows]
    counts = Counter(symbols)
    duplicate_symbols = sorted(symbol for symbol, count in counts.items() if count > 1)
    if duplicate_symbols:
        raise ValueError(f"Duplicate OKX seed symbols: {duplicate_symbols}")
    return rows


def load_okx_commodity_seed() -> tuple[CommodityPerpSeedEntry, ...]:
    """Load the checked-in OKX commodity perpetual-swap seed snapshot.

    ``symbol`` is the bare commodity code (``XAU``, ``CL``); ``inst_id`` is the
    OKX instrument id (``XAU-USDT-SWAP``). Row order is significant for the same
    reason as :func:`load_okx_seed` and must be preserved as written.
    """
    with _seed_text(_OKX_COMMODITY_SEED_CSV) as handle:
        reader = csv.DictReader(handle)
        validate_seed_header(reader.fieldnames, _OKX_COMMODITY_SEED_HEADER, _OKX_COMMODITY_SEED_CSV)
        rows = tuple(
            CommodityPerpSeedEntry(
                symbol=row["symbol"].strip(),
                inst_id=row["inst_id"].strip(),
                hint_start=row["hint_start"].strip(),
            )
            for row in reader
        )
    if not rows:
        raise ValueError(f"OKX commodity seed file is empty: {_OKX_COMMODITY_SEED_CSV}")
    counts = Counter(entry.symbol for entry in rows)
    duplicate_symbols = sorted(symbol for symbol, count in counts.items() if count > 1)
    if duplicate_symbols:
        raise ValueError(f"Duplicate OKX commodity seed symbols: {duplicate_symbols}")
    return rows


def load_okx_broad_crypto_seed() -> tuple[BroadCryptoPerpSeedEntry, ...]:
    """Load the checked-in broad OKX crypto USDT perpetual-swap seed snapshot.

    Swaps delisted before the snapshot are absent: a universe built from this seed alone is
    survivorship-biased.
    """
    with _seed_text(_OKX_BROAD_CRYPTO_SEED_CSV) as handle:
        reader = csv.DictReader(handle)
        validate_seed_header(
            reader.fieldnames, _OKX_BROAD_CRYPTO_SEED_HEADER, _OKX_BROAD_CRYPTO_SEED_CSV
        )
        rows = tuple(
            BroadCryptoPerpSeedEntry(
                symbol=row["symbol"].strip(),
                inst_id=row["inst_id"].strip(),
                hint_start=row["hint_start"].strip(),
            )
            for row in reader
        )
    if not rows:
        raise ValueError(f"OKX broad crypto seed file is empty: {_OKX_BROAD_CRYPTO_SEED_CSV}")
    counts = Counter(entry.symbol for entry in rows)
    duplicate_symbols = sorted(symbol for symbol, count in counts.items() if count > 1)
    if duplicate_symbols:
        raise ValueError(f"Duplicate OKX broad crypto seed symbols: {duplicate_symbols}")
    curated = sorted(set(counts) & {entry.symbol for entry in load_okx_seed()})
    if curated:
        raise ValueError(f"OKX broad crypto seed repeats curated okx_seed symbols: {curated}")
    bad_ids = sorted(e.inst_id for e in rows if e.inst_id != f"{e.symbol}-USDT-SWAP")
    if bad_ids:
        raise ValueError(f"OKX broad crypto seed inst_id is not <symbol>-USDT-SWAP: {bad_ids}")
    for entry in rows:
        dt.date.fromisoformat(entry.hint_start)  # raises on a malformed seed cell
    return rows


def load_okx_tokenized_equity_seed() -> tuple[TokenizedEquitySeedEntry, ...]:
    """Load the checked-in OKX tokenized/perpetual equity seed snapshot."""
    with _seed_text(_OKX_TOKENIZED_EQUITY_SEED_CSV) as handle:
        reader = csv.DictReader(handle)
        validate_seed_header(
            reader.fieldnames,
            _OKX_TOKENIZED_EQUITY_SEED_HEADER,
            _OKX_TOKENIZED_EQUITY_SEED_CSV,
        )
        rows = tuple(
            TokenizedEquitySeedEntry(
                symbol=row["symbol"].strip(),
                inst_id=row["inst_id"].strip(),
                inst_type=row["inst_type"].strip(),
                hint_start=row["hint_start"].strip(),
            )
            for row in reader
        )
    if not rows:
        raise ValueError(
            f"OKX tokenized equity seed file is empty: {_OKX_TOKENIZED_EQUITY_SEED_CSV}"
        )
    counts = Counter(entry.symbol for entry in rows)
    duplicate_symbols = sorted(symbol for symbol, count in counts.items() if count > 1)
    if duplicate_symbols:
        raise ValueError(f"Duplicate OKX tokenized equity seed symbols: {duplicate_symbols}")
    invalid_types = sorted({entry.inst_type for entry in rows} - {"SPOT", "SWAP"})
    if invalid_types:
        raise ValueError(f"OKX tokenized equity seed has unexpected inst_type: {invalid_types}")
    return rows


# Suffix appended to an OKX commodity/tokenized-equity bare symbol that would
# otherwise collide with a pre-existing US_EQUITY canonical symbol (OKX lists a
# CL perp; CL is also Colgate-Palmolive). The alias is always applied to the
# OKX-side symbol — never to the existing equity ticker, which is keyed on by
# stored catalog rows, backtest configs, and signals.
OKX_ALIAS_SUFFIX = "-OKX"


_COLLISION_SYMBOLS: ProcessCache[str, frozenset[str]] = ProcessCache(
    "rivus.adapters.okx.catalog_seed.okx_us_equity_collision_symbols"
)
_COLLISION_KEY = "okx_us_equity"


def okx_us_equity_collision_symbols() -> frozenset[str]:
    """Bare OKX commodity/tokenized-equity/broad-crypto symbols that collide with US equity.

    Derived from the seeds themselves rather than hand-enumerated, so adding a
    row to any OKX seed cannot silently reintroduce a collision. The curated
    ``okx_seed`` is excluded: its equity namesakes carry ``-EQ`` instead.
    """
    if _COLLISION_KEY in _COLLISION_SYMBOLS:
        return _COLLISION_SYMBOLS[_COLLISION_KEY]
    us_equity_symbols = {entry.symbol for entry in load_us_equity_seed()}
    okx_symbols = (
        {entry.symbol for entry in load_okx_commodity_seed()}
        | {entry.symbol for entry in load_okx_tokenized_equity_seed()}
        | {entry.symbol for entry in load_okx_broad_crypto_seed()}
    )
    _COLLISION_SYMBOLS[_COLLISION_KEY] = frozenset(okx_symbols & us_equity_symbols)
    return _COLLISION_SYMBOLS[_COLLISION_KEY]


def okx_catalog_symbol(symbol: str) -> str:
    """Return the catalog symbol for a bare OKX symbol, aliasing on collision."""
    if symbol in okx_us_equity_collision_symbols():
        return f"{symbol}{OKX_ALIAS_SUFFIX}"
    return symbol


def load_okx_crypto_spot_seed() -> tuple[CryptoSpotSeedEntry, ...]:
    """Load the checked-in OKX USDT crypto spot seed snapshot.

    Row order is significant: it fixes the order in which OKX spot instruments are
    emitted by the catalog migration, so it must be preserved as written.
    """
    cached = _SPOT_SEED_CACHE.get(_SPOT_SEED_KEY)
    if cached is not None:
        return cached
    with _seed_text(_OKX_CRYPTO_SPOT_SEED_CSV) as handle:
        reader = csv.DictReader(handle)
        validate_seed_header(
            reader.fieldnames, _OKX_CRYPTO_SPOT_SEED_HEADER, _OKX_CRYPTO_SPOT_SEED_CSV
        )
        rows = tuple(
            CryptoSpotSeedEntry(
                symbol=row["symbol"].strip(),
                inst_id=row["inst_id"].strip(),
                hint_start=row["hint_start"].strip(),
            )
            for row in reader
        )
    if not rows:
        raise ValueError(f"OKX crypto spot seed file is empty: {_OKX_CRYPTO_SPOT_SEED_CSV}")
    symbol_counts = Counter(entry.symbol for entry in rows)
    duplicate_symbols = sorted(symbol for symbol, count in symbol_counts.items() if count > 1)
    if duplicate_symbols:
        raise ValueError(f"Duplicate OKX crypto spot seed symbols: {duplicate_symbols}")
    inst_counts = Counter(entry.inst_id for entry in rows)
    duplicate_insts = sorted(inst for inst, count in inst_counts.items() if count > 1)
    if duplicate_insts:
        raise ValueError(f"Duplicate OKX crypto spot seed inst_ids: {duplicate_insts}")
    for entry in rows:
        if not entry.symbol.endswith(OKX_SPOT_SUFFIX):
            raise ValueError(
                f"OKX crypto spot seed symbol {entry.symbol!r} must end with {OKX_SPOT_SUFFIX!r}"
            )
        base = entry.symbol.removesuffix(OKX_SPOT_SUFFIX)
        expected_inst_id = f"{base}{_OKX_SPOT_QUOTE_SUFFIX}"
        if entry.inst_id != expected_inst_id:
            raise ValueError(
                f"OKX crypto spot seed inst_id {entry.inst_id!r} must be {expected_inst_id!r}"
            )
        dt.date.fromisoformat(entry.hint_start)
    _SPOT_SEED_CACHE[_SPOT_SEED_KEY] = rows
    return rows


def okx_spot_fetch_id_for_symbol(symbol: str) -> str | None:
    """Resolve a seeded OKX crypto spot symbol (e.g. ``BTC-SPOT``) to ``okx_spot:BTC-USDT``."""
    for entry in load_okx_crypto_spot_seed():
        if entry.symbol == symbol:
            return f"{OKX_SPOT_PREFIX}:{entry.inst_id}"
    return None


def okx_spot_canonical_symbol_from_tail(tail: str) -> str:
    """Resolve the tail after ``okx_spot:`` to its canonical catalog symbol.

    Seeded crypto spot pairs map to ``<BASE>-SPOT`` (distinct from their ``<BASE>`` perp rows);
    seeded tokenized equity spot rows map to their aliased symbol (e.g. ``XSPCX``); unseeded
    spot pairs fall back to the bare aliased base symbol.
    """
    for entry in load_okx_crypto_spot_seed():
        if entry.inst_id == tail:
            return entry.symbol
    for equity_entry in load_okx_tokenized_equity_seed():
        if equity_entry.inst_type == OKX_INST_TYPE_SPOT and equity_entry.inst_id == tail:
            return okx_catalog_symbol(equity_entry.symbol)
    return okx_catalog_symbol(tail.split("-", 1)[0])


def load_okx_catalog_seed() -> CryptoCatalogSeed:
    """Every OKX catalog seed, as the process installs it."""
    return CryptoCatalogSeed(
        perps=load_okx_seed(),
        commodity_perps=load_okx_commodity_seed(),
        tokenized_equities=load_okx_tokenized_equity_seed(),
        broad_crypto_perps=load_okx_broad_crypto_seed(),
        crypto_spots=load_okx_crypto_spot_seed(),
    )


CURATED_OKX_COINS: tuple[tuple[str, str], ...] = tuple(
    (entry.symbol, entry.hint_start) for entry in load_okx_seed()
)
