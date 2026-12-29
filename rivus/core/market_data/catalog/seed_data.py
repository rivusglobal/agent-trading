"""Explicit readers for the checked-in instrument seed data files."""

from __future__ import annotations

import csv
import datetime as dt
import io
import pkgutil
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

# Packaged CSV seed files read via __file__-relative paths below.
_WHEEL_PACKAGE_DATA: tuple[str, ...] = (
    "data/us_equity_seed.csv",
    "data/a_share_seed.csv",
    "data/inputs/sp500_members.csv",
    "data/inputs/csi_membership.csv",
    "data/coverage_exceptions.csv",
)

_PACKAGE_DIR = Path(__file__).parent
_DATA_DIR = _PACKAGE_DIR / "data"
_INPUTS_DIR = _DATA_DIR / "inputs"
_PRIVATE_US_EQUITY_SEED_FILENAME = "us_equity_seed_private.csv"
_PUBLIC_US_EQUITY_SEED_FILENAME = "us_equity_seed.csv"
_PRIVATE_SP500_MEMBERS_FILENAME = "sp500_members_private.csv"
_PUBLIC_SP500_MEMBERS_FILENAME = "sp500_members.csv"


def _resolve_private_sibling(base: Path, private_filename: str, public_filename: str) -> Path:
    private_path = base / private_filename
    return private_path if private_path.is_file() else base / public_filename


def resolve_us_equity_seed_csv(data_dir: Path | None = None) -> Path:
    """Return the private sibling US equity seed CSV when present, else the public file."""
    return _resolve_private_sibling(
        _DATA_DIR if data_dir is None else data_dir,
        _PRIVATE_US_EQUITY_SEED_FILENAME,
        _PUBLIC_US_EQUITY_SEED_FILENAME,
    )


def resolve_sp500_members_csv(inputs_dir: Path | None = None) -> Path:
    """Return the private sibling S&P 500 members CSV when present, else the public file."""
    return _resolve_private_sibling(
        _INPUTS_DIR if inputs_dir is None else inputs_dir,
        _PRIVATE_SP500_MEMBERS_FILENAME,
        _PUBLIC_SP500_MEMBERS_FILENAME,
    )


_PRIVATE_US_EQUITY_SEED_CSV = _DATA_DIR / _PRIVATE_US_EQUITY_SEED_FILENAME
_PUBLIC_US_EQUITY_SEED_CSV = _DATA_DIR / _PUBLIC_US_EQUITY_SEED_FILENAME
_US_EQUITY_SEED_CSV = resolve_us_equity_seed_csv()
_PRIVATE_SP500_MEMBERS_CSV = _INPUTS_DIR / _PRIVATE_SP500_MEMBERS_FILENAME
_PUBLIC_SP500_MEMBERS_CSV = _INPUTS_DIR / _PUBLIC_SP500_MEMBERS_FILENAME
_SP500_MEMBERS_CSV = resolve_sp500_members_csv()
_A_SHARE_SEED_CSV = _DATA_DIR / "a_share_seed.csv"


_CSI_MEMBERSHIP_CSV = _DATA_DIR / "inputs" / "csi_membership.csv"
_CSI_MEMBERSHIP_HEADER = ("month", "index_code", "members")
_COVERAGE_EXCEPTIONS_CSV = _DATA_DIR / "coverage_exceptions.csv"
_COVERAGE_EXCEPTIONS_HEADER = ("index_id", "symbol", "reason")
_CSI_INDEX_CODES = frozenset({"300", "500"})


def _seed_text(csv_path: Path) -> io.StringIO:
    """The text of one seed CSV shipped inside this package (immutable, like the code itself)."""
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"{csv_path.name} is not distributed with this package because its source does "
            f"not allow redistribution; supply your own file at {csv_path}"
        )
    data = pkgutil.get_data(__package__, csv_path.relative_to(_PACKAGE_DIR).as_posix())
    if data is None:
        raise FileNotFoundError(csv_path)
    return io.StringIO(data.decode("utf-8"), newline="")


# On-disk CSV headers. ``_US_EQUITY_SEED_HEADER`` is the full 7-column header as
# it appears in the file; ``USEquitySeedEntry`` consumes 5 of these
# (``security_type`` is read by other catalog tooling), so the expected header
# intentionally matches the file, not the dataclass. ``listing_date`` /
# ``delisting_date`` carry exchange listing/delisting truth (may be blank).
_US_EQUITY_SEED_HEADER = (
    "symbol",
    "fetch_symbol",
    "name",
    "security_type",
    "exchange",
    "listing_date",
    "delisting_date",
)
_SP500_MEMBERS_HEADER = ("symbol", "name", "last_member_date", "source_url", "fetched_on")
# A-share seed header. ``listing_date`` / ``delisting_date`` carry real exchange
# listing/delisting truth (from akshare bulk exchange listings); a blank
# listing_date makes survivorship-safe resolution fail loud rather than admit
# the instrument as always-listed.
_A_SHARE_SEED_HEADER = (
    "symbol",
    "fetch_symbol",
    "name",
    "exchange",
    "listing_date",
    "delisting_date",
    "security_type",
)


def _optional_csv_date(value: str | None) -> str | None:
    """Return a trimmed ISO date string, or None for a blank/absent cell.

    Validates the format loudly (a malformed date in the seed is a data bug,
    not a value to silently keep) so the seed can never carry an unparseable
    listing/delisting date.
    """
    if value is None:
        return None
    trimmed = value.strip()
    if not trimmed:
        return None
    dt.date.fromisoformat(trimmed)  # raises on a malformed seed cell
    return trimmed


def validate_seed_header(
    fieldnames: Sequence[str] | None, expected: tuple[str, ...], csv_path: Path
) -> None:
    """Fail loudly if a seed CSV header does not match ``expected`` (order ignored).
    Duplicate names are rejected: ``DictReader`` would keep only the last.
    """
    actual = tuple(fieldnames or ())
    duplicates = sorted(name for name, count in Counter(actual).items() if count > 1)
    if duplicates:
        raise ValueError(f"{csv_path} has duplicate column(s): {duplicates}")
    missing = sorted(set(expected) - set(actual))
    if missing:
        raise ValueError(f"{csv_path} is missing expected column(s): {missing}")
    extra = sorted(set(actual) - set(expected))
    if extra:
        raise ValueError(f"{csv_path} has unexpected extra column(s): {extra}")


@dataclass(frozen=True)
class USEquitySeedEntry:
    symbol: str
    fetch_symbol: str
    name: str
    # Tiingo listing-exchange code (N, Q, A, P, Z) carried verbatim from the seed.
    exchange: str
    # Exchange listing/delisting truth from Tiingo ``supported_tickers`` meta
    # (``startDate`` / ``endDate``). ``None`` when the snapshot lacks it; a blank
    # listing date makes survivorship-safe resolution fail loud rather than
    # silently admit the ticker. Regenerate via ``rivus.adapters.tiingo.seed_us_equity``.
    listing_date: str | None
    delisting_date: str | None


@dataclass(frozen=True)
class PerpSeedEntry:
    symbol: str
    hint_start: str


@dataclass(frozen=True)
class CommodityPerpSeedEntry:
    symbol: str
    inst_id: str
    hint_start: str


@dataclass(frozen=True)
class BroadCryptoPerpSeedEntry:
    symbol: str
    inst_id: str
    # The venue's listing time (UTC date) of the swap: real listing truth.
    hint_start: str


@dataclass(frozen=True)
class CryptoSpotSeedEntry:
    """One venue crypto spot pair seed row (canonical ``<BASE>-SPOT`` symbol and native id)."""

    symbol: str
    inst_id: str
    # The venue's listing time (UTC date) of the spot pair: real listing truth.
    hint_start: str


@dataclass(frozen=True)
class TokenizedEquitySeedEntry:
    symbol: str
    inst_id: str
    # ``SPOT`` (tokenized stock) or ``SWAP`` (stock perpetual swap). Fixes the
    # instrument-id prefix the catalog emits for the row.
    inst_type: str
    hint_start: str


@dataclass(frozen=True)
class VenueTokenizedEquitySeedEntry:
    """One non-OKX venue's tokenized/pre-IPO equity perpetual seed row."""

    symbol: str
    venue_id: str
    prefix: str
    native_id: str
    name: str
    exchange: str
    hint_start: str


@dataclass(frozen=True)
class VenueCryptoPerpSeedEntry:
    """One non-OKX venue's crypto perpetual swap seed row."""

    symbol: str
    venue_id: str
    prefix: str
    native_id: str
    name: str
    exchange: str
    hint_start: str
    unit_multiplier: int = 1


@dataclass(frozen=True)
class CryptoCatalogSeed:
    """The crypto venues' catalog seed rows; each tuple is in file order, which fixes the order
    the catalog emits them in."""

    perps: tuple[PerpSeedEntry, ...]
    commodity_perps: tuple[CommodityPerpSeedEntry, ...]
    tokenized_equities: tuple[TokenizedEquitySeedEntry, ...]
    broad_crypto_perps: tuple[BroadCryptoPerpSeedEntry, ...]
    venue_tokenized_equities: tuple[VenueTokenizedEquitySeedEntry, ...] = ()
    venue_crypto_perps: tuple[VenueCryptoPerpSeedEntry, ...] = ()
    crypto_spots: tuple[CryptoSpotSeedEntry, ...] = ()


_crypto_catalog_seed: CryptoCatalogSeed | None = None


def set_crypto_catalog_seed(seed: CryptoCatalogSeed) -> None:
    """Install the crypto venue's catalog seed (the venue adapter owns its seed files)."""
    global _crypto_catalog_seed
    _crypto_catalog_seed = seed


def require_crypto_catalog_seed() -> CryptoCatalogSeed:
    """The installed seed; raises when this process never installed one."""
    if _crypto_catalog_seed is None:
        raise RuntimeError(
            "crypto catalog seed is not installed; "
            "the program's start-up code must install it "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _crypto_catalog_seed


class AShareSecurityType(StrEnum):
    STOCK = "STOCK"
    ETF = "ETF"


@dataclass(frozen=True)
class AShareSeedEntry:
    symbol: str
    fetch_symbol: str
    name: str
    exchange: str
    # Exchange listing/delisting truth from akshare bulk exchange listings
    # (``stock_info_sh_name_code`` / ``stock_info_sz_name_code``). ``None`` when
    # the snapshot lacks it; a blank listing date makes survivorship-safe
    # resolution fail loud rather than assume the instrument was always listed.
    listing_date: str | None
    delisting_date: str | None
    # Same split as the US seed's ``security_type``.
    security_type: AShareSecurityType


def load_us_equity_seed() -> tuple[USEquitySeedEntry, ...]:
    """Load the checked-in US equity seed snapshot."""
    with _seed_text(_US_EQUITY_SEED_CSV) as handle:
        reader = csv.DictReader(handle)
        validate_seed_header(reader.fieldnames, _US_EQUITY_SEED_HEADER, _US_EQUITY_SEED_CSV)
        rows = tuple(
            USEquitySeedEntry(
                symbol=row["symbol"].strip(),
                fetch_symbol=row["fetch_symbol"].strip(),
                name=row["name"].strip(),
                exchange=row["exchange"].strip(),
                listing_date=_optional_csv_date(row.get("listing_date")),
                delisting_date=_optional_csv_date(row.get("delisting_date")),
            )
            for row in reader
        )
    if not rows:
        raise ValueError(f"US equity seed file is empty: {_US_EQUITY_SEED_CSV}")
    symbols = [entry.symbol for entry in rows]
    counts = Counter(symbols)
    duplicate_symbols = sorted(symbol for symbol, count in counts.items() if count > 1)
    if duplicate_symbols:
        raise ValueError(f"Duplicate US equity seed symbols: {duplicate_symbols}")
    invalid_symbols = sorted(symbol for symbol in symbols if "." in symbol or ":" in symbol)
    if invalid_symbols:
        raise ValueError(f"US equity seed symbols are not canonical: {invalid_symbols}")
    return rows


def load_us_equity_etf_symbols() -> tuple[str, ...]:
    """Canonical symbols of every listed US ETF in ``us_equity_seed.csv``, sorted."""
    with _seed_text(_US_EQUITY_SEED_CSV) as handle:
        reader = csv.DictReader(handle)
        validate_seed_header(reader.fieldnames, _US_EQUITY_SEED_HEADER, _US_EQUITY_SEED_CSV)
        symbols = [
            row["symbol"].strip()
            for row in reader
            if row["security_type"].strip() == "ETF"
            and _optional_csv_date(row.get("delisting_date")) is None
        ]
    if not symbols:
        raise ValueError(f"US equity seed file has no listed ETFs: {_US_EQUITY_SEED_CSV}")
    return tuple(sorted(symbols))


def load_sp500_ever_member_symbols() -> tuple[str, ...]:
    """Symbols of every S&P 500 member since 2023-01 (the owner's research universe), sorted.

    Returns ``()`` when only the header-only public stub is present; a few symbols are
    not in the catalog seed and callers intersect.
    """
    with _seed_text(_SP500_MEMBERS_CSV) as handle:
        reader = csv.DictReader(handle)
        validate_seed_header(reader.fieldnames, _SP500_MEMBERS_HEADER, _SP500_MEMBERS_CSV)
        symbols = [row["symbol"].strip() for row in reader]
    if not symbols:
        return ()
    if len(set(symbols)) != len(symbols):
        raise ValueError(f"Duplicate S&P 500 member symbols in {_SP500_MEMBERS_CSV}")
    return tuple(sorted(symbols))


def load_a_share_seed() -> tuple[AShareSeedEntry, ...]:
    """Load the checked-in China A-share (CSI 300/500 stocks plus index ETFs) seed snapshot."""
    with _seed_text(_A_SHARE_SEED_CSV) as handle:
        reader = csv.DictReader(handle)
        validate_seed_header(reader.fieldnames, _A_SHARE_SEED_HEADER, _A_SHARE_SEED_CSV)
        rows = tuple(
            AShareSeedEntry(
                symbol=row["symbol"].strip(),
                fetch_symbol=row["fetch_symbol"].strip(),
                name=row["name"].strip(),
                exchange=row["exchange"].strip(),
                listing_date=_optional_csv_date(row.get("listing_date")),
                delisting_date=_optional_csv_date(row.get("delisting_date")),
                security_type=AShareSecurityType(row["security_type"].strip()),
            )
            for row in reader
        )
    if not rows:
        raise ValueError(f"A-share seed file is empty: {_A_SHARE_SEED_CSV}")
    symbols = [entry.symbol for entry in rows]
    counts = Counter(symbols)
    duplicate_symbols = sorted(symbol for symbol, count in counts.items() if count > 1)
    if duplicate_symbols:
        raise ValueError(f"Duplicate A-share seed symbols: {duplicate_symbols}")
    invalid_symbols = sorted(symbol for symbol in symbols if "." in symbol or ":" in symbol)
    if invalid_symbols:
        raise ValueError(f"A-share seed symbols are not canonical: {invalid_symbols}")
    invalid_exchanges = sorted({e.exchange for e in rows} - {"SH", "SZ"})
    if invalid_exchanges:
        raise ValueError(f"A-share seed has unexpected exchanges: {invalid_exchanges}")
    return rows


@dataclass(frozen=True)
class CsiMembershipSnapshot:
    """The constituents of CSI ``index_code`` ("300" or "500") on ``month`` (first of the
    month), as ``600519.SH`` style fetch symbols."""

    month: dt.date
    index_code: str
    members: tuple[str, ...]


def load_csi_membership_seed() -> tuple[CsiMembershipSnapshot, ...]:
    """Monthly CSI 300 / CSI 500 membership snapshots, ordered by index then month."""
    with _seed_text(_CSI_MEMBERSHIP_CSV) as handle:
        reader = csv.DictReader(handle)
        validate_seed_header(reader.fieldnames, _CSI_MEMBERSHIP_HEADER, _CSI_MEMBERSHIP_CSV)
        rows = tuple(
            CsiMembershipSnapshot(
                month=dt.date.fromisoformat(row["month"]),
                index_code=row["index_code"].strip(),
                members=tuple(row["members"].split()),
            )
            for row in reader
        )
    if not rows:
        raise ValueError(f"CSI membership seed is empty: {_CSI_MEMBERSHIP_CSV}")
    unknown = sorted({r.index_code for r in rows} - _CSI_INDEX_CODES)
    if unknown:
        raise ValueError(f"CSI membership seed has unexpected index codes: {unknown}")
    keys = [(r.index_code, r.month) for r in rows]
    if keys != sorted(set(keys)):
        raise ValueError("CSI membership seed rows must be unique and ordered by index, month")
    empty = [k for k, r in zip(keys, rows, strict=True) if not r.members]
    if empty:
        raise ValueError(f"CSI membership seed has empty snapshots: {empty}")
    return rows


@dataclass(frozen=True)
class CoverageException:
    """An approved gap: ``symbol`` of ``index_id`` (``*`` = all of it), and why."""

    index_id: str
    symbol: str
    reason: str


def load_coverage_exceptions() -> tuple[CoverageException, ...]:
    """The checked-in approved catalog gaps; every row needs a reason."""
    with _seed_text(_COVERAGE_EXCEPTIONS_CSV) as handle:
        reader = csv.DictReader(handle)
        validate_seed_header(
            reader.fieldnames, _COVERAGE_EXCEPTIONS_HEADER, _COVERAGE_EXCEPTIONS_CSV
        )
        rows = tuple(
            CoverageException(row["index_id"], row["symbol"], row["reason"].strip())
            for row in reader
        )
    if not all(e.index_id and e.symbol and e.reason for e in rows):
        raise ValueError(f"{_COVERAGE_EXCEPTIONS_CSV} has a row with a blank cell")
    keys = [(e.index_id, e.symbol) for e in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{_COVERAGE_EXCEPTIONS_CSV} has duplicate rows")
    return rows
