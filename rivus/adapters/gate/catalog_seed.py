"""Gate.io's tokenized/pre-IPO equity catalog seed and canonical symbol mapping."""

from __future__ import annotations

import csv
import datetime as dt
import io
import math
import pkgutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rivus.adapters.gate.constant import (
    GATE_EXCHANGE,
    GATE_PERP_PREFIX,
    GATE_SYMBOL_SUFFIX,
    GATE_VENUE_ID,
)
from rivus.core.infra.process.state import ProcessCache
from rivus.core.market_data.catalog.seed_data import (
    VenueTokenizedEquitySeedEntry,
    validate_seed_header,
)

# Packaged CSV seed files read via pkgutil below.
_WHEEL_PACKAGE_DATA: tuple[str, ...] = ("data/gate_tokenized_equity_seed.csv",)

_PACKAGE_DIR = Path(__file__).parent
_SEED_CSV = _PACKAGE_DIR / "data" / "gate_tokenized_equity_seed.csv"
_SEED_HEADER = ("symbol", "contract", "name", "quanto_multiplier", "hint_start")

_SEED_CACHE: ProcessCache[str, tuple[GateTokenizedEquitySeedEntry, ...]] = ProcessCache(
    "rivus.adapters.gate.catalog_seed._SEED_CACHE"
)
_CACHE_KEY = "entries"


@dataclass(frozen=True)
class GateTokenizedEquitySeedEntry:
    """One Gate.io USDT perpetual tokenized/pre-IPO equity seed row."""

    symbol: str
    contract: str
    name: str
    quanto_multiplier: float
    hint_start: str

    @property
    def fetch_instrument_id(self) -> str:
        return f"{GATE_PERP_PREFIX}:{self.contract}"


def _seed_text(csv_path: Path) -> io.StringIO:
    package = __package__
    if package is None:
        raise RuntimeError("gate catalog_seed must be imported as a package module")
    data = pkgutil.get_data(package, csv_path.relative_to(_PACKAGE_DIR).as_posix())
    if data is None:
        raise FileNotFoundError(csv_path)
    return io.StringIO(data.decode("utf-8"), newline="")


def load_gate_tokenized_equity_seed() -> tuple[GateTokenizedEquitySeedEntry, ...]:
    """Load the checked-in Gate.io tokenized/pre-IPO equity perpetual seed snapshot."""
    cached = _SEED_CACHE.get(_CACHE_KEY)
    if cached is not None:
        return cached
    with _seed_text(_SEED_CSV) as handle:
        reader = csv.DictReader(handle)
        validate_seed_header(reader.fieldnames, _SEED_HEADER, _SEED_CSV)
        rows = tuple(
            GateTokenizedEquitySeedEntry(
                symbol=row["symbol"].strip(),
                contract=row["contract"].strip(),
                name=row["name"].strip(),
                quanto_multiplier=float(row["quanto_multiplier"].strip()),
                hint_start=row["hint_start"].strip(),
            )
            for row in reader
        )
    if not rows:
        raise ValueError(f"Gate tokenized equity seed file is empty: {_SEED_CSV}")
    symbol_counts = Counter(entry.symbol for entry in rows)
    duplicate_symbols = sorted(sym for sym, count in symbol_counts.items() if count > 1)
    if duplicate_symbols:
        raise ValueError(f"Duplicate Gate seed symbols: {duplicate_symbols}")
    contract_counts = Counter(entry.contract for entry in rows)
    duplicate_contracts = sorted(c for c, count in contract_counts.items() if count > 1)
    if duplicate_contracts:
        raise ValueError(f"Duplicate Gate seed contracts: {duplicate_contracts}")
    for entry in rows:
        if not entry.symbol.endswith(GATE_SYMBOL_SUFFIX):
            raise ValueError(
                f"Gate seed symbol {entry.symbol!r} must end with {GATE_SYMBOL_SUFFIX!r} "
                "to stay distinct from other venues"
            )
        if not math.isfinite(entry.quanto_multiplier) or entry.quanto_multiplier <= 0.0:
            raise ValueError(
                f"Gate seed quanto_multiplier for {entry.contract!r} must be positive finite, "
                f"got {entry.quanto_multiplier!r}"
            )
        dt.date.fromisoformat(entry.hint_start)
    _SEED_CACHE[_CACHE_KEY] = rows
    return rows


def load_gate_venue_seed_entries() -> tuple[VenueTokenizedEquitySeedEntry, ...]:
    """Project Gate's seed rows to the catalog's shared venue-tokenized-equity shape."""
    return tuple(
        VenueTokenizedEquitySeedEntry(
            symbol=entry.symbol,
            venue_id=str(GATE_VENUE_ID),
            prefix=GATE_PERP_PREFIX,
            native_id=entry.contract,
            name=entry.name,
            exchange=GATE_EXCHANGE,
            hint_start=entry.hint_start,
        )
        for entry in load_gate_tokenized_equity_seed()
    )


def gate_fetch_id_for_symbol(symbol: str) -> str | None:
    """Resolve a Gate catalog symbol (e.g. ``OPENAI-GATE``) to its fetch instrument id."""
    for entry in load_gate_tokenized_equity_seed():
        if entry.symbol == symbol:
            return entry.fetch_instrument_id
    return None


def gate_known_quanto_multiplier(contract: str) -> float | None:
    """Return the checked-in ``quanto_multiplier`` for ``contract`` if seeded, else ``None``."""
    for entry in load_gate_tokenized_equity_seed():
        if entry.contract == contract:
            return entry.quanto_multiplier
    return None


def gate_canonical_symbol_from_tail(contract: str) -> str:
    """Resolve the tail after ``gate_perp:`` (e.g. ``OPENAI_USDT``) to its canonical catalog
    symbol (``OPENAI-GATE``)."""
    for entry in load_gate_tokenized_equity_seed():
        if entry.contract == contract:
            return entry.symbol
    base = contract.split("_", 1)[0].strip().upper()
    if not base:
        raise ValueError(f"cannot derive Gate canonical symbol from contract {contract!r}")
    return f"{base}{GATE_SYMBOL_SUFFIX}"
