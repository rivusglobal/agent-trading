"""Canonical instrument catalog models."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from types import MappingProxyType
from typing import Annotated, Final, NewType

from pydantic import AfterValidator, BaseModel, ConfigDict

from rivus.core.market_data.catalog.schema import AccessScope, AssetClass, AvailabilityStatus

DataClient = NewType("DataClient", str)
"""Internal data client that can fetch bars for an instrument, opaque: its value is the client id
string the catalog stores. The closed set is installed data (:func:`set_data_clients`); clients
are never exposed in any user-facing API, worldview field, or error message. The migration's
seed-source-to-client mapping is kept in sync via a cross-check test
(``tests/catalog/test_canonical.py``)."""

YFINANCE_DATA_CLIENT: Final[DataClient] = DataClient("yfinance_equity")
POLYGON_DATA_CLIENT: Final[DataClient] = DataClient("polygon")
TIINGO_DATA_CLIENT: Final[DataClient] = DataClient("tiingo")
TENCENT_DATA_CLIENT: Final[DataClient] = DataClient("tencent_ashare")

_data_clients: frozenset[DataClient] | None = None


def set_data_clients(clients: frozenset[DataClient]) -> None:
    """Install the process's catalog data clients."""
    global _data_clients
    _data_clients = clients


def require_data_clients() -> frozenset[DataClient]:
    """The installed data clients; raises when this process never installed them."""
    if _data_clients is None:
        raise RuntimeError(
            "catalog data clients are not installed; "
            "the program's start-up code must install them "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _data_clients


def _require_known_data_client(client: DataClient) -> DataClient:
    if client not in require_data_clients():
        raise ValueError(f"{client!r} is not a catalog data client")
    return client


KnownDataClient = Annotated[DataClient, AfterValidator(_require_known_data_client)]


@dataclass(frozen=True)
class CatalogSymbolRule:
    """The source ids whose catalog symbol is a venue's bare symbol, and how that venue aliases a
    bare symbol that collides with a US equity ticker.

    ``resolvers_by_prefix`` handles venues whose canonical catalog symbol is derived from the full
    tail after ``<prefix>:`` (for example, Hyperliquid HIP-3 deployer-prefixed ids such as
    ``hyperliquid_perp:io:OAI -> OPENAI-HL`` or Gate contracts ``gate_perp:OPENAI_USDT ->
    OPENAI-GATE``).
    """

    prefixes: frozenset[str]
    alias: Callable[[str], str]
    resolvers_by_prefix: Mapping[str, Callable[[str], str]] = MappingProxyType({})


_catalog_symbol_rule: CatalogSymbolRule | None = None


def set_catalog_symbol_rule(rule: CatalogSymbolRule) -> None:
    """Install the process's crypto catalog symbol rule."""
    global _catalog_symbol_rule
    _catalog_symbol_rule = rule


def require_catalog_symbol_rule() -> CatalogSymbolRule:
    """The installed rule; raises when this process never installed one."""
    if _catalog_symbol_rule is None:
        raise RuntimeError(
            "catalog symbol rule is not installed; "
            "the program's start-up code must install it "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _catalog_symbol_rule


_US_EQUITY_CRYPTO_COLLISION_ALIASES = {
    "ATOM": "ATOM-EQ",
    "BCH": "BCH-EQ",
    "COMP": "COMP-EQ",
    "DRAM": "DRAM-EQ",
    "EWJ": "EWJ-EQ",
    "EWY": "EWY-EQ",
    "EWZ": "EWZ-EQ",
    "LINK": "LINK-EQ",
    "LTC": "LTC-EQ",
    "SHLD": "SHLD-EQ",
    "SKHY": "SKHY-EQ",
    "SMH": "SMH-EQ",
    "SOXL": "SOXL-EQ",
    "SQQQ": "SQQQ-EQ",
    "SUI": "SUI-EQ",
    "TQQQ": "TQQQ-EQ",
    "URNM": "URNM-EQ",
    "USO": "USO-EQ",
    "XBI": "XBI-EQ",
    "XLE": "XLE-EQ",
    "XTER": "XTER-EQ",
}
_US_EQUITY_ALIAS_TO_TICKER: dict[str, str] = {
    alias: ticker for ticker, alias in _US_EQUITY_CRYPTO_COLLISION_ALIASES.items()
}


def us_equity_ticker_from_canonical(symbol: str) -> str:
    """Resolve a registered US-equity crypto-collision alias (e.g. ``ATOM-EQ``) to its ticker."""
    return _US_EQUITY_ALIAS_TO_TICKER[symbol] if symbol in _US_EQUITY_ALIAS_TO_TICKER else symbol


# Stale bare US-equity tickers whose continuous security history lives in the catalog under a
# renamed ticker (same issuer, un-reused old symbol).
US_EQUITY_TICKER_ALIASES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "CDAY": "DAY",
    }
)


def canonical_us_equity_ticker(ticker: str) -> str:
    """Normalize a bare US equity ticker (class-share separator and stale ticker aliases)."""
    normalized = ticker.strip().replace(".", "-")
    return (
        US_EQUITY_TICKER_ALIASES[normalized]
        if normalized in US_EQUITY_TICKER_ALIASES
        else normalized
    )


_US_EQUITY_SOURCE_PREFIXES = {
    "alpaca_equity",
    "databento_equity",
    "massive_equity",
    "polygon_equity",
    "robinhood_equity",
    "tiingo_iex",
    "twelve_data_equity",
    "yfinance_equity",
}
# The generic US-equity fetch id the bar layer keys bars under; same symbols as the vendor ids.
_GENERIC_US_EQUITY_PREFIX = "us_equity"
# The A-share fetch id (``ashare_equity:600519.SH``): the catalog stores it under its bare code.
# Equals ``rivus.core.market_data.clients.symbology.ASHARE_VENUE`` (this leaf module cannot
# import it; ``tests/rivus/test_canonical_symbol_ashare.py`` pins the two together).
_ASHARE_SOURCE_PREFIX = "ashare_equity"
# Every equity instrument prefix, as data: readable before any bar source is installed.
EQUITY_INSTRUMENT_PREFIXES = frozenset(
    {*_US_EQUITY_SOURCE_PREFIXES, _GENERIC_US_EQUITY_PREFIX, _ASHARE_SOURCE_PREFIX}
)


def _canonicalized_source_prefixes() -> frozenset[str]:
    # Deliberately without the generic US-equity id: it is not a vendor pin.
    rule = require_catalog_symbol_rule()
    return frozenset(
        {
            *_US_EQUITY_SOURCE_PREFIXES,
            _ASHARE_SOURCE_PREFIX,
            *rule.prefixes,
            *rule.resolvers_by_prefix.keys(),
        }
    )


def is_canonicalized_source_id(instrument_id: str) -> bool:
    """Return true for legacy market-data source ids that map to catalog symbols."""
    prefix, separator, _tail = instrument_id.partition(":")
    return bool(separator) and prefix in _canonicalized_source_prefixes()


def canonicalize_source_id_if_needed(instrument_id: str) -> str:
    """Canonicalize legacy market-data source ids while preserving contract ids."""
    if is_canonicalized_source_id(instrument_id):
        return canonical_symbol(instrument_id)
    return instrument_id


def canonical_field_instrument_id(instrument_id: str) -> str:
    """The catalog key of a run's instrument id on a field path."""
    if instrument_id.partition(":")[0] == _GENERIC_US_EQUITY_PREFIX:
        return canonical_symbol(instrument_id)
    return canonicalize_source_id_if_needed(instrument_id)


def canonical_symbol(instrument_id: str) -> str:
    """Return the canonical bare-symbol id for an instrument reference."""
    prefix, separator, tail = instrument_id.partition(":")
    if not separator:
        return instrument_id.replace(".", "-")
    rule = require_catalog_symbol_rule()
    resolver = rule.resolvers_by_prefix.get(prefix)
    if resolver is not None:
        return resolver(tail)
    if prefix in rule.prefixes:
        # The venue also lists commodity perps and tokenized/perpetual equities whose
        # bare symbol can collide with a US equity ticker (CL, NG, AAPL, ...).
        # Those symbols get an alias suffix; every other symbol — every crypto
        # perp included — passes through unchanged.
        return rule.alias(tail.split("-", 1)[0])
    if prefix == _ASHARE_SOURCE_PREFIX:
        # The exchange suffix is not part of the catalog id: ``600519.SH`` -> ``600519``.
        return tail.rsplit(".", 1)[0]
    symbol = tail.replace(".", "-")
    if prefix in _US_EQUITY_SOURCE_PREFIXES or prefix == _GENERIC_US_EQUITY_PREFIX:
        return _US_EQUITY_CRYPTO_COLLISION_ALIASES.get(symbol, symbol)
    return symbol


# Data clients that were once DataClient members. Migration has no delete
# path (the migrate_to_canonical module in rivus/application/market_data/catalog is write-only,
# full-replace), so
# a stale stored availability row can still reference a retired client after
# it is removed from the enum. Deserializing such a row must fail loud with
# an actionable message, not an opaque pydantic ValidationError — see
# rivus.core.market_data.catalog.store.RetiredDataClientError.
RETIRED_DATA_CLIENTS: frozenset[str] = frozenset({"qmt"})


class CanonicalInstrument(BaseModel):
    """A single instrument identified by its bare-symbol id (no data source in the id).

    ``listing_date``/``delisting_date`` are exchange truth, not data-availability
    windows, and survivorship-safe resolution uses them. A missing ``listing_date`` makes
    equity universe resolution fail loud; ``delisting_date`` is ``None`` while listed.
    ``halted_since`` records an active regulatory exchange trading halt start date (e.g. a
    multi-year Nasdaq T12 halt) while still listed, and is cleared when trading resumes.
    """

    model_config = ConfigDict(frozen=True)

    instrument_id: str
    asset_class: AssetClass
    name: str
    exchange: str | None
    currency: str
    display_name: str
    listing_date: date | None = None
    delisting_date: date | None = None
    halted_since: date | None = None
    access_scope: AccessScope = AccessScope.PUBLIC


class DataClientAvailability(BaseModel):
    """Availability of one canonical instrument at one (client, frequency).

    ``fetch_instrument_id`` is the client-specific id used to actually fetch
    bars (the historical source-embedded id, e.g. ``yfinance_equity:SPY`` or
    ``<venue>_perp:BTC-USDT-SWAP``). ``preference_rank`` is 1-based; 1 is best.
    """

    model_config = ConfigDict(frozen=True)

    client: KnownDataClient
    frequency: str
    earliest_bar: date | None
    latest_bar: date | None
    status: AvailabilityStatus
    preference_rank: int
    fetch_instrument_id: str
    notes: str | None
    # When a discovery probe of the client measured this row. None = a
    # hand-coded seed row; a probed row is never overwritten by the seed.
    probed_at: datetime | None = None


# Schema version of CatalogMigrationMarker. Bump whenever the marker's fields
# or the plan-hash construction change: the version is part of the marker's
# store key, so a bump makes every previously written marker invisible and the
# next migration run does a full re-migration instead of reading a stale row.
MIGRATION_MARKER_SCHEMA_VERSION = 1


class CatalogMigrationMarker(BaseModel):
    """Record of the seed content last fully applied by the seed migration.

    Written only after every row landed. ``--skip-if-current`` skips only on an equal
    ``plan_hash``; otherwise (including a schema-version bump) the full migration runs.
    """

    model_config = ConfigDict(frozen=True)

    schema_version: int
    plan_hash: str
    instrument_count: int
    availability_count: int


class CanonicalInstrumentWithAvailability(BaseModel):
    """A canonical instrument joined with availability keyed by ``"{client}#{frequency}"``."""

    model_config = ConfigDict(frozen=True)

    instrument: CanonicalInstrument
    availability: dict[str, DataClientAvailability]

    @staticmethod
    def availability_key(client: DataClient, frequency: str) -> str:
        """Return the ``availability`` dict key for a (client, frequency)."""
        return f"{client}#{frequency}"
