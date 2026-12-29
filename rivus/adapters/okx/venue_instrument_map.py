"""Map Rivus instrument ids to venue-native tickers for TV outbound webhooks.

Each venue already has a ``parse_instrument_id`` used by its market-data /
order adapter. Webhook ``{{ticker}}`` goes through those parsers — never a
second suffix-split.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from rivus.adapters.binance.descriptor import BINANCE_INSTRUMENT_PREFIXES
from rivus.adapters.binance.instrument_id_parsing import parse_binance_instrument_id
from rivus.adapters.coinbase.descriptor import COINBASE_INSTRUMENT_PREFIXES
from rivus.adapters.coinbase.instrument_id_parsing import parse_coinbase_instrument_id
from rivus.adapters.local.instrument_id_parsing import symbol_from_instrument_id
from rivus.adapters.okx.constant import OKX_DATA_CLIENT
from rivus.adapters.okx.instrument_id_parsing import parse_okx_instrument_id
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.market_data.catalog.canonical import (
    _US_EQUITY_SOURCE_PREFIXES,
    DataClientAvailability,
)

if TYPE_CHECKING:
    from rivus.core.market_data.catalog.store import CatalogStore

VENUE_OKX = "okx"
VENUE_BINANCE = "binance"
VENUE_COINBASE = "coinbase"
VENUE_US_EQUITY = "us_equity"


def _optional_venue_for_fetch_prefix(prefix: str) -> str | None:
    if prefix in require_venue_descriptors().native_instrument_types():
        return VENUE_OKX
    if prefix in BINANCE_INSTRUMENT_PREFIXES:
        return VENUE_BINANCE
    if prefix in COINBASE_INSTRUMENT_PREFIXES:
        return VENUE_COINBASE
    if prefix in _US_EQUITY_SOURCE_PREFIXES:
        return VENUE_US_EQUITY
    return None


def venue_for_fetch_prefix(prefix: str) -> str:
    """Return the venue key for a Rivus fetch-id prefix, or raise."""
    venue = _optional_venue_for_fetch_prefix(prefix)
    if venue is None:
        raise ValueError(f"instrument prefix {prefix!r} has no venue parser")
    return venue


def native_id_from_fetch_id(fetch_id: str) -> str:
    """Venue-native symbol via that venue's ``parse_instrument_id``."""
    prefix, separator, _tail = fetch_id.partition(":")
    if not separator:
        raise ValueError(f"fetch id must be prefixed, got {fetch_id!r}")
    venue = venue_for_fetch_prefix(prefix)
    if venue == VENUE_OKX:
        return parse_okx_instrument_id(fetch_id)[2]
    if venue == VENUE_BINANCE:
        return parse_binance_instrument_id(fetch_id)[1]
    if venue == VENUE_COINBASE:
        return parse_coinbase_instrument_id(fetch_id)[1]
    return symbol_from_instrument_id(fetch_id, prefix)


def venue_native_id_from_instrument_id(
    instrument_id: str,
    *,
    catalog_store: Callable[[], "CatalogStore"],
    venue: str | None = None,
) -> str:
    """Return the native ticker a broker webhook should see.

    Ids with no ``:`` resolve through the catalog (``catalog_store`` is called only then) to a fetch
    id; both go through the venue's own parser. ``venue='okx'`` restricts catalog resolution to OKX.
    """
    raw = instrument_id.strip()
    if not raw:
        raise ValueError("instrument_id must be non-empty")
    if ":" in raw:
        prefix = raw.split(":", 1)[0]
        try:
            parsed_venue = venue_for_fetch_prefix(prefix)
        except ValueError:
            if venue == VENUE_OKX:
                raise ValueError(
                    f"instrument_id {instrument_id!r} is not an OKX fetch id"
                ) from None
            raise
        if venue is not None and parsed_venue != venue:
            raise ValueError(
                f"instrument_id {instrument_id!r} is not an OKX fetch id"
                if venue == VENUE_OKX
                else f"instrument_id {instrument_id!r} is not a {venue} fetch id"
            )
        return native_id_from_fetch_id(raw)
    fetch_id = _fetch_id_from_canonical(raw, catalog_store, venue=venue)
    return native_id_from_fetch_id(fetch_id)


def _fetch_id_from_canonical(
    symbol: str,
    catalog_store: Callable[[], "CatalogStore"],
    *,
    venue: str | None,
) -> str:
    store = catalog_store()
    try:
        rows = store.list_availabilities_for_instrument(symbol)
    except (KeyError, RuntimeError) as exc:
        raise ValueError(
            f"canonical instrument {symbol!r} could not be resolved to a fetch id"
        ) from exc
    fetch_ids = sorted(
        {
            row.fetch_instrument_id
            for row in rows
            if ":" in row.fetch_instrument_id and _catalog_row_matches_venue(row, venue)
        }
    )
    if not fetch_ids:
        if venue == VENUE_OKX:
            raise ValueError(f"canonical instrument {symbol!r} has no OKX fetch id in the catalog")
        raise ValueError(f"canonical instrument {symbol!r} has no fetch id in the catalog")
    if venue == VENUE_OKX:
        perps = [fid for fid in fetch_ids if fid.startswith("okx_perp:")]
        if len(perps) > 1:
            raise ValueError(
                f"canonical instrument {symbol!r} has multiple OKX perp fetch ids: {perps}"
            )
        if perps:
            return perps[0]
    if len(fetch_ids) > 1:
        raise ValueError(f"canonical instrument {symbol!r} has multiple fetch ids: {fetch_ids}")
    return fetch_ids[0]


def _catalog_row_matches_venue(row: DataClientAvailability, venue: str | None) -> bool:
    prefix = row.fetch_instrument_id.split(":", 1)[0]
    parsed = _optional_venue_for_fetch_prefix(prefix)
    if parsed is None:
        return False
    if venue is None:
        return True
    if venue == VENUE_OKX:
        return row.client == OKX_DATA_CLIENT and parsed == VENUE_OKX
    return parsed == venue
