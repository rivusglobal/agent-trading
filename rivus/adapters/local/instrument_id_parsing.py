"""Vendor symbol parsing shared by the HTTP equity adapters: the Rivus ``<prefix>:<ticker>``
convention and the share-class wire format. Venue parsers live in each venue's own package.
"""

from __future__ import annotations

from typing import Final

PREFIX_SEPARATOR = ":"

SHARE_CLASS_SEPARATOR = "-"
SHARE_CLASS_WIRE_SEPARATOR = "."

# Providers confirmed (see docstring on `_normalize_share_class_symbol` for the
# per-vendor source of each confirmation) to expect dot notation for a
# hyphenated share-class ticker (this codebase's internal instrument-id
# convention, e.g. BRK-B) rather than the hyphen itself.
#
# `tiingo_iex` and `yfinance_equity` are deliberately excluded: Tiingo's own
# publicly published `supported_tickers` snapshot (the exact snapshot this
# repo's `rivus/core/market_data/catalog/data/us_equity_seed.csv` was seeded from — see
# `rivus/adapters/tiingo/seed_us_equity.py`) lists these tickers with a hyphen
# (`BRK-A`, `BRK-B`, ...), confirming Tiingo's real wire format already IS the
# hyphen. Yahoo/yfinance's real convention is also hyphen. Neither needs a
# transform.
_DOT_SEPARATOR_SHARE_CLASS_PROVIDERS: Final[frozenset[str]] = frozenset(
    {
        "alpaca_equity",
        "twelve_data_equity",
        "massive_equity",
        "databento_equity",
        "polygon_equity",
    }
)


def _normalize_share_class_symbol(symbol: str, provider_name: str) -> str:
    """Rewrite a hyphenated share-class ticker to the vendor's wire format.

    - Dot (``BRK.B``): ``alpaca_equity`` (the hyphen form does not work), ``twelve_data_equity``,
      ``massive_equity`` / ``polygon_equity`` (Polygon-compatible), ``databento_equity``.
    - Hyphen kept (``BRK-B``): ``tiingo_iex`` and ``yfinance_equity`` use the hyphen on the wire
      (Tiingo's ``supported_tickers`` snapshot, which seeded ``us_equity_seed.csv``); transforming
      them would break a working vendor.
    """
    if SHARE_CLASS_SEPARATOR not in symbol:
        return symbol
    if provider_name not in _DOT_SEPARATOR_SHARE_CLASS_PROVIDERS:
        return symbol
    return symbol.replace(SHARE_CLASS_SEPARATOR, SHARE_CLASS_WIRE_SEPARATOR)


def symbol_from_instrument_id(instrument_id: str, provider_name: str) -> str:
    prefix = f"{provider_name}{PREFIX_SEPARATOR}"
    if instrument_id.startswith(prefix):
        symbol = instrument_id.removeprefix(prefix)
    elif PREFIX_SEPARATOR not in instrument_id:
        symbol = instrument_id
    else:
        raise ValueError(f"{provider_name} instrument_id must use {provider_name}: prefix")
    if not symbol:
        raise ValueError(f"{provider_name} instrument_id must include a ticker symbol")
    return _normalize_share_class_symbol(symbol.upper(), provider_name)
