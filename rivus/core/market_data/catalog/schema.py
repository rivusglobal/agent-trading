"""Shared enums for the canonical instrument catalog."""

from __future__ import annotations

from enum import StrEnum


class AssetClass(StrEnum):
    """Asset classes supported by the catalog."""

    US_EQUITY = "us_equity"
    CRYPTO_PERP = "crypto_perp"
    CRYPTO_SPOT = "crypto_spot"
    A_SHARE = "a_share"
    # Venue-listed commodity perpetual swaps (BZ, CL, NG, XAU, ...) and
    # tokenized/perpetual equities (XAAPL-USDT spot, AAPL-USDT-SWAP perp).
    COMMODITY_PERP = "commodity_perp"
    TOKENIZED_EQUITY = "tokenized_equity"


class AvailabilityStatus(StrEnum):
    """Status of a (instrument, client, frequency) tuple."""

    CACHED = "cached"  # Data available in local cache
    FETCHABLE = "fetchable"  # Can fetch from client but not cached yet
    RECENT_ONLY = "recent_only"  # Client only has recent bars (e.g. yfinance 1m)
    REQUIRES_CREDENTIALS = "requires_credentials"  # Need vendor credentials
    UNAVAILABLE = "unavailable"  # Data cannot be obtained


class AccessScope(StrEnum):
    """Visibility boundary for catalog metadata, series, and bar namespaces."""

    PUBLIC = "public"
    INTERNAL_RESEARCH = "internal_research"
