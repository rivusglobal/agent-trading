"""The currency each instrument of a run settles in.

The engine keeps one cash number and converts nothing, so a run holds one currency.
US dollars and dollar stablecoins count as one. Unrecognized venues or crypto quotes
fail closed instead of defaulting to US dollars.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from rivus.core.contracts.venue.descriptor import VenueDescriptorRegistry, require_venue_descriptors
from rivus.core.market_data.clients.constant import A_SHARE_SUFFIXES
from rivus.core.market_data.clients.symbology import ASHARE_VENUE

DOLLAR: Final = "USD"
_YUAN: Final = "CNY"
_HK_DOLLAR: Final = "HKD"
_HK_VENUE: Final = "hk_equity"
_DOLLAR_STABLECOINS: Final = frozenset({"USDT", "USDC", "FDUSD", "BUSD", "TUSD", "DAI", "USDE"})
_USD_SINGLE_SYMBOL_PERP_VENUES: Final = frozenset(
    {"hyperliquid", "hyperliquid_perp", "lighter", "lighter_perp"}
)
_KNOWN_USD_VENUES: Final = frozenset(
    {
        "us_equity",
        "alpaca",
        "alpaca_equity",
        "databento_equity",
        "robinhood",
        "robinhood_equity",
        "polygon",
        "polygon_equity",
        "massive_equity",
        "tiingo",
        "tiingo_iex",
        "twelve_data_equity",
        "yahoo",
        "yfinance",
        "yfinance_equity",
        "espn",
    }
)
_NON_USD_EQUITY_SUFFIXES: Final[tuple[tuple[str, str], ...]] = (
    (".HK", _HK_DOLLAR),
    (".T", "JPY"),
    (".JP", "JPY"),
    (".L", "GBP"),
    (".TO", "CAD"),
    (".AX", "AUD"),
    (".SW", "CHF"),
    (".KS", "KRW"),
    (".KQ", "KRW"),
    (".TW", "TWD"),
    (".SI", "SGD"),
    (".NS", "INR"),
    (".BO", "INR"),
    (".DE", "EUR"),
    (".PA", "EUR"),
    (".AS", "EUR"),
    (".MI", "EUR"),
    (".MC", "EUR"),
)
_EXTRA_CRYPTO_QUOTE_SUFFIXES: Final[tuple[str, ...]] = (
    "TUSD",
    "BUSD",
    "USDE",
    "EURI",
    "AEUR",
    "BIDR",
    "DAI",
    "EUR",
    "GBP",
    "JPY",
    "TRY",
    "BRL",
    "AUD",
    "PLN",
    "UAH",
    "ZAR",
    "MXN",
    "ARS",
    "RON",
    "CHF",
    "CAD",
    "HKD",
    "SGD",
    "CNY",
    "KRW",
)


class UnknownSettlementCurrencyError(ValueError):
    """Raised when an instrument's settlement currency cannot be safely determined."""


def _known_usd_venues(descriptors: VenueDescriptorRegistry) -> frozenset[str]:
    crypto = descriptors.crypto_venue_slugs()
    registered = {
        slug
        for d in descriptors.descriptors
        for slug in (str(d.venue_id), *d.instrument_prefixes, *d.series_prefixes)
        if slug not in crypto
    }
    return _KNOWN_USD_VENUES | registered


def _crypto_quote(
    venue: str, upper_feedcode: str, instrument_id: str, descriptors: VenueDescriptorRegistry
) -> str:
    if "-" in upper_feedcode or "_" in upper_feedcode:
        sep = "-" if "-" in upper_feedcode else "_"
        parts = upper_feedcode.split(sep)
        if len(parts) > 1 and parts[0] and parts[1]:
            return parts[1]
        raise UnknownSettlementCurrencyError(
            f"Cannot determine settlement currency for {instrument_id!r}."
        )
    if venue in _USD_SINGLE_SYMBOL_PERP_VENUES and upper_feedcode:
        return DOLLAR
    if venue in descriptors.concatenated_feedcode_slugs():
        suffixes = sorted(
            {*descriptors.feedcode_quote_suffixes(), *_EXTRA_CRYPTO_QUOTE_SUFFIXES},
            key=len,
            reverse=True,
        )
        for suffix in suffixes:
            if upper_feedcode.endswith(suffix) and len(upper_feedcode) > len(suffix):
                return suffix
    raise UnknownSettlementCurrencyError(
        f"Cannot determine settlement currency for {instrument_id!r}."
    )


def settlement_currency(instrument_id: str) -> str:
    """Settlement currency for ``instrument_id``; fails closed on unknown venues or quotes."""
    cleaned = instrument_id.strip()
    if not cleaned:
        raise UnknownSettlementCurrencyError("Cannot determine settlement currency for blank id.")
    raw_venue, sep, raw_feedcode = cleaned.partition(":")
    venue = raw_venue.strip().lower() if sep else ""
    feedcode = raw_feedcode.strip() if sep else cleaned
    upper_feedcode = feedcode.upper()
    if venue == ASHARE_VENUE or upper_feedcode.endswith(A_SHARE_SUFFIXES):
        return _YUAN
    if venue == _HK_VENUE or upper_feedcode.endswith(".HK"):
        return _HK_DOLLAR
    for suffix, currency in _NON_USD_EQUITY_SUFFIXES:
        if upper_feedcode.endswith(suffix):
            return currency
    descriptors = require_venue_descriptors()
    if venue in descriptors.crypto_venue_slugs():
        quote = _crypto_quote(venue, upper_feedcode, cleaned, descriptors)
        return DOLLAR if quote in _DOLLAR_STABLECOINS else quote
    if not venue or venue in _known_usd_venues(descriptors):
        return DOLLAR
    raise UnknownSettlementCurrencyError(f"Cannot determine settlement currency for {cleaned!r}.")


def mixed_currency_reason(instrument_ids: Sequence[str]) -> str | None:
    """Why this universe cannot be one run, naming an instrument of each currency, or None."""
    examples: dict[str, str] = {}
    for instrument_id in instrument_ids:
        try:
            currency = settlement_currency(instrument_id)
        except UnknownSettlementCurrencyError:
            return (
                f"Cannot verify the settlement currency for {instrument_id}. Rivus does not "
                "convert currencies, so every instrument in a run must use one recognized currency."
            )
        examples.setdefault(currency, instrument_id)
    if len(examples) < 2:
        return None
    named = ", ".join(f"{instrument} in {currency}" for currency, instrument in examples.items())
    return (
        f"These instruments trade in different currencies ({named}). Rivus does not convert "
        "currencies, so one run can hold only one: use a separate run for each currency."
    )


def require_one_currency(instrument_ids: Sequence[str]) -> None:
    reason = mixed_currency_reason(instrument_ids)
    if reason is not None:
        raise ValueError(reason)
