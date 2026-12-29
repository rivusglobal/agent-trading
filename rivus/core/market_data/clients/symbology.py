"""CanonicalSymbol — the only module permitted to parse symbol grammars."""

from dataclasses import dataclass
from typing import Optional

from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.market_data.clients.constant import (
    A_SHARE_SUFFIXES,
    ASHARE_VENUE,
    ASSET_CLASS_ASHARE,
    ASSET_CLASS_CRYPTO,
    ASSET_CLASS_STOCK,
)

# A-share (CN equity) venue slug used for ``ashare_equity:600519.SH`` style
# instrument ids. CNY is the only quote currency this asset class trades in
# (plan decision D2: segregated book, no FX layer).
ASHARE_QUOTE_CCY = "CNY"

# Two-digit numeric code prefix -> exchange suffix. Checked as an ordered
# tuple (not a dict) so the "no recognised prefix" case falls through to an
# explicit ValueError rather than a silent default exchange.
ASHARE_CODE_PREFIX_TO_SUFFIX: tuple[tuple[str, str], ...] = (
    ("60", ".SH"),
    ("68", ".SH"),
    ("51", ".SH"),  # SSE funds (ETFs)
    ("11", ".SH"),  # SSE bond ETFs
    ("00", ".SZ"),
    ("30", ".SZ"),
    ("15", ".SZ"),  # SZSE funds (ETFs)
    ("43", ".BJ"),
    ("83", ".BJ"),
    ("87", ".BJ"),
)

# Exchange suffix -> lowercase Tencent venue prefix (e.g. ``sh600519``).
ASHARE_SUFFIX_TO_TENCENT_PREFIX = {
    ".SH": "sh",
    ".SZ": "sz",
    ".BJ": "bj",
}


# Known crypto tickers → yfinance formatting. Imported by fundamental-data
# via re-export in ``rivus.core.market_data.fundamentals.constants``.
CRYPTO_SYMBOL_TO_YFINANCE = {
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "SOL": "SOL-USD",
    "DOGE": "DOGE-USD",
    "ADA": "ADA-USD",
    "XRP": "XRP-USD",
    "DOT": "DOT-USD",
    "AVAX": "AVAX-USD",
    "LINK": "LINK-USD",
    "SHIB": "SHIB-USD",
    "ATOM": "ATOM-USD",
    "UNI": "UNI-USD",
    "LTC": "LTC-USD",
    "BCH": "BCH-USD",
    "ETC": "ETC-USD",
    "AAVE": "AAVE-USD",
    "COMP": "COMP-USD",
    "PEPE": "PEPE-USD",
    "BNB": "BNB-USD",
    "SUI": "SUI-USD",
    "TIA": "TIA-USD",
    "POL": "POL-USD",
}


@dataclass(frozen=True)
class CanonicalSymbol:
    """A symbol in canonical form."""

    base: str
    quote: str
    asset_class: str
    venue: Optional[str] = None

    @classmethod
    def from_po(cls, symbol: str, asset_class: str) -> "CanonicalSymbol":
        """Build a canonical symbol from portfolio-optimizer inputs."""
        return cls(base=symbol.upper(), quote="USD", asset_class=asset_class)

    @classmethod
    def from_instrument_id(cls, instrument_id: str) -> "CanonicalSymbol":
        """Parse a v3 instrument id into canonical base/quote form."""
        if ":" not in instrument_id:
            raise ValueError(f"Invalid instrument_id (no venue prefix): {instrument_id}")
        venue, feedcode = instrument_id.split(":", 1)
        if venue == ASHARE_VENUE:
            return cls.from_ashare_symbol(feedcode)
        if "-" in feedcode:
            base, quote = feedcode.split("-", 1)
        elif venue in require_venue_descriptors().concatenated_feedcode_slugs():
            base, quote = _split_concatenated_feedcode(feedcode)
        else:
            raise ValueError(f"Invalid feedcode (no BASE-QUOTE): {feedcode}")
        asset_class = (
            ASSET_CLASS_CRYPTO
            if venue in require_venue_descriptors().crypto_venue_slugs()
            else ASSET_CLASS_STOCK
        )
        return cls(base=base.upper(), quote=quote.upper(), asset_class=asset_class, venue=venue)

    @classmethod
    def from_ashare_symbol(cls, symbol: str) -> "CanonicalSymbol":
        """Parse an A-share ``"600519.SH"``/``"000001.SZ"``/``"430047.BJ"`` symbol.

        Validates the suffix is a recognised A-share suffix and that the
        6-digit numeric code prefix matches the suffix's expected exchange
        (cross-checked, not trusted from the caller) — e.g. ``"600519.SZ"``
        is rejected because a ``60`` code prefix implies Shanghai, not
        Shenzhen. Raises ``ValueError`` on any malformed input; there is no
        fallback exchange.
        """
        if not symbol.upper().endswith(A_SHARE_SUFFIXES):
            raise ValueError(f"Invalid A-share symbol (unrecognised suffix): {symbol}")
        code, suffix = symbol[:-3], symbol[-3:].upper()
        if len(code) != 6 or not code.isdigit():
            raise ValueError(f"Invalid A-share symbol (code must be 6 digits): {symbol}")
        expected_suffix = _ashare_suffix_for_code(code)
        if suffix != expected_suffix:
            raise ValueError(
                f"Invalid A-share symbol: code {code!r} implies suffix "
                f"{expected_suffix!r}, got {suffix!r} ({symbol})"
            )
        return cls(
            base=code,
            quote=ASHARE_QUOTE_CCY,
            asset_class=ASSET_CLASS_ASHARE,
            venue=ASHARE_VENUE,
        )

    def to_tencent_code(self) -> str:
        """Convert an A-share canonical symbol to its Tencent vendor code."""
        if self.asset_class != ASSET_CLASS_ASHARE:
            raise ValueError(
                f"to_tencent_code() only applies to {ASSET_CLASS_ASHARE!r} symbols, "
                f"got asset_class={self.asset_class!r}"
            )
        suffix = _ashare_suffix_for_code(self.base)
        return f"{ASHARE_SUFFIX_TO_TENCENT_PREFIX[suffix]}{self.base}"

    def to_ashare_instrument_id(self) -> str:
        """Format an A-share canonical symbol as ``ashare_equity:600519.SH``."""
        if self.asset_class != ASSET_CLASS_ASHARE:
            raise ValueError(
                f"to_ashare_instrument_id() only applies to {ASSET_CLASS_ASHARE!r} "
                f"symbols, got asset_class={self.asset_class!r}"
            )
        suffix = _ashare_suffix_for_code(self.base)
        return f"{ASHARE_VENUE}:{self.base}{suffix}"

    def to_yfinance(self) -> str:
        """Convert to yfinance formatting (e.g. ``BTC-USD``, ``AAPL``)."""
        if self.asset_class == ASSET_CLASS_CRYPTO:
            return CRYPTO_SYMBOL_TO_YFINANCE.get(self.base, f"{self.base}-USD")
        return self.base

    def to_instrument_id(self, venue: str | None = None) -> str:
        """Format as a v3 ``venue:BASE-QUOTE`` instrument id (a venue-less symbol takes the
        registry's default id head)."""
        descriptors = require_venue_descriptors()
        effective_venue = self.venue or venue or descriptors.default_instrument_slug()
        if effective_venue in descriptors.concatenated_feedcode_slugs():
            return f"{effective_venue}:{self.base}{self.quote}"
        return f"{effective_venue}:{self.base}-{self.quote}"


def _split_concatenated_feedcode(feedcode: str) -> tuple[str, str]:
    symbol = feedcode.upper()
    for quote in require_venue_descriptors().feedcode_quote_suffixes():
        if symbol.endswith(quote) and len(symbol) > len(quote):
            return symbol[: -len(quote)], quote
    raise ValueError(f"Invalid Binance feedcode (unknown quote suffix): {feedcode}")


def _ashare_suffix_for_code(code: str) -> str:
    """Return the expected exchange suffix for a 6-digit A-share code prefix."""
    code_prefix = code[:2]
    for prefix, suffix in ASHARE_CODE_PREFIX_TO_SUFFIX:
        if code_prefix == prefix:
            return suffix
    raise ValueError(f"Invalid A-share code (unrecognised exchange prefix): {code}")
