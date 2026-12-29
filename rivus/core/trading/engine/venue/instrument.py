"""Maps an engine instrument id to what a broker venue is asked to trade.

Equity ids carry a BAR-SOURCE prefix (``<vendor>_equity:AAPL``) that means nothing
to a brokerage, so only the ticker is sent. Crypto ids are accepted only for SPOT
prefixes: a perpetual / swap / futures id names a derivative this venue cannot
express as a crypto pair, and mapping it onto spot would trade a different
instrument than the strategy asked for.
"""

from dataclasses import dataclass

from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.contracts.venue.types import VenueAssetClass
from rivus.core.market_data.bars.sources.us_equity_bar_source import us_equity_instrument_prefixes


@dataclass(frozen=True)
class VenueInstrument:
    instrument_id: str
    asset_class: VenueAssetClass
    symbol: str  # equity ticker, or the raw crypto pair text (resolved against listed pairs)


def is_equity_instrument(instrument_id: str) -> bool:
    """True when ``instrument_id`` routes as an equity symbol rather than crypto/prediction."""
    prefix, _, body = instrument_id.partition(":")
    symbol = (body if body else prefix).strip()
    return bool(symbol) and (
        prefix in us_equity_instrument_prefixes() or prefix == "us_equity" or not body
    )


def classify_venue_instrument(instrument_id: str) -> VenueInstrument:
    """Classify one engine instrument id; raises ValueError when the venue cannot take it."""
    prefix, _, body = instrument_id.partition(":")
    symbol = (body if body else prefix).strip().upper()
    if not symbol:
        raise ValueError(f"instrument id {instrument_id!r} carries no symbol")
    if prefix in us_equity_instrument_prefixes() or prefix == "us_equity" or not body:
        return VenueInstrument(instrument_id, VenueAssetClass.EQUITY, symbol)
    descriptors = require_venue_descriptors()
    if prefix in descriptors.spot_instrument_prefixes():
        return VenueInstrument(instrument_id, VenueAssetClass.CRYPTO, symbol)
    if prefix in descriptors.instrument_prefixes_of(VenueAssetClass.CRYPTO):
        raise ValueError(
            f"instrument {instrument_id!r} is a crypto derivative; only spot crypto "
            f"pairs can be routed"
        )
    raise ValueError(f"instrument {instrument_id!r} has no venue routing (prefix {prefix!r})")
