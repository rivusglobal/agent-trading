"""Polymarket US's venue descriptor (``rivus.core.contracts.venue.descriptor``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from rivus.core.contracts.instrument_convention import InstrumentConvention, VenueFamily
from rivus.core.contracts.types import CeilingEnforcement
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import VenueDescriptor
from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue
from rivus.core.contracts.venue.types import CredentialOwner, VenueAssetClass, VenueRoute
from rivus.core.market_data.series.types import SeriesFamily
from rivus.core.prediction_markets.types import MarketOrderTtlRule, TradabilitySource

POLYMARKET_US_VENUE_ID: Final[VenueId] = VenueId("polymarket_us")

# ``PolymarketUsExchangeAdapter`` on the owner's own connected key, behind the owner's trading
# authorization (``rivus/adapters/polymarket_us/live_wiring.py``).
POLYMARKET_US: Final[LiveExecutionVenue] = LiveExecutionVenue("polymarket_us")

_US_REFUSAL = (
    "Polymarket US instruments {instrument_ids} have no market data in Rivus yet: no live feed "
    "and no bar history is built for them, so no backtest, paper or live run can read a price."
)


def resolve_polymarket_us_execution_path(
    *, exchange: str, instruments: Sequence[str], declares_prediction_universe: bool
) -> LiveExecutionVenue | None:
    """Claimed only by its own ``exchange`` label, which no other venue carries."""
    return POLYMARKET_US if exchange == POLYMARKET_US_VENUE_ID else None


POLYMARKET_US_DESCRIPTOR: Final[VenueDescriptor] = VenueDescriptor(
    venue_id=POLYMARKET_US_VENUE_ID,
    instrument_prefixes=frozenset({"polymarket_us"}),
    credential_exchanges=frozenset(),
    market_data_exchange=False,
    tick_folded_feed=False,
    live_route=VenueRoute(
        POLYMARKET_US_VENUE_ID,
        POLYMARKET_US,
        frozenset({VenueAssetClass.PREDICTION}),
        CeilingEnforcement.IN_PROCESS,
    ),
    bar_fetch_prefixes=frozenset(),
    spot_instrument_prefixes=frozenset(),
    continuous_calendar_prefixes=frozenset(),
    funded_perp_prefixes=frozenset(),
    funding_unloaded_prefixes=frozenset(),
    series_family=SeriesFamily.PREDICTION_MARKET,
    series_prefixes=frozenset({"polymarket_us"}),
    crypto_venue_slugs=frozenset(),
    concatenated_feedcode_slugs=frozenset(),
    feedcode_quote_suffixes=(),
    default_instrument_slug=None,
    instrument_conventions=(
        InstrumentConvention(
            head="polymarket_us",
            family=VenueFamily("polymarket_us"),
            market_ttl_rule=MarketOrderTtlRule.GTC,
            tradability_source=TradabilitySource.NONE,
            sparse_tape=False,
            precise_window=False,
            densifies=False,
            trade_bar=False,
            per_game_bars=False,
            game_state=False,
            refused_everywhere=_US_REFUSAL,
            refused_live=None,
            event_slug_prefix=None,
        ),
    ),
    instrument_family=None,
    us_equity_paper_exchange=False,
    config_launch_refusal=None,
    closure_kind_feeds=(),
    native_instrument_types=(),
    contract_unit_prefixes=frozenset(),
    contract_size_symbols=frozenset(),
    prediction_market=None,
    execution_resolver=resolve_polymarket_us_execution_path,
    confirm_spec=None,
    request_buckets=(),
    funding_source=None,
    parent_held_capabilities=frozenset(),
    bar_fetch_via_market_data_client=False,
    credential_owner=CredentialOwner.USER,
    binary_settlement_prefixes=frozenset({"polymarket_us"}),
    supports_short=False,
)
