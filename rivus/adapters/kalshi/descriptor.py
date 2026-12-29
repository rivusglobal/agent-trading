"""Kalshi's venue descriptor (``rivus.core.contracts.venue.descriptor``)."""

from __future__ import annotations

from decimal import Decimal
from typing import Final

from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import PredictionMarketTraits, VenueDescriptor

KALSHI_VENUE_ID: Final[VenueId] = VenueId("kalshi")

KALSHI_DESCRIPTOR: Final[VenueDescriptor] = VenueDescriptor(
    venue_id=KALSHI_VENUE_ID,
    instrument_prefixes=frozenset({"kalshi"}),
    credential_exchanges=frozenset(),
    market_data_exchange=False,
    tick_folded_feed=False,
    live_route=None,
    bar_fetch_prefixes=frozenset(),
    spot_instrument_prefixes=frozenset(),
    continuous_calendar_prefixes=frozenset(),
    funded_perp_prefixes=frozenset(),
    funding_unloaded_prefixes=frozenset(),
    series_family=None,
    series_prefixes=frozenset(),
    crypto_venue_slugs=frozenset(),
    concatenated_feedcode_slugs=frozenset(),
    feedcode_quote_suffixes=(),
    default_instrument_slug=None,
    instrument_conventions=(),
    instrument_family=None,
    us_equity_paper_exchange=False,
    config_launch_refusal=(
        "exchange 'kalshi' is not launchable: Kalshi live execution has no permit-gated "
        "launch path yet; nothing can place or cancel a Kalshi order"
    ),
    closure_kind_feeds=(),
    native_instrument_types=(),
    contract_unit_prefixes=frozenset(),
    contract_size_symbols=frozenset(),
    prediction_market=PredictionMarketTraits(
        intent_venue=True,
        resolutions_ingested=False,
        settles_generic_events_at_payout=False,
        probability_priced=False,
        thin_flat_bar_min_volume=Decimal("0"),
        wallet_positions_venue=False,
    ),
    execution_resolver=None,
    confirm_spec=None,
    request_buckets=(),
    funding_source=None,
    parent_held_capabilities=frozenset(),
    bar_fetch_via_market_data_client=False,
    credential_owner=None,
    binary_settlement_prefixes=frozenset({"kalshi"}),
    supports_short=True,
)
