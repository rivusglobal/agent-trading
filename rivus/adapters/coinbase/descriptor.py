"""Coinbase's venue descriptor (``rivus.core.contracts.venue.descriptor``)."""

from __future__ import annotations

from typing import Final

from rivus.core.contracts.types import CeilingEnforcement
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import VenueDescriptor
from rivus.core.contracts.venue.live_execution_venue import EXCHANGE_ADAPTER
from rivus.core.contracts.venue.types import CRYPTO_ASSET_CLASSES, CredentialOwner, VenueRoute
from rivus.core.market_data.series.types import SeriesFamily

COINBASE_VENUE_ID: Final[VenueId] = VenueId("coinbase")

COINBASE_INSTRUMENT_PREFIXES: Final[frozenset[str]] = frozenset({"coinbase_spot"})

COINBASE_DESCRIPTOR: Final[VenueDescriptor] = VenueDescriptor(
    venue_id=COINBASE_VENUE_ID,
    instrument_prefixes=COINBASE_INSTRUMENT_PREFIXES,
    credential_exchanges=frozenset(),
    market_data_exchange=True,
    tick_folded_feed=True,
    live_route=VenueRoute(
        COINBASE_VENUE_ID,
        EXCHANGE_ADAPTER,
        CRYPTO_ASSET_CLASSES,
        CeilingEnforcement.IN_PROCESS,
    ),
    bar_fetch_prefixes=frozenset(),
    spot_instrument_prefixes=COINBASE_INSTRUMENT_PREFIXES,
    shared_coin_prefixes=COINBASE_INSTRUMENT_PREFIXES,
    continuous_calendar_prefixes=frozenset(),
    funded_perp_prefixes=frozenset(),
    funding_unloaded_prefixes=frozenset(),
    series_family=SeriesFamily.CRYPTO,
    series_prefixes=COINBASE_INSTRUMENT_PREFIXES,
    crypto_venue_slugs=frozenset({"coinbase"}) | COINBASE_INSTRUMENT_PREFIXES,
    concatenated_feedcode_slugs=frozenset(),
    feedcode_quote_suffixes=(),
    default_instrument_slug=None,
    instrument_conventions=(),
    instrument_family=None,
    us_equity_paper_exchange=False,
    config_launch_refusal=None,
    closure_kind_feeds=(),
    native_instrument_types=(),
    contract_unit_prefixes=frozenset(),
    contract_size_symbols=frozenset(),
    prediction_market=None,
    execution_resolver=None,
    confirm_spec=None,
    request_buckets=(),
    funding_source=None,
    parent_held_capabilities=frozenset(),
    bar_fetch_via_market_data_client=False,
    credential_owner=CredentialOwner.PLATFORM,
    binary_settlement_prefixes=frozenset(),
    supports_short=False,
)
