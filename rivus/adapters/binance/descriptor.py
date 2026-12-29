"""Binance's venue descriptor (``rivus.core.contracts.venue.descriptor``)."""

from __future__ import annotations

from typing import Final

from rivus.core.contracts.types import CeilingEnforcement
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import VenueDescriptor
from rivus.core.contracts.venue.live_execution_venue import EXCHANGE_ADAPTER
from rivus.core.contracts.venue.types import CRYPTO_ASSET_CLASSES, CredentialOwner, VenueRoute
from rivus.core.market_data.fetch.request_bucket import (
    DEFAULT_RETRY_POLICY,
    BarListing,
    RequestBucket,
    RequestBucketPolicy,
)
from rivus.core.market_data.series.types import SeriesFamily

BINANCE_VENUE_ID: Final[VenueId] = VenueId("binance")

BINANCE_BUCKET: Final[RequestBucket] = RequestBucket("binance")
# 20/s mirrors the public REST limit used by the existing client.
BINANCE_REQUEST_BUCKET: Final[RequestBucketPolicy] = RequestBucketPolicy(
    bucket=BINANCE_BUCKET,
    requests_per_second=20.0,
    retry_policy=DEFAULT_RETRY_POLICY,
    bar_listing=BarListing.NO_LISTING_LIFECYCLE,
    resolution_lookups=False,
)

BINANCE_SPOT_PREFIX: Final[str] = "binance_spot"
BINANCE_USD_M_FUTURES_PREFIXES: Final[frozenset[str]] = frozenset({"binance_um", "binance_perp"})
BINANCE_INSTRUMENT_PREFIXES: Final[frozenset[str]] = (
    frozenset({BINANCE_SPOT_PREFIX}) | BINANCE_USD_M_FUTURES_PREFIXES
)

BINANCE_DESCRIPTOR: Final[VenueDescriptor] = VenueDescriptor(
    venue_id=BINANCE_VENUE_ID,
    instrument_prefixes=BINANCE_INSTRUMENT_PREFIXES,
    credential_exchanges=frozenset(),
    market_data_exchange=True,
    tick_folded_feed=True,
    live_route=VenueRoute(
        BINANCE_VENUE_ID,
        EXCHANGE_ADAPTER,
        CRYPTO_ASSET_CLASSES,
        CeilingEnforcement.IN_PROCESS,
    ),
    bar_fetch_prefixes=BINANCE_INSTRUMENT_PREFIXES,
    spot_instrument_prefixes=frozenset({BINANCE_SPOT_PREFIX}),
    continuous_calendar_prefixes=BINANCE_INSTRUMENT_PREFIXES,
    funded_perp_prefixes=frozenset(),
    funding_unloaded_prefixes=BINANCE_USD_M_FUTURES_PREFIXES,
    series_family=SeriesFamily.CRYPTO,
    series_prefixes=BINANCE_INSTRUMENT_PREFIXES,
    crypto_venue_slugs=frozenset({"binance"}) | BINANCE_INSTRUMENT_PREFIXES,
    concatenated_feedcode_slugs=frozenset({"binance"}) | BINANCE_INSTRUMENT_PREFIXES,
    feedcode_quote_suffixes=("FDUSD", "USDT", "USDC", "USD", "BTC", "ETH", "BNB"),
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
    request_buckets=(BINANCE_REQUEST_BUCKET,),
    funding_source=None,
    parent_held_capabilities=frozenset(),
    bar_fetch_via_market_data_client=True,
    credential_owner=CredentialOwner.PLATFORM,
    binary_settlement_prefixes=frozenset(),
    supports_short=True,
)
