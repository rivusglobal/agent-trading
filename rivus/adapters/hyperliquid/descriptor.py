"""Hyperliquid's venue descriptor (``rivus.core.contracts.venue.descriptor``)."""

from __future__ import annotations

from typing import Final

from rivus.adapters.hyperliquid.constant import (
    HYPERLIQUID_PERP_PREFIX,
    HYPERLIQUID_RETRY_POLICY,
    HYPERLIQUID_VENUE_ID,
)
from rivus.core.contracts.instrument_convention import InstrumentConvention, VenueFamily
from rivus.core.contracts.venue.descriptor import VenueDescriptor
from rivus.core.market_data.fetch.request_bucket import (
    BarListing,
    RequestBucket,
    RequestBucketPolicy,
)
from rivus.core.market_data.series.types import SeriesFamily

HYPERLIQUID_BUCKET: Final[RequestBucket] = RequestBucket("hyperliquid")
HYPERLIQUID_FUNDING_BUCKET: Final[RequestBucket] = RequestBucket("hyperliquid_funding")

# Public /info REST weight budget is 1200 weight/min (candleSnapshot & fundingHistory are 20 weight
# each -> ~1 req/s sustained; 5 req/s allows short bursts under governor pacing).
HYPERLIQUID_REQUEST_BUCKET: Final[RequestBucketPolicy] = RequestBucketPolicy(
    bucket=HYPERLIQUID_BUCKET,
    requests_per_second=5.0,
    retry_policy=HYPERLIQUID_RETRY_POLICY,
    bar_listing=BarListing.CATALOG_ROW_WHEN_CANONICAL,
    resolution_lookups=False,
)
HYPERLIQUID_FUNDING_REQUEST_BUCKET: Final[RequestBucketPolicy] = RequestBucketPolicy(
    bucket=HYPERLIQUID_FUNDING_BUCKET,
    requests_per_second=5.0,
    retry_policy=HYPERLIQUID_RETRY_POLICY,
    bar_listing=None,
    resolution_lookups=False,
)

HYPERLIQUID_INSTRUMENT_PREFIXES: Final[frozenset[str]] = frozenset({HYPERLIQUID_PERP_PREFIX})

HYPERLIQUID_DESCRIPTOR: Final[VenueDescriptor] = VenueDescriptor(
    venue_id=HYPERLIQUID_VENUE_ID,
    instrument_prefixes=HYPERLIQUID_INSTRUMENT_PREFIXES,
    credential_exchanges=frozenset(),
    market_data_exchange=False,
    tick_folded_feed=False,
    live_route=None,
    bar_fetch_prefixes=HYPERLIQUID_INSTRUMENT_PREFIXES,
    spot_instrument_prefixes=frozenset(),
    continuous_calendar_prefixes=HYPERLIQUID_INSTRUMENT_PREFIXES,
    funded_perp_prefixes=HYPERLIQUID_INSTRUMENT_PREFIXES,
    funding_unloaded_prefixes=frozenset(),
    series_family=SeriesFamily.CRYPTO,
    series_prefixes=HYPERLIQUID_INSTRUMENT_PREFIXES,
    crypto_venue_slugs=frozenset({str(HYPERLIQUID_VENUE_ID)}) | HYPERLIQUID_INSTRUMENT_PREFIXES,
    concatenated_feedcode_slugs=frozenset(),
    feedcode_quote_suffixes=(),
    default_instrument_slug=None,
    instrument_conventions=(
        InstrumentConvention.plain(HYPERLIQUID_PERP_PREFIX, VenueFamily("hyperliquid")),
    ),
    instrument_family=None,
    us_equity_paper_exchange=False,
    config_launch_refusal=None,
    closure_kind_feeds=(),
    native_instrument_types=((HYPERLIQUID_PERP_PREFIX, "SWAP"),),
    contract_unit_prefixes=frozenset(),
    contract_size_symbols=frozenset(),
    prediction_market=None,
    execution_resolver=None,
    confirm_spec=None,
    request_buckets=(HYPERLIQUID_REQUEST_BUCKET, HYPERLIQUID_FUNDING_REQUEST_BUCKET),
    funding_source="hyperliquid",
    parent_held_capabilities=frozenset(),
    bar_fetch_via_market_data_client=False,
    credential_owner=None,
    binary_settlement_prefixes=frozenset(),
    supports_short=True,
)
