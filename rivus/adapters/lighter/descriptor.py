"""Lighter's venue descriptor (``rivus.core.contracts.venue.descriptor``)."""

from __future__ import annotations

from typing import Final

from rivus.adapters.lighter.constant import (
    LIGHTER_PERP_PREFIX,
    LIGHTER_RETRY_POLICY,
    LIGHTER_VENUE_ID,
)
from rivus.core.contracts.instrument_convention import InstrumentConvention, VenueFamily
from rivus.core.contracts.venue.descriptor import VenueDescriptor
from rivus.core.market_data.fetch.request_bucket import (
    BarListing,
    RequestBucket,
    RequestBucketPolicy,
)
from rivus.core.market_data.series.types import SeriesFamily

LIGHTER_BUCKET: Final[RequestBucket] = RequestBucket("lighter")
LIGHTER_FUNDING_BUCKET: Final[RequestBucket] = RequestBucket("lighter_funding")

# Conservative pacing for Lighter's public mainnet REST API.
LIGHTER_REQUEST_BUCKET: Final[RequestBucketPolicy] = RequestBucketPolicy(
    bucket=LIGHTER_BUCKET,
    requests_per_second=5.0,
    retry_policy=LIGHTER_RETRY_POLICY,
    bar_listing=BarListing.CATALOG_ROW_WHEN_CANONICAL,
    resolution_lookups=False,
)
LIGHTER_FUNDING_REQUEST_BUCKET: Final[RequestBucketPolicy] = RequestBucketPolicy(
    bucket=LIGHTER_FUNDING_BUCKET,
    requests_per_second=5.0,
    retry_policy=LIGHTER_RETRY_POLICY,
    bar_listing=None,
    resolution_lookups=False,
)

LIGHTER_INSTRUMENT_PREFIXES: Final[frozenset[str]] = frozenset({LIGHTER_PERP_PREFIX})

LIGHTER_DESCRIPTOR: Final[VenueDescriptor] = VenueDescriptor(
    venue_id=LIGHTER_VENUE_ID,
    instrument_prefixes=LIGHTER_INSTRUMENT_PREFIXES,
    credential_exchanges=frozenset(),
    market_data_exchange=False,
    tick_folded_feed=False,
    live_route=None,
    bar_fetch_prefixes=LIGHTER_INSTRUMENT_PREFIXES,
    spot_instrument_prefixes=frozenset(),
    continuous_calendar_prefixes=LIGHTER_INSTRUMENT_PREFIXES,
    funded_perp_prefixes=LIGHTER_INSTRUMENT_PREFIXES,
    funding_unloaded_prefixes=frozenset(),
    series_family=SeriesFamily.CRYPTO,
    series_prefixes=LIGHTER_INSTRUMENT_PREFIXES,
    crypto_venue_slugs=frozenset({str(LIGHTER_VENUE_ID)}) | LIGHTER_INSTRUMENT_PREFIXES,
    concatenated_feedcode_slugs=frozenset(),
    feedcode_quote_suffixes=(),
    default_instrument_slug=None,
    instrument_conventions=(
        InstrumentConvention.plain(LIGHTER_PERP_PREFIX, VenueFamily("lighter")),
    ),
    instrument_family=None,
    us_equity_paper_exchange=False,
    config_launch_refusal=None,
    closure_kind_feeds=(),
    native_instrument_types=((LIGHTER_PERP_PREFIX, "SWAP"),),
    contract_unit_prefixes=frozenset(),
    contract_size_symbols=frozenset(),
    prediction_market=None,
    execution_resolver=None,
    confirm_spec=None,
    request_buckets=(LIGHTER_REQUEST_BUCKET, LIGHTER_FUNDING_REQUEST_BUCKET),
    funding_source="lighter",
    parent_held_capabilities=frozenset(),
    bar_fetch_via_market_data_client=False,
    credential_owner=None,
    binary_settlement_prefixes=frozenset(),
    supports_short=True,
)
