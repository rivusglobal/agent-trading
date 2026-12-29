"""OKX's venue descriptor (``rivus.core.contracts.venue.descriptor``)."""

from __future__ import annotations

from typing import Final

from rivus.adapters.okx.constant import OKX_RETRY_POLICY
from rivus.adapters.okx.volume_units import (
    OKX_CONTRACT_SIZE_BY_SYMBOL,
    OKX_NATIVE_INSTRUMENT_TYPES,
)
from rivus.core.contracts.instrument_convention import InstrumentConvention, VenueFamily
from rivus.core.contracts.types import CeilingEnforcement
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import VenueDescriptor
from rivus.core.contracts.venue.live_execution_venue import EXCHANGE_ADAPTER
from rivus.core.contracts.venue.types import CRYPTO_ASSET_CLASSES, CredentialOwner, VenueRoute
from rivus.core.market_data.fetch.request_bucket import (
    BarListing,
    RequestBucket,
    RequestBucketPolicy,
)
from rivus.core.market_data.series.types import SeriesFamily

OKX_VENUE_ID: Final[VenueId] = VenueId("okx")

OKX_BUCKET: Final[RequestBucket] = RequestBucket("okx")
OKX_FUNDING_BUCKET: Final[RequestBucket] = RequestBucket("okx_funding")
# 10/s: the governor charges ONCE per whole per-instrument live-backfill fetch, so it does not
# pace the individual paged HTTP calls; that per-request cadence is owned by the OKX client's own
# RateLimiter (10/s, the authoritative source for OKX request pacing). OKX's deep-history
# endpoint (``/api/v5/market/history-candles``) allows 20 req / 2 s = 10/s, STRICTER than
# ``/market/candles`` (40 req / 2 s = 20/s).
OKX_REQUEST_BUCKET: Final[RequestBucketPolicy] = RequestBucketPolicy(
    bucket=OKX_BUCKET,
    requests_per_second=10.0,
    retry_policy=OKX_RETRY_POLICY,
    bar_listing=BarListing.CATALOG_ROW_WHEN_CANONICAL,
    resolution_lookups=False,
)
# Funding history is a different OKX endpoint family with its own pacing (mirrors
# ``funding_rate_fetcher``'s default rate_limit).
OKX_FUNDING_REQUEST_BUCKET: Final[RequestBucketPolicy] = RequestBucketPolicy(
    bucket=OKX_FUNDING_BUCKET,
    requests_per_second=10.0,
    retry_policy=OKX_RETRY_POLICY,
    bar_listing=None,
    resolution_lookups=False,
)

OKX_INSTRUMENT_PREFIXES: Final[frozenset[str]] = frozenset(
    {"okx_spot", "okx_perp", "okx_swap", "okx_futures"}
)

OKX_DESCRIPTOR: Final[VenueDescriptor] = VenueDescriptor(
    venue_id=OKX_VENUE_ID,
    instrument_prefixes=OKX_INSTRUMENT_PREFIXES,
    credential_exchanges=frozenset(),
    market_data_exchange=True,
    tick_folded_feed=True,
    live_route=VenueRoute(
        OKX_VENUE_ID,
        EXCHANGE_ADAPTER,
        CRYPTO_ASSET_CLASSES,
        CeilingEnforcement.IN_PROCESS,
    ),
    bar_fetch_prefixes=OKX_INSTRUMENT_PREFIXES,
    spot_instrument_prefixes=frozenset({"okx_spot"}),
    continuous_calendar_prefixes=OKX_INSTRUMENT_PREFIXES,
    funded_perp_prefixes=frozenset({"okx_perp", "okx_swap"}),
    funding_unloaded_prefixes=frozenset(),
    series_family=SeriesFamily.CRYPTO,
    series_prefixes=OKX_INSTRUMENT_PREFIXES,
    crypto_venue_slugs=frozenset({"okx"}) | OKX_INSTRUMENT_PREFIXES,
    concatenated_feedcode_slugs=frozenset(),
    feedcode_quote_suffixes=(),
    default_instrument_slug="okx_spot",
    instrument_conventions=tuple(
        InstrumentConvention.plain(head, VenueFamily("okx"))
        for head in sorted(OKX_INSTRUMENT_PREFIXES)
    ),
    instrument_family=None,
    us_equity_paper_exchange=False,
    config_launch_refusal=None,
    closure_kind_feeds=(),
    native_instrument_types=OKX_NATIVE_INSTRUMENT_TYPES,
    contract_unit_prefixes=frozenset({"okx_perp", "okx_futures"}),
    contract_size_symbols=frozenset(OKX_CONTRACT_SIZE_BY_SYMBOL),
    prediction_market=None,
    execution_resolver=None,
    confirm_spec=None,
    request_buckets=(OKX_REQUEST_BUCKET, OKX_FUNDING_REQUEST_BUCKET),
    funding_source="okx",
    parent_held_capabilities=frozenset(),
    bar_fetch_via_market_data_client=False,
    credential_owner=CredentialOwner.PLATFORM,
    binary_settlement_prefixes=frozenset(),
    supports_short=True,
)
