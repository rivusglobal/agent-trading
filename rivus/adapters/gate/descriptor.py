"""Gate.io's venue descriptor (``rivus.core.contracts.venue.descriptor``)."""

from __future__ import annotations

from typing import Final

from rivus.adapters.gate.constant import (
    GATE_PERP_PREFIX,
    GATE_RETRY_POLICY,
    GATE_VENUE_ID,
)
from rivus.core.contracts.instrument_convention import InstrumentConvention, VenueFamily
from rivus.core.contracts.venue.descriptor import VenueDescriptor
from rivus.core.market_data.fetch.request_bucket import (
    BarListing,
    RequestBucket,
    RequestBucketPolicy,
)
from rivus.core.market_data.series.types import SeriesFamily

GATE_BUCKET: Final[RequestBucket] = RequestBucket("gate")
GATE_FUNDING_BUCKET: Final[RequestBucket] = RequestBucket("gate_funding")

# Gate public futures REST allows up to 200 req / 10s per IP; 10 req/s stays safely inside it.
GATE_REQUEST_BUCKET: Final[RequestBucketPolicy] = RequestBucketPolicy(
    bucket=GATE_BUCKET,
    requests_per_second=10.0,
    retry_policy=GATE_RETRY_POLICY,
    bar_listing=BarListing.CATALOG_ROW_WHEN_CANONICAL,
    resolution_lookups=False,
)
GATE_FUNDING_REQUEST_BUCKET: Final[RequestBucketPolicy] = RequestBucketPolicy(
    bucket=GATE_FUNDING_BUCKET,
    requests_per_second=10.0,
    retry_policy=GATE_RETRY_POLICY,
    bar_listing=None,
    resolution_lookups=False,
)

GATE_INSTRUMENT_PREFIXES: Final[frozenset[str]] = frozenset({GATE_PERP_PREFIX})

GATE_DESCRIPTOR: Final[VenueDescriptor] = VenueDescriptor(
    venue_id=GATE_VENUE_ID,
    instrument_prefixes=GATE_INSTRUMENT_PREFIXES,
    credential_exchanges=frozenset(),
    market_data_exchange=False,
    tick_folded_feed=False,
    live_route=None,
    bar_fetch_prefixes=GATE_INSTRUMENT_PREFIXES,
    spot_instrument_prefixes=frozenset(),
    continuous_calendar_prefixes=GATE_INSTRUMENT_PREFIXES,
    funded_perp_prefixes=GATE_INSTRUMENT_PREFIXES,
    funding_unloaded_prefixes=frozenset(),
    series_family=SeriesFamily.CRYPTO,
    series_prefixes=GATE_INSTRUMENT_PREFIXES,
    crypto_venue_slugs=frozenset({str(GATE_VENUE_ID)}) | GATE_INSTRUMENT_PREFIXES,
    concatenated_feedcode_slugs=frozenset(),
    feedcode_quote_suffixes=(),
    default_instrument_slug=None,
    instrument_conventions=(InstrumentConvention.plain(GATE_PERP_PREFIX, VenueFamily("gate")),),
    instrument_family=None,
    us_equity_paper_exchange=False,
    config_launch_refusal=None,
    closure_kind_feeds=(),
    native_instrument_types=((GATE_PERP_PREFIX, "SWAP"),),
    contract_unit_prefixes=frozenset(),
    contract_size_symbols=frozenset(),
    prediction_market=None,
    execution_resolver=None,
    confirm_spec=None,
    request_buckets=(GATE_REQUEST_BUCKET, GATE_FUNDING_REQUEST_BUCKET),
    funding_source="gate",
    parent_held_capabilities=frozenset(),
    bar_fetch_via_market_data_client=False,
    credential_owner=None,
    binary_settlement_prefixes=frozenset(),
    supports_short=True,
)
