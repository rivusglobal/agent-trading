"""Polymarket's venue descriptor (``rivus.core.contracts.venue.descriptor``)."""

from __future__ import annotations

from typing import Final

from rivus.adapters.polymarket.execution import (
    POLYMARKET_DIRECT,
    resolve_polymarket_execution_path,
)
from rivus.core.contracts.instrument_convention import (
    InstrumentConvention,
    InstrumentHeadFamily,
    VenueFamily,
)
from rivus.core.contracts.types import CeilingEnforcement
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import PredictionMarketTraits, VenueDescriptor
from rivus.core.contracts.venue.types import CredentialOwner, VenueAssetClass, VenueRoute
from rivus.core.market_data.fetch.request_bucket import (
    DEFAULT_RETRY_POLICY,
    RequestBucket,
    RequestBucketPolicy,
)
from rivus.core.market_data.series.types import SeriesFamily
from rivus.core.prediction_markets.types import MarketOrderTtlRule, TradabilitySource
from rivus.core.trading.engine.constant import THIN_FLAT_BAR_MIN_VOLUME
from rivus.core.trading.types import CapabilityName

POLYMARKET_VENUE_ID: Final[VenueId] = VenueId("polymarket")
# The parent holds the funder lease for a live engine child that trades this venue.
POLYMARKET_FUNDER_LEASE_CAPABILITY: Final[CapabilityName] = CapabilityName(
    "polymarket_funder_lease"
)
POLYMARKET_BUCKET: Final[RequestBucket] = RequestBucket("polymarket")
# 10/s conservatively paces each Data API trade-page attempt; retries and subsequent offset
# pages are charged and paced independently.
POLYMARKET_REQUEST_BUCKET: Final[RequestBucketPolicy] = RequestBucketPolicy(
    bucket=POLYMARKET_BUCKET,
    requests_per_second=10.0,
    retry_policy=DEFAULT_RETRY_POLICY,
    bar_listing=None,
    resolution_lookups=True,
)

_SPORTS_LIVE_REFUSAL = (
    "Polymarket sports instruments {instrument_ids} are backtest-only: the "
    "ESPN paper/live state client and per-game bar stream are not built, "
    "and the realtime runner would silently give them no client or bars."
)
_FILL_TIMEOUT = MarketOrderTtlRule.LIVE_FILL_TIMEOUT
_SPORTS_FAMILY = VenueFamily("polymarket_sports")
_POLYMARKET_CONVENTIONS = (
    InstrumentConvention(
        head="polymarket",
        family=VenueFamily("polymarket"),
        market_ttl_rule=_FILL_TIMEOUT,
        tradability_source=TradabilitySource.CONTRACT_EXPIRY,
        sparse_tape=True,
        precise_window=True,
        densifies=True,
        trade_bar=True,
        per_game_bars=False,
        game_state=False,
        refused_everywhere=None,
        refused_live=None,
        event_slug_prefix="event:",
    ),
    InstrumentConvention(
        head="polymarket_nba",
        family=VenueFamily("polymarket_nba"),
        market_ttl_rule=_FILL_TIMEOUT,
        tradability_source=TradabilitySource.GAME_RESOLUTION,
        sparse_tape=True,
        precise_window=False,
        densifies=False,
        trade_bar=False,
        per_game_bars=True,
        game_state=False,
        refused_everywhere=None,
        refused_live=None,
        event_slug_prefix=None,
    ),
    InstrumentConvention(
        head="polymarket_sports",
        family=_SPORTS_FAMILY,
        market_ttl_rule=_FILL_TIMEOUT,
        tradability_source=TradabilitySource.GAME_RESOLUTION,
        sparse_tape=True,
        precise_window=True,
        densifies=False,
        trade_bar=False,
        per_game_bars=False,
        game_state=True,
        refused_everywhere=None,
        refused_live=_SPORTS_LIVE_REFUSAL,
        event_slug_prefix=None,
    ),
)
# Any other ``polymarket_<x>:`` head (tennis, mlb, ...) is a sport bar source of the same family.
_POLYMARKET_FAMILY = InstrumentHeadFamily(
    head="polymarket",
    excluded_heads=frozenset({"polymarket_us"}),
    other_members=InstrumentConvention(
        head="polymarket_*",
        family=_SPORTS_FAMILY,
        market_ttl_rule=_FILL_TIMEOUT,
        tradability_source=TradabilitySource.GAME_RESOLUTION,
        sparse_tape=False,
        precise_window=False,
        densifies=False,
        trade_bar=False,
        per_game_bars=False,
        game_state=False,
        refused_everywhere=None,
        refused_live=None,
        event_slug_prefix=None,
    ),
)

# ``credential_exchanges`` is deliberately wider than the prefix live adapter selection matches
# on (``POLYMARKET_PREFIX``); see ``_requires_polymarket_live_credentials``.
POLYMARKET_DESCRIPTOR: Final[VenueDescriptor] = VenueDescriptor(
    venue_id=POLYMARKET_VENUE_ID,
    instrument_prefixes=frozenset(
        {
            "polymarket",
            "polymarket_nba",
            "polymarket_mlb",
            "polymarket_tennis",
            "polymarket_sports",
        }
    ),
    credential_exchanges=frozenset({"polymarket"}),
    market_data_exchange=False,
    tick_folded_feed=False,
    live_route=VenueRoute(
        POLYMARKET_VENUE_ID,
        POLYMARKET_DIRECT,
        frozenset({VenueAssetClass.PREDICTION}),
        CeilingEnforcement.IN_PROCESS,
    ),
    bar_fetch_prefixes=frozenset(),
    spot_instrument_prefixes=frozenset(),
    # Always-open: the international, NBA and sports prefixes (not mlb, tennis or us).
    continuous_calendar_prefixes=frozenset({"polymarket", "polymarket_nba", "polymarket_sports"}),
    funded_perp_prefixes=frozenset(),
    funding_unloaded_prefixes=frozenset(),
    series_family=SeriesFamily.PREDICTION_MARKET,
    series_prefixes=frozenset({"polymarket", "polymarket_nba", "polymarket_sports"}),
    crypto_venue_slugs=frozenset(),
    concatenated_feedcode_slugs=frozenset(),
    feedcode_quote_suffixes=(),
    default_instrument_slug=None,
    instrument_conventions=_POLYMARKET_CONVENTIONS,
    instrument_family=_POLYMARKET_FAMILY,
    us_equity_paper_exchange=False,
    config_launch_refusal=None,
    closure_kind_feeds=(),
    native_instrument_types=(),
    contract_unit_prefixes=frozenset(),
    contract_size_symbols=frozenset(),
    prediction_market=PredictionMarketTraits(
        intent_venue=True,
        resolutions_ingested=True,
        settles_generic_events_at_payout=True,
        probability_priced=True,
        thin_flat_bar_min_volume=THIN_FLAT_BAR_MIN_VOLUME,
        wallet_positions_venue=True,
    ),
    execution_resolver=resolve_polymarket_execution_path,
    confirm_spec=None,
    request_buckets=(POLYMARKET_REQUEST_BUCKET,),
    funding_source=None,
    parent_held_capabilities=frozenset({POLYMARKET_FUNDER_LEASE_CAPABILITY}),
    bar_fetch_via_market_data_client=False,
    credential_owner=CredentialOwner.PLATFORM,
    binary_settlement_prefixes=frozenset(
        {
            "polymarket",
            "polymarket_nba",
            "polymarket_mlb",
            "polymarket_tennis",
            "polymarket_sports",
        }
    ),
    supports_short=True,
)
