"""ESPN's venue descriptor (``rivus.core.contracts.venue.descriptor``): a data-only venue, no
instruments."""

from __future__ import annotations

from typing import Final

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NBA_PBP_FEATURES,
    CLIENT_ESPN_NBA_PLUS_MINUS,
    CLIENT_ESPN_NFL_PBP_FEATURES,
    CLIENT_ESPN_TENNIS_GAMESTATE,
    ESPN_NBA_ON_COURT_PLUS_MINUS_FIELD_NAMES,
    ESPN_NBA_PBP_FEATURES_FIELD_NAMES,
    ESPN_NFL_PBP_FEATURES_FIELD_NAMES,
    ESPN_TENNIS_GAMESTATE_FIELD_NAMES,
)
from rivus.core.contracts.constant import FeedId
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import SourceFeedSpec, VenueDescriptor
from rivus.core.market_data.closure.types import ClosureObjectKind

ESPN_VENUE_ID: Final[VenueId] = VenueId("espn")
# ESPN NBA play-by-play: a play is stamped when it happened and seen by a live consumer some tens
# of seconds later. The stored value is the key of a run config's ``feed_delay_seconds``.
ESPN_NBA_PBP_FEED: Final[FeedId] = FeedId("espn_nba_pbp")
# ESPN sports play-by-play (NFL and other ESPN-joined leagues under ``polymarket_sports:``):
# same publication-lag model as ``ESPN_NBA_PBP_FEED`` for ``SPORTS_GAME_GAMESTATE`` objects.
ESPN_SPORTS_PBP_FEED: Final[FeedId] = FeedId("espn_sports_pbp")
# ESPN NBA in-game PBP features (Package A FieldStore source): stamped at strict causal play
# wallclock with zero publication lag baked in; backtests delay staged rows via this feed.
ESPN_NBA_PBP_FEATURES_FEED: Final[FeedId] = FeedId(CLIENT_ESPN_NBA_PBP_FEATURES)
# ESPN NBA on-court plus-minus: stamped at play wallclock like the PBP features.
ESPN_NBA_PLUS_MINUS_FEED: Final[FeedId] = FeedId(CLIENT_ESPN_NBA_PLUS_MINUS)
# ESPN NFL in-game PBP features (Package A FieldStore source): stamped at strict causal play
# wallclock with zero publication lag baked in; backtests delay staged rows via this feed.
ESPN_NFL_PBP_FEATURES_FEED: Final[FeedId] = FeedId(CLIENT_ESPN_NFL_PBP_FEATURES)
# ESPN tennis live gamestate (FieldStore source): live polls stamp at poll observed_at, while
# historical backfills carry fetch time; registered so backtests may apply sensitivity delays.
ESPN_TENNIS_GAMESTATE_FEED: Final[FeedId] = FeedId(CLIENT_ESPN_TENNIS_GAMESTATE)

ESPN_DESCRIPTOR: Final[VenueDescriptor] = VenueDescriptor(
    venue_id=ESPN_VENUE_ID,
    instrument_prefixes=frozenset(),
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
    config_launch_refusal=None,
    closure_kind_feeds=(
        (ClosureObjectKind.NBA_GAME_GAMESTATE, ESPN_NBA_PBP_FEED),
        (ClosureObjectKind.SPORTS_GAME_GAMESTATE, ESPN_SPORTS_PBP_FEED),
    ),
    source_feeds=(
        SourceFeedSpec(
            client=CLIENT_ESPN_NBA_PBP_FEATURES,
            feed_id=ESPN_NBA_PBP_FEATURES_FEED,
            field_names=frozenset(ESPN_NBA_PBP_FEATURES_FIELD_NAMES),
            unlagged_event_time=True,
        ),
        SourceFeedSpec(
            client=CLIENT_ESPN_NBA_PLUS_MINUS,
            feed_id=ESPN_NBA_PLUS_MINUS_FEED,
            field_names=frozenset(ESPN_NBA_ON_COURT_PLUS_MINUS_FIELD_NAMES),
            unlagged_event_time=True,
        ),
        SourceFeedSpec(
            client=CLIENT_ESPN_NFL_PBP_FEATURES,
            feed_id=ESPN_NFL_PBP_FEATURES_FEED,
            field_names=frozenset(ESPN_NFL_PBP_FEATURES_FIELD_NAMES),
            unlagged_event_time=True,
        ),
        SourceFeedSpec(
            client=CLIENT_ESPN_TENNIS_GAMESTATE,
            feed_id=ESPN_TENNIS_GAMESTATE_FEED,
            field_names=frozenset(ESPN_TENNIS_GAMESTATE_FIELD_NAMES),
            unlagged_event_time=False,
        ),
    ),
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
    credential_owner=None,
    binary_settlement_prefixes=frozenset(),
    supports_short=False,
)
