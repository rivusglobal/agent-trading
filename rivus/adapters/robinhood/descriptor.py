"""Venue descriptors of the equity brokers in this package
(``rivus.core.contracts.venue.descriptor``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from rivus.adapters.alpaca.us_equity_sources import US_EQUITY_BAR_SOURCES
from rivus.core.contracts.confirm_types import ConfirmVenueSpec
from rivus.core.contracts.instrument_convention import InstrumentConvention, VenueFamily
from rivus.core.contracts.types import CeilingEnforcement, ProposalTimeInForce
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import VenueDescriptor
from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue
from rivus.core.contracts.venue.types import CredentialOwner, VenueAssetClass, VenueRoute
from rivus.core.market_data.bars.sources.us_equity_bar_source import GENERIC_US_EQUITY_PREFIX
from rivus.core.market_data.constant import ASHARE_INSTRUMENT_PREFIXES

_EQUITY_HEADS: Final[frozenset[str]] = (
    frozenset(declaration.source for declaration in US_EQUITY_BAR_SOURCES)
    | ASHARE_INSTRUMENT_PREFIXES
    | {GENERIC_US_EQUITY_PREFIX}
)
ROBINHOOD_VENUE_ID: Final[VenueId] = VenueId("robinhood")

# ``RivusConfig.exchange`` value naming Robinhood as the ORDER broker.
# Deliberately NOT an instrument-prefix match: the ``alpaca_equity:`` /
# ``polygon_equity:`` / ``tiingo_iex:`` prefixes name a bar SOURCE (see
# ``rivus/core/market_data/bars/sources/us_equity_bar_source.py``), not a broker, and routing
# on them would send every existing equity strategy to a live broker.
ROBINHOOD_EQUITY_EXCHANGE: Final[str] = "robinhood"

# RobinhoodExchangeAdapter behind the shared LiveAdapter stack, over the Robinhood Agent MCP
# server. US equities only; options/crypto/short-selling are refused by the adapter.
ROBINHOOD_EQUITY: Final[LiveExecutionVenue] = LiveExecutionVenue("robinhood_equity")

# Declared GTC and unproven: the parent-side confirm submitter sends only when Robinhood's own
# order preview states this time in force for the exact order. The Agent MCP
# ``place_equity_order`` tool takes no time-in-force, so the venue's own default applies.
ROBINHOOD_CONFIRM_SPEC: Final[ConfirmVenueSpec] = ConfirmVenueSpec(
    execution_venue=ROBINHOOD_EQUITY,
    venue_id=VenueId("robinhood"),
    credential_integration="robinhood_mcp",
    limit_time_in_force=ProposalTimeInForce.GTC,
    whole_share_only=True,
)
ROBINHOOD_LIMIT_TIME_IN_FORCE: Final[ProposalTimeInForce] = (
    ROBINHOOD_CONFIRM_SPEC.limit_time_in_force
)


def resolve_robinhood_execution_path(
    *, exchange: str, instruments: Sequence[str], declares_prediction_universe: bool
) -> LiveExecutionVenue | None:
    """Robinhood claims a config only by its ``exchange`` label; it is asked first, and keyed on
    a value no other config carries."""
    return ROBINHOOD_EQUITY if exchange == ROBINHOOD_EQUITY_EXCHANGE else None


# Robinhood routes no instrument prefix: a live engine reaches it only by declaring it.
ROBINHOOD_DESCRIPTOR: Final[VenueDescriptor] = VenueDescriptor(
    venue_id=ROBINHOOD_VENUE_ID,
    instrument_prefixes=frozenset(),
    credential_exchanges=frozenset(),
    market_data_exchange=False,
    tick_folded_feed=False,
    live_route=VenueRoute(
        ROBINHOOD_EQUITY_EXCHANGE,
        ROBINHOOD_EQUITY,
        frozenset({VenueAssetClass.EQUITY}),
        CeilingEnforcement.USER_CONFIRMED,
    ),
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
    instrument_conventions=tuple(
        InstrumentConvention.plain(head, VenueFamily("equity")) for head in sorted(_EQUITY_HEADS)
    ),
    instrument_family=None,
    us_equity_paper_exchange=True,
    config_launch_refusal=None,
    closure_kind_feeds=(),
    native_instrument_types=(),
    contract_unit_prefixes=frozenset(),
    contract_size_symbols=frozenset(),
    prediction_market=None,
    execution_resolver=resolve_robinhood_execution_path,
    confirm_spec=ROBINHOOD_CONFIRM_SPEC,
    request_buckets=(),
    funding_source=None,
    parent_held_capabilities=frozenset(),
    bar_fetch_via_market_data_client=False,
    credential_owner=CredentialOwner.USER,
    binary_settlement_prefixes=frozenset(),
    supports_short=False,
)
