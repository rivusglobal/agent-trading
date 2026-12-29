"""Alpaca's two venue descriptors, paper and live (``rivus.core.contracts.venue.descriptor``).

Neither routes an instrument prefix or declares equity conventions (Robinhood's descriptor owns
those): an engine reaches Alpaca only by declaring the venue as its ``exchange``. Both build on
their own execution path, ``ALPACA_EQUITY`` (``rivus.adapters.alpaca.live_wiring``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from rivus.adapters.alpaca.types import AlpacaEnv
from rivus.core.contracts.types import CeilingEnforcement
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import VenueDescriptor
from rivus.core.contracts.venue.live_execution_venue import (
    ExecutionPathResolver,
    LiveExecutionVenue,
)
from rivus.core.contracts.venue.types import CredentialOwner, VenueAssetClass, VenueRoute

ALPACA_PAPER_VENUE_ID: Final[VenueId] = VenueId("alpaca_paper")
ALPACA_LIVE_VENUE_ID: Final[VenueId] = VenueId("alpaca")
ALPACA_EQUITY: Final[LiveExecutionVenue] = LiveExecutionVenue("alpaca_equity")


def alpaca_venue_id(env: AlpacaEnv) -> VenueId:
    if env == AlpacaEnv.PAPER:
        return ALPACA_PAPER_VENUE_ID
    return ALPACA_LIVE_VENUE_ID


def _claims(venue_id: VenueId) -> ExecutionPathResolver:
    """Claims a config only by its ``exchange`` label, the Robinhood pattern."""

    def resolve(
        *, exchange: str, instruments: Sequence[str], declares_prediction_universe: bool
    ) -> LiveExecutionVenue | None:
        return ALPACA_EQUITY if exchange == venue_id else None

    return resolve


def _descriptor(venue_id: VenueId) -> VenueDescriptor:
    return VenueDescriptor(
        venue_id=venue_id,
        instrument_prefixes=frozenset(),
        credential_exchanges=frozenset(),
        market_data_exchange=False,
        tick_folded_feed=False,
        live_route=VenueRoute(
            venue_id,
            ALPACA_EQUITY,
            frozenset({VenueAssetClass.EQUITY}),
            CeilingEnforcement.IN_PROCESS,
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
        instrument_conventions=(),
        instrument_family=None,
        us_equity_paper_exchange=False,
        config_launch_refusal=None,
        closure_kind_feeds=(),
        native_instrument_types=(),
        contract_unit_prefixes=frozenset(),
        contract_size_symbols=frozenset(),
        prediction_market=None,
        execution_resolver=_claims(venue_id),
        confirm_spec=None,
        request_buckets=(),
        funding_source=None,
        parent_held_capabilities=frozenset(),
        bar_fetch_via_market_data_client=False,
        credential_owner=CredentialOwner.USER,
        binary_settlement_prefixes=frozenset(),
        supports_short=False,
    )


ALPACA_PAPER_DESCRIPTOR: Final[VenueDescriptor] = _descriptor(ALPACA_PAPER_VENUE_ID)
ALPACA_LIVE_DESCRIPTOR: Final[VenueDescriptor] = _descriptor(ALPACA_LIVE_VENUE_ID)
