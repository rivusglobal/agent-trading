"""What one NBA slate materialization stages resolutions into and asks the venue through."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from rivus.core.market_data.fetch.governor import JobRequestGovernor
from rivus.core.prediction_markets.data.venue_resolution_store import VenueResolutionStore
from rivus.core.prediction_markets.discovery.game_spec_store import GameSpecStore
from rivus.core.prediction_markets.game_market.json_get import JsonGet, JsonGetPairs

if TYPE_CHECKING:
    from rivus.adapters.polymarket.market_data.client import PolymarketDataClient


@dataclass(frozen=True)
class NbaSlateVenue:
    scratch_store: VenueResolutionStore
    durable_store: VenueResolutionStore | None
    governor: JobRequestGovernor
    client: "PolymarketDataClient | None"
    spec_store: GameSpecStore | None = None
    get_json: JsonGet | None = None
    get_json_pairs: JsonGetPairs | None = None
