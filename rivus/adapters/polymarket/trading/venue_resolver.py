"""The Polymarket venue resolvers: rotating-window direction contracts and NBA moneyline tokens."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Callable, Mapping, Sequence

from rivus.adapters.polymarket.descriptor import POLYMARKET_VENUE_ID
from rivus.core.contracts.trade_intent import VenueExecutionSpec
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.trading.execution.venue_resolver import StaticVenueResolver


class RotatingPolymarketVenueResolver:
    """Resolve the CURRENT window's ``VenueExecutionSpec`` for a rotating Polymarket instrument,
    from already-published in-memory state only (never a network call).

    The instrument id encodes its window, so it is the lookup key into what the session last
    published via ``TradingEngine.replace_contract_specs``. ``contract_specs_snapshot`` is a
    zero-arg callable because the engine does not exist yet at construction.

    LIMITATION: ``signed_quantity`` is the order's delta, so token selection by sign is right only
    for flat-to-full opens and full flips; a partial reduction would pick the wrong token. Do not
    wire a partial-reducing strategy through this until routing is position-aware.
    """

    def __init__(
        self,
        contract_specs_snapshot: Callable[[], Mapping[str, PredictionContractSpec]],
    ) -> None:
        self._contract_specs_snapshot = contract_specs_snapshot

    def resolve(self, instrument_id: str, signed_quantity: Decimal) -> VenueExecutionSpec:
        if signed_quantity == Decimal("0"):
            raise ValueError(
                f"RotatingPolymarketVenueResolver.resolve({instrument_id!r}): "
                "signed_quantity must not be zero — cannot pick Up vs Down token"
            )
        specs = self._contract_specs_snapshot()
        spec = specs.get(instrument_id)
        if spec is None:
            raise KeyError(
                f"RotatingPolymarketVenueResolver: no currently-active window "
                f"published for instrument_id={instrument_id!r} "
                f"(published instrument_ids: {sorted(specs.keys())!r})"
            )
        if spec.tick_size is None or spec.neg_risk is None:
            raise ValueError(
                f"RotatingPolymarketVenueResolver: spec for {instrument_id!r} is "
                f"missing tick_size/neg_risk (condition_id={spec.condition_id!r}) — "
                "discovery must capture these before publishing the spec"
            )
        # Confirmed mapping (one instrument per outcome token): BUY = Up token
        # (yes_token_id); SELL = Down token (no_token_id) — Polymarket CLOB
        # has no native short, so a negative target on the Up-probability
        # series means holding the opposite token, never shorting Up.
        token_id = spec.yes_token_id if signed_quantity > 0 else spec.no_token_id
        return VenueExecutionSpec(
            venue=POLYMARKET_VENUE_ID,
            condition_id=spec.condition_id,
            token_id=token_id,
            tick_size=spec.tick_size,
            neg_risk=spec.neg_risk,
        )


@dataclass(frozen=True)
class ResolvedNbaMarket:
    """One NBA moneyline market's already-resolved Polymarket token knowledge."""

    game_id: str
    condition_id: str
    home_tricode: str
    away_tricode: str
    home_token_id: str
    away_token_id: str
    tick_size: Decimal
    neg_risk: bool


def build_polymarket_nba_venue_resolver(
    markets: Sequence[ResolvedNbaMarket],
) -> StaticVenueResolver:
    """Build a :class:`StaticVenueResolver` for NBA moneyline outcome tokens.

    A separate id namespace from the combined ``polymarket_nba:{game_id}`` instrument of the
    simulated engine path.
    Each team's YES token is its own instrument, ``polymarket_nba:{game_id}:{tricode}``.
    """
    specs: dict[str, VenueExecutionSpec] = {}
    for market in markets:
        execution = VenueExecutionSpec(
            venue=POLYMARKET_VENUE_ID,
            condition_id=market.condition_id,
            token_id=market.home_token_id,
            tick_size=market.tick_size,
            neg_risk=market.neg_risk,
        )
        specs[f"polymarket_nba:{market.game_id}:{market.home_tricode}"] = execution
        specs[f"polymarket_nba:{market.game_id}:{market.away_tricode}"] = VenueExecutionSpec(
            venue=POLYMARKET_VENUE_ID,
            condition_id=market.condition_id,
            token_id=market.away_token_id,
            tick_size=market.tick_size,
            neg_risk=market.neg_risk,
        )
    return StaticVenueResolver(specs)
