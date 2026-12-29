"""Small value types and enums of ``rivus.core.prediction_markets.contracts``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, Final, List, Mapping, Optional, Tuple

from rivus.core.prediction_markets.contracts.errors import ResolutionLegPayoutTypeError
from rivus.core.prediction_markets.contracts.game_event import GameEvent, GameState
from rivus.core.prediction_markets.contracts.prediction_contract import PredictionContract


@dataclass(frozen=True)
class DiscoveredMarket:
    """The venue facts that make a mid-run discovered market tradeable and priceable.

    Expiry and underlying are unknown and never invented (they would feed settlement):
    only routing (tokens, tick, neg-risk) and fee capture (condition id, raw row).
    Unresolved tokens are ``None`` and the market stays deferred.
    """

    instrument_id: str
    yes_token_id: Optional[str]
    no_token_id: Optional[str]
    tick_size: str
    neg_risk: bool
    condition_id: Optional[str]
    gamma_market_row: Optional[Mapping[str, Any]]  # raw Gamma boundary


@dataclass(frozen=True)
class HistoricalGameData:
    """Container for aligned NBA play-by-play and venue trade history."""

    game_state: GameState
    events: List[GameEvent]
    ticker: str
    price_series: Tuple[Tuple[datetime, PredictionContract], ...]


class LifeEndSource(StrEnum):
    """Evidence behind ``PredictionContractSpec.life_end``: ``GAMMA_END_DATE`` (scheduled
    ``expiry``) or ``VENUE_CLOSED_TIME`` (a resolved market's ``closedTime``, when Gamma's
    ``endDate`` is stale, absent or early).
    """

    GAMMA_END_DATE = "gamma_end_date"
    VENUE_CLOSED_TIME = "venue_closed_time"


class PredictionContractSubtype(StrEnum):
    """Prediction contract families with runtime-specific behavior."""

    DIRECTION = "direction"
    # A generic prediction-venue event market. Settles at its
    # venue-resolved payout when one is stored.
    GENERIC_EVENT = "generic_event"
    # A sports game market keyed by its venue event slug.
    GAME_MARKET = "game_market"


# A *resolved* binary venue market pays a clean vector — ["1", "0"] or ["0", "1"].
# A leg at or above this threshold is the side that paid out; anything murkier
# (e.g. ["0.6", "0.4"]) is not a settlement at all and is refused upstream as
# absence, never booked. Mirrored by ``rivus.application.trading.paper``'s ``RESOLVE_HI`` and
# by ``settlement_parity_constant.PARITY_WIN_MIN``; those are separately owned and
# cross-checked in tests rather than unified.
RESOLVED_PAYOUT_MIN: Final[Decimal] = Decimal("0.99")


@dataclass(frozen=True)
class ResolutionLeg:
    """A single side of a venue-reported settlement.

    ``payout`` is the venue's own recorded price for ``token_id`` at resolution,
    in ``[0, 1]``. It is not rounded to 0/1: a void carries ``Decimal("0.5")``,
    and a decided leg may be reported as ``0.9999`` rather than exactly ``1``.
    """

    token_id: str
    payout: Decimal

    def __post_init__(self) -> None:
        if not self.token_id.strip():
            raise ValueError(f"ResolutionLeg.token_id must be non-blank, got: {self.token_id!r}")
        if not isinstance(self.payout, Decimal):
            # A float here would silently reintroduce binary-float comparison into
            # a money path, which is the representation hazard RESOLVED_PAYOUT_MIN
            # being a Decimal exists to remove.
            raise ResolutionLegPayoutTypeError(
                f"ResolutionLeg.payout must be a Decimal, got: {self.payout!r}"
            )
        if not self.payout.is_finite():
            # Decimal("NaN") and Decimal("Infinity") construct successfully from an
            # untrusted venue string, then raise InvalidOperation on the first
            # comparison — which would surface as an opaque crash inside `.paid`
            # rather than a named construction error here.
            raise ValueError(f"ResolutionLeg.payout must be finite, got: {self.payout!r}")
        if not (Decimal("0") <= self.payout <= Decimal("1")):
            raise ValueError(f"ResolutionLeg.payout must be in [0, 1], got: {self.payout!r}")

    @property
    def paid(self) -> bool:
        """True iff this leg cleared the settlement threshold, i.e. it is the winner."""
        return self.payout >= RESOLVED_PAYOUT_MIN


class ResolutionOutcome(StrEnum):
    """How a venue resolved a binary prediction contract."""

    DECIDED = "decided"
    VOID = "void"
