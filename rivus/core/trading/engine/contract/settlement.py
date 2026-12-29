"""Small value types and enums of ``rivus.core.trading.engine.settlement``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Optional

from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.venue_resolution import VenueResolution


class SettlementDecisionKind(StrEnum):
    """The three outcomes of the shared settlement decision.

    ``SETTLE_AT_MARK``: not a venue-settled position at this endpoint (crypto,
    unregistered, still-active direction contract, or a prediction-venue event with no
    stored resolution). The backtest closes it at the mark; realtime leaves it.

    ``PENDING``: an expired direction contract with no stored resolution. Each
    sweep keeps its own handling: raise (terminal backtest), leave open
    (independent-batch boundary), retry (realtime).
    ``SETTLE_AT_RESOLUTION``: close at the venue's YES-token payout, fee-free.
    """

    SETTLE_AT_MARK = "settle_at_mark"
    SETTLE_AT_RESOLUTION = "settle_at_resolution"
    PENDING = "pending"


@dataclass(frozen=True)
class SettlementDecision:
    """``TradingEngine._settlement_decision``'s answer for one position.

    ``spec`` is set for every venue-settled contract (direction or prediction-venue
    event), including a ``SETTLE_AT_MARK`` event the caller warns about; it is
    ``None`` only for a position with no venue-settled spec. ``resolution`` and
    ``settlement_time`` are set exactly when ``kind`` is ``SETTLE_AT_RESOLUTION``.
    """

    kind: SettlementDecisionKind
    spec: Optional[PredictionContractSpec]
    resolution: Optional[VenueResolution]
    settlement_time: Optional[datetime]

    def __post_init__(self) -> None:
        resolved = self.kind is SettlementDecisionKind.SETTLE_AT_RESOLUTION
        if resolved != (self.resolution is not None and self.settlement_time is not None):
            raise ValueError(
                "SettlementDecision.resolution and settlement_time must be set exactly "
                f"when kind is SETTLE_AT_RESOLUTION, got kind={self.kind!r}"
            )
        if self.kind is not SettlementDecisionKind.SETTLE_AT_MARK and self.spec is None:
            raise ValueError(f"SettlementDecision.spec is required for kind={self.kind!r}")
