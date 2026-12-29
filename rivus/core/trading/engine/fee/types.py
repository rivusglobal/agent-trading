"""Small value types and enums of ``rivus.core.trading.engine.fee``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from rivus.core.trading.engine.fee.model import FeeModelConfig, FeeModelKind


class FeeBasisSource(StrEnum):
    """``FEE_MODEL`` = a declared ``fee_model``; ``VENUE_SCHEDULE`` = each market's captured
    schedule; ``FLAT_FEES_BPS`` = the flat ``fees_bps`` / ``fees_maker_bps`` fields (declared
    by the caller, or the 0 bps gross assumption: the engine cannot tell those apart)."""

    FEE_MODEL = "fee_model"
    VENUE_SCHEDULE = "venue_schedule"
    FLAT_FEES_BPS = "flat_fees_bps"


class FeeRateUnit(StrEnum):
    BPS = "bps"
    FRACTION = "fraction"
    VENUE_SCHEDULE = "venue_schedule"


FEE_BASIS_SUMMARY_KEY = "fee_basis"


@dataclass(frozen=True)
class FeeBasis:
    kind: FeeModelKind
    taker_rate: float
    maker_rate: float
    unit: FeeRateUnit
    source: FeeBasisSource

    @classmethod
    def resolve(
        cls, fee_model: FeeModelConfig | None, fees_bps: float, maker_fees_bps: float
    ) -> FeeBasis:
        if fee_model is None:
            return cls(
                FeeModelKind.FLAT_BPS,
                fees_bps,
                maker_fees_bps,
                FeeRateUnit.BPS,
                FeeBasisSource.FLAT_FEES_BPS,
            )
        if fee_model.kind is FeeModelKind.VENUE_SCHEDULE:
            return cls(
                fee_model.kind, 0.0, 0.0, FeeRateUnit.VENUE_SCHEDULE, FeeBasisSource.VENUE_SCHEDULE
            )
        unit = FeeRateUnit.BPS if fee_model.kind is FeeModelKind.FLAT_BPS else FeeRateUnit.FRACTION
        return cls(
            fee_model.kind,
            fee_model.taker_rate,
            fee_model.maker_rate,
            unit,
            FeeBasisSource.FEE_MODEL,
        )

    def to_block(self) -> dict:  # summary boundary
        return {
            "kind": self.kind.value,
            "taker_rate": self.taker_rate,
            "maker_rate": self.maker_rate,
            "rate_unit": self.unit.value,
            "source": self.source.value,
        }
