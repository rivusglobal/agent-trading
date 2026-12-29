"""One (instrument, frequency) unit of the paper/live prediction-branch warmup, planned before any
fetch."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.window_phase import ContractWindowPhase
from rivus.core.trading.realtime.warmup_disposition import WarmupDisposition


@dataclass(frozen=True)
class WarmupUnit:
    """``requested_start`` is ``None`` for a frequency declaring 0 warmup bars (no venue call).

    ``spec``, ``phase``, ``window_start`` and ``bucket_delta`` are all ``None`` for an instrument
    without a resolved contract spec. ``start`` is the fetch start: ``requested_start`` clamped
    forward to the contract's effective window start.
    """

    instrument_id: str
    frequency: str
    requested_start: datetime | None
    start: datetime | None
    end: datetime
    spec: PredictionContractSpec | None
    disposition: WarmupDisposition | None
    phase: ContractWindowPhase | None
    window_start: datetime | None
    bucket_delta: timedelta | None
