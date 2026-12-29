"""Small value types and enums of ``rivus.adapters.polymarket.discovery``."""

from __future__ import annotations

from dataclasses import dataclass, field

from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule


@dataclass
class ConditionResolutionTally:
    """Mutable by design: filled market by market while Gamma batches are read.

    ``specs`` and ``conflicted`` are keyed by instrument id; ``no_end_date`` and ``skipped`` by
    lowercased condition id.
    """

    specs: dict[str, PredictionContractSpec] = field(default_factory=dict)
    no_end_date: set[str] = field(default_factory=set)
    fee_schedules: list[VenueFeeSchedule] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    conflicted: set[str] = field(default_factory=set)
