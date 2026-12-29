"""Shared classification of a contract's question-window phase, used by realtime seeding
and gap recovery; do not add inline special cases.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from enum import StrEnum

from rivus.core.prediction_markets.constant import PREDICTION_WARMUP_NASCENT_GRACE
from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
    PredictionContractSpec,
    contract_effective_window_start,
)


class ContractWindowPhase(StrEnum):
    """Phase of a contract's question window relative to ``now``.

    ``NOT_OPEN``: before ``contract_effective_window_start`` (no history).
    ``NASCENT``: opened less than ``bucket_delta + PREDICTION_WARMUP_NASCENT_GRACE`` ago,
    where emptiness is guaranteed by bucket clamping, not a gap. ``OPEN``: an empty fetch
    is a real gap and fatal.
    """

    NOT_OPEN = "not_open"
    NASCENT = "nascent"
    OPEN = "open"
    EXPIRED = "expired"


def classify_contract_window(
    spec: PredictionContractSpec, now: datetime, bucket_delta: timedelta
) -> ContractWindowPhase:
    """Classify ``spec``'s window phase at ``now``: ``NOT_OPEN``, then ``EXPIRED``, then
    ``NASCENT``/``OPEN``.
    """
    window_start = contract_effective_window_start(spec)
    if now < window_start:
        return ContractWindowPhase.NOT_OPEN
    if spec.expiry <= now:
        return ContractWindowPhase.EXPIRED
    if now < window_start + bucket_delta + PREDICTION_WARMUP_NASCENT_GRACE:
        return ContractWindowPhase.NASCENT
    return ContractWindowPhase.OPEN
