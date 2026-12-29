"""Warmup fetch disposition for a single ``(instrument, frequency)`` stream.

Wraps ``ContractWindowPhase`` classification with the realtime-warmup-
specific decision: an empty warmup fetch is only ever fatal when it is real
evidence of a gap, never when emptiness is the structurally-correct answer
for a contract that has not opened, just opened, already expired — or is
simply open and untraded.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from rivus.core.prediction_markets.constant import PREDICTION_FREQUENCY_DELTAS
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.window_phase import (
    ContractWindowPhase,
    classify_contract_window,
)


class WarmupDisposition(StrEnum):
    """Whether the warmup fetch happens, and whether an empty result is fatal.

    ``REQUIRED``: fetch, and treat an empty result as real evidence of a data
    gap that must raise. Applies to every non-Polymarket instrument — no spec
    means no contract window, so the feed is continuous and history must exist.

    ``BEST_EFFORT``: fetch, but tolerate an empty result. Applies to an ``OPEN`` Polymarket
    contract: real history is expected *if the market has traded*, and it may legitimately not
    have. Emptiness here is never a transport failure in disguise —
    ``_fetch_required_bars_with_retry`` raises on every transport-level exception class rather
    than returning ``[]`` — so there is nothing left for a fatal-on-empty rule to protect.

    ``DEFERRABLE``: do not fetch at all; an empty result is the structurally
    correct answer and the request would be wasted. Applies to a Polymarket
    contract whose window is ``NOT_OPEN``, ``NASCENT``, or ``EXPIRED``.
    """

    REQUIRED = "required"
    BEST_EFFORT = "best_effort"
    DEFERRABLE = "deferrable"


def resolve_warmup_disposition(
    instrument_id: str,
    frequency: str,
    spec: PredictionContractSpec | None,
    now: datetime,
) -> WarmupDisposition:
    """Resolve the warmup disposition for one ``(instrument, frequency)`` stream.

    ``spec is None`` means the instrument has no resolved prediction-contract
    window (a non-Polymarket instrument, or a Polymarket instrument whose
    spec was never resolved) — history must exist unconditionally, so this
    always resolves to ``REQUIRED``. Otherwise the disposition follows
    ``classify_contract_window``'s phase.
    """
    if spec is None:
        return WarmupDisposition.REQUIRED
    if spec.instrument_id != instrument_id:
        raise ValueError(
            f"resolve_warmup_disposition called with mismatched spec: "
            f"instrument_id={instrument_id!r} but spec.instrument_id={spec.instrument_id!r}"
        )
    bucket_delta = PREDICTION_FREQUENCY_DELTAS.get(frequency)
    if bucket_delta is None:
        raise ValueError(f"Unsupported Polymarket trade-bar frequency: {frequency!r}")
    phase = classify_contract_window(spec, now, bucket_delta)
    if phase is ContractWindowPhase.OPEN:
        return WarmupDisposition.BEST_EFFORT
    return WarmupDisposition.DEFERRABLE
