"""Capture a discovered market's own Gamma fee schedule and
preflight it, shared by live and paper.
Live registration persists the schedule and refreshes the shared snapshot; paper adds it in memory
only. A refused row never reaches a store.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

from rivus.adapters.polymarket.discovery.fee_schedule_parser import parse_gamma_fee_schedule
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.prediction_markets.discovery.catalog_fee_rate_source import CatalogFeeRateSource
from rivus.core.trading.engine.fee.rate_source import (
    FeeSchedulePreflightError,
    ensure_fee_schedules,
)

if TYPE_CHECKING:
    from rivus.core.prediction_markets.contracts.types import DiscoveredMarket


from dataclasses import dataclass
from enum import StrEnum
from typing import Optional

from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule


class FeeCaptureRefusalReason(StrEnum):
    CAPTURE_FAILED = "capture_failed"
    UNMETERED = "unmetered"


@dataclass(frozen=True)
class FeeScheduleCapture:
    """Exactly one of ``schedule`` (tradeable) or ``reason`` (with its ``detail``) is set."""

    schedule: Optional[VenueFeeSchedule] = None
    reason: Optional[FeeCaptureRefusalReason] = None
    detail: str = ""

    def __post_init__(self) -> None:
        if (self.schedule is None) == (self.reason is None):
            raise ValueError("a capture is either a schedule or a refusal reason, never both")


def capture_priceable_fee_schedule(
    market: DiscoveredMarket, *, expected_host: str
) -> FeeScheduleCapture:
    """Parse the schedule from the Gamma row ``market`` already carries, then preflight it.

    Refuses with ``CAPTURE_FAILED`` when the market retained no row or condition id, the
    parser refuses the row (a Gamma shape change) or the row's own condition id disagrees with
    the retained one, and with ``UNMETERED`` when the schedule is not priceable (non-taker-only
    with a non-zero rate, or a host mismatch).
    """
    instrument_id = market.instrument_id
    row = market.gamma_market_row
    condition_id = market.condition_id
    if row is None or not condition_id:
        return FeeScheduleCapture(
            reason=FeeCaptureRefusalReason.CAPTURE_FAILED,
            detail=f"{instrument_id}: the market retained no Gamma market row or condition id",
        )
    try:
        schedule = parse_gamma_fee_schedule(row, datetime.now(timezone.utc), expected_host)
    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
        return FeeScheduleCapture(
            reason=FeeCaptureRefusalReason.CAPTURE_FAILED,
            detail=f"{instrument_id}: {stored_class_name(exc)}: {exc}",
        )
    # The id the schedule is keyed by comes from the ROW itself, so a retained id that
    # disagrees would be decorative: registration would price one market while the carrier
    # claims another. Refuse instead.
    if schedule.condition_id != condition_id.lower():
        return FeeScheduleCapture(
            reason=FeeCaptureRefusalReason.CAPTURE_FAILED,
            detail=(
                f"{instrument_id}: retained condition id {condition_id!r} does not match the "
                f"parsed row's {schedule.condition_id!r}"
            ),
        )
    candidate = CatalogFeeRateSource(
        condition_by_instrument={instrument_id: schedule.condition_id},
        schedules={schedule.condition_id: schedule},
        expected_host=expected_host,
    )
    try:
        ensure_fee_schedules(candidate, (instrument_id,))
    except FeeSchedulePreflightError as exc:
        return FeeScheduleCapture(reason=FeeCaptureRefusalReason.UNMETERED, detail=str(exc))
    return FeeScheduleCapture(schedule=schedule)
