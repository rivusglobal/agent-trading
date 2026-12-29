"""Run-scoped ASSUMED venue fee schedules: a counterfactual rate priced in memory, never stored."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Mapping

from rivus.core.trading.engine.venue.fee_schedule import MAX_SOURCE_HOST_CHARS, VenueFeeSchedule

ASSUMED_FEE_TYPE = "assumed"
ASSUMED_HOST_PREFIX = "assumed:"


def assumed_source_host(run: str) -> str:
    """``assumed:<run>`` (capped to the stored-host length), the visible cost-basis stamp."""
    return (ASSUMED_HOST_PREFIX + (run or "run"))[:MAX_SOURCE_HOST_CHARS]


def assumed_fee_schedules(
    condition_by_instrument: Mapping[str, str],
    rate: float,
    run: str,
    window_start: str,
    stored: Mapping[str, VenueFeeSchedule] | None = None,
) -> dict[str, VenueFeeSchedule]:
    """One taker-only, exponent-1 schedule at ``rate`` per mapped condition id.

    Refuses (``ValueError``) an empty mapping or an instrument with a blank condition id: an
    assumption must cover the whole mapped universe, never a part of it.
    Fills gaps only: a stored row with ``fees_enabled`` true is kept verbatim.
    A missing or fees-disabled row is replaced by the assumption.
    """
    if not condition_by_instrument:
        raise ValueError("assumed_venue_fee_rate set but no mapped instruments to price")
    blank = sorted(i for i, c in condition_by_instrument.items() if not c)
    if blank:
        raise ValueError(
            f"assumed_venue_fee_rate: {len(blank)} mapped instrument(s) have no condition id: "
            f"{', '.join(blank[:10])}"
        )
    # Deterministic and never "before the window": the basis label then stays conservative.
    captured = datetime.fromisoformat(window_start[:10]).replace(tzinfo=timezone.utc)
    stored = stored or {}
    return {
        condition: stored[condition]
        if condition in stored and stored[condition].fees_enabled
        else VenueFeeSchedule(
            condition_id=condition,
            captured_at=captured,
            source_host=assumed_source_host(run),
            fee_type=ASSUMED_FEE_TYPE,
            fees_enabled=True,
            rate=Decimal(str(rate)),
            exponent=1,
            taker_only=True,
            rebate_rate=Decimal("0"),
        )
        for condition in set(condition_by_instrument.values())
    }
