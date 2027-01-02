"""Live-access freshness policy of an external field.

Pure data lookup over :mod:`rivus.core.market_data.fields.constant`: whether a paper/live
engine can read the field at all, and how old its last observation may be.
"""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.fields.constant import (
    EVENT_FIELD_MAX_AGE_DAYS,
    FIELD_MAX_AGE_DAYS_BY_CADENCE,
    FIELD_MAX_AGE_DAYS_BY_NAME,
    IN_GRID_ALIGNMENTS,
)
from rivus.core.market_data.fields.field.types import FieldCadence


@dataclass(frozen=True)
class FieldFreshnessPolicy:
    """``live_capable`` False: no live producer exists, the gate refuses the field.

    ``max_age_days`` None means existence is the only criterion; it never turns a
    missing file into a pass.
    """

    live_capable: bool
    max_age_days: int | None


def freshness_policy_for(definition: FieldDefinition) -> FieldFreshnessPolicy:
    """Resolve the policy for one external field definition.

    BAR cadence and LAST_IN_GRID/SUM_IN_GRID alignment need an observation inside
    the live bar bucket, which a daily-refreshed file never holds (NaN on the live
    bar), so they are not live capable. An EVENT field without an explicit entry in
    ``EVENT_FIELD_MAX_AGE_DAYS`` raises ``KeyError`` (a cross-check test keeps the
    table complete). Per-field bounds in ``FIELD_MAX_AGE_DAYS_BY_NAME`` override
    the cadence default while keeping existence required.
    """
    if definition.cadence is FieldCadence.BAR or definition.alignment_policy in IN_GRID_ALIGNMENTS:
        return FieldFreshnessPolicy(live_capable=False, max_age_days=None)
    if definition.cadence is FieldCadence.EVENT:
        return FieldFreshnessPolicy(
            live_capable=True, max_age_days=EVENT_FIELD_MAX_AGE_DAYS[definition.name]
        )
    max_age_days = (
        FIELD_MAX_AGE_DAYS_BY_NAME[definition.name]
        if definition.cadence is FieldCadence.QUARTERLY
        and definition.name in FIELD_MAX_AGE_DAYS_BY_NAME
        else FIELD_MAX_AGE_DAYS_BY_CADENCE[definition.cadence]
    )
    return FieldFreshnessPolicy(live_capable=True, max_age_days=max_age_days)
