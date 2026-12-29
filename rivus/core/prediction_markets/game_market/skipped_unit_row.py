"""One skipped unit as the job summary and status row carry it (standing order 13)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from rivus.core.market_data.constant import (
    SKIPPED_UNIT_ID_MAX_CHARS,
    SKIPPED_UNIT_REASON_MAX_CHARS,
)
from rivus.core.prediction_markets.game_market.skipped_unit_types import SkippedUnitKind

_SKIPPED_UNIT_KINDS = frozenset(kind.value for kind in SkippedUnitKind)


def required_row_text(row: Mapping[str, str | None], key: str) -> str:
    value = row[key]
    if value is None:
        raise ValueError(f"skipped-unit row has no {key}")
    return value


@dataclass(frozen=True)
class SkippedUnitRow:
    """``id`` is None exactly when ``unit_kind`` is DAY (the whole ``et_date``)."""

    unit_kind: SkippedUnitKind
    et_date: str | None
    id: str | None
    reason: str

    def to_row(
        self,
    ) -> dict[str, str | None]:  # persisted summary row boundary
        return {
            "unit_kind": self.unit_kind.value,
            "et_date": self.et_date,
            "id": None if self.id is None else self.id[:SKIPPED_UNIT_ID_MAX_CHARS],
            "reason": self.reason[:SKIPPED_UNIT_REASON_MAX_CHARS],
        }

    @classmethod
    def from_row(cls, row: object) -> SkippedUnitRow | None:
        """A child-written row reduced to the four known fields, or None if malformed.

        The child's text is untrusted.
        """
        if not isinstance(row, dict):
            return None
        unit_kind, unit_id, reason, et_date = (
            row.get("unit_kind"),
            row.get("id"),
            row.get("reason"),
            row.get("et_date"),
        )
        if not isinstance(unit_kind, str) or unit_kind not in _SKIPPED_UNIT_KINDS:
            return None
        kind = SkippedUnitKind(unit_kind)
        # A whole-day scoreboard skip has no entity id (``id`` is None exactly for ``day`` rows).
        if kind is SkippedUnitKind.DAY:
            if unit_id is not None:
                return None
        elif not isinstance(unit_id, str):
            return None
        if not isinstance(reason, str) or not (et_date is None or isinstance(et_date, str)):
            return None
        return cls(
            kind,
            et_date if et_date is None else et_date[:SKIPPED_UNIT_REASON_MAX_CHARS],
            unit_id if unit_id is None else unit_id[:SKIPPED_UNIT_ID_MAX_CHARS],
            reason,
        )
