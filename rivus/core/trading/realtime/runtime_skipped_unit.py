"""A unit the realtime runner skipped at runtime, as exported to status.json (SO-13)."""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.trading.realtime.runtime_skipped_unit_kind import RuntimeSkippedUnitKind


@dataclass(frozen=True)
class RuntimeSkippedUnit:
    """One skipped unit; ``to_status`` is the shape the status consumers parse."""

    kind: RuntimeSkippedUnitKind
    id: str
    reason: str
    consecutive_failures: int

    def to_status(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "id": self.id,
            "reason": self.reason,
            "consecutive_failures": self.consecutive_failures,
        }
