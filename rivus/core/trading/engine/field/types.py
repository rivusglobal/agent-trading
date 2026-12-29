"""Small value types and enums of ``rivus.core.trading.engine.field``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Sequence

from rivus.core.market_data.catalog.field_client_availability import FieldPitExclusion
from rivus.core.trading.engine.constant import FIELD_HEALTH_LISTED_FINDINGS, FIELD_HEALTH_MAX_CHARS
from rivus.core.trading.engine.execution.halt import bounded_ascii_line


class FieldReadinessStatus(StrEnum):
    FRESH = "fresh"
    STALE = "stale"
    MISSING = "missing"


@dataclass(frozen=True)
class FieldReadinessFinding:
    field_name: str
    instrument_id: str
    status: FieldReadinessStatus
    latest_obs: datetime | None
    age_days: int | None
    max_age_days: int | None
    pit_exclusion: FieldPitExclusion | None = None

    def describe(self) -> str:
        exclusion = (
            ""
            if self.pit_exclusion is None
            else f", pit_exclusion={self.pit_exclusion.latest_filing_reason.value}"
            f"@{self.pit_exclusion.latest_filing_date.isoformat()}"
        )
        return (
            f"{self.field_name}/{self.instrument_id}: {self.status.value} "
            f"(latest_obs={self.latest_obs}, age_days={self.age_days}, "
            f"max_age_days={self.max_age_days}{exclusion})"
        )


@dataclass(frozen=True)
class FieldHealth:
    """Why a running engine's declared external fields are not all fresh.

    Informational only: it never stops the engine and never reaches the order
    path. ``summary`` is one bounded line of printable ASCII (bounded here, so no
    caller can publish an unbounded value); published as ``field_health`` on the
    run record, ``None`` there means every declared cell is fresh.
    """

    summary: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "summary", bounded_ascii_line(self.summary, FIELD_HEALTH_MAX_CHARS)
        )

    @staticmethod
    def from_findings(findings: Sequence[FieldReadinessFinding]) -> FieldHealth | None:
        """``None`` when every finding is FRESH, else counts plus the first few cells."""
        not_fresh = [f for f in findings if f.status is not FieldReadinessStatus.FRESH]
        if not not_fresh:
            return None
        listed = "; ".join(
            f"{f.field_name}/{f.instrument_id} {f.status.value}"
            + ("" if f.age_days is None else f" age={f.age_days}d max={f.max_age_days}d")
            for f in not_fresh[:FIELD_HEALTH_LISTED_FINDINGS]
        )
        extra = len(not_fresh) - FIELD_HEALTH_LISTED_FINDINGS
        more = f"; +{extra} more" if extra > 0 else ""
        return FieldHealth(
            f"{len(not_fresh)} of {len(findings)} field cells not fresh: {listed}{more}"
        )
