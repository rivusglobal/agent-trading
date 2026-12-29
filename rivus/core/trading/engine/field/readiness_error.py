"""Raised when a declared field is missing or stale at engine start."""

from __future__ import annotations

from itertools import groupby

from rivus.core.trading.engine.constant import FIELD_READINESS_MAX_LISTED_INSTRUMENTS
from rivus.core.trading.engine.field.types import FieldReadinessFinding, FieldReadinessStatus


def summarize_findings(findings: tuple[FieldReadinessFinding, ...]) -> list[str]:
    """One bounded line per offending field: counts plus the first few instruments."""
    lines = []
    for field_name, group in groupby(
        sorted(findings, key=lambda f: f.field_name), key=lambda f: f.field_name
    ):
        cells = list(group)
        n_missing = sum(1 for c in cells if c.status is FieldReadinessStatus.MISSING)
        listed = ", ".join(c.describe() for c in cells[:FIELD_READINESS_MAX_LISTED_INSTRUMENTS])
        more = len(cells) - FIELD_READINESS_MAX_LISTED_INSTRUMENTS
        lines.append(
            f"{field_name}: {len(cells)} instrument(s) not ready "
            f"({n_missing} missing, {len(cells) - n_missing} stale) [{listed}"
            + (f", and {more} more]" if more > 0 else "]")
        )
    return lines


class FieldReadinessError(RuntimeError):
    """Carries EVERY non-fresh finding on ``findings``; the message is bounded."""

    def __init__(self, findings: tuple[FieldReadinessFinding, ...]) -> None:
        self.findings = findings
        super().__init__(
            f"{len(findings)} declared external field cell(s) are not ready for a paper/live "
            f"start: {' | '.join(summarize_findings(findings))}. Run the owning ingestion job, "
            "make /data reach the engine, or remove the field from the strategy's required_fields."
        )
