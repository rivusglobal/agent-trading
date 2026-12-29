"""Boundary adapters for ``SkippedScoreboardUnit``: config rows (parent -> child) and summary
rows."""

from __future__ import annotations

from collections.abc import Sequence

from rivus.core.market_data.closure.universe_skip import display_id
from rivus.core.market_data.constant import (
    SKIPPED_UNIT_ID_MAX_CHARS,
    SKIPPED_UNITS_SUMMARY_MAX_ROWS,
)
from rivus.core.prediction_markets.game_market.skipped_unit_row import (
    SkippedUnitRow,
    required_row_text,
)
from rivus.core.prediction_markets.game_market.skipped_unit_types import (
    SkippedScoreboardUnit,
    SkippedUnitKind,
)


def units_to_config_rows(
    units: Sequence[SkippedScoreboardUnit],
) -> list[dict[str, str | None]]:
    """Lossless rows for ``RivusConfig.skipped_scoreboard_units`` (the sandbox seam)."""
    return [
        {
            "unit_kind": unit.unit_kind.value,
            "et_date": unit.et_date,
            "espn_event_id": unit.event_id,
            "reason": unit.reason,
        }
        for unit in units
    ]


def units_from_config_rows(
    rows: Sequence[dict[str, str | None]],
) -> tuple[SkippedScoreboardUnit, ...]:
    return tuple(
        SkippedScoreboardUnit(
            unit_kind=SkippedUnitKind(required_row_text(row, "unit_kind")),
            et_date=required_row_text(row, "et_date"),
            event_id=row["espn_event_id"],
            reason=required_row_text(row, "reason"),
        )
        for row in rows
    )


def units_to_summary_rows(
    units: Sequence[SkippedScoreboardUnit],
) -> list[dict[str, str | None]]:
    """The persisted summary rows, capped; the caller stamps the true total separately."""
    return [
        SkippedUnitRow(
            unit.unit_kind,
            unit.et_date,
            None
            if unit.event_id is None
            else display_id(unit.event_id[:SKIPPED_UNIT_ID_MAX_CHARS]),
            unit.reason,
        ).to_row()
        for unit in units[:SKIPPED_UNITS_SUMMARY_MAX_ROWS]
    ]
