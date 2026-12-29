"""What one ``FieldIcEvaluator.run`` resolved about its request and score panel."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from rivus.core.research.features.bar.grid import BarGrid


@dataclass(frozen=True)
class FieldIcFrame:
    """The request, grid and score-panel facts every result shape of one run is built from."""

    family_name: str
    bar_grid: BarGrid
    horizon_bars_list: list[int]
    gate_horizon_bars: int
    selected_transform: str
    target_by_horizon: Mapping[int, pd.DataFrame] | None
    return_data: bool
    target_feature: str | None
    n_timestamps: int
    n_grid_points: int
    n_instruments: int
    field_coverage_summary: Mapping[str, object]
    prefer_chunked: bool = False
