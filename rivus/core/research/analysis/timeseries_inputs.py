"""``TimeseriesInputs`` -- the panels and horizon one alpha timeseries is computed from."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TimeseriesInputs:
    """The signal and close panels and the horizon in bars ``compute`` measures them at."""

    signal_df: pd.DataFrame
    close_df: pd.DataFrame
    horizon_bars: int
    #: Per-date index membership on ``signal_df``'s labels; None without an index membership.
    member_cells: pd.DataFrame | None = None
