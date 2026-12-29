"""Where :class:`CombinedAlphaFamily` gets each alpha's score from."""

from __future__ import annotations

from typing import Protocol

import pandas as pd

from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.strategies.pipeline.inline.types import InlineAlphaTiming
from rivus.core.strategies.pipeline.types import BarAlphaScores


class AlphaScoreSource(Protocol):
    """Supplies the per-alpha scores of one decision instant."""

    def scores_at(self, ctx: DataContext) -> BarAlphaScores:
        """Every active instrument's per-alpha values, or why it has none."""
        ...

    def first_score_ahead(
        self, alpha_id: str, instrument_id: str, ctx: DataContext
    ) -> pd.Timestamp | None:
        """First score key of ``(alpha_id, instrument_id)`` when it is still ahead of
        ``ctx``'s visible cut (leading warm-up), else ``None`` (an interior hole or an
        alpha that never scores the instrument)."""
        ...

    def frame_keys(self) -> tuple[str, ...]:
        """Sorted instrument keys the source scored from, for diagnostics."""
        ...

    def recorded_timings(self) -> tuple[InlineAlphaTiming, ...]:
        """Per-alpha compute time this run (empty for a source that computes nothing)."""
        ...

    def required_lookback_bars(self) -> int:
        """History bars the source's scores need before the first valid one (0 when none)."""
        ...
