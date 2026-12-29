"""The shipped byte budget refuses a sparse panel; no monkeypatched limit."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.research.features.alpha.lookback import AlphaReplayPanelTooLargeError
from rivus.core.research.features.alpha.replay_panel import AlphaReplayPanel

_T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
_STEP = timedelta(seconds=15)


def test_a_sparse_panel_of_gigabytes_is_refused_by_the_shipped_budget() -> None:
    # 600 one-bar contracts on 200k grid points: 1.2 GB of dense grids.
    bars = {
        f"g{k}": [
            Bar(
                instrument_id=f"g{k}",
                timestamp=_T0,
                frequency=Frequency("15s"),
                open=0.5,
                high=0.5,
                low=0.5,
                close=0.5,
                volume=1.0,
            )
        ]
        for k in range(600)
    }
    grid = [_T0 + i * _STEP for i in range(200_000)]

    with pytest.raises(AlphaReplayPanelTooLargeError):
        AlphaReplayPanel.build(bars, frozenset(), grid, 1, _STEP)
