from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.alpha import metric_session
from rivus.core.research.features.bar.grid import BarGrid

pd = metric_session.pd
GRID = BarGrid(Frequency("15s"), MarketCalendar.CONTINUOUS)
HORIZONS = (4, 60)


def _game_panels(n_games: int, life: int, stagger: int):
    """Contracts alive ``life`` rows each, a new one every ``stagger`` rows."""
    rng = np.random.default_rng(11)
    index = pd.date_range(
        "2026-01-01", periods=stagger * (n_games - 1) + life, freq="15s", tz="UTC"
    )
    columns = [f"nba:g{k}" for k in range(n_games)]
    signal = pd.DataFrame(np.nan, index=index, columns=columns)
    close = pd.DataFrame(np.nan, index=index, columns=columns)
    for k in range(n_games):
        rows = slice(k * stagger, k * stagger + life)
        signal.iloc[rows, k] = rng.normal(size=life)
        close.iloc[rows, k] = 5 + rng.normal(size=life).cumsum() * 0.01
    return signal, close


def _both(signal, close):
    ic = metric_session._ic_summary(signal, close, HORIZONS, GRID)
    residual, _ = metric_session._residual_ic_by_horizon(signal, close, None, HORIZONS, GRID)
    return ic, residual


def test_blocked_ic_and_residual_ic_equal_the_whole_window_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 20 contracts alive together, so residual IC has the names it needs.
    signal, close = _game_panels(n_games=60, life=600, stagger=30)
    monkeypatch.setattr(metric_session, "_BLOCK_ROWS", 10**9)
    whole_ic, whole_residual = _both(signal, close)
    monkeypatch.setattr(metric_session, "_BLOCK_ROWS", 250)
    block_ic, block_residual = _both(signal, close)
    for h in HORIZONS:
        assert whole_residual[h] is not None
        assert block_residual[h] == pytest.approx(whole_residual[h], rel=1e-8)
        for whole, blocked in zip(whole_ic[:4], block_ic[:4], strict=True):
            assert blocked[h] == pytest.approx(whole[h], rel=1e-8)


def test_sparse_contracts_are_not_copied_dense_over_the_whole_window() -> None:
    signal, close = _game_panels(n_games=100, life=400, stagger=400)
    panel_bytes = int(signal.memory_usage().sum())
    tracemalloc.start()
    try:
        _both(signal, close)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 5 * panel_bytes
