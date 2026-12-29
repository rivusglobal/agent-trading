from __future__ import annotations

import tracemalloc
from datetime import datetime, timedelta, timezone

import pytest

from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.research.features.alpha import replay_panel
from rivus.core.research.features.alpha.lookback import (
    MAX_PANEL_BARS,
    MAX_REPLAY_PANEL_BYTES,
    AlphaReplayPanelTooLargeError,
)
from rivus.core.research.features.alpha.replay_panel import AlphaReplayPanel, panel_bytes

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
STEP = timedelta(hours=1)
LIFE = 720  # a 30-day contract at 1h
N_TS = 40_000
LOOKBACK = 12


def _sparse_game_bars(n_inst: int) -> dict[str, list[Bar]]:
    """One instrument per contract, alive for LIFE bars of the N_TS-point grid, back to back."""
    return {
        f"g{k}": [
            Bar(
                instrument_id=f"g{k}",
                timestamp=T0 + (k * LIFE + j) * STEP,
                frequency=Frequency("1h"),
                open=0.5,
                high=0.5,
                low=0.5,
                close=0.5,
                volume=1.0,
            )
            for j in range(LIFE)
        ]
        for k in range(n_inst)
    }


def _build(n_inst: int) -> AlphaReplayPanel:
    grid = [T0 + i * STEP for i in range(N_TS)]
    return AlphaReplayPanel.build(_sparse_game_bars(n_inst), frozenset(), grid, LOOKBACK, STEP)


def test_a_sparse_panel_above_the_byte_budget_is_refused_with_the_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n_inst = 30
    estimate = panel_bytes(n_inst, N_TS, LIFE)
    monkeypatch.setattr(replay_panel, "MAX_REPLAY_PANEL_BYTES", estimate - 1)
    with pytest.raises(AlphaReplayPanelTooLargeError) as raised:
        _build(n_inst)
    message = str(raised.value)
    assert f"{n_inst} instruments x {N_TS} timestamps" in message
    assert f"estimated {estimate} bytes" in message
    for remedy in ("shrink_window", "shrink_instruments", "coarser bar_frequency"):
        assert remedy in message


def test_a_sparse_panel_at_the_byte_budget_builds_within_its_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n_inst = 30
    estimate = panel_bytes(n_inst, N_TS, LIFE)
    monkeypatch.setattr(replay_panel, "MAX_REPLAY_PANEL_BYTES", estimate)
    bars = _sparse_game_bars(n_inst)
    grid = [T0 + i * STEP for i in range(N_TS)]
    tracemalloc.start()
    try:
        panel = AlphaReplayPanel.build(bars, frozenset(), grid, LOOKBACK, STEP)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert panel.present.sum() == n_inst * LIFE
    assert peak <= estimate * 1.25


@pytest.mark.parametrize(
    "instruments,bars_each",
    [
        (200, 17_520),  # 200 perps, 2 years at 1h
        (10, MAX_PANEL_BARS // 10),  # a dense panel at the bar bound
        (MAX_PANEL_BARS // 8_760, 8_760),  # the same bound over many instruments
    ],
)
def test_a_dense_evaluation_the_bar_bound_admits_is_not_refused(
    instruments: int, bars_each: int
) -> None:
    assert panel_bytes(instruments, bars_each, bars_each) <= MAX_REPLAY_PANEL_BYTES
