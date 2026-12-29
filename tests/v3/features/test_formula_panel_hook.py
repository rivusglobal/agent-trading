"""Without a panel compiler the formula engine and family work per timestamp, with no error."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.research.features import formula
from rivus.core.research.features.alpha.replay_panel import AlphaReplayPanel
from rivus.core.research.features.formula.alpha_family import FormulaAlphaFamily
from rivus.core.research.features.formula.panel_hook import panel_compiler, set_panel_compiler

_T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
_STEP = timedelta(hours=1)


@pytest.fixture
def no_compiler(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    installed = panel_compiler()
    monkeypatch.setattr(formula, "__path__", [])
    set_panel_compiler(None)
    yield
    set_panel_compiler(installed)


@pytest.mark.usefixtures("no_compiler")
def test_batch_scores_are_the_per_timestamp_values_without_a_compiler() -> None:
    timestamps = [_T0 + i * _STEP for i in range(6)]
    closes = {"a": [1, 2, 3, 4, 5, 6], "b": [6, 4, 3, 3, 2, 1]}
    bars = {
        name: [
            Bar(
                instrument_id=name,
                timestamp=ts,
                frequency=Frequency.H_1,
                open=price,
                high=price,
                low=price,
                close=price,
                volume=1,
                is_sealed=True,
            )
            for ts, price in zip(timestamps, series, strict=True)
        ]
        for name, series in closes.items()
    }
    panel = AlphaReplayPanel.build(bars, frozenset(), timestamps, 3, _STEP)
    family = FormulaAlphaFamily("time_series_mean(field('close'), 3)", 3, "1h")

    assert family.compute_batch_scores(panel, [5]) is None
    (scores,) = family.compute_batch(panel, [5]).values()
    feature = family.feature_definitions[0].name
    np.testing.assert_allclose([scores["a"][feature], scores["b"][feature]], [5.0, 2.0])


@pytest.mark.usefixtures("no_compiler")
def test_batch_values_are_compute_at_every_timestamp_with_stale_and_reference_bars() -> None:
    timestamps = [_T0 + i * _STEP for i in range(12)]
    rng = np.random.default_rng(3)
    closes = {name: rng.uniform(5, 9, len(timestamps)).tolist() for name in "abcr"}
    closes["b"][-4:] = [7.0] * 4
    bars = {
        name: [
            Bar(
                instrument_id=name,
                timestamp=ts,
                frequency=Frequency.H_1,
                open=price,
                high=price,
                low=price,
                close=price,
                volume=1,
                is_sealed=True,
            )
            for ts, price in zip(timestamps, series, strict=True)
        ]
        for name, series in closes.items()
    }
    panel = AlphaReplayPanel.build(bars, frozenset("r"), timestamps, 4, _STEP)
    family = FormulaAlphaFamily(
        "cross_sectional_demean(time_series_mean(field('close'), 3))", 4, "1h", stale_bars=3
    )

    batch = family.compute_batch(panel, range(3, len(timestamps)))

    for j in range(3, len(timestamps)):
        context = SimpleNamespace(
            instruments=("a", "b", "c"),
            get_bars=lambda name, lookback, end=j + 1: bars[name][:end][-lookback:],
        )
        assert batch[timestamps[j]] == family.compute(context)
    assert sorted(batch[timestamps[-1]]) == ["a", "c"]


def test_a_plugin_module_that_appears_later_is_loaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    installed = panel_compiler()
    monkeypatch.setattr(formula, "__path__", [str(tmp_path)])
    set_panel_compiler(None)
    try:
        assert panel_compiler() is None
        (tmp_path / "plugin_probe.py").write_text(
            "from rivus.core.research.features.formula.panel_hook import set_panel_compiler\n"
            "def compile_nothing(*_):\n    return None\n"
            "def register_plugin():\n    set_panel_compiler(compile_nothing)\n"
        )
        importlib.invalidate_caches()
        compiler = panel_compiler()
        assert compiler is not None and compiler.__module__.endswith(".plugin_probe")
    finally:
        set_panel_compiler(installed)
        sys.modules.pop("rivus.core.research.features.formula.plugin_probe", None)
