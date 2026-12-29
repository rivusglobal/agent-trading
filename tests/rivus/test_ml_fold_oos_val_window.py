"""A fold's OOS validation window never reaches past the declared in-sample end."""

import pandas as pd

from rivus.core.research.ml.fold.trainer import FoldTrainer
from rivus.core.research.ml.trainer import MLTrainer

_HORIZON = 2
_FOLDS = [20, 40, 60, 80]


def _val_windows(training_days: int, panel_days: int) -> list[pd.DatetimeIndex]:
    full = pd.date_range("2024-01-01", periods=panel_days, freq="D", tz="UTC")
    training = full[:training_days]
    folds = [f for f in _FOLDS if f <= training_days]
    ml_trainer = MLTrainer.__new__(MLTrainer)
    ml_trainer._label_horizon = _HORIZON
    trainer = FoldTrainer(ml_trainer)
    return [
        trainer._oos_val_timestamps(i, folds, end, full, training) for i, end in enumerate(folds)
    ]


def test_no_val_window_exceeds_in_sample_end() -> None:
    windows = _val_windows(training_days=80, panel_days=200)
    in_sample_end = pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(days=79)
    assert max(w[-1] for w in windows if len(w)) == in_sample_end
    assert len(windows[-1]) == 0 and len(windows[-2]) == 20


def test_earlier_folds_are_unchanged_by_panel_extending_past_in_sample() -> None:
    clipped = _val_windows(training_days=80, panel_days=200)
    unextended = _val_windows(training_days=80, panel_days=80)
    for a, b in zip(clipped, unextended, strict=True):
        assert a.equals(b)
    assert clipped[0][0] == pd.Timestamp("2024-01-21", tz="UTC")
    assert len(clipped[0]) == 20 + _HORIZON
