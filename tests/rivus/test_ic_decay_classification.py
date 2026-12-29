"""Live IC-decay classification: each rule's status and reason, and the monitor end to end."""

import numpy as np
import pandas as pd
import pytest

from rivus.core.contracts.constant import MlIcDecayStatus
from rivus.core.research.ml.ic_decay import (
    IcDecayMonitor,
    IcDecayResult,
    IcDecayThresholds,
    ScoredRows,
    TrainingBaseline,
)
from rivus.core.research.ml.types import IcDefinition, IcMeasurement

LIVE_DEF = IcDefinition.CROSS_SECTIONAL_RANK_IC_V2
OTHER_DEF = IcDefinition.PER_INSTRUMENT_V1


def _classify(
    live_ic: float,
    training_ic: float,
    *,
    n_samples: int = 500,
    n_timestamps: int = 200,
    training_definition: IcDefinition = LIVE_DEF,
) -> IcDecayResult:
    return IcDecayResult.classify(
        IcMeasurement(live_ic, training_ic, n_samples, n_timestamps),
        IcDecayThresholds(abs_threshold=0.02, rel_drop=0.5, min_samples=30, min_timestamps=120),
        live_ic_definition=LIVE_DEF,
        training_ic_definition=training_definition,
    )


def test_definition_mismatch_is_never_compared() -> None:
    result = _classify(0.5, 0.5, training_definition=OTHER_DEF)
    assert result.status is MlIcDecayStatus.INSUFFICIENT_DATA
    assert result.reason == (
        f"ic definition mismatch: baseline training_ic is {OTHER_DEF.value} but live_ic is "
        f"{LIVE_DEF.value}; values are not comparable — "
        "retrain the model to record a baseline under the live definition"
    )
    assert (result.live_ic_definition, result.training_ic_definition) == (LIVE_DEF, OTHER_DEF)


def test_too_few_samples_or_nan_live_ic_is_insufficient() -> None:
    few = _classify(0.1, 0.1, n_samples=29)
    assert few.status is MlIcDecayStatus.INSUFFICIENT_DATA
    assert few.reason == "insufficient live data: n_samples=29 (min 30), live_ic=0.1"
    nan = _classify(float("nan"), 0.1)
    assert nan.status is MlIcDecayStatus.INSUFFICIENT_DATA


def test_too_few_cross_sections_is_insufficient() -> None:
    result = _classify(0.1, 0.1, n_timestamps=119)
    assert result.status is MlIcDecayStatus.INSUFFICIENT_DATA
    assert result.reason == (
        "insufficient cross-sections: n_timestamps=119 (min 120) qualifying timestamps, "
        "live_ic=0.1000"
    )


def test_absolute_floor_breach_is_decayed() -> None:
    result = _classify(0.02, 0.02)
    assert result.status is MlIcDecayStatus.DECAYED
    assert result.reason == "absolute-floor breach: live_ic=0.0200 <= abs_threshold=0.0200"


def test_relative_erosion_is_decayed_even_above_the_floor() -> None:
    result = _classify(0.05, 0.10)
    assert result.status is MlIcDecayStatus.DECAYED
    assert result.reason == (
        "relative erosion: live_ic=0.0500 is a 50% drop from training_ic=0.1000 (>= 50%)"
    )


def test_within_tolerance_is_ok_and_carries_the_counts() -> None:
    result = _classify(0.06, 0.10)
    assert result.status is MlIcDecayStatus.OK
    assert result.reason == (
        "live_ic=0.0600 above abs_threshold=0.0200 and within relative tolerance "
        "of training_ic=0.1000"
    )
    assert (result.live_ic, result.training_ic, result.n_samples, result.n_timestamps) == (
        0.06,
        0.10,
        500,
        200,
    )
    assert not result.decayed


def test_non_positive_baseline_skips_the_relative_rule() -> None:
    assert _classify(0.03, -0.1).status is MlIcDecayStatus.OK


def _panel(n_ts: int, n_inst: int, *, predictive: bool) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(7)
    targets = rng.normal(size=n_ts * n_inst)
    noise = rng.normal(size=n_ts * n_inst)
    predictions = targets if predictive else noise
    timestamps = np.repeat(pd.date_range("2024-01-01", periods=n_ts, freq="h", tz="UTC"), n_inst)
    instruments = np.tile([f"I{i}" for i in range(n_inst)], n_ts)
    return predictions, targets, timestamps, instruments


def test_monitor_scores_a_perfect_predictor_as_ok_with_unit_ic() -> None:
    predictions, targets, timestamps, instruments = _panel(130, 8, predictive=True)
    result = IcDecayMonitor().evaluate(
        ScoredRows(predictions, targets, list(timestamps), list(instruments)),
        TrainingBaseline(0.9, LIVE_DEF),
        "m1",
    )
    assert result.status is MlIcDecayStatus.OK
    assert result.live_ic == pytest.approx(1.0)
    assert (result.n_samples, result.n_timestamps) == (130 * 8, 130)


def test_monitor_flags_noise_as_decayed_by_the_floor() -> None:
    predictions, targets, timestamps, instruments = _panel(130, 8, predictive=False)
    result = IcDecayMonitor().evaluate(
        ScoredRows(predictions, targets, list(timestamps), list(instruments)),
        TrainingBaseline(0.5, LIVE_DEF),
    )
    assert result.status is MlIcDecayStatus.DECAYED
    assert result.decayed
