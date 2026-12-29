"""ML labels and features rank equal values equally; models saved before that stay loadable."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.research.ml.booster_fit import BoosterFit
from rivus.core.research.ml.feature.builder import FeatureBuilder
from rivus.core.research.ml.feature.types import FeatureRankTies
from rivus.core.research.ml.fold.trainer import FoldTrainer
from rivus.core.research.ml.label.store import LabelStore
from rivus.core.research.ml.model_store import ModelSlot, ModelStore, compute_model_version_hash
from rivus.core.research.ml.preprocessing import PreprocessConfig, SamplePreprocessor
from rivus.core.research.ml.trainer import MLTrainer
from rivus.core.research.ml.version_hash_inputs import (
    fold_hash_hyperparams,
    multi_head_hash_hyperparams,
)
from tests.rivus.test_ml_medmad_normalization import _InMemoryBarSource, _UnusedSourceReader

_IDS = ["okx_perp:A", "okx_perp:B", "okx_perp:C", "okx_perp:D"]
_FOLD_END = pd.Timestamp("2021-06-30", tz="UTC")
_NAMES = ["f0", "f1"]


def _trainer(tmp_path: Path, **overrides: object) -> MLTrainer:
    config: dict[str, object] = {
        "feature_set": ["raw_ohlcv"],
        "instruments": _IDS,
        "bar_frequency": "1d",
        "user_id": "u",
        "worldview_id": "w",
        "job_id": "j",
        "feature_start": "2021-01-01",
        "feature_end": "2021-12-31",
        "training_start": "2021-06-01",
        "training_end": "2021-06-30",
        "label_horizon_bars": 1,
        "retrain_interval_bars": 50,
        "min_train_samples": 20,
        "model_backend": "lightgbm",
        "_model_store_backend": LocalStorageBackend(tmp_path),
        **overrides,
    }
    return MLTrainer(config, _InMemoryBarSource({}), _UnusedSourceReader())


@pytest.mark.parametrize("label_type", ["cs_rank", "residual_cs_rank"])
def test_equal_returns_get_equal_labels_whatever_the_row_order(
    tmp_path: Path, label_type: str
) -> None:
    fold = FoldTrainer(_trainer(tmp_path, label_type=label_type))
    returns = np.array([0.0, 0.02, 0.0, -0.01, 0.0, 0.0, 0.0, 0.0])
    stamps = [pd.Timestamp("2021-06-01", tz="UTC")] * 4 + [_FOLD_END] * 4
    order = np.random.default_rng(3).permutation(8)

    labels = fold.transform_labels(returns, stamps)
    shuffled = fold.transform_labels(returns[order], [stamps[i] for i in order])

    assert_allclose(labels, [0.625, 1.0, 0.625, 0.25] + [0.625] * 4)
    assert_array_equal(shuffled, labels[order])


def test_beta_residuals_that_tie_get_equal_labels(tmp_path: Path) -> None:
    ids = ["okx_perp:BTC-USDT-SWAP", "okx_perp:B", "okx_perp:C", "okx_perp:D"]
    bars = 40
    btc = np.where(np.arange(bars) % 2 == 0, 0.01, -0.01)
    returns = np.column_stack([btc, 2.0 * btc, np.full(bars, 0.5), np.full(bars, 0.5)])
    stamps = np.repeat(pd.date_range("2021-06-01", periods=bars, tz="UTC").asi8, 4)
    builder = FeatureBuilder(_trainer(tmp_path, label_type="residual_cs_rank"))

    labels = builder.residualize_cs_rank(returns.ravel(), stamps, ids * bars).reshape(bars, 4)

    assert_allclose(labels[:, 2:], 0.875)


def test_stored_rank_labels_average_equal_returns() -> None:
    days = pd.date_range("2021-06-01", periods=2, tz="UTC")
    closes = {
        inst: pd.Series([100.0, close], index=days)
        for inst, close in zip(_IDS, (100.0, 102.0, 100.0, 99.0), strict=True)
    }

    labels = LabelStore.build_labels(closes, _IDS, 1)

    assert [labels[i]["cs_rank"].iloc[0] for i in _IDS] == [0.625, 1.0, 0.625, 0.25]


def test_rank_normalised_features_average_ties_and_skip_missing_values() -> None:
    values = np.array([[2.0, 1.0, np.nan, 2.0, 5.0], [7.0, 7.0, 7.0, 7.0, 7.0]])
    tensor = values[:, :, None].copy()

    FeatureBuilder.cs_rank_normalize_tensor(
        tensor, np.ones(values.shape, dtype=bool), FeatureRankTies.AVERAGE
    )

    assert_allclose(tensor[0, :, 0], [0.625, 0.25, np.nan, 0.625, 1.0])
    assert_allclose(tensor[1, :, 0], 0.6)


def test_a_constant_feature_does_not_pass_the_ic_threshold() -> None:
    target = np.random.default_rng(0).normal(size=200)
    x = np.column_stack([target, np.ones(200)])
    selector = SamplePreprocessor(PreprocessConfig(feature_selection="ic_threshold"))

    selector.fit(x, ["real", "constant"], target)

    assert selector.transform(x).shape == (200, 1)


def _single_head_key(trainer: MLTrainer, label_type: str, **replaced: object) -> str:
    return compute_model_version_hash(
        feature_spec_version=trainer._spec_hash,
        hyperparams={**fold_hash_hyperparams(trainer, _NAMES), **replaced},
        training_start="2021-06-01",
        training_end="2021-06-30",
        label_type=label_type,
    )


@pytest.mark.parametrize(
    ("label_type", "old_key"),
    [("cs_rank", "cs_rank"), ("residual_cs_rank", "residual_cs_rank_v2")],
)
def test_a_model_saved_under_the_old_label_key_loads_and_is_not_reused_as_new(
    tmp_path: Path, label_type: str, old_key: str
) -> None:
    trainer = _trainer(tmp_path, label_type=label_type)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 2))
    fold = FoldTrainer(trainer)
    model, _ = fold.train_booster(
        x,
        x[:, 0],
        list(pd.date_range("2021-01-01", periods=200, tz="UTC")),
        BoosterFit(objective="regression"),
    )
    old_version = _single_head_key(trainer, old_key)
    store: ModelStore = trainer._model_store
    store.save(old_version, model, {"label_type": label_type}, ModelSlot())

    loaded, metadata = store.load(old_version)
    new_version, _ = fold._fold_version(_FOLD_END, _NAMES)

    assert_array_equal(loaded.predict(x), model.predict(x))
    assert metadata["label_type"] == label_type
    assert new_version not in {_single_head_key(trainer, k) for k in (label_type, old_key)}
    assert not store.exists(new_version)


def test_only_runs_that_rank_get_a_new_model_version(tmp_path: Path) -> None:
    raw = _trainer(tmp_path, label_type="raw_return", cs_rank_normalize_features=False)
    ranked = _trainer(tmp_path, label_type="raw_return", cs_rank_normalize_features=True)

    raw_version, _ = FoldTrainer(raw)._fold_version(_FOLD_END, _NAMES)
    ranked_version, _ = FoldTrainer(ranked)._fold_version(_FOLD_END, _NAMES)

    assert raw_version == _single_head_key(raw, "raw_return", _cs_rank=False)
    assert ranked_version != _single_head_key(ranked, "raw_return", _cs_rank=True)
    assert "_cs_rank" not in multi_head_hash_hyperparams(raw, _NAMES)
    assert "_cs_rank" in multi_head_hash_hyperparams(ranked, _NAMES)
