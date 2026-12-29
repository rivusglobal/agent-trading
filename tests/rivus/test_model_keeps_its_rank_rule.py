"""A stored model scores with the feature tie rule it was trained with."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

from rivus.core.contracts.portfolio import Portfolio
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.research.analysis.rank import average_ranks
from rivus.core.research.ml.booster_fit import BoosterFit
from rivus.core.research.ml.constant import RAW_OHLCV_FEATURE_NAMES
from rivus.core.research.ml.fold.trainer import FoldTrainer
from rivus.core.research.ml.model_alpha_family import MLModelAlphaFamily
from rivus.core.research.ml.model_store import ModelSlot, ModelStore
from rivus.core.research.ml.models.protocol import PredictionModel
from rivus.core.strategies.pipeline.books.ml_score_book import (
    MLScoreBookStrategy,
    RebalanceCadence,
)
from tests.rivus.test_ml_medmad_normalization import _InMemoryBarSource, _SyntheticBar
from tests.rivus.test_ml_rank_ties import _trainer

_IDS = [f"okx_perp:{i:02d}" for i in range(12)]
_NOW = datetime(2024, 3, 1, tzinfo=timezone.utc)
_RNG = np.random.default_rng(4)
_BAR = np.column_stack([_RNG.integers(0, 3, (12, 4)), np.full(12, 7.0)]).astype(float)


def _ctx(bar: np.ndarray) -> DataContext:
    def get_field(instrument_id: str, name: str, lookback: int) -> list[float]:
        assert lookback == 1
        return [float(bar[_IDS.index(instrument_id), RAW_OHLCV_FEATURE_NAMES.index(name)])]

    grid = SimpleNamespace(bar_frequency=Frequency.D_1)
    return cast(DataContext, SimpleNamespace(timestamp=_NOW, bar_grid=grid, get_field=get_field))


def _saved(tmp_path: Path, rank_rule: dict[str, object]) -> tuple[ModelStore, PredictionModel]:
    trainer = _trainer(tmp_path, instruments=_IDS, cs_rank_normalize_features=True)
    fold = FoldTrainer(trainer)
    x = _RNG.uniform(0, 1, (2000, 5))
    model, _ = fold.train_booster(
        x,
        x @ np.array([0.1, -0.2, 0.3, 0.1, 1.0]),
        list(pd.date_range("2018-01-01", periods=len(x), tz="UTC")),
        BoosterFit(objective="regression"),
    )
    metadata = {
        "feature_set": ["raw_ohlcv"],
        "instruments": _IDS,
        "dropped_instruments_for_coverage": [],
        "cs_rank_normalize_features": True,
        "feature_normalization": "none",
        **rank_rule,
    }
    store: ModelStore = trainer._model_store
    store.save("v1", model, metadata, ModelSlot())
    return store, model


def _family(store: ModelStore) -> MLModelAlphaFamily:
    return MLModelAlphaFamily("v1", _IDS, store, rebalance_bars=1)


def _scores(store: ModelStore, bar: np.ndarray) -> np.ndarray:
    panel = _family(store).compute(_ctx(bar))
    return np.array([panel[i]["ml_score"] for i in _IDS])


def _demeaned(model: PredictionModel, ranks: np.ndarray) -> np.ndarray:
    predictions = np.asarray(model.predict(ranks / len(_IDS)))
    return predictions - predictions.mean()


def _list_order_ranks(bar: np.ndarray) -> np.ndarray:
    return np.column_stack([column.argsort().argsort() + 1 for column in bar.T])


def test_a_model_saved_without_a_tie_rule_scores_ties_in_list_order(tmp_path: Path) -> None:
    store, model = _saved(tmp_path, {})

    assert_array_equal(_scores(store, _BAR), _demeaned(model, _list_order_ranks(_BAR)))


def test_a_newly_trained_model_scores_ties_with_their_average_rank(tmp_path: Path) -> None:
    trained = FoldTrainer(_trainer(tmp_path))._normalization_metadata()
    store, model = _saved(tmp_path, {"feature_rank_ties": trained["feature_rank_ties"]})
    averaged = np.column_stack([average_ranks(column) for column in _BAR.T])

    scores = _scores(store, _BAR)

    assert_array_equal(scores, _demeaned(model, averaged))
    assert not np.array_equal(scores, _demeaned(model, _list_order_ranks(_BAR)))


def test_an_unknown_tie_rule_is_refused(tmp_path: Path) -> None:
    store, _ = _saved(tmp_path, {"feature_rank_ties": "coin_toss"})

    with pytest.raises(ValueError, match="coin_toss"):
        _scores(store, _BAR)


class _ConstantModel:
    def __init__(self, value: float) -> None:
        self._value = value

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self._value)


def test_equal_predictions_open_no_position(tmp_path: Path) -> None:
    store, _ = _saved(tmp_path, {})
    _, metadata = store.load("v1")

    for value in np.random.default_rng(0).normal(0.0, 0.01, 20):
        constant = SimpleNamespace(load=lambda _version, v=value: (_ConstantModel(v), metadata))
        book = MLScoreBookStrategy(
            _IDS,
            cast(ModelStore, constant),
            model_version="v1",
            cadence=RebalanceCadence(rebalance_bars=1, primary_frequency="1d"),
            max_gross=Decimal("1"),
        )
        assert book.target_intents(_ctx(_BAR), Portfolio(_NOW, Decimal("100000"))) == []


def test_a_new_multi_head_model_records_its_rank_rule_in_every_document(tmp_path: Path) -> None:
    ids = _IDS[:4]
    days = pd.date_range("2021-01-01", periods=420, tz="UTC")  # a year must be covered
    heads = [
        {"name": name, "label_type": "cs_rank", "horizon_bars": bars, "weight": 0.5}
        for name, bars in (("fast", 1), ("slow", 3))
    ]
    trainer = _trainer(
        tmp_path,
        instruments=ids,
        multi_targets=heads,
        cs_rank_normalize_features=True,
        training_start="2021-01-01",
        training_end="2022-02-20",
        feature_end="2022-02-24",
        retrain_interval_bars=300,
        lgb_n_estimators=5,
    )
    path = 100.0 * np.exp(np.cumsum(_RNG.normal(0, 0.01, (4, 420)), axis=1))
    bars = {
        name: [
            _SyntheticBar(day.to_pydatetime(), *[Decimal(f"{price:.4f}")] * 4, Decimal("1000"))
            for day, price in zip(days, row, strict=True)
        ]
        for name, row in zip(ids, path, strict=True)
    }
    trainer._bar_source = _InMemoryBarSource(bars)

    version = next(v for v in trainer.train() if v)

    store: ModelStore = trainer._model_store
    documents = [store.load_metadata(version)]
    documents += [store.load(version, head_name=head["name"])[1] for head in heads]
    assert [d["feature_rank_ties"] for d in documents] == ["average"] * 3
