"""Regression tests for MedMAD feature normalization and sample scaling."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.infra.storage.alpha_identity import OwnerSegment, alpha_feature_name
from rivus.core.infra.wire_adapter import JsonMapping
from rivus.core.research.ml.constant import MEDMAD_ROLL_CAP
from rivus.core.research.ml.feature.builder import FeatureBuilder
from rivus.core.research.ml.model_alpha_family import MLModelAlphaFamily
from rivus.core.research.ml.model_store import ModelStore
from rivus.core.research.ml.preprocessing import PreprocessConfig, SamplePreprocessor
from rivus.core.research.ml.trainer import MLTrainer

_OWNER = "test-owner"
_WORLDVIEW = "crypto-test-1d"
_INSTRUMENTS = [
    "okx_perp:BTC-USDT-SWAP",
    "okx_perp:ETH-USDT-SWAP",
    "okx_perp:SOL-USDT-SWAP",
    "okx_perp:XRP-USDT-SWAP",
    "okx_perp:DOGE-USDT-SWAP",
]


@dataclass(frozen=True)
class _SyntheticBar:
    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal


class _InMemoryBarSource:
    def __init__(self, bars_by_instrument: Dict[str, List[_SyntheticBar]]) -> None:
        self._bars = bars_by_instrument

    def available_range(
        self, instrument_id: str, frequency: str
    ) -> Optional[Tuple[datetime, datetime]]:
        del frequency
        bars = self._bars.get(instrument_id)
        if not bars:
            return None
        return bars[0].timestamp, bars[-1].timestamp

    def fetch_bars_from_cache(
        self,
        instrument_id: str,
        frequency: str,
        start: datetime,
        end: datetime,
    ) -> List[_SyntheticBar]:
        del frequency
        return [b for b in self._bars.get(instrument_id, []) if start <= b.timestamp <= end]

    def hydrate(
        self,
        instrument_id: str,
        frequency: str,
        start: datetime,
        end: datetime,
    ) -> None:
        del instrument_id, frequency, start, end


class _UnusedSourceReader:
    def read_alpha_source_version_metadata(
        self, *, source_ref: str, owner_user_id: str
    ) -> JsonMapping:
        raise AssertionError(
            f"unexpected read_alpha_source_version_metadata: {source_ref} ({owner_user_id})"
        )

    def materialize_alpha_source_version(
        self, *, source_ref: str, owner_user_id: str, expected_code_hash: str
    ) -> str:
        raise AssertionError(
            "unexpected materialize_alpha_source_version: "
            f"{source_ref} ({owner_user_id}, {expected_code_hash})"
        )


def _build_synthetic_bars(timestamps: pd.DatetimeIndex) -> Dict[str, List[_SyntheticBar]]:
    rng = np.random.default_rng(1118)
    bars: Dict[str, List[_SyntheticBar]] = {}
    for inst_idx, inst in enumerate(_INSTRUMENTS):
        returns = rng.normal(0.0002 * (inst_idx - 2), 0.01, size=len(timestamps))
        prices = 100.0 * np.exp(np.cumsum(returns))
        inst_bars: List[_SyntheticBar] = []
        for ts, px in zip(timestamps, prices, strict=True):
            d_px = Decimal(f"{float(px):.4f}")
            inst_bars.append(
                _SyntheticBar(
                    timestamp=ts.to_pydatetime(),
                    open=d_px,
                    high=d_px,
                    low=d_px,
                    close=d_px,
                    volume=Decimal("1000"),
                )
            )
        bars[inst] = inst_bars
    return bars


def _write_alpha_pool_signals(
    backend: LocalStorageBackend, timestamps: pd.DatetimeIndex
) -> List[dict]:
    """Create 3 alpha signals: normal noisy, zero-MAD thresholded spikes, and sparse-NaN."""
    rng = np.random.default_rng(2026)
    owner_seg = str(OwnerSegment.from_user_id(_OWNER))
    entries: List[dict] = []

    specs = ("alpha-noisy", "alpha-zero-mad-spikes", "alpha-sparse-nan")
    for idx, alpha_id in enumerate(specs):
        data: Dict[str, np.ndarray] = {}
        for inst_i, inst in enumerate(_INSTRUMENTS):
            if alpha_id == "alpha-noisy":
                vals = rng.normal(0.0, 1.0, size=len(timestamps))
                vals[60] = 500.0
                vals[120] = -400.0
            elif alpha_id == "alpha-zero-mad-spikes":
                vals = np.zeros(len(timestamps), dtype=np.float64)
                vals[::17] = (inst_i - 2) * 1.5 + 0.5
            else:
                vals = rng.normal(0.1 * (inst_i - 2), 0.5, size=len(timestamps))
                vals[::11] = np.nan
            data[inst] = vals
        frame = pd.DataFrame(data, index=timestamps)
        stem = f"signals/{owner_seg}/{_WORLDVIEW}/{alpha_id}"
        buf = io.BytesIO()
        frame.to_parquet(buf, index=True)
        backend.write_bytes(f"{stem}.parquet", buf.getvalue())
        entries.append(
            {
                "alpha_id": alpha_id,
                "worldview_id": _WORLDVIEW,
                "ic": 0.05 - 0.01 * idx,
                "signal_store_path": f"{stem}.parquet",
            }
        )
    return entries


def test_medmad_clip_series_exact_bounds_and_zero_mad_noop() -> None:
    zero_mad = np.array([2.0, 2.0, 2.0, 2.0, 100.0, 2.0], dtype=np.float64)
    np.testing.assert_allclose(
        FeatureBuilder.medmad_clip_series(zero_mad, clip_factor=3.0, roll_cap=4),
        zero_mad,
    )

    series = np.array([1.0, 2.0, 3.0, 4.0, 100.0, np.nan, -100.0], dtype=np.float64)
    clipped = FeatureBuilder.medmad_clip_series(series, clip_factor=3.0, roll_cap=4)
    med = 2.5
    mad = 1.0
    smad = 1.4826 * mad
    np.testing.assert_allclose(clipped[4], med + 3.0 * smad, rtol=1e-12)
    assert np.isnan(clipped[5])
    # Prior 4 finite values before -100.0 are [2.0, 3.0, 4.0, 100.0]: median=3.5, MAD=1.0.
    np.testing.assert_allclose(clipped[6], 3.5 - 3.0 * smad, rtol=1e-12)


@pytest.mark.parametrize("scaling", ["medmad", "zscore"])
def test_sample_preprocessor_handles_all_nan_zero_mad_and_sub_epsilon_columns(
    scaling: str,
) -> None:
    x = np.array(
        [
            [np.nan, 4.0, 1.0, 0.0],
            [np.nan, 4.0, 1.0 + 1e-16, 1.0],
            [np.nan, 4.0, 1.0 - 1e-16, 2.0],
            [np.nan, 4.0, 1.0, 3.0],
            [np.nan, 4.0, 1.0, 4.0],
        ],
        dtype=np.float64,
    )
    pp = SamplePreprocessor(PreprocessConfig(scaling=scaling, clip=3.0))
    pp.fit(x, ["all_nan", "const", "sub_eps", "normal"])

    payload = pp.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    restored = SamplePreprocessor.from_dict(json.loads(encoded), PreprocessConfig(scaling=scaling))

    probe = np.array([[0.5, 4.0, 1.0 + 1e-6, 100.0]], dtype=np.float64)
    transformed = restored.transform(probe)
    assert np.all(np.isfinite(transformed))
    np.testing.assert_allclose(transformed[0, 0], 0.5, rtol=1e-12)
    np.testing.assert_allclose(transformed[0, 1], 0.0, rtol=1e-12)
    # Sub-epsilon jitter column must NOT divide by ~1e-16 and saturate at +3.0.
    np.testing.assert_allclose(transformed[0, 2], 1e-6, rtol=1e-9)
    np.testing.assert_allclose(transformed[0, 3], 3.0, rtol=1e-12)


def test_sample_preprocessor_auto_scaling_handles_zero_mad_fat_tailed_column() -> None:
    # >50% zeros with one large spike + sub-epsilon jitter: FeatureScalePolicy picks "medmad"
    # (std > 1e-12, outlier/kurtosis high) while MAD is ~1e-16.
    col_zero_mad = np.array(
        [0.0, 1e-16, -1e-16, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0], dtype=np.float64
    )
    col_normal = np.linspace(-2.0, 2.0, 10, dtype=np.float64)
    x = np.column_stack([col_zero_mad, col_normal])

    pp = SamplePreprocessor(PreprocessConfig(scaling="auto", clip=3.0))
    pp.fit(x, ["sparse_spike", "normal"])
    transformed = pp.transform(np.array([[0.25, 0.0]], dtype=np.float64))

    assert np.all(np.isfinite(transformed))
    np.testing.assert_allclose(transformed[0, 0], 0.25, rtol=1e-12)


@pytest.mark.parametrize("model_backend", ["lightgbm", "double_ensemble"])
def test_ml_trainer_medmad_lookback_1_alpha_pool_raw_return_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_backend: str,
) -> None:
    backend = LocalStorageBackend(tmp_path)
    monkeypatch.setattr("rivus.core.market_data.paths.get_storage_backend", lambda: backend)

    # 420 days of 1d bars (> MIN_TRAINING_WINDOW_COVERAGE_DAYS = 364).
    start_dt = datetime(2023, 1, 1, tzinfo=timezone.utc)
    n_bars = 420
    timestamps = pd.DatetimeIndex(
        [start_dt + timedelta(days=d) for d in range(n_bars)], name="timestamp"
    )
    bars_by_inst = _build_synthetic_bars(timestamps)
    entries = _write_alpha_pool_signals(backend, timestamps)

    config = {
        "user_id": _OWNER,
        "worldview_id": _WORLDVIEW,
        "instruments": list(_INSTRUMENTS),
        "feature_set": ["alpha_pool"],
        "alpha_pool_entries": entries,
        "alpha_signal_ids": [e["alpha_id"] for e in entries],
        "lookbacks": 1,
        "bar_frequency": "1d",
        "feature_start": start_dt.date().isoformat(),
        "feature_end": (timestamps[-1] + timedelta(days=2)).date().isoformat(),
        "training_start": start_dt.date().isoformat(),
        "training_end": timestamps[-1].date().isoformat(),
        "label_type": "raw_return",
        "label_horizon_bars": 1,
        "retrain_schedule": "bars",
        "retrain_interval_bars": 120,
        "train_window_policy": "expanding",
        "min_train_samples": 100,
        "feature_normalization": "medmad",
        "feature_normalization_clip": 3.0,
        "sample_scaling": "auto",
        "model_backend": model_backend,
        "lgb_n_estimators": 8,
        "lgb_learning_rate": 0.1,
        "lgb_max_depth": 3,
        "lgb_num_leaves": 7,
        "lgb_feature_fraction": 1.0,
        "lgb_bagging_fraction": 1.0,
        "require_validation_metrics": True,
        "_model_store_backend": backend,
    }

    trainer = MLTrainer(
        config,
        bar_source=_InMemoryBarSource(bars_by_inst),
        source_reader=_UnusedSourceReader(),
    )
    versions, fold_diags = trainer.train(capture_diagnostics=True)

    assert len(versions) == len(_INSTRUMENTS)
    assert len(set(versions)) == 1
    assert len(fold_diags) >= 2
    assert any(np.isfinite(d.val_ic) for d in fold_diags)

    store = ModelStore(user_id=_OWNER, worldview_id=_WORLDVIEW, backend=backend)
    meta = store.load_metadata(versions[0])
    assert meta["feature_normalization"] == "medmad"
    assert meta["feature_normalization_clip"] == 3.0
    assert meta["lookbacks"] == 1
    assert meta["model_backend"] == model_backend

    # Verify the saved MedMAD preprocessor metadata is clean JSON with finite parameters.
    assert json.dumps(meta["preprocessor"], allow_nan=False)

    # Verify MLModelAlphaFamily replays the same MedMAD roll-cap window cleanly on lookback=1 model.
    alpha_col = alpha_feature_name(_WORLDVIEW, "alpha-noisy", prefix="alpha_")
    assert alpha_col in meta["feature_names"]
    family = MLModelAlphaFamily(
        model_version=versions[0],
        instruments=list(_INSTRUMENTS),
        model_store=store,
        rebalance_bars=1,
    )
    family._ensure_loaded()
    assert family._feature_normalization.value == "medmad"
    assert MEDMAD_ROLL_CAP == 50
