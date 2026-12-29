"""A cached pair correlation counts only while both signals are the ones it was measured on."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.infra.storage.alpha_identity import OwnerSegment, owned_alpha_storage_id
from rivus.core.research.analysis.signal_pair_correlation_store import SignalPairCorrelationStore
from rivus.core.research.analysis.signal_pair_correlation_summary_adapter import (
    summary_object_key,
)
from rivus.core.research.analysis.signal_store import (
    load_signal_score_frame,
    signal_artifact_key,
)

_OWNER = OwnerSegment.from_user_id("owner-1")
_WV = "wv"


def _stem(alpha_id: str) -> str:
    return owned_alpha_storage_id(owner=_OWNER, worldview_id=_WV, alpha_id=alpha_id)


def _write_signal(backend: LocalStorageBackend, alpha_id: str, sign: float) -> None:
    index = pd.date_range("2026-01-01", periods=40, freq="D", tz="UTC")
    values = sign * np.outer(np.arange(40.0), np.arange(1.0, 7.0))
    buffer = io.BytesIO()
    pd.DataFrame(values, index=index, columns=list("abcdef")).to_parquet(buffer)
    backend.write_bytes(
        signal_artifact_key(owner=_OWNER, worldview_id=_WV, alpha_id=alpha_id), buffer.getvalue()
    )


def _pair(backend: LocalStorageBackend) -> float | None:
    """One selection: a fresh store that preloads the cache, as the pool correlator does."""
    store = SignalPairCorrelationStore(backend=backend)
    return store.get_or_compute_pair(
        _stem("a"),
        _stem("b"),
        lambda stem: load_signal_score_frame(stem, backend=backend),
        known_pairs=store.load_cached_pairs(owner=_OWNER, worldview_id=_WV),
    ).corr


def test_a_rewritten_signal_gets_a_fresh_correlation(tmp_path) -> None:
    backend = LocalStorageBackend(str(tmp_path))
    _write_signal(backend, "a", 1.0)
    _write_signal(backend, "b", 1.0)
    assert _pair(backend) == pytest.approx(1.0)
    store = SignalPairCorrelationStore(backend=backend)
    measured = store.load_cached_pairs(owner=_OWNER, worldview_id=_WV).popitem()[1]
    store.write_target_summary(_stem("a"), {_stem("b"): measured})
    assert SignalPairCorrelationStore(backend=backend).read_target_summary(_stem("a"))

    _write_signal(backend, "b", -1.0)

    assert SignalPairCorrelationStore(backend=backend).read_target_summary(_stem("a")) == {}
    assert _pair(backend) == pytest.approx(-1.0)


def test_an_unchanged_signal_is_not_measured_again(tmp_path) -> None:
    backend = LocalStorageBackend(str(tmp_path))
    _write_signal(backend, "a", 1.0)
    _write_signal(backend, "b", 1.0)
    _pair(backend)

    def _no_load(stem: str) -> pd.DataFrame:
        raise AssertionError(f"{stem} was loaded again")

    store = SignalPairCorrelationStore(backend=backend)
    assert store.get_or_compute_pair(_stem("a"), _stem("b"), _no_load).corr == pytest.approx(1.0)


def test_a_rewrite_between_the_first_load_and_the_measure_is_not_kept(tmp_path) -> None:
    """The /correlations job on an empty cache reads the target before it measures any pair."""
    backend = LocalStorageBackend(str(tmp_path))
    _write_signal(backend, "a", 1.0)
    _write_signal(backend, "b", 1.0)
    store = SignalPairCorrelationStore(backend=backend)
    store.load_cached_pairs(owner=_OWNER, worldview_id=_WV)
    old_a = load_signal_score_frame(_stem("a"), backend=backend)

    _write_signal(backend, "a", -1.0)
    store.get_or_compute_pair(
        _stem("a"),
        _stem("b"),
        lambda stem: (
            old_a if stem == _stem("a") else load_signal_score_frame(stem, backend=backend)
        ),
    )

    assert _pair(backend) == pytest.approx(-1.0)


def test_an_entry_stored_without_write_times_is_measured_again(tmp_path) -> None:
    backend = LocalStorageBackend(str(tmp_path))
    _write_signal(backend, "a", 1.0)
    _write_signal(backend, "b", 1.0)
    old = SignalPairCorrelationStore(backend=backend)
    entry = {"corr": 0.3, "schema": 4}
    old._write_json(old.pair_key(_stem("a"), _stem("b")), entry)
    old._write_json(
        summary_object_key(_stem("a")),
        {"pairs": {_stem("b"): [0.3, None, None]}, "schema": 4},
    )

    assert SignalPairCorrelationStore(backend=backend).read_target_summary(_stem("a")) == {}
    assert _pair(backend) == pytest.approx(1.0)
