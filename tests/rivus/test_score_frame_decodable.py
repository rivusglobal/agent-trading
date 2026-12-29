"""A score file that does not decode is blamed on the file; absent and good files pass."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.research.analysis import signal_store
from rivus.core.research.analysis.signal_store import (
    SIGNAL_PARQUET_SUFFIX,
    ScoreFrameCorruptError,
    require_decodable_score_frame,
)

STEM = "stem"


def _put(backend: LocalStorageBackend, data: bytes) -> None:
    backend.write_bytes(signal_store._signal_key(f"{STEM}{SIGNAL_PARQUET_SUFFIX}"), data)


def test_bytes_that_are_not_parquet_blame_the_file(tmp_path: Path) -> None:
    backend = LocalStorageBackend(tmp_path)
    _put(backend, b"not a parquet file")

    with pytest.raises(ScoreFrameCorruptError, match=STEM):
        require_decodable_score_frame(STEM, backend=backend)


def test_a_decodable_frame_and_an_absent_one_pass(tmp_path: Path) -> None:
    backend = LocalStorageBackend(tmp_path)
    require_decodable_score_frame(STEM, backend=backend)
    buffer = io.BytesIO()
    pd.DataFrame({"AAA": [1.0, 2.0]}).to_parquet(buffer)
    _put(backend, buffer.getvalue())

    require_decodable_score_frame(STEM, backend=backend)
