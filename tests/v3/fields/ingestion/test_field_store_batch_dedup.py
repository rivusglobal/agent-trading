"""Intra-batch deduplication and monotonicity invariants on FieldStore batch writes."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
from numpy.testing import assert_allclose

from rivus.core.market_data.catalog.field_definition import FieldCadence, FieldDefinition
from rivus.core.market_data.fields.constant import FIELD_PARQUET_TIMESTAMP_COL, UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.store import FieldStore, FieldStoreLocation
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.types import AlignmentPolicy

_UTC = timezone.utc
_FIELD = "test_external_metric"


def _make_store(tmp_path: Path) -> FieldStore:
    defn = FieldDefinition(
        name=_FIELD,
        cadence=FieldCadence.EVENT,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description="test external field for batch deduplication",
    )
    return FieldStore({defn.name: defn}, location=FieldStoreLocation(root=tmp_path / "fields"))


def _obs(day: int, value: float) -> FieldObservation:
    return FieldObservation(timestamp=datetime(2026, 1, day, 12, 0, tzinfo=_UTC), value=value)


def _parquet_timestamps(store: FieldStore, instrument_id: str) -> list[datetime]:
    path = store.series_path(_FIELD, instrument_id)
    frame = pd.read_parquet(path)
    stamps = pd.to_datetime(frame[FIELD_PARQUET_TIMESTAMP_COL], utc=True)
    return [ts.to_pydatetime() for ts in stamps]


@pytest.mark.parametrize("method", ["insert_missing_many", "append_newer_many"])
def test_identical_intra_batch_duplicates_collapse_without_entering_parquet(
    tmp_path: Path, method: str
) -> None:
    store = _make_store(tmp_path)
    writer = getattr(store, method)

    written = writer(
        "AAPL",
        _FIELD,
        [_obs(1, 10.0), _obs(1, 10.0), _obs(2, math.nan), _obs(2, math.nan), _obs(3, 30.0)],
    )

    assert written == 3
    stored = store.read_stored("AAPL", _FIELD)
    expected_ts = [
        datetime(2026, 1, 1, 12, 0, tzinfo=_UTC),
        datetime(2026, 1, 2, 12, 0, tzinfo=_UTC),
        datetime(2026, 1, 3, 12, 0, tzinfo=_UTC),
    ]
    assert [obs.timestamp for obs in stored] == expected_ts
    assert _parquet_timestamps(store, "AAPL") == expected_ts
    assert_allclose(stored[0].value, 10.0)
    assert math.isnan(stored[1].value)
    assert_allclose(stored[2].value, 30.0)


def test_insert_missing_many_older_only_deduplicates_identical_pre_head_batch(
    tmp_path: Path,
) -> None:
    store = _make_store(tmp_path)
    assert store.append_newer_many("AAPL", _FIELD, [_obs(10, 100.0)]) == 1

    inserted = store.insert_missing_many(
        "AAPL",
        _FIELD,
        [_obs(5, 50.0), _obs(5, 50.0), _obs(12, 120.0), _obs(12, 120.0)],
        older_only=True,
    )

    assert inserted == 1
    stored = store.read_stored("AAPL", _FIELD)
    assert [obs.timestamp.day for obs in stored] == [5, 10]
    assert_allclose([obs.value for obs in stored], [50.0, 100.0])


@pytest.mark.parametrize("method", ["insert_missing_many", "append_newer_many"])
@pytest.mark.parametrize(
    ("first_val", "second_val"),
    [
        (10.0, 10.5),
        (10.0, math.nan),
        (math.nan, 10.0),
        (math.inf, -math.inf),
    ],
)
def test_conflicting_intra_batch_duplicates_fail_loudly_and_write_nothing(
    tmp_path: Path, method: str, first_val: float, second_val: float
) -> None:
    store = _make_store(tmp_path)
    writer = getattr(store, method)

    with pytest.raises(ValueError, match="Conflicting duplicate timestamp"):
        writer("AAPL", _FIELD, [_obs(1, first_val), _obs(1, second_val)])

    assert not store.series_exists(_FIELD, "AAPL")


@pytest.mark.parametrize("method", ["insert_missing_many", "append_newer_many"])
def test_conflicting_intra_batch_duplicate_at_existing_timestamp_still_fails_loudly(
    tmp_path: Path, method: str
) -> None:
    store = _make_store(tmp_path)
    assert store.append_newer_many("AAPL", _FIELD, [_obs(10, 1.0)]) == 1
    writer = getattr(store, method)

    with pytest.raises(ValueError, match="Conflicting duplicate timestamp"):
        writer("AAPL", _FIELD, [_obs(10, 1.0), _obs(10, 2.0), _obs(20, 3.0)])

    stored = store.read_stored("AAPL", _FIELD)
    assert [obs.timestamp.day for obs in stored] == [10]
    assert_allclose([obs.value for obs in stored], [1.0])


@pytest.mark.parametrize("method", ["insert_missing_many", "append_newer_many"])
@pytest.mark.parametrize(
    "batch",
    [
        [_obs(5, 1.0), _obs(3, 2.0)],
        [_obs(1, 1.0), _obs(3, 3.0), _obs(1, 1.0)],
        [_obs(1, 1.0), _obs(3, 3.0), _obs(1, 9.0)],
    ],
)
def test_out_of_order_batch_fails_loudly_and_preserves_existing_series(
    tmp_path: Path, method: str, batch: list[FieldObservation]
) -> None:
    store = _make_store(tmp_path)
    assert store.append_newer_many("AAPL", _FIELD, [_obs(10, 100.0)]) == 1
    writer = getattr(store, method)

    with pytest.raises(ValueError, match="Out-of-order"):
        writer("AAPL", _FIELD, batch)

    stored = store.read_stored("AAPL", _FIELD)
    assert [obs.timestamp.day for obs in stored] == [10]
    assert_allclose([obs.value for obs in stored], [100.0])


def test_stored_rows_remain_authoritative_against_clean_incoming_batches(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    assert store.append_newer_many("AAPL", _FIELD, [_obs(10, 1.0), _obs(20, 2.0)]) == 2

    assert store.insert_missing_many("AAPL", _FIELD, [_obs(5, 5.0), _obs(10, 99.0)]) == 1
    assert store.append_newer_many("AAPL", _FIELD, [_obs(20, 88.0), _obs(25, 25.0)]) == 1

    stored = store.read_stored("AAPL", _FIELD)
    assert [obs.timestamp.day for obs in stored] == [5, 10, 20, 25]
    assert_allclose([obs.value for obs in stored], [5.0, 1.0, 2.0, 25.0])
