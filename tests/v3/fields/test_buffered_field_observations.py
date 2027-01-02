"""Tests for buffered field-observation writes, read-through, and atomic batch flush."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest
from numpy.testing import assert_allclose

from rivus.core.contracts.portfolio import Portfolio
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.catalog.field_definition import FieldCadence, FieldDefinition
from rivus.core.market_data.fields.constant import (
    FIELD_PARQUET_TIMESTAMP_COL,
    FIELD_PARQUET_VALUE_COL,
    UNBOUNDED_CARRY,
)
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.fields.field import series_writer
from rivus.core.market_data.fields.field import store as store_mod
from rivus.core.market_data.fields.field.series_view import ExternalViews
from rivus.core.market_data.fields.field.series_writer import (
    FieldObservationBuffer,
    FieldSeriesFlushError,
    write_series_file,
)
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.types import AlignmentPolicy
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.run_spec import RunSpec
from rivus.core.trading.engine.trading_engine import EngineAttachments, TradingEngine

_UTC = timezone.utc
_T0 = datetime(2026, 6, 1, 12, 0, tzinfo=_UTC)


def _ts(offset_seconds: int) -> datetime:
    return _T0 + timedelta(seconds=offset_seconds)


def _obs(offset_seconds: int, value: float) -> FieldObservation:
    return FieldObservation(timestamp=_ts(offset_seconds), value=value)


def _definition(name: str) -> FieldDefinition:
    return FieldDefinition(
        name=name,
        cadence=FieldCadence.EVENT,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description=f"buffered write test field {name}",
    )


def _make_store(
    tmp_path: Path,
    field_names: tuple[str, ...],
    *,
    observation_buffer: FieldObservationBuffer | None = None,
    frozen_history: bool = False,
    root: Path | None = None,
) -> FieldStore:
    defs = {name: _definition(name) for name in field_names}
    return FieldStore(
        defs,
        location=FieldStoreLocation(root=root if root is not None else tmp_path / "fields"),
        policy=FieldSeriesPolicy(
            frozen_history=frozen_history,
            observation_buffer=observation_buffer,
        ),
    )


class _NoopStrategy:
    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        del ctx, portfolio
        return []


def _count_writes(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    writes: list[Path] = []
    real_write = series_writer.write_series_file

    def tracked_write(path: Path, derive: series_writer.DeriveFrame) -> bool:
        writes.append(path)
        return real_write(path, derive)

    monkeypatch.setattr(series_writer, "write_series_file", tracked_write)
    monkeypatch.setattr(store_mod, "write_series_file", tracked_write)
    return writes


def test_burst_of_30_appends_writes_zero_files_until_flush_then_one_per_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writes = _count_writes(monkeypatch)
    field_names = ("metric_a", "metric_b", "metric_c")
    buf = FieldObservationBuffer()
    store = _make_store(tmp_path, field_names, observation_buffer=buf)

    for step in range(10):
        for idx, field_name in enumerate(field_names):
            store.append("INST_1", field_name, _obs(step * 10 + idx, float(step * 100 + idx)))

    assert writes == []
    assert store.pending_observation_count() == 30
    for field_name in field_names:
        assert not store.series_path(field_name, "INST_1").exists()
        assert store.series_exists(field_name, "INST_1")

    result = store.flush_observations()
    assert len(result.flushed_paths) == 3
    assert result.rows_written == 30
    assert len(writes) == 3
    assert len({p.resolve() for p in writes}) == 3
    assert store.pending_observation_count() == 0

    for idx, field_name in enumerate(field_names):
        stored = store.read_stored("INST_1", field_name)
        assert len(stored) == 10
        assert_allclose(
            [o.value for o in stored],
            [float(step * 100 + idx) for step in range(10)],
        )


def test_read_through_merges_disk_and_pending_with_overwrite_and_sort_semantics(
    tmp_path: Path,
) -> None:
    path = tmp_path / "fields" / "metric_a" / "INST_1.parquet"
    seed = pd.DataFrame(
        {
            FIELD_PARQUET_TIMESTAMP_COL: pd.to_datetime([_ts(10), _ts(30)], utc=True),
            FIELD_PARQUET_VALUE_COL: [1.0, 3.0],
        }
    )
    assert write_series_file(path, lambda _existing: seed)

    buf = FieldObservationBuffer()
    buf.append(path, _obs(20, 2.0), field_name="metric_a", root=tmp_path / "fields")
    buf.append(path, _obs(30, 30.0), field_name="metric_a", root=tmp_path / "fields")
    buf.append(path, _obs(5, 0.5), field_name="metric_a", root=tmp_path / "fields")
    buf.append(path, _obs(20, 20.0), field_name="metric_a", root=tmp_path / "fields")

    frame = buf.read_frame(path)
    assert frame is not None
    assert [ts.to_pydatetime() for ts in frame[FIELD_PARQUET_TIMESTAMP_COL]] == [
        _ts(5),
        _ts(10),
        _ts(20),
        _ts(30),
    ]
    assert_allclose(frame[FIELD_PARQUET_VALUE_COL].to_numpy(), [0.5, 1.0, 20.0, 30.0])

    on_disk_before = series_writer.read_series_frame(path)
    assert on_disk_before is not None
    assert_allclose(on_disk_before[FIELD_PARQUET_VALUE_COL].to_numpy(), [1.0, 3.0])

    buf.flush()
    assert buf.pending_count() == 0
    on_disk_after = series_writer.read_series_frame(path)
    assert on_disk_after is not None
    assert [ts.to_pydatetime() for ts in on_disk_after[FIELD_PARQUET_TIMESTAMP_COL]] == [
        _ts(5),
        _ts(10),
        _ts(20),
        _ts(30),
    ]
    assert_allclose(on_disk_after[FIELD_PARQUET_VALUE_COL].to_numpy(), [0.5, 1.0, 20.0, 30.0])
    after_read = buf.read_frame(path)
    assert after_read is not None
    assert_allclose(after_read[FIELD_PARQUET_VALUE_COL].to_numpy(), [0.5, 1.0, 20.0, 30.0])


def test_read_through_sees_updates_during_in_progress_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "fields" / "metric_a" / "INST_1.parquet"
    buf = FieldObservationBuffer()
    buf.append(path, _obs(10, 1.0), field_name="metric_a", root=tmp_path / "fields")

    entered = threading.Event()
    release = threading.Event()
    real_write = series_writer.write_series_file

    def blocking_write(target: Path, derive: series_writer.DeriveFrame) -> bool:
        entered.set()
        assert release.wait(timeout=5.0)
        return real_write(target, derive)

    monkeypatch.setattr(series_writer, "write_series_file", blocking_write)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(buf.flush)
        assert entered.wait(timeout=5.0)

        # Appends during the in-progress flush must not block and must appear on read-through.
        buf.append(path, _obs(20, 2.0), field_name="metric_a", root=tmp_path / "fields")
        buf.append(path, _obs(10, 10.0), field_name="metric_a", root=tmp_path / "fields")

        mid_frame = buf.read_frame(path)
        assert mid_frame is not None
        assert [ts.to_pydatetime() for ts in mid_frame[FIELD_PARQUET_TIMESTAMP_COL]] == [
            _ts(10),
            _ts(20),
        ]
        assert_allclose(mid_frame[FIELD_PARQUET_VALUE_COL].to_numpy(), [10.0, 2.0])

        release.set()
        future.result(timeout=5.0)

    # First flush committed t=10 (1.0); newer concurrent entries remain buffered.
    assert buf.pending_count() == 2
    after_first = buf.read_frame(path)
    assert after_first is not None
    assert_allclose(after_first[FIELD_PARQUET_VALUE_COL].to_numpy(), [10.0, 2.0])

    buf.flush()
    assert buf.pending_count() == 0
    on_disk = series_writer.read_series_frame(path)
    assert on_disk is not None
    assert_allclose(on_disk[FIELD_PARQUET_VALUE_COL].to_numpy(), [10.0, 2.0])


def test_failed_atomic_write_retains_entries_and_retry_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "fields"
    good_path = root / "metric_good" / "INST_1.parquet"
    bad_path = root / "metric_bad" / "INST_1.parquet"
    seed = pd.DataFrame(
        {
            FIELD_PARQUET_TIMESTAMP_COL: pd.to_datetime([_ts(1)], utc=True),
            FIELD_PARQUET_VALUE_COL: [99.0],
        }
    )
    assert write_series_file(bad_path, lambda _existing: seed)

    buf = FieldObservationBuffer()
    buf.append(good_path, _obs(10, 1.0), field_name="metric_good", root=root)
    buf.append(bad_path, _obs(10, 2.0), field_name="metric_bad", root=root)

    should_fail = [True]
    real_write = series_writer.write_series_file

    def flaky_write(target: Path, derive: series_writer.DeriveFrame) -> bool:
        if target.resolve() == bad_path.resolve() and should_fail[0]:
            raise OSError("simulated atomic replace failure")
        return real_write(target, derive)

    monkeypatch.setattr(series_writer, "write_series_file", flaky_write)

    with pytest.raises(FieldSeriesFlushError) as exc_info:
        buf.flush()

    assert len(exc_info.value.failed) == 1
    assert exc_info.value.failed[0][0].resolve() == bad_path.resolve()
    assert good_path.resolve() in {p.resolve() for p in exc_info.value.flushed_paths}
    assert buf.pending_count() == 1
    assert buf.pending_paths() == (bad_path.resolve(),)

    # On-disk parquet for the failed file must remain intact.
    bad_on_disk = series_writer.read_series_frame(bad_path)
    assert bad_on_disk is not None
    assert_allclose(bad_on_disk[FIELD_PARQUET_VALUE_COL].to_numpy(), [99.0])

    # Retry succeeds and clears buffer without rewriting the already-flushed file.
    should_fail[0] = False
    retry_result = buf.flush()
    assert retry_result.flushed_paths == (bad_path.resolve(),)
    assert buf.pending_count() == 0

    bad_after = series_writer.read_series_frame(bad_path)
    assert bad_after is not None
    assert_allclose(bad_after[FIELD_PARQUET_VALUE_COL].to_numpy(), [99.0, 2.0])


def test_failed_flush_preserves_order_with_concurrent_appends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "fields" / "metric_a" / "INST_1.parquet"
    buf = FieldObservationBuffer()
    buf.append(path, _obs(10, 1.0), field_name="metric_a", root=tmp_path / "fields")

    entered = threading.Event()
    release = threading.Event()
    real_write = series_writer.write_series_file

    def fail_after_gate(target: Path, derive: series_writer.DeriveFrame) -> bool:
        entered.set()
        assert release.wait(timeout=5.0)
        raise OSError("boom")

    monkeypatch.setattr(series_writer, "write_series_file", fail_after_gate)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(buf.flush)
        assert entered.wait(timeout=5.0)

        # Concurrent overwrite of the same timestamp must still win over the failed older entry.
        buf.append(path, _obs(10, 2.0), field_name="metric_a", root=tmp_path / "fields")
        buf.append(path, _obs(20, 3.0), field_name="metric_a", root=tmp_path / "fields")

        release.set()
        with pytest.raises(FieldSeriesFlushError):
            future.result(timeout=5.0)

    monkeypatch.setattr(series_writer, "write_series_file", real_write)
    buf.flush()
    final_frame = series_writer.read_series_frame(path)
    assert final_frame is not None
    assert [ts.to_pydatetime() for ts in final_frame[FIELD_PARQUET_TIMESTAMP_COL]] == [
        _ts(10),
        _ts(20),
    ]
    assert_allclose(final_frame[FIELD_PARQUET_VALUE_COL].to_numpy(), [2.0, 3.0])


def _assert_reader_monotonic(
    buf: FieldObservationBuffer,
    paths: list[Path],
    stop_flag: threading.Event,
) -> None:
    while not stop_flag.is_set():
        for target in paths:
            frame = buf.read_frame(target)
            if frame is not None and len(frame) > 1:
                assert frame[FIELD_PARQUET_TIMESTAMP_COL].is_monotonic_increasing


def _run_flusher(buf: FieldObservationBuffer, stop_flag: threading.Event) -> None:
    while not stop_flag.is_set():
        buf.flush()
        time.sleep(0.001)


def _run_writer(
    buf: FieldObservationBuffer,
    paths: list[Path],
    root: Path,
    worker_id: int,
) -> None:
    for seq in range(50):
        offset = worker_id * 1000 + seq
        target = paths[seq % len(paths)]
        buf.append(
            target,
            _obs(offset, float(offset)),
            field_name=target.parent.name,
            root=root,
        )
        if seq % 7 == 0:
            time.sleep(0.0005)


def test_concurrent_appends_reads_and_flushes_lose_zero_observations(tmp_path: Path) -> None:
    root = tmp_path / "fields"
    paths = [root / f"metric_{i}" / "INST_1.parquet" for i in range(4)]
    buf = FieldObservationBuffer()
    stop_flag = threading.Event()

    with ThreadPoolExecutor(max_workers=6) as pool:
        writer_futures = [pool.submit(_run_writer, buf, paths, root, w) for w in range(4)]
        reader_future = pool.submit(_assert_reader_monotonic, buf, paths, stop_flag)
        flusher_future = pool.submit(_run_flusher, buf, stop_flag)
        for fut in writer_futures:
            fut.result(timeout=10.0)
        stop_flag.set()
        reader_future.result(timeout=10.0)
        flusher_future.result(timeout=10.0)

    buf.flush()
    assert buf.pending_count() == 0

    all_values: set[int] = set()
    for target in paths:
        frame = series_writer.read_series_frame(target)
        assert frame is not None
        assert frame[FIELD_PARQUET_TIMESTAMP_COL].is_monotonic_increasing
        all_values.update(int(v) for v in frame[FIELD_PARQUET_VALUE_COL])

    expected = {w * 1000 + seq for w in range(4) for seq in range(50)}
    assert all_values == expected


def test_empty_flush_is_idempotent_with_zero_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writes = _count_writes(monkeypatch)
    buf = FieldObservationBuffer()
    store = _make_store(tmp_path, ("metric_a",), observation_buffer=buf)

    res1 = buf.flush()
    res2 = store.flush_observations()
    assert res1.flushed_paths == ()
    assert res1.rows_written == 0
    assert res2.flushed_paths == ()
    assert res2.rows_written == 0
    assert writes == []


def test_scoped_flush_by_field_and_root(tmp_path: Path) -> None:
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    p_a1 = root_a / "metric_x" / "I1.parquet"
    p_a2 = root_a / "metric_y" / "I1.parquet"
    p_b1 = root_b / "metric_x" / "I1.parquet"

    buf = FieldObservationBuffer()
    buf.append(p_a1, _obs(1, 1.0), field_name="metric_x", root=root_a)
    buf.append(p_a2, _obs(1, 2.0), field_name="metric_y", root=root_a)
    buf.append(p_b1, _obs(1, 3.0), field_name="metric_x", root=root_b)

    res_field = buf.flush(field_name="metric_x")
    assert {p.resolve() for p in res_field.flushed_paths} == {p_a1.resolve(), p_b1.resolve()}
    assert p_a1.exists()
    assert p_b1.exists()
    assert not p_a2.exists()
    assert buf.pending_count() == 1

    res_root = buf.flush(root=root_a)
    assert res_root.flushed_paths == (p_a2.resolve(),)
    assert p_a2.exists()
    assert buf.pending_count() == 0


def test_unbuffered_store_preserves_immediate_parquet_write_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writes = _count_writes(monkeypatch)
    store = _make_store(tmp_path, ("metric_a",))
    store.append("INST_1", "metric_a", _obs(10, 4.25))

    assert len(writes) == 1
    assert store.series_path("metric_a", "INST_1").exists()
    assert store.pending_observation_count() == 0
    stored = store.read_stored("INST_1", "metric_a")
    assert_allclose([o.value for o in stored], [4.25])


def test_engine_append_field_observation_buffers_reads_through_and_flushes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    writes = _count_writes(monkeypatch)
    field_a = _definition("funding_rate")
    field_b = _definition("macro_actual")
    engine = TradingEngine(
        strategy=_NoopStrategy(),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("10000"),
            primary_frequency="1m",
            frequencies=["1m"],
        ),
        attachments=EngineAttachments(
            run_spec=RunSpec(
                effective_fields={field_a.name: field_a, field_b.name: field_b},
                inline_live_field_names=frozenset({field_a.name, field_b.name}),
            )
        ),
    )
    try:
        for step in range(15):
            engine.append_field_observation("INST_1", field_a.name, _obs(step * 5, float(step)))
            engine.append_field_observation(
                "INST_1", field_b.name, _obs(step * 5, float(step + 100))
            )

        assert writes == []
        grid = BarGrid(Frequency.M_1, MarketCalendar.CONTINUOUS)
        last_ts = _ts(14 * 5)
        assert_allclose(
            engine.field_store.read_aligned("INST_1", field_a.name, 1, grid, last_ts)[-1], 14.0
        )
        assert_allclose(
            engine.field_store.read_aligned("INST_1", field_b.name, 1, grid, last_ts)[-1], 114.0
        )
        assert engine.field_store.existing_series_keys(
            [(field_a.name, "INST_1"), (field_b.name, "INST_1"), ("missing", "INST_1")]
        ) == {(field_a.name, "INST_1"), (field_b.name, "INST_1")}

        result = engine.flush_field_observations()
        assert len(result.flushed_paths) == 2
        assert result.rows_written == 30
        assert len(writes) == 2
    finally:
        engine.stop()


@pytest.mark.parametrize(("bad_offset", "bad_value"), [(20, 200.0), (15, 150.0)])
def test_append_many_rejects_stale_tail_after_concurrent_flush_commits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_offset: int,
    bad_value: float,
) -> None:
    buf = FieldObservationBuffer()
    store = _make_store(tmp_path, ("metric_a",), observation_buffer=buf)
    store.append("INST_1", "metric_a", _obs(10, 1.0))
    store.flush_observations()
    # Warm cached disk_tail=t10 before the concurrent flush starts.
    assert_allclose([o.value for o in store.read_stored("INST_1", "metric_a")], [1.0])

    store.append("INST_1", "metric_a", _obs(20, 2.0))

    disk_read_done = threading.Event()
    flush_finished = threading.Event()
    real_view = store._external_views.view

    def intercept_view(path: Path) -> object:
        result = real_view(path)
        if not disk_read_done.is_set():
            disk_read_done.set()
            assert flush_finished.wait(timeout=5.0)
        return result

    monkeypatch.setattr(store._external_views, "view", intercept_view)

    def run_flush() -> None:
        assert disk_read_done.wait(timeout=5.0)
        store.flush_observations()
        flush_finished.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(run_flush)
        with pytest.raises(ValueError, match="Out-of-order append"):
            store.append_many("INST_1", "metric_a", [_obs(bad_offset, bad_value)])
        fut.result(timeout=5.0)

    stored = store.read_stored("INST_1", "metric_a")
    assert [o.timestamp for o in stored] == [_ts(10), _ts(20)]
    assert_allclose([o.value for o in stored], [1.0, 2.0])


def test_frozen_history_invalidates_symlinked_ancestor_after_flush(tmp_path: Path) -> None:
    real_parent = tmp_path / "real_parent"
    real_root = real_parent / "fields"
    real_root.mkdir(parents=True)
    link_parent = tmp_path / "link_parent"
    link_parent.symlink_to(real_parent)
    link_root = link_parent / "fields"

    buf = FieldObservationBuffer()
    store = _make_store(
        tmp_path,
        ("metric_a",),
        observation_buffer=buf,
        frozen_history=True,
        root=link_root,
    )
    store.append("INST_1", "metric_a", _obs(10, 1.0))
    store.flush_observations()
    # Populate ExternalViews._views via the symlinked ancestor path.
    assert_allclose([o.value for o in store.read_stored("INST_1", "metric_a")], [1.0])

    store.append("INST_1", "metric_a", _obs(20, 2.0))
    store.flush_observations()

    stored = store.read_stored("INST_1", "metric_a")
    assert [o.timestamp for o in stored] == [_ts(10), _ts(20)]
    assert_allclose([o.value for o in stored], [1.0, 2.0])


def test_external_views_invalidate_matches_resolved_and_alias_paths(tmp_path: Path) -> None:
    real_parent = tmp_path / "real_parent"
    real_dir = real_parent / "fields" / "metric_a"
    real_dir.mkdir(parents=True)
    link_parent = tmp_path / "link_parent"
    link_parent.symlink_to(real_parent)
    real_path = real_dir / "INST_1.parquet"
    alias_path = link_parent / "fields" / "metric_a" / "INST_1.parquet"

    write_series_file(
        real_path,
        lambda _existing: pd.DataFrame(
            {
                FIELD_PARQUET_TIMESTAMP_COL: pd.to_datetime([_ts(10)], utc=True),
                FIELD_PARQUET_VALUE_COL: [1.0],
            }
        ),
    )
    views = ExternalViews(frozen=True)
    first = views.view(alias_path)
    assert first is not None
    assert_allclose(list(first.values), [1.0])

    write_series_file(
        real_path,
        lambda _existing: pd.DataFrame(
            {
                FIELD_PARQUET_TIMESTAMP_COL: pd.to_datetime([_ts(10), _ts(20)], utc=True),
                FIELD_PARQUET_VALUE_COL: [1.0, 2.0],
            }
        ),
    )
    views.invalidate(real_path)
    second = views.view(alias_path)
    assert second is not None
    assert_allclose(list(second.values), [1.0, 2.0])


def test_frozen_history_concurrent_read_during_on_flushed_never_sees_stale(
    tmp_path: Path,
) -> None:
    buf = FieldObservationBuffer()
    store = _make_store(
        tmp_path,
        ("metric_a",),
        observation_buffer=buf,
        frozen_history=True,
    )
    store.append("INST_1", "metric_a", _obs(10, 1.0))
    store.flush_observations()
    assert_allclose([o.value for o in store.read_stored("INST_1", "metric_a")], [1.0])

    store.append("INST_1", "metric_a", _obs(20, 2.0))

    in_callback = threading.Event()
    release_callback = threading.Event()

    def paused_on_flushed(path: Path) -> None:
        in_callback.set()
        assert release_callback.wait(timeout=5.0)
        store._external_views.invalidate(path)

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(buf.flush, on_flushed=paused_on_flushed)
        assert in_callback.wait(timeout=5.0)

        mid_stored = store.read_stored("INST_1", "metric_a")
        assert [o.timestamp for o in mid_stored] == [_ts(10), _ts(20)]
        assert_allclose([o.value for o in mid_stored], [1.0, 2.0])

        release_callback.set()
        fut.result(timeout=5.0)

    after_stored = store.read_stored("INST_1", "metric_a")
    assert [o.timestamp for o in after_stored] == [_ts(10), _ts(20)]
    assert_allclose([o.value for o in after_stored], [1.0, 2.0])


def test_discard_preserves_flush_generation_and_direct_append_rejects_naive_ts(
    tmp_path: Path,
) -> None:
    path = tmp_path / "fields" / "metric_a" / "INST_1.parquet"
    buf = FieldObservationBuffer()
    buf.append(path, _obs(10, 1.0))
    buf.flush()
    gen_after_flush = buf.generation(path)
    assert gen_after_flush == 1

    buf.append(path, _obs(20, 2.0))
    assert buf.discard(path) == 1
    assert buf.generation(path) == gen_after_flush

    naive_obs = object.__new__(FieldObservation)
    object.__setattr__(naive_obs, "timestamp", datetime(2026, 6, 1, 12, 0))
    object.__setattr__(naive_obs, "value", 3.0)
    with pytest.raises(ValueError, match="tz-aware UTC"):
        buf.append(path, naive_obs)
    assert buf.pending_count() == 0


def test_non_retryable_flush_abort_propagates_and_restores_pending_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "fields" / "metric_a" / "INST_1.parquet"
    buf = FieldObservationBuffer()
    buf.append(path, _obs(10, 1.5), field_name="metric_a", root=tmp_path / "fields")

    real_write = series_writer.write_series_file

    def abort_write(target: Path, derive: series_writer.DeriveFrame) -> bool:
        del target, derive
        raise KeyboardInterrupt("simulated interrupt")

    monkeypatch.setattr(series_writer, "write_series_file", abort_write)
    with pytest.raises(KeyboardInterrupt, match="simulated interrupt"):
        buf.flush()

    assert buf.pending_count() == 1
    assert buf.generation(path) == 0

    monkeypatch.setattr(series_writer, "write_series_file", real_write)
    result = buf.flush()
    assert result.flushed_paths == (path.resolve(),)
    assert result.rows_written == 1
    assert buf.pending_count() == 0
    assert buf.generation(path) == 1
    stored = series_writer.read_series_frame(path)
    assert stored is not None
    assert_allclose(stored[FIELD_PARQUET_VALUE_COL].to_numpy(), [1.5])
