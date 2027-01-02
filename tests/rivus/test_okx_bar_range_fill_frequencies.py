"""``fill_missing`` repairs a one-bar hole on every stored frequency it accepts: a dry run writes
nothing, an execute inserts exactly the missing bar and leaves stored rows as they were."""

from __future__ import annotations

import contextlib
import io
from datetime import datetime, timedelta, timezone
from typing import Any, cast

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from rivus.adapters.okx.bar_range_backfill import constant as c
from rivus.adapters.okx.bar_range_backfill import shards
from rivus.adapters.okx.bar_range_backfill.candle import (
    Candle,
    HttpGet,
    OkxHttpCandleSource,
    VenueError,
)
from rivus.adapters.okx.bar_range_backfill.request import Mode, RangeBackfillRequest, RequestError
from rivus.adapters.okx.bar_range_backfill.run import MonthStatus, RunManifest, run, shard_key
from rivus.adapters.okx.bar_range_backfill.types import RunPorts, ShardSpan
from rivus.adapters.okx.constant import OKX_TRANSIENT_BODY_ERROR_CODES
from rivus.core.infra.storage.base import ABSENT_VERSION, StorageBackend
from rivus.core.market_data.bars.provider import _dedup_shard_frame_to_feather_bytes
from rivus.core.research.features.bar.types import BarShardTarget

_INSTRUMENT = "okx_perp:BTC-USDT-SWAP"
_START = datetime(2024, 3, 1, tzinfo=timezone.utc)
_NOW = datetime(2024, 6, 1, tzinfo=timezone.utc)
# OKX ``bar`` -> candle spacing and the UTC hour its candles open on (plain ``1D`` is UTC+8).
_VENUE = {
    "1H": (timedelta(hours=1), 0),
    "1D": (timedelta(days=1), 16),
    "1Dutc": (timedelta(days=1), 0),
    "15m": (timedelta(minutes=15), 0),
    "1m": (timedelta(minutes=1), 0),
}


def _okx(url: str, params: dict[str, str]) -> tuple[int, Any]:
    step, open_hour = _VENUE[params["bar"]]
    first = _START.replace(hour=open_hour) - timedelta(days=1)
    ts = first + step * (
        (datetime.fromtimestamp(int(params["after"]) / 1000, timezone.utc) - first) // step
    )
    assert int(params["limit"]) <= 100  # the venue rejects larger history-candles pages
    rows: list[list[str]] = []
    while len(rows) < int(params["limit"]) and ts >= first:
        if ts.timestamp() * 1000 < int(params["after"]):
            ms = str(int(ts.timestamp() * 1000))
            rows.append([ms, "10", "12", "9", "11", "500", "5", "55", "1"])
        ts -= step
    return 200, {"code": "0", "data": rows}


@pytest.fixture(autouse=True)
def _series_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shards, "current_series_epoch", lambda _: 0)  # a coordination-store read


class _Store:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def read_bytes_with_version(self, key: str) -> tuple[bytes, str]:
        if key not in self.blobs:
            raise FileNotFoundError(key)
        return self.blobs[key], str(len(self.blobs[key]))

    def write_bytes_if_match(self, key: str, data: bytes, expected_version: str) -> str:
        current = str(len(self.blobs[key])) if key in self.blobs else ABSENT_VERSION
        assert expected_version == current
        self.blobs[key] = data
        return str(len(data))

    def write_bytes(self, key: str, data: bytes) -> None:
        self.blobs[key] = data

    def exists(self, key: str) -> bool:
        return key in self.blobs


def _run(
    store: _Store, frequency: str, end: datetime, *, dry_run: bool, mode: Mode = Mode.FILL_MISSING
) -> RunManifest:
    request = RangeBackfillRequest(
        "okx", (_INSTRUMENT,), frequency, _START, end, mode, dry_run, max_requests=100
    )
    source = OkxHttpCandleSource(
        http_get=_okx, sleep=lambda _: None, monotonic=lambda: 0.0, max_requests=100
    )
    ports = RunPorts(
        source=source,
        backend=cast(StorageBackend, store),
        claim=lambda *_: contextlib.nullcontext(True),
        clock=lambda: _NOW,
    )
    return run(request, run_id="r", ports=ports)


def _stored(timestamps: pd.DatetimeIndex, volume: float) -> pd.DataFrame:
    return pd.DataFrame({"timestamp": timestamps}).assign(
        open=10.0, high=12.0, low=9.0, close=11.0, volume=volume, instrument_id=_INSTRUMENT
    )


def _shard(frame: pd.DataFrame, frequency: str) -> tuple[_Store, str]:
    key = shard_key(_INSTRUMENT, frequency, "202403")
    store = _Store()
    store.blobs[key] = _dedup_shard_frame_to_feather_bytes(frame.copy(), _INSTRUMENT, 0)
    return store, key


# The fake venue trades 500 contracts = 5 base units; stored months exist in either unit.
@pytest.mark.parametrize("volume", [500.0, 5.0], ids=["contracts", "base"])
@pytest.mark.parametrize(
    ("frequency", "step", "end"),
    [
        ("1d", timedelta(days=1), datetime(2024, 4, 1, tzinfo=timezone.utc)),
        ("1h", timedelta(hours=1), datetime(2024, 3, 2, tzinfo=timezone.utc)),
        ("15m", timedelta(minutes=15), datetime(2024, 3, 1, 6, tzinfo=timezone.utc)),
        ("1m", timedelta(minutes=1), datetime(2024, 3, 1, 5, tzinfo=timezone.utc)),
    ],
)
def test_fill_missing_repairs_a_single_bar_hole(
    frequency: str, step: timedelta, end: datetime, volume: float
) -> None:
    grid = pd.date_range(_START, end - step, freq=step)
    hole = grid[len(grid) // 2]
    # Stored month shards can start with the previous month's last bar, held nowhere else.
    stray = pd.DatetimeIndex([_START - step])
    stored = _stored(stray.append(grid.drop(hole)), volume)
    store, key = _shard(stored, frequency)
    before = store.blobs[key]

    dry = _run(store, frequency, end, dry_run=True)

    assert [(m.status, m.rows_added) for m in dry.months] == [(MonthStatus.DRY_RUN, 1)]
    assert store.blobs == {key: before}

    done = _run(store, frequency, end, dry_run=False)

    assert [(m.status, m.rows_added, m.holes_after) for m in done.months] == [
        (MonthStatus.WRITTEN, 1, 0)
    ]
    after = pd.read_feather(io.BytesIO(store.blobs[key]))
    assert list(after["timestamp"]) == list(stray.append(grid))
    assert after.loc[after["timestamp"] == hole, ["volume", "base_volume"]].values.tolist() == [
        [volume, 5.0]
    ]
    kept = after[after["timestamp"] != hole]
    assert_frame_equal(kept[list(stored.columns)].reset_index(drop=True), stored, check_dtype=False)


def test_fill_missing_refuses_a_month_whose_volume_is_in_neither_unit() -> None:
    grid = pd.date_range(_START, periods=24, freq="h")
    store, key = _shard(_stored(grid.drop(grid[5]), 7.0), "1h")
    before = store.blobs[key]

    done = _run(store, "1h", _START + timedelta(days=1), dry_run=False)

    assert [m.status for m in done.months] == [MonthStatus.ABORTED]
    assert store.blobs[key] == before


@pytest.mark.parametrize("frequency", ["1d", "15m", "1m"])
def test_join_columns_stays_hourly(frequency: str) -> None:
    with pytest.raises(RequestError):
        _run(_Store(), frequency, _NOW - timedelta(days=30), dry_run=True, mode=Mode.JOIN_COLUMNS)


def _candles(grid: pd.DatetimeIndex) -> list[Candle]:
    return [Candle(t.to_pydatetime(), 10.0, 12.0, 9.0, 11.0, 500.0, 5.0, 55.0) for t in grid]


def _span(start: datetime, end: datetime, frequency: str) -> ShardSpan:
    return ShardSpan(start.strftime("%Y%m"), _INSTRUMENT, start, end, frequency)


def test_an_inserted_bar_takes_the_unit_of_the_nearest_stored_bar() -> None:
    grid = pd.date_range(_START, periods=24, freq="h")
    near_contracts, near_base = grid[3], grid[20]
    kept = grid.drop([near_contracts, near_base])
    volumes = [500.0 if t < grid[12] else 5.0 for t in kept]
    stored = _stored(kept, 0.0).assign(volume=volumes)
    span = _span(_START, _START + timedelta(days=1), "1h")

    edit = shards.fill_missing(
        _dedup_shard_frame_to_feather_bytes(stored.copy(), _INSTRUMENT, 0), _candles(grid), span
    )

    after = pd.read_feather(io.BytesIO(cast(bytes, edit.new_bytes))).set_index("timestamp")
    assert after.loc[[near_contracts, near_base], "volume"].tolist() == [500.0, 5.0]


def test_a_bar_from_the_cutover_on_is_inserted_in_base_units_and_never_in_contracts() -> None:
    cutover = datetime(2026, 8, 9, 8, tzinfo=timezone.utc)
    grid = pd.date_range(cutover, periods=24, freq="h")
    span = _span(cutover.replace(day=1, hour=0), cutover + timedelta(days=30), "1h")
    base_month = _stored(grid.drop(grid[5]), 5.0)
    edit = shards.fill_missing(
        _dedup_shard_frame_to_feather_bytes(base_month.copy(), _INSTRUMENT, 0),
        _candles(grid),
        span,
    )
    after = pd.read_feather(io.BytesIO(cast(bytes, edit.new_bytes))).set_index("timestamp")
    assert after.at[grid[5], "volume"] == 5.0

    contracts_month = _stored(grid.drop(grid[5]), 500.0)
    with pytest.raises(shards.ShardAbortError):
        shards.fill_missing(
            _dedup_shard_frame_to_feather_bytes(contracts_month.copy(), _INSTRUMENT, 0),
            _candles(grid),
            span,
        )


@pytest.mark.parametrize(
    ("frequency", "step"),
    [
        ("1d", timedelta(days=1)),
        ("1h", timedelta(hours=1)),
        ("15m", timedelta(minutes=15)),
        ("1m", timedelta(minutes=1)),
    ],
)
def test_holes_are_counted_on_the_grid_of_the_stored_frequency(
    frequency: str, step: timedelta
) -> None:
    end = _START + step * 10
    present = pd.date_range(_START, end - step, freq=step)
    # Two inner holes and the last bar of the window missing; a missing first bar is not a hole.
    frame = _stored(present.drop([present[0], present[4], present[6], present[9]]), 5.0)

    assert shards._holes(frame, _span(_START, end, frequency)) == 3


def test_a_hole_after_the_cutover_is_filled_in_base_units_next_to_contract_rows() -> None:
    cutover = datetime(2026, 8, 9, 8, tzinfo=timezone.utc)
    grid = pd.date_range(cutover - timedelta(hours=6), periods=12, freq="h")
    hole = cutover + timedelta(hours=1)
    kept = grid.drop(hole)
    stored = _stored(kept, 0.0).assign(volume=[500.0 if t < cutover else 5.0 for t in kept])
    span = _span(cutover.replace(day=1, hour=0), cutover + timedelta(days=30), "1h")

    edit = shards.fill_missing(
        _dedup_shard_frame_to_feather_bytes(stored.copy(), _INSTRUMENT, 0), _candles(grid), span
    )

    after = pd.read_feather(io.BytesIO(cast(bytes, edit.new_bytes))).set_index("timestamp")
    assert after.at[hole, "volume"] == 5.0


def test_the_bar_at_the_cutover_is_base_units_and_the_bar_before_it_keeps_the_stored_unit() -> None:
    cutover = datetime(2026, 8, 9, 8, tzinfo=timezone.utc)
    grid = pd.date_range(cutover - timedelta(hours=6), periods=12, freq="h")
    before_cut, at_cut = cutover - timedelta(hours=1), cutover
    kept = grid.drop([before_cut, at_cut])
    stored = _stored(kept, 0.0).assign(volume=[500.0 if t < cutover else 5.0 for t in kept])
    span = _span(cutover.replace(day=1, hour=0), cutover + timedelta(days=30), "1h")

    edit = shards.fill_missing(
        _dedup_shard_frame_to_feather_bytes(stored.copy(), _INSTRUMENT, 0), _candles(grid), span
    )

    after = pd.read_feather(io.BytesIO(cast(bytes, edit.new_bytes))).set_index("timestamp")
    assert after.loc[[before_cut, at_cut], "volume"].tolist() == [500.0, 5.0]


@pytest.mark.parametrize("frequency", ["1h", "1d", "15m", "1m"])
def test_the_shard_target_and_series_epoch_carry_the_requested_frequency(
    frequency: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys: list[str] = []
    targets: list[BarShardTarget] = []
    real_merge = shards._merge_bar_rows_into_feather_bytes

    def epoch(key: str) -> int:
        keys.append(key)
        return 0

    def merge(
        existing: bytes | None, rows: list[dict[str, object]], target: BarShardTarget
    ) -> bytes:
        targets.append(target)
        return real_merge(existing, rows, target)

    monkeypatch.setattr(shards, "current_series_epoch", epoch)
    monkeypatch.setattr(shards, "_merge_bar_rows_into_feather_bytes", merge)
    freq_alias = {"1h": "h", "1d": "D", "15m": "15min", "1m": "min"}[frequency]
    grid = pd.date_range(_START, periods=3, freq=freq_alias)
    span = _span(_START, grid[-1] + (grid[1] - grid[0]), frequency)

    shards.fill_missing(None, _candles(grid), span)

    assert [t.frequency for t in targets] == [frequency]
    assert [k.rsplit("_", 1)[1] for k in keys] == [frequency]


_CUTOVER = datetime(2026, 8, 9, 8, tzinfo=timezone.utc)


def _fill(
    grid: pd.DatetimeIndex, hole: list[pd.Timestamp], volumes: dict[pd.Timestamp, float]
) -> bytes:
    kept = grid.drop(hole)
    stored = _stored(kept, 0.0).assign(volume=[volumes[t] for t in kept])
    span = _span(_CUTOVER.replace(day=1, hour=0), _CUTOVER + timedelta(days=30), "1h")
    edit = shards.fill_missing(
        _dedup_shard_frame_to_feather_bytes(stored.copy(), _INSTRUMENT, 0), _candles(grid), span
    )
    return cast(bytes, edit.new_bytes)


def _volumes(grid: pd.DatetimeIndex, before: float) -> dict[pd.Timestamp, float]:
    return {t: before if t < _CUTOVER else 5.0 for t in grid}


def test_a_stored_contract_volume_at_the_cutover_is_a_unit_mismatch() -> None:
    grid = pd.date_range(_CUTOVER - timedelta(hours=3), periods=6, freq="h")
    span = _span(_CUTOVER.replace(day=1, hour=0), _CUTOVER + timedelta(days=30), "1h")
    stored = _stored(grid.drop(grid[1]), 500.0)

    with pytest.raises(shards.ShardAbortError) as abort:
        shards.fill_missing(
            _dedup_shard_frame_to_feather_bytes(stored.copy(), _INSTRUMENT, 0),
            _candles(grid),
            span,
        )

    assert abort.value.reason == "unit_mismatch"


def test_a_single_stored_bar_at_the_cutover_verifies_the_unit_after_it() -> None:
    grid = pd.date_range(_CUTOVER, periods=3, freq="h")
    out = _fill(grid, [grid[1], grid[2]], _volumes(grid, 500.0))
    after = pd.read_feather(io.BytesIO(out)).set_index("timestamp")
    assert after.loc[[grid[1], grid[2]], "volume"].tolist() == [5.0, 5.0]


def test_a_hole_at_the_cutover_needs_a_stored_bar_on_the_after_side_only() -> None:
    after_only = pd.date_range(_CUTOVER, periods=4, freq="h")
    out = _fill(after_only, [after_only[0]], _volumes(after_only, 500.0))
    assert (
        pd.read_feather(io.BytesIO(out)).set_index("timestamp").at[after_only[0], "volume"] == 5.0
    )

    before_only = pd.date_range(_CUTOVER - timedelta(hours=3), periods=4, freq="h")
    with pytest.raises(shards.ShardAbortError) as abort:
        _fill(before_only, [before_only[-1]], _volumes(before_only, 500.0))
    assert abort.value.reason == "unit_unverifiable"


def test_a_stored_bar_at_the_cutover_does_not_set_the_unit_of_the_bars_before_it() -> None:
    grid = pd.date_range(_CUTOVER - timedelta(hours=3), periods=5, freq="h")
    hole = grid[2]
    out = _fill(grid, [grid[1], hole], _volumes(grid, 500.0))
    assert pd.read_feather(io.BytesIO(out)).set_index("timestamp").at[hole, "volume"] == 500.0


def test_holes_ignore_bars_before_the_span_and_count_a_gap_right_after_its_first_bar() -> None:
    start = datetime(2024, 3, 5, tzinfo=timezone.utc)
    end = datetime(2024, 3, 10, tzinfo=timezone.utc)
    days = [1, 5, 7, 8, 9]
    frame = _stored(
        pd.DatetimeIndex([datetime(2024, 3, d, tzinfo=timezone.utc) for d in days]), 5.0
    )

    assert shards._holes(frame, _span(start, end, "1d")) == 1


def test_a_merge_that_alters_a_stored_row_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    real = shards._merge_bar_rows_into_feather_bytes

    def corrupting(
        existing: bytes | None, rows: list[dict[str, object]], target: BarShardTarget
    ) -> bytes:
        frame = pd.read_feather(io.BytesIO(real(existing, rows, target)))
        frame.loc[0, "close"] = 99.0
        return _dedup_shard_frame_to_feather_bytes(frame, _INSTRUMENT, 0)

    monkeypatch.setattr(shards, "_merge_bar_rows_into_feather_bytes", corrupting)
    grid = pd.date_range(_START, periods=6, freq="h")
    stored = _stored(grid.drop(grid[3]), 500.0)
    with pytest.raises(shards.ShardAbortError, match="merge changed an existing row"):
        shards.fill_missing(
            _dedup_shard_frame_to_feather_bytes(stored.copy(), _INSTRUMENT, 0),
            _candles(grid),
            _span(_START, _START + timedelta(hours=6), "1h"),
        )


def test_an_empty_stored_shard_is_filled_without_a_unit_proof() -> None:
    grid = pd.date_range(_START, periods=3, freq="h")
    empty = _stored(grid[:0], 500.0)
    edit = shards.fill_missing(
        _dedup_shard_frame_to_feather_bytes(empty, _INSTRUMENT, 0),
        _candles(grid),
        _span(_START, _START + timedelta(hours=3), "1h"),
    )
    assert edit.rows_added == 3


def test_fetch_keeps_the_start_bar_drops_the_end_bar_and_stops_at_the_start() -> None:
    start = _START + timedelta(days=2)
    end = _START + timedelta(days=5)
    requests: list[dict[str, str]] = []

    def get(url: str, params: dict[str, str]) -> tuple[int, Any]:
        requests.append(params)
        rows = [
            [
                str(int((end - timedelta(days=i)).timestamp() * 1000)),
                "10",
                "12",
                "9",
                "11",
                "500",
                "5",
                "55",
                "1",
            ]
            for i in range(
                4
            )  # the venue is made to return the end bar too, and nothing before start
        ]
        return 200, {"code": "0", "data": rows if len(requests) == 1 else []}

    source = OkxHttpCandleSource(
        http_get=get, sleep=lambda _: None, monotonic=lambda: 0.0, max_requests=100
    )

    got = source.fetch("BTC-USDT-SWAP", start, end, "1d")

    assert [cd.ts for cd in got.candles] == [start + timedelta(days=i) for i in range(3)]
    assert len(requests) == 1
    assert not got.history_limited


@pytest.mark.parametrize("failure", [502, 503, 504, ConnectionError("reset by peer")])
def test_okx_candle_source_retries_transient_5xx_and_transport_errors_then_succeeds(
    failure: int | Exception,
) -> None:
    start = datetime(2025, 1, 1, 0, tzinfo=timezone.utc)
    end = datetime(2025, 1, 1, 2, tzinfo=timezone.utc)
    sleeps: list[float] = []
    calls = 0

    def get(url: str, params: dict[str, str]):
        nonlocal calls
        calls += 1
        if calls <= 2:
            if isinstance(failure, Exception):
                raise failure
            return failure, None
        row = [
            str(int(start.timestamp() * 1000)),
            "10",
            "12",
            "9",
            "11",
            "500",
            "5",
            "55",
            "1",
        ]
        return 200, {"code": "0", "data": [row]}

    now = 0.0

    def sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    source = OkxHttpCandleSource(http_get=get, sleep=sleep, monotonic=lambda: now, max_requests=20)

    got = source.fetch("BTC-USDT-SWAP", start, end, "1h")

    assert [cd.ts for cd in got.candles] == [start]
    assert got.candles[0].close == 11.0
    assert sleeps == [1.0, 2.0]
    assert source.requests_used == 3


@pytest.mark.parametrize("failure", [504, TimeoutError("read timed out")])
def test_okx_candle_source_raises_venue_error_after_exhausting_retries(
    failure: int | Exception,
) -> None:
    start = datetime(2025, 1, 1, 0, tzinfo=timezone.utc)
    end = datetime(2025, 1, 1, 2, tzinfo=timezone.utc)
    sleeps: list[float] = []

    def get(url: str, params: dict[str, str]):
        if isinstance(failure, Exception):
            raise failure
        return failure, None

    now = 0.0

    def sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    source = OkxHttpCandleSource(http_get=get, sleep=sleep, monotonic=lambda: now, max_requests=20)

    with pytest.raises(VenueError):
        source.fetch("BTC-USDT-SWAP", start, end, "1h")

    assert len(sleeps) == c.MAX_RETRIES
    assert source.requests_used == c.MAX_RETRIES + 1


def test_okx_candle_source_does_not_retry_non_429_4xx() -> None:
    start = datetime(2025, 1, 1, 0, tzinfo=timezone.utc)
    end = datetime(2025, 1, 1, 2, tzinfo=timezone.utc)
    sleeps: list[float] = []

    source = OkxHttpCandleSource(
        http_get=lambda _url, _params: (400, {"code": "51000", "msg": "bad param"}),
        sleep=sleeps.append,
        monotonic=lambda: 0.0,
        max_requests=20,
    )

    with pytest.raises(VenueError, match="http=400"):
        source.fetch("BTC-USDT-SWAP", start, end, "1h")

    assert sleeps == []
    assert source.requests_used == 1


@pytest.mark.parametrize("code", sorted(OKX_TRANSIENT_BODY_ERROR_CODES))
def test_okx_candle_source_retries_transient_body_codes_then_succeeds(code: str) -> None:
    start = datetime(2025, 1, 1, 0, tzinfo=timezone.utc)
    end = datetime(2025, 1, 1, 2, tzinfo=timezone.utc)
    sleeps: list[float] = []
    calls = 0

    def get(url: str, params: dict[str, str]) -> tuple[int, object]:
        nonlocal calls
        calls += 1
        if calls <= 2:
            return 200, {"code": code, "data": [], "msg": f"transient {code}"}
        row = [
            str(int(start.timestamp() * 1000)),
            "10",
            "12",
            "9",
            "11.5",
            "500",
            "5",
            "55",
            "1",
        ]
        return 200, {"code": "0", "data": [row]}

    now = 0.0

    def sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    source = OkxHttpCandleSource(http_get=get, sleep=sleep, monotonic=lambda: now, max_requests=20)

    got = source.fetch("BTC-USDT-SWAP", start, end, "1h")

    assert [cd.ts for cd in got.candles] == [start]
    assert got.candles[0].close == 11.5
    assert sleeps == [1.0, 2.0]
    assert source.requests_used == 3


def test_okx_candle_source_exhausts_transient_body_code_and_fails_fast_on_non_transient() -> None:
    start = datetime(2025, 1, 1, 0, tzinfo=timezone.utc)
    end = datetime(2025, 1, 1, 2, tzinfo=timezone.utc)

    exhaust_sleeps: list[float] = []
    now = 0.0

    def sleep(seconds: float) -> None:
        nonlocal now
        exhaust_sleeps.append(seconds)
        now += seconds

    exhaust_source = OkxHttpCandleSource(
        http_get=lambda _url, _params: (
            200,
            {"code": "50004", "data": [], "msg": "Endpoint request timeout"},
        ),
        sleep=sleep,
        monotonic=lambda: now,
        max_requests=20,
    )
    with pytest.raises(VenueError, match="http=200 code=50004"):
        exhaust_source.fetch("BTC-USDT-SWAP", start, end, "1h")
    assert len(exhaust_sleeps) == c.MAX_RETRIES
    assert exhaust_source.requests_used == c.MAX_RETRIES + 1

    def _permanent_get(status: int, body_code: str) -> HttpGet:
        def _call(_url: str, _params: dict[str, str]) -> tuple[int, object]:
            return status, {"code": body_code, "data": [], "msg": "permanent"}

        return _call

    for status, body_code in ((200, "51000"), (200, "51001"), (400, "50001")):
        perm_sleeps: list[float] = []
        perm_source = OkxHttpCandleSource(
            http_get=_permanent_get(status, body_code),
            sleep=perm_sleeps.append,
            monotonic=lambda: 0.0,
            max_requests=20,
        )
        with pytest.raises(VenueError, match=f"http={status} code={body_code}"):
            perm_source.fetch("BTC-USDT-SWAP", start, end, "1h")
        assert perm_sleeps == []
        assert perm_source.requests_used == 1


@pytest.mark.parametrize(
    "drop_slice",
    [
        "all_missing",
        "only_last_hour",
        "first_720_hours",
    ],
)
def test_fill_missing_31_day_month_writes_all_744_hours_including_2300_utc(
    drop_slice: str,
) -> None:
    may_start = datetime(2021, 5, 1, 0, tzinfo=timezone.utc)
    june_start = datetime(2021, 6, 1, 0, tzinfo=timezone.utc)
    grid = pd.date_range(may_start, june_start - timedelta(hours=1), freq="h")
    assert len(grid) == 744

    def _may_okx(_url: str, params: dict[str, str]) -> tuple[int, Any]:
        assert params["bar"] == "1H"
        assert int(params["limit"]) <= 100
        after_ms = int(params["after"])
        ts = june_start
        rows: list[list[str]] = []
        while len(rows) < int(params["limit"]) and ts >= may_start - timedelta(hours=2):
            ms = int(ts.timestamp() * 1000)
            if ms < after_ms:
                rows.append([str(ms), "10", "12", "9", "11", "500", "5", "55", "1"])
            ts -= timedelta(hours=1)
        return 200, {"code": "0", "data": rows}

    store = _Store()
    key = shard_key(_INSTRUMENT, "1h", "202105")
    if drop_slice == "only_last_hour":
        stored = _stored(grid[:-1], 500.0)
        store.blobs[key] = _dedup_shard_frame_to_feather_bytes(stored.copy(), _INSTRUMENT, 0)
        expected_added = 1
    elif drop_slice == "first_720_hours":
        stored = _stored(grid[720:], 500.0)
        store.blobs[key] = _dedup_shard_frame_to_feather_bytes(stored.copy(), _INSTRUMENT, 0)
        expected_added = 720
    else:
        expected_added = 744

    request = RangeBackfillRequest(
        "okx",
        (_INSTRUMENT,),
        "1h",
        may_start,
        june_start,
        Mode.FILL_MISSING,
        False,
        max_requests=20,
    )
    source = OkxHttpCandleSource(
        http_get=_may_okx, sleep=lambda _: None, monotonic=lambda: 0.0, max_requests=20
    )
    ports = RunPorts(
        source=source,
        backend=cast(StorageBackend, store),
        claim=lambda *_: contextlib.nullcontext(True),
        clock=lambda: _NOW,
    )

    manifest = run(request, run_id="may-31-full", ports=ports)

    assert manifest.exit_code == 0
    assert [(m.status, m.rows_added, m.holes_after) for m in manifest.months] == [
        (MonthStatus.WRITTEN, expected_added, 0)
    ]
    after = pd.read_feather(io.BytesIO(store.blobs[key]))
    assert list(after["timestamp"]) == list(grid)
    assert after["timestamp"].iloc[0] == pd.Timestamp(may_start)
    assert after["timestamp"].iloc[-1] == pd.Timestamp(
        datetime(2021, 5, 31, 23, tzinfo=timezone.utc)
    )
