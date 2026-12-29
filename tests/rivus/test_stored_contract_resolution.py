"""Resolving contracts from the stored spec catalog costs the window, not the catalog."""

from __future__ import annotations

import datetime as dt
import io
import tracemalloc
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.discovery import universe_resolver
from rivus.core.infra.storage.base import RangeReadStat
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.infra.storage.range_reads.errors import RangeReadVersionChangedError
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.types import LifeEndSource
from rivus.core.prediction_markets.discovery import historical_spec_catalog
from rivus.core.prediction_markets.discovery.prediction_contract_serialization import spec_to_row

FILTER: dict[str, JsonValue] = {
    "underlying": "BTC",
    "contract_subtype": "direction",
    "min_duration_minutes": 15,
    "max_duration_minutes": 15,
}
START = dt.datetime(2026, 7, 13, tzinfo=dt.timezone.utc)
DAY = dt.timedelta(days=1)


def _spec(name: str, start: dt.datetime) -> PredictionContractSpec:
    return PredictionContractSpec(
        instrument_id=f"polymarket:{name}",
        venue="polymarket",
        condition_id=name,
        yes_token_id=f"y{name}",
        no_token_id=f"n{name}",
        underlying="BTC",
        strike_usd=None,
        expiry=start + dt.timedelta(minutes=15),
        market_start=start,
        contract_subtype="direction",
        duration_minutes=15,
    )


def _store(tmp_path: Path, rows: list[dict[str, str]]) -> LocalStorageBackend:
    backend = LocalStorageBackend(tmp_path)
    buffer = io.BytesIO()
    pd.DataFrame(rows).to_parquet(buffer, index=False)
    backend.write_bytes("prediction_markets/spec_catalog.parquet", buffer.getvalue())
    return backend


def _resolve(backend: LocalStorageBackend, *filters: dict[str, JsonValue]) -> list[str]:
    per_filter = universe_resolver.resolve_stored_crypto_contract_ids(
        backend, list(filters) or [FILTER], START, START + DAY
    )
    return list(dict.fromkeys(i for ids in per_filter for i in ids))


@pytest.mark.parametrize("batch_rows", [1, 20_000])
def test_only_contracts_alive_in_the_window_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch_rows: int
) -> None:
    monkeypatch.setattr(historical_spec_catalog, "_READ_BATCH_ROWS", batch_rows)
    specs = [
        _spec("inside", START + dt.timedelta(hours=1)),
        _spec("ends-at-start", START - dt.timedelta(minutes=15)),
        _spec("before", START - 3 * DAY),
        _spec("after", START + 4 * DAY),
    ]
    # A rolling contract starts at expiry minus duration, whatever market_start the row holds.
    straddles = spec_to_row(_spec("straddles", START - dt.timedelta(minutes=5)))
    straddles["market_start"] = (START + 30 * DAY).isoformat()

    # Stored at UTC-12, so its written date is the day before the window.
    offset = spec_to_row(_spec("offset", START + dt.timedelta(hours=2)))
    west = dt.timezone(dt.timedelta(hours=-12))
    offset["expiry"] = dt.datetime.fromisoformat(offset["expiry"]).astimezone(west).isoformat()

    assert _resolve(_store(tmp_path, [*map(spec_to_row, specs), straddles, offset])) == [
        "polymarket:straddles",
        "polymarket:inside",
        "polymarket:offset",
    ]


def test_long_lived_contracts_resolve_on_their_stored_life(tmp_path: Path) -> None:
    month = 30 * DAY
    listed = spec_to_row(
        replace(_spec("listed", START - DAY), contract_subtype="threshold", expiry=START + month)
    )
    unlisted = {**listed, "instrument_id": "polymarket:unlisted", "market_start": ""}
    # The scheduled expiry is stale; the contract really lived into the window.
    outlived = spec_to_row(
        replace(
            _spec("outlived", START - month),
            contract_subtype="threshold",
            life_end=START + dt.timedelta(hours=1),
            life_end_source=LifeEndSource.VENUE_CLOSED_TIME,
        )
    )
    backend = _store(tmp_path, [listed, unlisted, outlived])

    assert sorted(_resolve(backend, {"contract_subtype": "threshold"})) == [
        "polymarket:listed",
        "polymarket:outlived",
        "polymarket:unlisted",
    ]


def test_every_filter_contributes_its_contracts(tmp_path: Path) -> None:
    specs = [_spec("btc", START), replace(_spec("eth", START), underlying="ETH")]
    backend = _store(tmp_path, [spec_to_row(s) for s in specs])

    assert _resolve(backend, FILTER, {**FILTER, "underlying": "ETH"}) == [
        "polymarket:btc",
        "polymarket:eth",
    ]


def test_an_unreadable_expiry_is_refused(tmp_path: Path) -> None:
    row = {**spec_to_row(_spec("bad", START)), "expiry": "unknown"}

    with pytest.raises(ValueError, match="unknown"):
        _resolve(_store(tmp_path, [row]))


def test_memory_follows_the_window_not_the_catalog(tmp_path: Path) -> None:
    old = spec_to_row(_spec("old", START - 90 * DAY))
    rows = [{**old, "instrument_id": f"polymarket:old-{i}"} for i in range(60_000)]
    rows.append(spec_to_row(_spec("inside", START)))
    backend = _store(tmp_path, rows)

    tracemalloc.start()
    ids = _resolve(backend)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    assert ids == ["polymarket:inside"]
    # Decoding the whole catalog peaks near 300 MB.
    assert peak < 30_000_000


def test_only_a_window_over_the_cap_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    specs = [_spec("a", START), _spec("b", START + dt.timedelta(hours=1))]
    backend = _store(tmp_path, [spec_to_row(s) for s in specs])

    monkeypatch.setattr(universe_resolver, "MAX_SPAN_COVERAGE_CONTRACTS", 2)
    assert len(_resolve(backend)) == 2

    monkeypatch.setattr(universe_resolver, "MAX_SPAN_COVERAGE_CONTRACTS", 1)
    with pytest.raises(universe_resolver.UnsupportedPredictionFilterError, match="shorter window"):
        _resolve(backend)


class _RecordingBackend(LocalStorageBackend):
    """A range-reading backend that counts bytes and can be rewritten under the reader."""

    bytes_read = 0
    rewrites = 0

    def stat(self, key: str) -> RangeReadStat:
        return RangeReadStat(size=len(self.read_bytes(key)), version="v1")

    def read_range(self, key: str, offset: int, length: int, version: str) -> bytes:
        if self.rewrites:
            self.rewrites -= 1
            raise RangeReadVersionChangedError(f"{key} changed")
        self.bytes_read += length
        return self.read_bytes(key)[offset : offset + length]


def test_the_first_batch_arrives_without_reading_the_whole_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = "prediction_markets/spec_catalog.parquet"
    rows = [spec_to_row(_spec(f"c{i}", START)) for i in range(20_000)]
    buffer = io.BytesIO()
    pd.DataFrame(rows).to_parquet(buffer, index=False, row_group_size=1_000)
    backend = _RecordingBackend(tmp_path)
    backend.write_bytes(key, buffer.getvalue())
    monkeypatch.setattr(historical_spec_catalog, "_READ_BATCH_ROWS", 1_000)
    catalog = historical_spec_catalog.HistoricalSpecCatalog(storage_backend=backend)

    first = next(catalog.iter_near_window(START, START + DAY))

    assert len(first) == 1_000
    assert backend.bytes_read
    assert backend.bytes_read < len(buffer.getvalue()) / 2


def test_a_catalog_rewritten_mid_read_is_read_again(tmp_path: Path) -> None:
    _store(tmp_path, [spec_to_row(_spec("inside", START))])
    backend = _RecordingBackend(tmp_path)
    backend.rewrites = 1

    assert _resolve(backend) == ["polymarket:inside"]
    assert not backend.rewrites


def test_resolve_stored_crypto_window_opens_catalog_once_with_arrow_prefilter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single-pass omitted-start resolution opens the catalog once and narrows in memory."""
    specs = []
    for day_offset in range(6):
        t = START + dt.timedelta(days=day_offset)
        specs.append(_spec(f"btc-{day_offset}", t))
        sol = replace(
            _spec(f"sol-{day_offset}", t),
            underlying="SOL",
            condition_id=f"c-sol-{day_offset}",
        )
        specs.append(sol)
    _store(tmp_path, [spec_to_row(s) for s in specs])

    open_count = 0
    orig_iter = historical_spec_catalog.HistoricalSpecCatalog.iter_near_window

    def _counting_iter(self, *args, **kwargs):
        nonlocal open_count
        open_count += 1
        return orig_iter(self, *args, **kwargs)

    monkeypatch.setattr(
        historical_spec_catalog.HistoricalSpecCatalog,
        "iter_near_window",
        _counting_iter,
    )
    monkeypatch.setattr(universe_resolver, "MAX_SPAN_COVERAGE_CONTRACTS", 3)

    backend = LocalStorageBackend(tmp_path)
    sol_filter: dict[str, JsonValue] = {
        "underlying": "SOL",
        "contract_subtype": "direction",
        "min_duration_minutes": 15,
        "max_duration_minutes": 15,
    }
    end_day = (START + dt.timedelta(days=5)).date()
    end_ts = START + dt.timedelta(days=6)
    resolved_start, per_filter = universe_resolver.resolve_stored_crypto_window(
        backend,
        [sol_filter],
        end_day,
        end_ts,
    )

    assert open_count == 1
    assert 0 < len(per_filter[0]) <= 3
    assert all(cid.startswith("polymarket:sol-") for cid in per_filter[0])
    since = dt.datetime.combine(resolved_start, dt.time(), tzinfo=dt.timezone.utc)
    expected = universe_resolver.resolve_stored_crypto_contract_ids(
        backend, [sol_filter], since, end_ts
    )
    assert per_filter == expected


def test_max_contracts_is_enforced_globally_across_arrow_batches(tmp_path: Path) -> None:
    """``max_contracts`` caps across ALL 20k-row batches after sorting, not per batch."""
    late = spec_to_row(
        replace(_spec("late", START + dt.timedelta(hours=2)), contract_subtype="threshold")
    )
    rows = [
        {**late, "instrument_id": f"polymarket:late-{i}", "condition_id": f"c-late-{i}"}
        for i in range(20_000)
    ]
    rows.extend(
        spec_to_row(
            replace(
                _spec(f"early-{i}", START + dt.timedelta(minutes=i + 1)),
                contract_subtype="threshold",
            )
        )
        for i in range(5)
    )
    backend = _store(tmp_path, rows)

    capped_filter: dict[str, JsonValue] = {
        "underlying": "BTC",
        "contract_subtype": "threshold",
        "max_contracts": 5,
    }
    ids = _resolve(backend, capped_filter)
    expected = [f"polymarket:early-{i}" for i in range(5)]
    assert ids == expected

    _, window_ids_explicit = universe_resolver.resolve_stored_crypto_window(
        backend, [capped_filter], START.date(), START + DAY, start_date=START.date()
    )
    assert window_ids_explicit == [expected]

    _, window_ids_omitted = universe_resolver.resolve_stored_crypto_window(
        backend, [capped_filter], START.date(), START + DAY, start_date=None
    )
    assert window_ids_omitted == [expected]


def test_default_1990_start_date_auto_narrows_like_omitted_start_and_scales(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Passing 1990-01-01 auto-narrows under the cap instead of 422; non-default still fails."""
    import time

    base = dt.datetime(2026, 3, 1, tzinfo=dt.timezone.utc)
    rows = []
    for i in range(40_000):
        coin = ("BTC", "ETH", "SOL", "XRP")[i % 4]
        t = base + dt.timedelta(minutes=15 * (i // 4))
        rows.append(
            spec_to_row(
                replace(
                    _spec(f"{coin.lower()}-updown-15m-{i}", t),
                    underlying=coin,
                    condition_id=f"c-{coin}-{i}",
                )
            )
        )
    backend = _store(tmp_path, rows)
    sol_filter: dict[str, JsonValue] = {
        "underlying": "SOL",
        "contract_subtype": "direction",
        "min_duration_minutes": 15,
        "max_duration_minutes": 15,
    }
    end_d = dt.date(2026, 12, 20)
    end_ts = dt.datetime(2026, 12, 21, tzinfo=dt.timezone.utc)

    t0 = time.perf_counter()
    start_1990, ids_1990 = universe_resolver.resolve_stored_crypto_window(
        backend, [sol_filter], end_d, end_ts, start_date=dt.date(1990, 1, 1)
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0
    start_none, ids_none = universe_resolver.resolve_stored_crypto_window(
        backend, [sol_filter], end_d, end_ts, start_date=None
    )
    assert start_1990 == start_none
    assert start_1990 > dt.date(1990, 1, 1)
    assert ids_1990 == ids_none
    assert 0 < len(ids_1990[0]) <= universe_resolver.MAX_SPAN_COVERAGE_CONTRACTS

    # A non-default explicit window that exceeds the cap still raises.
    monkeypatch.setattr(universe_resolver, "MAX_SPAN_COVERAGE_CONTRACTS", 500)
    with pytest.raises(universe_resolver.UnsupportedPredictionFilterError, match="shorter window"):
        universe_resolver.resolve_stored_crypto_window(
            backend, [sol_filter], end_d, end_ts, start_date=dt.date(2026, 3, 1)
        )


def _make_range_test_rows(n: int = 60_000) -> list[dict[str, str]]:
    base_ts = dt.datetime(2026, 12, 20, 0, 0, tzinfo=dt.timezone.utc)
    rows: list[dict[str, str]] = []
    for i in range(n):
        row = spec_to_row(
            replace(
                _spec(
                    f"sol-updown-15m-{i}",
                    base_ts - dt.timedelta(minutes=15 * ((n - 1 - i) // 4)),
                ),
                underlying=("BTC", "ETH", "SOL", "XRP")[i % 4],
                condition_id=f"0x{i:064x}",
                yes_token_id=f"{i:077d}",
                no_token_id=f"{i + 1_000_000:077d}",
            )
        )
        # Pin one 2028 threshold row in RG 4 so stats don't date-prune RG 4.
        if i == 40_000:
            row["expiry"] = "2028-01-01T00:00:00+00:00"
            row["contract_subtype"] = "threshold"
        rows.append(row)
    return rows


class _VersionedRangeBackend(LocalStorageBackend):
    def __init__(self, root: Path, raw: bytes) -> None:
        super().__init__(root_dir=root)
        self.raw = raw
        self.version = "etag-v1"
        self.gets = 0
        self.bytes_read = 0
        self.ranges: list[tuple[int, int]] = []

    def stat(self, key: str) -> RangeReadStat:
        return RangeReadStat(size=len(self.raw), version=self.version)

    def read_range(self, key: str, offset: int, length: int, version: str) -> bytes:
        if version != self.version:
            raise RangeReadVersionChangedError(f"{key} version mismatch")
        self.gets += 1
        self.bytes_read += length
        self.ranges.append((offset, offset + length))
        return self.raw[offset : offset + length]


def _assert_rg_heavy_columns_skipped(
    payload: bytes, rg_indices: list[int], ranges: list[tuple[int, int]]
) -> None:
    import pyarrow.parquet as pq

    meta = pq.ParquetFile(io.BytesIO(payload)).metadata
    heavy_cols = {"condition_id", "yes_token_id", "no_token_id"}
    for rg_i in rg_indices:
        rg = meta.row_group(rg_i)
        for col_i in range(rg.num_columns):
            col = rg.column(col_i)
            if col.path_in_schema not in heavy_cols:
                continue
            c_start = (
                col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
            )
            c_end = c_start + col.total_compressed_size
            assert all(r_end <= c_start or r_start >= c_end for r_start, r_end in ranges)


def test_projected_window_specs_cache_and_scale_subsecond_cold_and_warm(
    tmp_path: Path,
) -> None:
    """Two-phase window scan skips heavy columns in non-matching RGs and caches warm reads."""
    import time

    rows = _make_range_test_rows()
    buf = io.BytesIO()
    pd.DataFrame(rows).to_parquet(buf, index=False, row_group_size=10_000)
    payload_v1 = buf.getvalue()

    backend = _VersionedRangeBackend(tmp_path, payload_v1)
    backend.write_bytes("prediction_markets/spec_catalog.parquet", payload_v1)
    sol_filter: dict[str, JsonValue] = {
        "underlying": "SOL",
        "contract_subtype": "direction",
        "min_duration_minutes": 15,
        "max_duration_minutes": 15,
    }
    end_d = dt.date(2026, 12, 20)
    end_ts = dt.datetime(2026, 12, 21, tzinfo=dt.timezone.utc)

    t0 = time.perf_counter()
    start_cold, ids_cold = universe_resolver.resolve_stored_crypto_window(
        backend, [sol_filter], end_d, end_ts, start_date=None
    )
    assert time.perf_counter() - t0 < 2.0
    assert 0 < len(ids_cold[0]) <= universe_resolver.MAX_SPAN_COVERAGE_CONTRACTS
    assert backend.bytes_read < len(payload_v1) * 0.5
    # Non-matching older RGs (0..3) skip heavy token/condition columns in Phase 2.
    _assert_rg_heavy_columns_skipped(payload_v1, [0, 1, 2, 3], backend.ranges[1:])

    # An explicit Dec window verifies Phase 1 also skips stats-overlapping RG 4 without Phase 2.
    backend_scoped = _VersionedRangeBackend(tmp_path / "scoped", payload_v1)
    backend_scoped.write_bytes("prediction_markets/spec_catalog.parquet", payload_v1)
    universe_resolver.resolve_stored_crypto_window(
        backend_scoped, [sol_filter], end_d, end_ts, start_date=dt.date(2026, 12, 1)
    )
    assert backend_scoped.bytes_read < len(payload_v1) * 0.35
    _assert_rg_heavy_columns_skipped(payload_v1, [0, 1, 2, 3, 4], backend_scoped.ranges[1:])

    backend.gets = 0
    backend.bytes_read = 0
    t1 = time.perf_counter()
    start_warm, ids_warm = universe_resolver.resolve_stored_crypto_window(
        backend, [sol_filter], end_d, end_ts, start_date=None
    )
    assert time.perf_counter() - t1 < 0.5
    assert backend.gets == 0
    assert backend.bytes_read == 0
    assert (start_warm, ids_warm) == (start_cold, ids_cold)


def test_projected_window_cache_invalidates_on_version_change_and_load_ids(
    tmp_path: Path,
) -> None:
    """Version bumps invalidate the cached footer/RGs, and ``load_ids`` prunes RGs."""
    rows = _make_range_test_rows(n=40_000)
    buf_v1 = io.BytesIO()
    pd.DataFrame(rows).to_parquet(buf_v1, index=False, row_group_size=20_000)
    payload_v1 = buf_v1.getvalue()

    backend = _VersionedRangeBackend(tmp_path, payload_v1)
    backend.write_bytes("prediction_markets/spec_catalog.parquet", payload_v1)
    sol_filter: dict[str, JsonValue] = {
        "underlying": "SOL",
        "contract_subtype": "direction",
        "min_duration_minutes": 15,
        "max_duration_minutes": 15,
    }
    end_d = dt.date(2026, 12, 20)
    end_ts = dt.datetime(2026, 12, 21, tzinfo=dt.timezone.utc)
    universe_resolver.resolve_stored_crypto_window(
        backend, [sol_filter], end_d, end_ts, start_date=None
    )

    rows.append(
        spec_to_row(
            replace(
                _spec("sol-new-v2", dt.datetime(2026, 12, 20, 12, 0, tzinfo=dt.timezone.utc)),
                underlying="SOL",
                condition_id="0x" + "f" * 64,
            )
        )
    )
    buf_v2 = io.BytesIO()
    pd.DataFrame(rows).to_parquet(buf_v2, index=False, row_group_size=20_000)
    payload_v2 = buf_v2.getvalue()
    backend.raw = payload_v2
    backend.version = "etag-v2"
    backend.bytes_read = 0
    backend.write_bytes("prediction_markets/spec_catalog.parquet", payload_v2)

    _, ids_v2 = universe_resolver.resolve_stored_crypto_window(
        backend, [sol_filter], end_d, end_ts, start_date=None
    )
    assert "polymarket:sol-new-v2" in ids_v2[0]
    assert backend.bytes_read > 0

    backend.gets = 0
    backend.bytes_read = 0
    loaded = historical_spec_catalog.HistoricalSpecCatalog(storage_backend=backend).load_ids(
        ["polymarket:sol-new-v2"]
    )
    assert [spec.instrument_id for spec in loaded] == ["polymarket:sol-new-v2"]
    assert backend.bytes_read < len(payload_v2) * 0.6


def test_resolve_stored_crypto_window_reads_filter_columns_only_and_keeps_full_iter_intact(
    tmp_path: Path,
) -> None:
    """ID resolution skips heavy metadata columns (questions, token ids, URLs)."""
    heavy_question = "Will SOL close above target in this 15 minute window? " + ("q" * 240)
    rows: list[dict[str, str]] = []
    for i in range(6_000):
        day = dt.datetime(2026, 12, 18, 0, 0, tzinfo=dt.timezone.utc) + dt.timedelta(minutes=15 * i)
        spec = replace(
            _spec(f"sol-heavy-{i:05d}", day),
            underlying="SOL",
            condition_id=f"0x{i:064x}",
            yes_token_id=f"{10**70 + i}",
            no_token_id=f"{2 * 10**70 + i}",
            question=f"{heavy_question}-{i}",
            slug=f"sol-updown-15m-{i:06d}",
            event_url=f"https://polymarket.com/event/sol-updown-15m-{i:06d}",
        )
        rows.append(spec_to_row(spec))
    buf = io.BytesIO()
    pd.DataFrame(rows).to_parquet(buf, index=False, row_group_size=3_000)
    payload = buf.getvalue()

    backend = _VersionedRangeBackend(tmp_path, payload)
    backend.write_bytes("prediction_markets/spec_catalog.parquet", payload)
    sol_filter: dict[str, JsonValue] = {
        "underlying": "SOL",
        "contract_subtype": "direction",
        "min_duration_minutes": 15,
        "max_duration_minutes": 15,
    }
    end_d = dt.date(2026, 12, 20)
    end_ts = dt.datetime(2026, 12, 21, tzinfo=dt.timezone.utc)

    _, per_filter = universe_resolver.resolve_stored_crypto_window(
        backend, [sol_filter], end_d, end_ts, start_date=dt.date(2026, 12, 18)
    )
    assert len(per_filter[0]) > 100
    assert backend.bytes_read < len(payload) * 0.45

    full_specs = list(
        historical_spec_catalog.HistoricalSpecCatalog(storage_backend=backend).iter_near_window(
            dt.datetime(2026, 12, 18, tzinfo=dt.timezone.utc),
            end_ts,
            predicate=historical_spec_catalog.CatalogPredicate(underlyings=("SOL",)),
        )
    )
    assert full_specs
    assert full_specs[0][0].yes_token_id.startswith("1000")
    assert full_specs[0][0].question is not None
    assert heavy_question in full_specs[0][0].question
