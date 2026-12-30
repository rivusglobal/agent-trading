"""Stage-one CSI reader: derives CSI 300 and CSI 500 from existing spans without writes.

Proves the reader-first migration contract:
- accepts existing ``origin/main`` ``universe_membership/csi.parquet`` snapshots read-only;
- pins one spans read per ``BasketClient`` lifetime across both indices;
- ignores stale shared hot copies (even with future mtimes) and legacy cold basket objects;
- prewarms sandboxed children from one atomic spans read;
- fails loud when cold spans are absent rather than falling back to split legacy cold baskets;
- preserves non-CSI basket behavior and offline local hot-store reads.
"""

from __future__ import annotations

import datetime as dt
import io
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.market_data.baskets import client as basket_client
from rivus.core.market_data.baskets.client import (
    BasketClient,
    basket_cold_key,
    basket_safe_id,
    merge_definitions,
    prewarm_basket_cache,
)
from rivus.core.market_data.baskets.csi_spans import (
    SPANS_KEY,
    csi_definitions,
    spans_to_bytes,
)
from rivus.core.market_data.baskets.errors import BasketNotFoundError
from rivus.core.market_data.baskets.index_membership import BasketIndexMembership
from rivus.core.market_data.baskets.types import (
    BasketConstituent,
    BasketDefinition,
    BasketSource,
)
from rivus.core.market_data.catalog import seed_data
from rivus.core.market_data.catalog.csi_membership import (
    MembershipSource,
    MembershipSpan,
    MembershipStamp,
    apply_constituent_list,
    members_on,
    spans_from_seed,
)
from rivus.core.market_data.catalog.seed_data import load_csi_membership_seed

pytestmark = pytest.mark.skipif(
    not seed_data._CSI_MEMBERSHIP_CSV.is_file(),
    reason="data file not distributed in the public copy",
)

CSI300_ETF = "ashare_equity:510300.SH"
CSI500_ETF = "ashare_equity:510500.SH"
SPY_ETF = "us_equity:SPY"
REBALANCE_DAY = dt.date(2026, 12, 14)

_ORIGIN_MAIN_SPANS_SCHEMA = pa.schema(
    [
        ("index_code", pa.string()),
        ("instrument_id", pa.string()),
        ("effective_from", pa.date32()),
        ("effective_to", pa.date32()),
        ("source", pa.string()),
        ("announced_at", pa.date32()),
    ]
)


class _ReadOnlySpyBackend(LocalStorageBackend):
    """Wraps LocalStorageBackend to record every key read and forbid all writes."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.read_keys: list[str] = []
        self.exists_keys: list[str] = []

    def read_bytes(self, key: str) -> bytes:
        self.read_keys.append(key)
        return super().read_bytes(key)

    def exists(self, key: str) -> bool:
        self.exists_keys.append(key)
        return super().exists(key)

    def write_bytes(self, key: str, data: bytes) -> None:
        raise AssertionError(f"stage-one reader must never write cold key {key!r}")

    def write_bytes_if_match(self, key: str, data: bytes, expected_version: str) -> str:
        raise AssertionError(f"stage-one reader must never CAS-write cold key {key!r}")

    def delete(self, key: str) -> None:
        raise AssertionError(f"stage-one reader must never delete cold key {key!r}")


def _seed_spans() -> tuple[MembershipSpan, ...]:
    return spans_from_seed(load_csi_membership_seed())


def _origin_main_spans_bytes(spans: tuple[MembershipSpan, ...]) -> bytes:
    """Serialize spans with the exact schema produced by origin/main csi_membership_source."""
    ordered = sorted(spans, key=lambda s: (s.index_code, s.effective_from, s.instrument_id))
    table = pa.Table.from_pylist(
        [
            {
                "index_code": s.index_code,
                "instrument_id": s.instrument_id,
                "effective_from": s.effective_from,
                "effective_to": s.effective_to,
                "source": s.source.value,
                "announced_at": s.announced_at,
            }
            for s in ordered
        ],
        schema=_ORIGIN_MAIN_SPANS_SCHEMA,
    )
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    return buffer.getvalue()


def _legacy_basket_bytes(spans: tuple[MembershipSpan, ...], index_code: str) -> bytes:
    buffer = io.BytesIO()
    merge_definitions(None, csi_definitions(spans, index_code)).to_parquet(buffer, index=False)
    return buffer.getvalue()


def _swap(
    spans: tuple[MembershipSpan, ...],
    index_code: str,
    new_symbol: str,
    effective: dt.date = REBALANCE_DAY,
) -> tuple[MembershipSpan, ...]:
    held = sorted(i.split(":")[1] for i in members_on(spans, index_code, dt.date(2026, 12, 1)))
    updated, _ = apply_constituent_list(
        spans,
        index_code=index_code,
        members=[*held[1:], new_symbol],
        stamp=MembershipStamp(
            effective=effective,
            source=MembershipSource.CSINDEX_DIFF,
        ),
    )
    return updated


def _codes(ids: frozenset[str]) -> set[str]:
    return {i.split(":")[1].split(".")[0] for i in ids}


def test_reader_accepts_existing_main_schema_spans_snapshot_without_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    cold_root = tmp_path / "cold"
    writer = LocalStorageBackend(cold_root)
    base = _seed_spans()
    updated = _swap(_swap(base, "300", "999300.SH"), "500", "999500.SH")
    writer.write_bytes(SPANS_KEY, _origin_main_spans_bytes(updated))

    spy = _ReadOnlySpyBackend(cold_root)
    monkeypatch.setattr(basket_client, "_get_cold_store_backend", lambda: spy)

    hot = tmp_path / "hot"
    client = BasketClient(hot)
    csi300 = BasketIndexMembership(client, CSI300_ETF)
    csi500 = BasketIndexMembership(client, CSI500_ETF)

    assert client.has_coverage(CSI300_ETF)
    assert client.earliest_filed_date_if_stored(CSI300_ETF) == dt.date(2014, 12, 1)
    assert csi300.members_at(dt.date(2015, 6, 14)) == _codes(
        members_on(base, "300", dt.date(2015, 6, 14))
    )
    assert csi300.members_at(dt.date(2015, 6, 15)) == _codes(
        members_on(base, "300", dt.date(2015, 6, 15))
    )
    assert "999300" not in csi300.members_at(REBALANCE_DAY - dt.timedelta(days=1))
    assert "999300" in csi300.members_at(REBALANCE_DAY)
    assert "999500" in csi500.members_at(REBALANCE_DAY)

    assert spy.read_keys == [SPANS_KEY]
    assert basket_cold_key(CSI300_ETF) not in spy.read_keys
    assert basket_cold_key(CSI500_ETF) not in spy.read_keys
    assert basket_cold_key(CSI300_ETF) not in spy.exists_keys
    assert basket_cold_key(CSI500_ETF) not in spy.exists_keys
    assert not hot.exists()


def test_live_reader_pins_single_spans_generation_across_both_indices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    store = LocalStorageBackend(tmp_path / "cold")
    gen1 = _seed_spans()
    gen2 = _swap(_swap(gen1, "300", "888300.SH"), "500", "888500.SH")
    store.write_bytes(SPANS_KEY, spans_to_bytes(gen1))
    monkeypatch.setattr(basket_client, "_get_cold_store_backend", lambda: store)

    client = BasketClient(tmp_path / "hot")
    assert "888300" not in BasketIndexMembership(client, CSI300_ETF).members_at(REBALANCE_DAY)

    # Advance cold spans after client already loaded CSI 300.
    store.write_bytes(SPANS_KEY, spans_to_bytes(gen2))

    # Same client stays pinned to generation 1 for CSI 500 as well.
    assert client.has_coverage(CSI500_ETF)
    assert "888500" not in BasketIndexMembership(client, CSI500_ETF).members_at(REBALANCE_DAY)

    # A fresh client observes generation 2 consistently on both indices.
    fresh = BasketClient(tmp_path / "hot")
    assert "888300" in BasketIndexMembership(fresh, CSI300_ETF).members_at(REBALANCE_DAY)
    assert "888500" in BasketIndexMembership(fresh, CSI500_ETF).members_at(REBALANCE_DAY)


def test_live_reader_and_prewarm_ignore_newer_stale_hot_copy_and_legacy_cold_baskets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    cold_root = tmp_path / "cold"
    writer = LocalStorageBackend(cold_root)
    stale_spans = _seed_spans()
    fresh_spans = _swap(_swap(stale_spans, "300", "777300.SH"), "500", "777500.SH")
    writer.write_bytes(SPANS_KEY, spans_to_bytes(fresh_spans))
    writer.write_bytes(basket_cold_key(CSI300_ETF), _legacy_basket_bytes(stale_spans, "300"))
    writer.write_bytes(basket_cold_key(CSI500_ETF), _legacy_basket_bytes(stale_spans, "500"))

    hot = tmp_path / "hot"
    hot.mkdir()
    stale_hot = hot / f"{basket_safe_id(CSI300_ETF)}.parquet"
    stale_bytes = _legacy_basket_bytes(stale_spans, "300")
    stale_hot.write_bytes(stale_bytes)
    future = stale_hot.stat().st_mtime + 60
    os.utime(stale_hot, (future, future))

    spy = _ReadOnlySpyBackend(cold_root)
    monkeypatch.setattr(basket_client, "_get_cold_store_backend", lambda: spy)

    live = BasketClient(hot)
    assert "777300" in BasketIndexMembership(live, CSI300_ETF).members_at(REBALANCE_DAY)
    assert "777500" in BasketIndexMembership(live, CSI500_ETF).members_at(REBALANCE_DAY)
    assert stale_hot.read_bytes() == stale_bytes

    child_root = tmp_path / "child-scratch"
    prewarm_basket_cache([CSI300_ETF, CSI500_ETF], basket_root=child_root)
    assert spy.read_keys == [SPANS_KEY, SPANS_KEY]
    assert basket_cold_key(CSI300_ETF) not in spy.read_keys
    assert basket_cold_key(CSI500_ETF) not in spy.read_keys

    monkeypatch.setenv("RIVUS_BAR_NO_BACKFILL", "1")
    child = BasketClient(child_root)
    assert "777300" in BasketIndexMembership(child, CSI300_ETF).members_at(REBALANCE_DAY)
    assert "777500" in BasketIndexMembership(child, CSI500_ETF).members_at(REBALANCE_DAY)


def test_prewarm_materializes_both_csi_indices_from_one_spans_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    store = LocalStorageBackend(tmp_path / "cold")
    gen1 = _seed_spans()
    gen2 = _swap(_swap(gen1, "300", "666300.SH"), "500", "666500.SH")
    store.write_bytes(SPANS_KEY, spans_to_bytes(gen1))

    reads: list[str] = []
    original_read = store.read_bytes

    def mutating_read(key: str) -> bytes:
        reads.append(key)
        data = original_read(key)
        if key == SPANS_KEY and len(reads) == 1:
            store.write_bytes(SPANS_KEY, spans_to_bytes(gen2))
        return data

    monkeypatch.setattr(store, "read_bytes", mutating_read)
    monkeypatch.setattr(basket_client, "_get_cold_store_backend", lambda: store)

    child_root = tmp_path / "child-atomic"
    prewarm_basket_cache([CSI300_ETF, CSI500_ETF], basket_root=child_root)

    assert reads == [SPANS_KEY]
    monkeypatch.setenv("RIVUS_BAR_NO_BACKFILL", "1")
    child = BasketClient(child_root)
    assert "666300" not in BasketIndexMembership(child, CSI300_ETF).members_at(REBALANCE_DAY)
    assert "666500" not in BasketIndexMembership(child, CSI500_ETF).members_at(REBALANCE_DAY)


def test_rolling_upgrade_child_accepts_legacy_prewarmed_parquets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spans = _seed_spans()
    child_root = tmp_path / "legacy-parent-prewarm"
    child_root.mkdir()
    (child_root / f"{basket_safe_id(CSI300_ETF)}.parquet").write_bytes(
        _legacy_basket_bytes(spans, "300")
    )
    (child_root / f"{basket_safe_id(CSI500_ETF)}.parquet").write_bytes(
        _legacy_basket_bytes(spans, "500")
    )

    monkeypatch.setenv("RIVUS_BAR_NO_BACKFILL", "1")
    monkeypatch.setattr(
        basket_client,
        "_get_cold_store_backend",
        lambda: (_ for _ in ()).throw(AssertionError("child must not touch cold store")),
    )
    child = BasketClient(child_root)
    assert child.has_coverage(CSI300_ETF)
    assert child.has_coverage(CSI500_ETF)
    assert BasketIndexMembership(child, CSI300_ETF).members_at(dt.date(2020, 3, 17)) == _codes(
        members_on(spans, "300", dt.date(2020, 3, 17))
    )
    assert BasketIndexMembership(child, CSI500_ETF).members_at(dt.date(2020, 3, 17)) == _codes(
        members_on(spans, "500", dt.date(2020, 3, 17))
    )


def test_missing_spans_fails_loud_even_when_legacy_cold_baskets_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    cold_root = tmp_path / "cold"
    writer = LocalStorageBackend(cold_root)
    legacy_bytes = _legacy_basket_bytes(_seed_spans(), "300")
    writer.write_bytes(basket_cold_key(CSI300_ETF), legacy_bytes)
    # Plant a stale shared hot copy under ${RIVUS_DATA_ROOT}/basket as well.
    shared_hot = tmp_path / "basket"
    shared_hot.mkdir()
    (shared_hot / f"{basket_safe_id(CSI300_ETF)}.parquet").write_bytes(legacy_bytes)
    spy = _ReadOnlySpyBackend(cold_root)
    monkeypatch.setattr(basket_client, "_get_cold_store_backend", lambda: spy)

    # Default shared-root client refuses both legacy cold baskets and shared hot copies.
    client = BasketClient()
    assert not client.has_coverage(CSI300_ETF)
    assert client.earliest_filed_date_if_stored(CSI300_ETF) is None
    with pytest.raises(BasketNotFoundError, match=SPANS_KEY):
        client.get_basket(CSI300_ETF, dt.datetime(2026, 12, 14, tzinfo=dt.timezone.utc))
    with pytest.raises(RuntimeError, match="prewarm_basket_cache"):
        prewarm_basket_cache([CSI300_ETF], basket_root=tmp_path / "child")
    assert basket_cold_key(CSI300_ETF) not in spy.read_keys


def test_non_csi_baskets_and_empty_index_prewarm_and_offline_local_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    store = LocalStorageBackend(tmp_path / "cold")
    spy_def = BasketDefinition(
        etf_instrument_id=SPY_ETF,
        period_end=dt.date(2025, 3, 31),
        filed_at=dt.datetime(2025, 5, 29, tzinfo=dt.timezone.utc),
        source=BasketSource.SEC_NPORT,
        constituents=(BasketConstituent("us_equity:AAPL", 0.07, 100.0, 20000.0),),
        accession_number="0001752724-25-000001",
    )
    buf = io.BytesIO()
    merge_definitions(None, (spy_def,)).to_parquet(buf, index=False)
    store.write_bytes(basket_cold_key(SPY_ETF), buf.getvalue())

    only_300 = tuple(s for s in _seed_spans() if s.index_code == "300")
    store.write_bytes(SPANS_KEY, spans_to_bytes(only_300))
    monkeypatch.setattr(basket_client, "_get_cold_store_backend", lambda: store)

    client = BasketClient(tmp_path / "hot")
    assert BasketIndexMembership(client, SPY_ETF).members_at(dt.date(2025, 6, 1)) == frozenset(
        {"AAPL"}
    )
    prewarm_basket_cache([SPY_ETF, CSI300_ETF], basket_root=tmp_path / "child-mixed")
    assert (tmp_path / "child-mixed" / f"{basket_safe_id(SPY_ETF)}.parquet").exists()
    assert (tmp_path / "child-mixed" / f"{basket_safe_id(CSI300_ETF)}.parquet").exists()

    with pytest.raises(RuntimeError, match="prewarm_basket_cache"):
        prewarm_basket_cache([CSI500_ETF], basket_root=tmp_path / "child-missing-500")

    # Offline local hot-only mode (no cold store configured) still reads local CSI parquets.
    monkeypatch.setattr(basket_client, "_get_cold_store_backend", lambda: None)
    offline_hot = tmp_path / "offline-hot"
    offline_hot.mkdir()
    (offline_hot / f"{basket_safe_id(CSI300_ETF)}.parquet").write_bytes(
        _legacy_basket_bytes(only_300, "300")
    )
    offline_client = BasketClient(offline_hot)
    assert offline_client.has_coverage(CSI300_ETF)
    assert BasketIndexMembership(offline_client, CSI300_ETF).members_at(
        dt.date(2020, 3, 17)
    ) == _codes(members_on(only_300, "300", dt.date(2020, 3, 17)))
