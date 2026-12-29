"""The catalog holds one background-fetch lane and remembers which series a fetch left short."""

from __future__ import annotations

from datetime import datetime, timezone

from rivus.core.market_data.catalog.field_store import FieldCatalogStore

T0 = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
T1 = datetime(2026, 1, 1, 13, tzinfo=timezone.utc)


def test_only_one_fetch_holds_the_lane_and_its_holder_is_readable(
    catalog: FieldCatalogStore,
) -> None:
    assert catalog.fetch_lane_holder() is None
    assert catalog.claim_fetch_lane("a", T0)
    assert not catalog.claim_fetch_lane("b", T1)
    assert catalog.fetch_lane_holder() == ("a", T0)


def test_a_takeover_succeeds_only_from_the_current_holder(catalog: FieldCatalogStore) -> None:
    catalog.claim_fetch_lane("a", T0)
    assert not catalog.take_over_fetch_lane("stale", "b", T1)
    assert catalog.fetch_lane_holder() == ("a", T0)
    assert catalog.take_over_fetch_lane("a", "b", T1)
    assert catalog.fetch_lane_holder() == ("b", T1)


def test_a_fetch_attempt_is_remembered_per_series(catalog: FieldCatalogStore) -> None:
    catalog.record_fetch_attempt("close", "us_equity:AAPL", T0)
    assert catalog.fetch_attempted_at("close", "us_equity:AAPL") == T0
    assert catalog.fetch_attempted_at("close", "us_equity:MSFT") is None
    assert catalog.fetch_attempted_at("volume", "us_equity:AAPL") is None


def test_fetch_attempted_at_many_batches_in_one_backend_call(
    catalog: FieldCatalogStore, monkeypatch: object
) -> None:
    import pytest

    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    pairs = [(f"field_{i % 3}", f"SYM{i:03d}") for i in range(40)]
    for pair in pairs[:10]:
        catalog.record_fetch_attempt(pair[0], pair[1], T0)
    catalog.record_fetch_attempt(pairs[10][0], pairs[10][1], T1)

    batch_calls: list[int] = []
    real_batch_read = catalog._backend.batch_read

    def _counting_batch_read(keys: list[str], *, consistent: bool = True):
        batch_calls.append(len(keys))
        return real_batch_read(keys, consistent=consistent)

    def _forbid_single_read(*_a: object, **_k: object):
        raise AssertionError("fetch_attempted_at_many must not issue per-pair read() calls")

    monkeypatch.setattr(catalog._backend, "batch_read", _counting_batch_read)
    monkeypatch.setattr(catalog._backend, "read", _forbid_single_read)

    found = catalog.fetch_attempted_at_many(pairs)
    assert batch_calls == [40]
    assert len(found) == 40
    for pair in pairs[:10]:
        assert found[pair] == T0
    assert found[pairs[10]] == T1
    for pair in pairs[11:]:
        assert found[pair] is None


def test_field_store_existing_series_keys_and_read_series_frame_bytes(tmp_path) -> None:
    from rivus.core.market_data.catalog.field_definition import FieldDefinition
    from rivus.core.market_data.fields.field.series_writer import (
        read_series_frame,
        read_series_frame_bytes,
    )
    from rivus.core.market_data.fields.field.store import FieldStore, FieldStoreLocation
    from rivus.core.market_data.fields.field.types import FieldCadence, FieldObservation
    from rivus.core.market_data.fields.types import AlignmentPolicy, Carry

    carry = Carry(engine_max_gap_bars=None, eval_max_gap_bars=None)
    defs = {
        "f_a": FieldDefinition(
            name="f_a",
            description="test field a",
            cadence=FieldCadence.DAILY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=carry,
        ),
        "f_b": FieldDefinition(
            name="f_b",
            description="test field b",
            cadence=FieldCadence.DAILY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=carry,
        ),
    }
    store = FieldStore(defs, location=FieldStoreLocation(root=tmp_path))
    store.append_many("AAPL", "f_a", [FieldObservation(T0, 1.5), FieldObservation(T1, 2.5)])

    pairs = [("f_a", "AAPL"), ("f_a", "us_equity:AAPL"), ("f_a", "MSFT"), ("f_b", "AAPL")]
    existing = store.existing_series_keys(pairs)
    assert existing == {("f_a", "AAPL"), ("f_a", "us_equity:AAPL")}
    for pair in pairs:
        assert (pair in existing) is store.series_exists(pair[0], pair[1])

    path = store.series_path("f_a", "AAPL")
    from_disk = read_series_frame(path)
    from_mem = read_series_frame_bytes(path.read_bytes())
    assert from_disk is not None
    assert from_mem.equals(from_disk)
