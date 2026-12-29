"""Unit and property tests for the DB-agnostic data coverage store contract and hook."""

from __future__ import annotations

import ast
import inspect
import json
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rivus.core.market_data import data_coverage_store, data_coverage_store_hook
from rivus.core.market_data.data_coverage_store import (
    BAR_COVERAGE_FIELD,
    PENDING_INITIAL_BACKFILL_REASON,
    DataCoverageKey,
    DataCoverageQuarantine,
    DataCoverageRecord,
    DataCoverageStore,
    dedupe_coverage_records,
    dedupe_quarantine_updates,
    serialize_quarantine_detail,
)
from rivus.core.market_data.data_coverage_store_hook import (
    clear_data_coverage_store_factory,
    optional_data_coverage_store,
    override_data_coverage_store_factory,
    require_data_coverage_store,
    set_data_coverage_store_factory,
)


class _InMemoryDataCoverageStore:
    """Reference in-memory implementation exercising the DataCoverageStore protocol."""

    def __init__(self) -> None:
        self._rows: dict[DataCoverageKey, DataCoverageRecord] = {}

    def get_many(
        self, keys: Sequence[DataCoverageKey]
    ) -> dict[DataCoverageKey, DataCoverageRecord]:
        return {k: self._rows[k] for k in dict.fromkeys(keys) if k in self._rows}

    def list_by_venue_freq_prefix(
        self,
        venue: str,
        freq: str,
        instrument_prefix: str = "",
        *,
        field: str = BAR_COVERAGE_FIELD,
    ) -> tuple[DataCoverageRecord, ...]:
        matched = [
            rec
            for rec in self._rows.values()
            if rec.venue == venue
            and rec.freq == freq
            and rec.field == field
            and rec.instrument_id.startswith(instrument_prefix)
        ]
        return tuple(sorted(matched, key=lambda rec: rec.key.sort_key()))

    def upsert_many(self, records: Sequence[DataCoverageRecord]) -> int:
        written = 0
        for rec in dedupe_coverage_records(records):
            existing = self._rows.get(rec.key)
            if existing is None or rec.epoch >= existing.epoch:
                self._rows[rec.key] = rec
                written += 1
        return written

    def mark_quarantined_many(self, updates: Sequence[DataCoverageQuarantine]) -> int:
        written = 0
        for upd in dedupe_quarantine_updates(updates):
            existing = self._rows.get(upd.key)
            if existing is not None and upd.epoch < existing.epoch:
                continue
            if existing is None or upd.epoch > existing.epoch:
                self._rows[upd.key] = DataCoverageRecord(
                    venue=upd.key.venue,
                    instrument_id=upd.key.instrument_id,
                    freq=upd.key.freq,
                    field=upd.key.field,
                    epoch=upd.epoch,
                    quarantine_reason=upd.reason,
                    quarantine_detail=upd.detail,
                    live_capable=False,
                    pit_safe=False,
                )
            else:
                self._rows[upd.key] = DataCoverageRecord(
                    venue=existing.venue,
                    instrument_id=existing.instrument_id,
                    freq=existing.freq,
                    field=existing.field,
                    first_date=existing.first_date,
                    last_date=existing.last_date,
                    pct_covered=existing.pct_covered,
                    nan_share=existing.nan_share,
                    missing_months=existing.missing_months,
                    epoch=upd.epoch,
                    quarantine_reason=upd.reason,
                    quarantine_detail=upd.detail,
                    live_capable=False,
                    pit_safe=existing.pit_safe,
                )
            written += 1
        return written

    def seed_pending_if_absent(
        self,
        keys: Sequence[DataCoverageKey],
        *,
        reason: str = PENDING_INITIAL_BACKFILL_REASON,
        detail: Mapping[str, object] | None = None,
    ) -> int:
        seeded = 0
        for key in sorted(dict.fromkeys(keys), key=DataCoverageKey.sort_key):
            if key in self._rows:
                continue
            self._rows[key] = DataCoverageRecord(
                venue=key.venue,
                instrument_id=key.instrument_id,
                freq=key.freq,
                field=key.field,
                quarantine_reason=reason,
                quarantine_detail=detail,
                live_capable=False,
                pit_safe=False,
            )
            seeded += 1
        return seeded


def test_modules_have_zero_sql_driver_imports() -> None:
    forbidden = {"psycopg2", "psycopg", "asyncpg", "sqlalchemy", "sqlite3"}
    for module in (data_coverage_store, data_coverage_store_hook):
        source = Path(inspect.getfile(module)).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".", 1)[0])
        assert imported.isdisjoint(forbidden), f"unexpected DB imports: {imported & forbidden}"


@pytest.mark.parametrize(
    ("venue", "instrument_id", "freq", "field"),
    [
        ("", "AAPL", "1d", ""),
        ("   ", "AAPL", "1d", ""),
        ("us_equity", "", "1d", ""),
        ("us_equity", "   ", "1d", ""),
        ("us_equity", "AAPL", "", ""),
        ("us_equity", "AAPL", "   ", ""),
        ("us_equity", "AAPL", "1d", "   "),
        ("sec_xbrl", "AAPL", "   ", "roe"),
    ],
)
def test_data_coverage_key_rejects_invalid_components(
    venue: str, instrument_id: str, freq: str, field: str
) -> None:
    with pytest.raises(ValueError):
        DataCoverageKey(venue=venue, instrument_id=instrument_id, freq=freq, field=field)


def test_data_coverage_key_allows_cadenceless_field_row() -> None:
    key = DataCoverageKey(venue="sec_xbrl", instrument_id="AAPL", freq="", field="roe")
    assert key.sort_key() == ("sec_xbrl", "AAPL", "", "roe")


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"first_date": date(2025, 1, 1), "last_date": None}, ValueError),
        ({"first_date": None, "last_date": date(2025, 1, 1)}, ValueError),
        ({"first_date": date(2025, 1, 2), "last_date": date(2025, 1, 1)}, ValueError),
        (
            {
                "first_date": datetime(2025, 1, 1, tzinfo=timezone.utc),
                "last_date": date(2025, 1, 2),
            },
            TypeError,
        ),
        ({"pct_covered": -0.01}, ValueError),
        ({"pct_covered": 1.01}, ValueError),
        ({"pct_covered": float("nan")}, ValueError),
        ({"pct_covered": float("inf")}, ValueError),
        ({"pct_covered": True}, TypeError),
        ({"nan_share": -0.001}, ValueError),
        ({"nan_share": 1.001}, ValueError),
        ({"nan_share": float("nan")}, ValueError),
        ({"epoch": -1}, ValueError),
        ({"epoch": True}, TypeError),
        ({"quarantine_reason": ""}, ValueError),
        ({"quarantine_reason": "   "}, ValueError),
        ({"quarantine_detail": {"ratio": float("nan")}}, ValueError),
        ({"quarantine_detail": ["not", "an", "object"]}, TypeError),
        ({"quarantine_detail": {1: "non-str-key"}}, TypeError),
        ({"missing_months": ("2025-13",)}, ValueError),
        ({"missing_months": ("2025-00",)}, ValueError),
        ({"missing_months": ("2025-01,2025-02",)}, ValueError),
        ({"missing_months": ("2025-01\n",)}, ValueError),
        ({"missing_months": ("\u0662\u0660\u0662\u0665-01",)}, ValueError),
        ({"updated_at": datetime(2025, 1, 1, 12, 0)}, ValueError),
    ],
)
def test_data_coverage_record_validation_matches_sql_checks(
    kwargs: dict[str, object], exc_type: type[Exception]
) -> None:
    with pytest.raises(exc_type):
        DataCoverageRecord(venue="us_equity", instrument_id="AAPL", freq="1d", **kwargs)


def test_quarantine_detail_is_deeply_frozen_and_rejects_cycles() -> None:
    nested: dict[str, object] = {"ratio": 4.0}
    gaps = ["2025-06-09T13:30:00Z"]
    source: dict[str, object] = {"nested": nested, "gap_timestamps": gaps}
    record = DataCoverageRecord(
        venue="us_equity",
        instrument_id="AAPL",
        freq="1d",
        quarantine_reason="split_unverified",
        quarantine_detail=source,
        updated_at=datetime(2025, 6, 10, 0, 0, tzinfo=timezone.utc),
    )
    # Post-construction mutations on caller's outer/nested containers cannot affect record.
    source["mutated"] = True
    nested["ratio"] = float("nan")
    gaps.append("2025-06-10T13:30:00Z")

    assert record.is_quarantined
    assert isinstance(record.quarantine_detail, MappingProxyType)
    assert "mutated" not in record.quarantine_detail
    frozen_nested = record.quarantine_detail["nested"]
    assert isinstance(frozen_nested, MappingProxyType)
    assert frozen_nested["ratio"] == 4.0
    assert record.quarantine_detail["gap_timestamps"] == ("2025-06-09T13:30:00Z",)
    with pytest.raises(TypeError):
        cast(dict[str, object], record.quarantine_detail)["extra"] = 1
    with pytest.raises(TypeError):
        cast(dict[str, object], frozen_nested)["ratio"] = 2.0

    serialized = serialize_quarantine_detail(record.quarantine_detail)
    assert serialized is not None
    assert json.loads(serialized) == {
        "gap_timestamps": ["2025-06-09T13:30:00Z"],
        "nested": {"ratio": 4.0},
    }

    cyclic_dict: dict[str, object] = {}
    cyclic_dict["self"] = cyclic_dict
    with pytest.raises(ValueError, match="circular reference"):
        DataCoverageRecord(
            venue="us_equity",
            instrument_id="AAPL",
            freq="1d",
            quarantine_detail=cyclic_dict,
        )

    cyclic_list: list[object] = []
    cyclic_list.append(cyclic_list)
    with pytest.raises(ValueError, match="circular reference"):
        DataCoverageRecord(
            venue="us_equity",
            instrument_id="AAPL",
            freq="1d",
            quarantine_detail={"items": cyclic_list},
        )


def test_data_coverage_quarantine_validation_and_deep_freeze() -> None:
    key = DataCoverageKey("us_equity", "USO", "1d")
    nested = {"bad_bars": 2}
    upd = DataCoverageQuarantine(
        key=key, epoch=1, reason="tiingo_inconsistent_ohlc", detail={"meta": nested}
    )
    nested["bad_bars"] = 999
    assert isinstance(upd.detail, MappingProxyType)
    assert isinstance(upd.detail["meta"], MappingProxyType)
    assert upd.detail["meta"]["bad_bars"] == 2

    with pytest.raises(ValueError):
        DataCoverageQuarantine(key=key, epoch=-1, reason="bad")
    with pytest.raises(TypeError):
        DataCoverageQuarantine(key=key, epoch=True, reason="bad")
    with pytest.raises(ValueError):
        DataCoverageQuarantine(key=key, epoch=0, reason="   ")
    with pytest.raises(TypeError):
        DataCoverageQuarantine(key=cast(DataCoverageKey, "not-a-key"), epoch=0, reason="bad")


@given(
    updates=st.lists(
        st.builds(
            DataCoverageQuarantine,
            key=st.builds(
                DataCoverageKey,
                venue=st.sampled_from(["us_equity", "okx_perp"]),
                instrument_id=st.sampled_from(["AAPL", "USO", "EWJ"]),
                freq=st.sampled_from(["1d", "1h"]),
            ),
            epoch=st.integers(min_value=0, max_value=5),
            reason=st.sampled_from(["split_unverified", "tiingo_inconsistent_ohlc", "gap"]),
        ),
        min_size=1,
        max_size=25,
    )
)
def test_dedupe_quarantine_updates_enforces_pk_order_and_epoch_monotonicity(
    updates: list[DataCoverageQuarantine],
) -> None:
    deduped = dedupe_quarantine_updates(updates)
    sort_keys = [upd.key.sort_key() for upd in deduped]
    assert sort_keys == sorted(sort_keys)
    assert len(sort_keys) == len(set(sort_keys))

    by_key = {upd.key: upd for upd in deduped}
    for key in {upd.key for upd in updates}:
        matching = [upd for upd in updates if upd.key == key]
        max_epoch = max(upd.epoch for upd in matching)
        expected = [upd for upd in matching if upd.epoch == max_epoch][-1]
        assert by_key[key] == expected


def test_reference_store_quarantine_seed_and_prefix_contract() -> None:
    store: DataCoverageStore = _InMemoryDataCoverageStore()
    k1 = DataCoverageKey("polymarket_sports", "cbb-duke-unc", "1m")
    k2 = DataCoverageKey("polymarket_sports", "nba-lal-bos", "1m")
    assert store.seed_pending_if_absent([k1, k2], detail={"origin": "auto"}) == 2
    assert store.seed_pending_if_absent([k1]) == 0

    assert (
        store.mark_quarantined_many(
            [DataCoverageQuarantine(key=k1, epoch=1, reason="gap_detected", detail={"gaps": [1]})]
        )
        == 1
    )
    assert (
        store.mark_quarantined_many(
            [DataCoverageQuarantine(key=k1, epoch=0, reason="stale_ignored")]
        )
        == 0
    )
    cbb = store.list_by_venue_freq_prefix("polymarket_sports", "1m", "cbb-")
    assert len(cbb) == 1
    assert cbb[0].epoch == 1
    assert cbb[0].quarantine_reason == "gap_detected"
    assert cbb[0].quarantine_detail == {"gaps": (1,)}


_NON_BLANK_TEXT = st.text(
    alphabet=st.characters(min_codepoint=48, max_codepoint=122, categories=("Lu", "Ll", "Nd")),
    min_size=1,
    max_size=8,
)


@given(
    records=st.lists(
        st.builds(
            DataCoverageRecord,
            venue=st.sampled_from(["us_equity", "okx_perp"]),
            instrument_id=st.sampled_from(["AAPL", "MSFT", "USO"]),
            freq=st.sampled_from(["1d", "1h"]),
            epoch=st.integers(min_value=0, max_value=5),
            pct_covered=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
            nan_share=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        ),
        min_size=1,
        max_size=25,
    )
)
def test_dedupe_coverage_records_enforces_pk_order_and_epoch_monotonicity(
    records: list[DataCoverageRecord],
) -> None:
    deduped = dedupe_coverage_records(records)
    sort_keys = [rec.key.sort_key() for rec in deduped]
    assert sort_keys == sorted(sort_keys)
    assert len(sort_keys) == len(set(sort_keys))

    by_key = {rec.key: rec for rec in deduped}
    for key in {rec.key for rec in records}:
        matching = [rec for rec in records if rec.key == key]
        max_epoch = max(rec.epoch for rec in matching)
        expected = [rec for rec in matching if rec.epoch == max_epoch][-1]
        assert by_key[key] == expected


@given(
    initial_epoch=st.integers(min_value=0, max_value=10),
    incoming_epoch=st.integers(min_value=0, max_value=10),
    ticker=_NON_BLANK_TEXT,
)
def test_monotonic_epoch_invariant_in_reference_store(
    initial_epoch: int, incoming_epoch: int, ticker: str
) -> None:
    store: DataCoverageStore = _InMemoryDataCoverageStore()
    key = DataCoverageKey(venue="us_equity", instrument_id=ticker, freq="1d")
    initial = DataCoverageRecord(
        venue="us_equity",
        instrument_id=ticker,
        freq="1d",
        first_date=date(2024, 1, 2),
        last_date=date(2025, 1, 2),
        pct_covered=0.98,
        nan_share=0.02,
        epoch=initial_epoch,
        live_capable=True,
    )
    incoming = DataCoverageRecord(
        venue="us_equity",
        instrument_id=ticker,
        freq="1d",
        first_date=date(2024, 1, 2),
        last_date=date(2025, 6, 2),
        pct_covered=1.0,
        nan_share=0.0,
        epoch=incoming_epoch,
        live_capable=True,
    )
    assert store.upsert_many([initial]) == 1
    written = store.upsert_many([incoming])
    stored = store.get_many([key])[key]
    if incoming_epoch >= initial_epoch:
        assert written == 1
        assert stored == incoming
    else:
        assert written == 0
        assert stored == initial


def test_hook_install_override_and_clear() -> None:
    clear_data_coverage_store_factory()
    assert optional_data_coverage_store() is None
    with pytest.raises(RuntimeError, match="not installed"):
        require_data_coverage_store()

    primary = _InMemoryDataCoverageStore()
    override = _InMemoryDataCoverageStore()
    set_data_coverage_store_factory(lambda: primary)
    try:
        assert require_data_coverage_store() is primary
        with override_data_coverage_store_factory(lambda: override):
            assert require_data_coverage_store() is override
        assert require_data_coverage_store() is primary

        with pytest.raises(ValueError, match="boom"):
            with override_data_coverage_store_factory(lambda: override):
                assert require_data_coverage_store() is override
                raise ValueError("boom")
        assert require_data_coverage_store() is primary
    finally:
        clear_data_coverage_store_factory()
    assert optional_data_coverage_store() is None
