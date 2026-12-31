"""Tests for DB-agnostic data-coverage dual-write hooks, key parsing, and metric derivation."""

from __future__ import annotations

import contextvars
import logging
import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rivus.adapters.hyperliquid.catalog_seed import (
    load_hyperliquid_crypto_perp_seed,
    load_hyperliquid_tokenized_equity_seed,
)
from rivus.core.infra.process import env_hook
from rivus.core.infra.storage.errors import PostgresInfrastructureError
from rivus.core.market_data.bars import bar_resync, cold_store_sync
from rivus.core.market_data.bars.shard_index import (
    ConsolidatedCoverageSummary,
    ConsolidatedSummaryManifest,
)
from rivus.core.market_data.catalog.field_client_availability import (
    FieldClientAvailability,
    FieldPitExclusion,
    PitExclusionReason,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.coverage_ledger import SeriesConvention, SeriesPin
from rivus.core.market_data.data_coverage_store import (
    BAR_COVERAGE_FIELD,
    DataCoverageKey,
    DataCoverageQuarantine,
    DataCoverageRecord,
    dedupe_coverage_records,
    dedupe_quarantine_updates,
)
from rivus.core.market_data.data_coverage_store_hook import override_data_coverage_store_factory
from rivus.core.market_data.data_coverage_sync import (
    BASIS_RESYNC_PENDING_REASON,
    DATA_COVERAGE_PG_WRITE_ENV,
    DATA_COVERAGE_SHADOW_COMPARE_ENV,
    MAX_STORED_MISSING_MONTHS,
    FieldCoverageWrite,
    bar_coverage_key_from_instrument_id,
    bar_coverage_metrics,
    batch_data_coverage_writes,
    cap_missing_months,
    data_coverage_pg_write_enabled,
    data_coverage_shadow_compare_enabled,
    dual_write_bar_epoch_bump,
    dual_write_bar_quarantines,
    dual_write_coverage_records,
    dual_write_field_availability,
    missing_months_from_covered,
    parse_bar_series_key,
    record_from_consolidated_summary,
)
from rivus.core.market_data.equity_adjustment_resync import AdjustmentBasisChange
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion import catalog_writer
from rivus.core.market_data.fields.types import AlignmentPolicy, Carry
from rivus.core.market_data.series.identity import SeriesId


class _InMemoryCoverageStore:
    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.rows: dict[DataCoverageKey, DataCoverageRecord] = {}
        self.upsert_calls: list[tuple[DataCoverageRecord, ...]] = []
        self.quarantine_calls: list[tuple[DataCoverageQuarantine, ...]] = []
        self.fail_with = fail_with

    def get_many(
        self, keys: Sequence[DataCoverageKey]
    ) -> dict[DataCoverageKey, DataCoverageRecord]:
        return {k: self.rows[k] for k in keys if k in self.rows}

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
            for rec in self.rows.values()
            if rec.venue == venue
            and rec.freq == freq
            and rec.field == field
            and rec.instrument_id.startswith(instrument_prefix)
        ]
        return tuple(sorted(matched, key=lambda r: r.key.sort_key()))

    def upsert_many(self, records: Sequence[DataCoverageRecord]) -> int:
        if self.fail_with is not None:
            raise self.fail_with
        deduped = dedupe_coverage_records(records)
        self.upsert_calls.append(deduped)
        written = 0
        for rec in deduped:
            existing = self.rows.get(rec.key)
            if existing is None or rec.epoch >= existing.epoch:
                self.rows[rec.key] = rec
                written += 1
        return written

    def mark_quarantined_many(self, updates: Sequence[DataCoverageQuarantine]) -> int:
        if self.fail_with is not None:
            raise self.fail_with
        deduped = dedupe_quarantine_updates(updates)
        self.quarantine_calls.append(deduped)
        written = 0
        for upd in deduped:
            existing = self.rows.get(upd.key)
            if existing is None or upd.epoch >= existing.epoch:
                self.rows[upd.key] = DataCoverageRecord(
                    venue=upd.key.venue,
                    instrument_id=upd.key.instrument_id,
                    freq=upd.key.freq,
                    field=upd.key.field,
                    first_date=(
                        None
                        if existing is None or upd.epoch > existing.epoch
                        else existing.first_date
                    ),
                    last_date=(
                        None
                        if existing is None or upd.epoch > existing.epoch
                        else existing.last_date
                    ),
                    pct_covered=(
                        0.0
                        if existing is None or upd.epoch > existing.epoch
                        else existing.pct_covered
                    ),
                    nan_share=(
                        1.0
                        if existing is None or upd.epoch > existing.epoch
                        else existing.nan_share
                    ),
                    missing_months=(
                        ()
                        if existing is None or upd.epoch > existing.epoch
                        else existing.missing_months
                    ),
                    epoch=upd.epoch,
                    quarantine_reason=upd.reason,
                    quarantine_detail=upd.detail,
                    live_capable=False,
                    pit_safe=(
                        False
                        if existing is None or upd.epoch > existing.epoch
                        else existing.pit_safe
                    ),
                )
                written += 1
        return written

    def seed_pending_if_absent(
        self,
        keys: Sequence[DataCoverageKey],
        *,
        reason: str = "pending_initial_backfill",
        detail: Mapping[str, object] | None = None,
    ) -> int:
        inserted = 0
        for key in keys:
            if key not in self.rows:
                self.rows[key] = DataCoverageRecord(
                    venue=key.venue,
                    instrument_id=key.instrument_id,
                    freq=key.freq,
                    field=key.field,
                    quarantine_reason=reason,
                    quarantine_detail=detail,
                )
                inserted += 1
        return inserted


@pytest.fixture
def env_vars(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    values: dict[str, str] = {}
    monkeypatch.setattr(env_hook, "_reader", values.get)
    return values


def test_env_flags_default_false_and_enable_on_truthy_values(env_vars: dict[str, str]) -> None:
    assert data_coverage_pg_write_enabled() is False
    assert data_coverage_shadow_compare_enabled() is False

    env_vars[DATA_COVERAGE_PG_WRITE_ENV] = "1"
    env_vars[DATA_COVERAGE_SHADOW_COMPARE_ENV] = "true"
    assert data_coverage_pg_write_enabled() is True
    assert data_coverage_shadow_compare_enabled() is True

    env_vars[DATA_COVERAGE_PG_WRITE_ENV] = "0"
    env_vars[DATA_COVERAGE_SHADOW_COMPARE_ENV] = "false"
    assert data_coverage_pg_write_enabled() is False
    assert data_coverage_shadow_compare_enabled() is False


@pytest.mark.parametrize(
    ("raw_id", "freq", "expected"),
    [
        ("us_equity:AAPL", "1d", DataCoverageKey("us_equity", "AAPL", "1d")),
        ("ashare_equity:600519.SH", "1d", DataCoverageKey("ashare_equity", "600519.SH", "1d")),
        ("okx_perp:BTC-USDT-SWAP", "1h", DataCoverageKey("okx_perp", "BTC-USDT-SWAP", "1h")),
        ("hyperliquid_perp:io:ANTH", "1h", DataCoverageKey("hyperliquid_perp", "io:ANTH", "1h")),
        ("hyperliquid_perp:io:OAI", "15m", DataCoverageKey("hyperliquid_perp", "io:OAI", "15m")),
        ("hyperliquid_perp:BTC", "1h", DataCoverageKey("hyperliquid_perp", "BTC", "1h")),
        ("AAPL", "1d", None),
        (":AAPL", "1d", None),
        ("us_equity:", "1d", None),
        ("us_equity:AAPL", "", None),
    ],
)
def test_bar_coverage_key_from_instrument_id(
    raw_id: str, freq: str, expected: DataCoverageKey | None
) -> None:
    assert bar_coverage_key_from_instrument_id(raw_id, freq) == expected


@pytest.mark.parametrize(
    ("series_key", "freq", "expected"),
    [
        ("us_equity_AAPL_1d", None, DataCoverageKey("us_equity", "AAPL", "1d")),
        ("us_equity_BRK-B_1h", "1h", DataCoverageKey("us_equity", "BRK-B", "1h")),
        ("ashare_equity_600519_SH_1d", None, DataCoverageKey("ashare_equity", "600519.SH", "1d")),
        ("ashare_equity_000001_SZ_1d", "1d", DataCoverageKey("ashare_equity", "000001.SZ", "1d")),
        ("ashare_equity_430047_BJ_1d", None, DataCoverageKey("ashare_equity", "430047.BJ", "1d")),
        ("okx_perp_BTC-USDT-SWAP_15m", None, DataCoverageKey("okx_perp", "BTC-USDT-SWAP", "15m")),
        ("twelve_data_equity_SPY_1d", None, DataCoverageKey("twelve_data_equity", "SPY", "1d")),
        (
            "hyperliquid_perp_io_ANTH_1h",
            None,
            DataCoverageKey("hyperliquid_perp", "io:ANTH", "1h"),
        ),
        (
            "hyperliquid_perp_io_ANTH_1h",
            "1h",
            DataCoverageKey("hyperliquid_perp", "io:ANTH", "1h"),
        ),
        (
            "hyperliquid_perp_io_OAI_1h",
            "1h",
            DataCoverageKey("hyperliquid_perp", "io:OAI", "1h"),
        ),
        (
            "hyperliquid_perp_io_OAI_15m",
            "15m",
            DataCoverageKey("hyperliquid_perp", "io:OAI", "15m"),
        ),
        (
            "hyperliquid_perp_vntl_OPENAI_1h",
            None,
            DataCoverageKey("hyperliquid_perp", "vntl:OPENAI", "1h"),
        ),
        ("hyperliquid_perp_BTC_1h", "1h", DataCoverageKey("hyperliquid_perp", "BTC", "1h")),
        ("hyperliquid_perp_ETH_1d", None, DataCoverageKey("hyperliquid_perp", "ETH", "1d")),
        ("hyperliquid_perp_kSHIB_1h", "1h", DataCoverageKey("hyperliquid_perp", "kSHIB", "1h")),
        (
            "gate_perp_OPENAI_USDT_1h",
            "1h",
            DataCoverageKey("gate_perp", "OPENAI_USDT", "1h"),
        ),
        ("field:roe:AAPL", None, None),
        ("field-checked:tiingo:roe:AAPL", None, None),
        ("field-seed:roe:AAPL", None, None),
        ("badkey", None, None),
    ],
)
def test_parse_bar_series_key(
    series_key: str, freq: str | None, expected: DataCoverageKey | None
) -> None:
    assert parse_bar_series_key(series_key, frequency=freq) == expected


def test_hyperliquid_series_key_round_trip_matches_instrument_id() -> None:
    fetch_ids = [
        *(entry.fetch_instrument_id for entry in load_hyperliquid_tokenized_equity_seed()),
        *(entry.fetch_instrument_id for entry in load_hyperliquid_crypto_perp_seed()),
        "hyperliquid_perp:vntl:OPENAI",
    ]
    assert "hyperliquid_perp:io:ANTH" in fetch_ids
    assert "hyperliquid_perp:io:OAI" in fetch_ids
    assert "hyperliquid_perp:BTC" in fetch_ids
    assert "hyperliquid_perp:ETH" in fetch_ids

    for fetch_id in fetch_ids:
        for freq in ("1d", "4h", "1h", "15m"):
            expected = bar_coverage_key_from_instrument_id(fetch_id, freq)
            assert expected is not None
            series_key = SeriesId(fetch_id, freq).coverage_key
            assert parse_bar_series_key(series_key, frequency=freq) == expected
            assert parse_bar_series_key(series_key) == expected


@given(
    start_year=st.integers(min_value=2018, max_value=2024),
    start_month=st.integers(min_value=1, max_value=12),
    span_months=st.integers(min_value=1, max_value=24),
    drop_mask=st.lists(st.booleans(), min_size=24, max_size=24),
)
def test_bar_coverage_metrics_invariants(
    start_year: int,
    start_month: int,
    span_months: int,
    drop_mask: list[bool],
) -> None:
    all_months: list[tuple[int, int]] = []
    y, m = start_year, start_month
    for _ in range(span_months):
        all_months.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)

    kept = [
        ym
        for idx, ym in enumerate(all_months)
        if idx in (0, len(all_months) - 1) or not drop_mask[idx]
    ]
    missing = missing_months_from_covered(kept)
    first_date = date(kept[0][0], kept[0][1], 1)
    last_date = date(kept[-1][0], kept[-1][1], 28)

    pct, nan_share = bar_coverage_metrics(first_date, last_date, missing)
    assert 0.0 <= pct <= 1.0
    assert 0.0 <= nan_share <= 1.0
    assert math.isclose(pct + nan_share, 1.0, abs_tol=1e-12)
    if not missing:
        assert math.isclose(pct, 1.0, abs_tol=1e-12)
        assert math.isclose(nan_share, 0.0, abs_tol=1e-12)
    else:
        assert pct < 1.0
        assert nan_share > 0.0


def test_cap_missing_months_warns_and_keeps_most_recent(caplog: pytest.LogCaptureFixture) -> None:
    months = tuple(f"{2000 + i // 12:04d}-{(i % 12) + 1:02d}" for i in range(250))
    with caplog.at_level(logging.WARNING):
        capped = cap_missing_months(months, context_key="us_equity_OLD_1d")
    assert len(capped) == MAX_STORED_MISSING_MONTHS
    assert capped == months[-MAX_STORED_MISSING_MONTHS:]
    assert any(r.message == "data_coverage_missing_months_truncated" for r in caplog.records)


def test_record_from_consolidated_summary_normalizes_epoch_and_missing_months() -> None:
    summary = ConsolidatedCoverageSummary(
        epoch=None,
        listing_digest="abc",
        covered_months=((2024, 1), (2024, 3)),
        bar_start=date(2024, 3, 1),
        bar_end=date(2024, 3, 29),
        first_bar=date(2024, 1, 2),
        last_bar=date(2024, 3, 29),
    )
    record = record_from_consolidated_summary(SeriesId("us_equity:AAPL", "1d"), summary)
    assert record is not None
    assert record.key == DataCoverageKey("us_equity", "AAPL", "1d", "")
    assert record.first_date == date(2024, 1, 2)
    assert record.last_date == date(2024, 3, 29)
    assert record.missing_months == ("2024-02",)
    assert record.epoch == 0
    assert record.quarantine_reason is None
    assert 0.6 < record.pct_covered < 0.7
    assert math.isclose(record.pct_covered + record.nan_share, 1.0, abs_tol=1e-12)


def test_dual_write_is_guarded_non_fatal_and_logs_warning(
    env_vars: dict[str, str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    env_vars[DATA_COVERAGE_PG_WRITE_ENV] = "1"
    broken = _InMemoryCoverageStore(fail_with=RuntimeError("pg connection timeout"))
    rec = DataCoverageRecord(
        venue="us_equity",
        instrument_id="AAPL",
        freq="1d",
        first_date=date(2024, 1, 2),
        last_date=date(2024, 12, 31),
        pct_covered=1.0,
        nan_share=0.0,
        epoch=1,
    )
    with (
        override_data_coverage_store_factory(lambda: broken),
        caplog.at_level(logging.WARNING),
    ):
        written = dual_write_coverage_records((rec,), source="unit_test")
        q_written = dual_write_bar_quarantines(
            (DataCoverageQuarantine(rec.key, epoch=1, reason="invalid_vendor_bars"),),
            source="unit_test_q",
        )
    assert written == 0
    assert q_written == 0
    messages = [r.message for r in caplog.records]
    assert "data_coverage_dual_write_failed" in messages
    assert "data_coverage_dual_write_quarantine_failed" in messages


def test_parse_bar_series_key_multi_word_venues_unsorted_prefixes_and_freq_validation() -> None:
    assert parse_bar_series_key("databento_equity_AAPL_1d") == DataCoverageKey(
        "databento_equity", "AAPL", "1d"
    )
    assert parse_bar_series_key("polymarket_tennis_match-1_1m") == DataCoverageKey(
        "polymarket_tennis", "match-1", "1m"
    )
    assert parse_bar_series_key("polymarket_mlb_nyy-bos_1m") == DataCoverageKey(
        "polymarket_mlb", "nyy-bos", "1m"
    )
    assert parse_bar_series_key(
        "okx_perp_BTC-USDT-SWAP_1d", venue_prefixes=("okx", "okx_perp")
    ) == DataCoverageKey("okx_perp", "BTC-USDT-SWAP", "1d")
    assert parse_bar_series_key("us_equity_AAPL_bad freq", frequency="bad freq") is None


def test_missing_months_rejects_invalid_month_and_metrics_dedupe_duplicates() -> None:
    with pytest.raises(ValueError, match="invalid covered"):
        missing_months_from_covered([(2024, 13), (2025, 1)])
    with pytest.raises(ValueError, match="invalid covered"):
        missing_months_from_covered([(2024, 0), (2025, 1)])

    pct_single, nan_single = bar_coverage_metrics(date(2024, 1, 1), date(2024, 3, 31), ("2024-02",))
    pct_dup, nan_dup = bar_coverage_metrics(
        date(2024, 1, 1), date(2024, 3, 31), ("2024-02", "2024-02")
    )
    assert math.isclose(pct_single, pct_dup, abs_tol=1e-12)
    assert math.isclose(nan_single, nan_dup, abs_tol=1e-12)


def test_refresh_frequency_group_preserves_quarantine_and_survives_epoch_lookup_error(
    env_vars: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    env_vars[DATA_COVERAGE_PG_WRITE_ENV] = "1"
    store = _InMemoryCoverageStore()
    nvda_key = DataCoverageKey("us_equity", "NVDA", "1d")
    store.upsert_many(
        [
            DataCoverageRecord(
                venue="us_equity",
                instrument_id="NVDA",
                freq="1d",
                epoch=3,
                quarantine_reason=BASIS_RESYNC_PENDING_REASON,
            )
        ]
    )
    prior_summary = ConsolidatedCoverageSummary(
        epoch=2,
        listing_digest="old",
        covered_months=((2024, 1),),
        bar_start=date(2024, 1, 2),
        bar_end=date(2024, 1, 31),
        first_bar=date(2024, 1, 2),
        last_bar=date(2024, 1, 31),
    )
    monkeypatch.setattr(
        cold_store_sync,
        "read_consolidated_summary_manifest",
        lambda _backend, _freq: ConsolidatedSummaryManifest(
            entries={"us_equity_NVDA_1d": prior_summary, "us_equity_ERR_1d": prior_summary},
            absent=frozenset(),
            dirty={},
            complete=False,
            exists=True,
        ),
    )
    monkeypatch.setattr(
        cold_store_sync,
        "derive_consolidated_summary_for_series",
        lambda _backend, _target, _deps, *, options=None: None,
    )
    monkeypatch.setattr(
        cold_store_sync,
        "write_consolidated_summary_manifest",
        lambda _backend, _freq, _patch: True,
    )

    def _epoch_lookup(iid: str, _freq: str) -> int:
        if iid == "us_equity:ERR":
            raise PostgresInfrastructureError("pg down")
        return 3

    deps = SimpleNamespace(stored_shard_epoch=_epoch_lookup)
    with (
        override_data_coverage_store_factory(lambda: store),
        caplog.at_level(logging.WARNING),
    ):
        ok = cold_store_sync._refresh_frequency_group(
            MagicMock(),
            "1d",
            (SeriesId("us_equity:NVDA", "1d"), SeriesId("us_equity:ERR", "1d")),
            deps,
            max_workers=1,
        )

    assert ok is True
    assert store.rows[nvda_key].quarantine_reason == BASIS_RESYNC_PENDING_REASON
    assert any(r.message == "data_coverage_dual_write_failed" for r in caplog.records)


def test_catalog_writer_guards_get_definition_error_and_caches_within_batch(
    env_vars: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_vars[DATA_COVERAGE_PG_WRITE_ENV] = "1"
    store = _InMemoryCoverageStore()

    class _CountingCatalog:
        records_series_days = True

        def __init__(self, *, fail_on: str | None = None) -> None:
            self.calls = 0
            self.fail_on = fail_on

        def put_availability(self, _row: FieldClientAvailability) -> None:
            return None

        def get_definition(self, name: str) -> FieldDefinition | None:
            self.calls += 1
            if self.fail_on == name:
                raise PostgresInfrastructureError("catalog read miss")
            return FieldDefinition(
                name=name,
                cadence=FieldCadence.DAILY,
                alignment_policy=AlignmentPolicy.FFILL,
                carry=Carry(engine_max_gap_bars=None, eval_max_gap_bars=None),
                description="test",
            )

    fake_source = SimpleNamespace(family=SimpleNamespace(value="sec_xbrl"))
    monkeypatch.setattr(catalog_writer, "get_source", lambda _client: fake_source)
    monkeypatch.setattr(catalog_writer, "record_field_days", lambda *a, **k: None)

    catalog = _CountingCatalog(fail_on="broken_field")
    with override_data_coverage_store_factory(lambda: store):
        with batch_data_coverage_writes(source="batch_cadence_test"):
            for sym in ("AAPL", "MSFT", "NVDA"):
                catalog_writer.write_availability(
                    catalog,
                    catalog_writer.AvailabilityWrite(
                        field_name="roe",
                        instrument_id=f"us_equity:{sym}",
                        client="sec_xbrl",
                        earliest_obs=date(2024, 1, 2),
                        latest_obs=date(2024, 12, 31),
                        status=AvailabilityStatus.CACHED,
                        fetch_field_id="sec_xbrl:roe",
                    ),
                )
            catalog_writer.write_availability(
                catalog,
                catalog_writer.AvailabilityWrite(
                    field_name="broken_field",
                    instrument_id="us_equity:AAPL",
                    client="sec_xbrl",
                    earliest_obs=date(2024, 1, 2),
                    latest_obs=date(2024, 12, 31),
                    status=AvailabilityStatus.CACHED,
                    fetch_field_id="sec_xbrl:broken_field",
                ),
            )

    assert catalog.calls == 2
    assert DataCoverageKey("sec_xbrl", "AAPL", FieldCadence.DAILY.value, "roe") in store.rows
    assert DataCoverageKey("sec_xbrl", "AAPL", "", "broken_field") in store.rows


def test_batch_closed_context_chunking_exception_flush_and_bug_propagation(
    env_vars: dict[str, str],
) -> None:
    env_vars[DATA_COVERAGE_PG_WRITE_ENV] = "1"
    store = _InMemoryCoverageStore()

    def _rec(sym: str) -> DataCoverageRecord:
        return DataCoverageRecord(
            venue="us_equity",
            instrument_id=sym,
            freq="1d",
            first_date=date(2024, 1, 2),
            last_date=date(2024, 12, 31),
            pct_covered=1.0,
            nan_share=0.0,
        )

    copied_ctx: contextvars.Context | None = None
    with override_data_coverage_store_factory(lambda: store):
        with batch_data_coverage_writes(source="chunk_test", chunk_size=2):
            copied_ctx = contextvars.copy_context()
            dual_write_coverage_records([_rec(f"S{i}") for i in range(5)], source="chunk_test")
        assert [len(batch) for batch in store.upsert_calls] == [2, 2, 1]

        # Writing inside a detached copied context after outer batch closed flushes directly.
        assert copied_ctx is not None
        copied_ctx.run(dual_write_coverage_records, (_rec("LATE"),), source="late_worker")
        assert DataCoverageKey("us_equity", "LATE", "1d") in store.rows

        # Partial buffered records still flush when body raises, without swallowing the error.
        with pytest.raises(KeyError, match="boom"):
            with batch_data_coverage_writes(source="exc_test", chunk_size=10):
                dual_write_coverage_records((_rec("PARTIAL"),), source="exc_test")
                raise KeyError("boom")
        assert DataCoverageKey("us_equity", "PARTIAL", "1d") in store.rows

        # Quarantine inside an active batch drains earlier buffered records first.
        with batch_data_coverage_writes(source="q_order", chunk_size=10):
            dual_write_coverage_records((_rec("QSYM"),), source="q_order")
            dual_write_bar_quarantines(
                (DataCoverageQuarantine(DataCoverageKey("us_equity", "QSYM", "1d"), 0, "bad"),),
                source="q_order",
            )
        assert store.rows[DataCoverageKey("us_equity", "QSYM", "1d")].quarantine_reason == "bad"

    # Programming bugs (TypeError) must propagate, never be silently swallowed.
    buggy = _InMemoryCoverageStore(fail_with=TypeError("unexpected bug"))
    with override_data_coverage_store_factory(lambda: buggy):
        with pytest.raises(TypeError, match="unexpected bug"):
            dual_write_coverage_records((_rec("BUG"),), source="bug_test")


def test_bar_resync_handles_non_finite_change_floats_without_crashing(
    env_vars: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_vars[DATA_COVERAGE_PG_WRITE_ENV] = "1"
    store = _InMemoryCoverageStore()
    change = AdjustmentBasisChange(
        instrument_id="us_equity:NAN1",
        frequency="1d",
        sample_date=date(2024, 6, 7),
        cached_close=float("nan"),
        fetched_close=float("inf"),
        rel_diff=float("nan"),
    )
    monkeypatch.setattr(bar_resync, "basis_change", lambda *a, **k: change)
    monkeypatch.setattr(bar_resync, "require_every_stored_month", lambda *a, **k: None)
    monkeypatch.setattr(bar_resync, "_serving_vendor", lambda *a, **k: "tiingo_iex")
    ledger = MagicMock()
    ledger.bump_epoch.return_value = SeriesPin("tiingo_iex", 1, SeriesConvention.VERIFIED)
    deps = SimpleNamespace(coverage_ledger=lambda: ledger)
    with override_data_coverage_store_factory(lambda: store):
        got = bar_resync.resync_on_adjustment_basis_change(
            "us_equity:NAN1", "1d", Path("/tmp/bars"), [], deps
        )
    assert got == change
    row = store.rows[DataCoverageKey("us_equity", "NAN1", "1d")]
    assert row.quarantine_reason == BASIS_RESYNC_PENDING_REASON
    assert row.quarantine_detail is not None
    assert row.quarantine_detail["cached_close"] is None


def test_batch_data_coverage_writes_coalesces_and_chunks(env_vars: dict[str, str]) -> None:
    env_vars[DATA_COVERAGE_PG_WRITE_ENV] = "1"
    store = _InMemoryCoverageStore()
    with override_data_coverage_store_factory(lambda: store):
        with batch_data_coverage_writes(source="batch_test", chunk_size=2):
            for idx in range(5):
                dual_write_field_availability(
                    FieldCoverageWrite(
                        venue="sec_xbrl",
                        instrument_id=f"SYM{idx}",
                        freq="quarterly",
                        field_name="roe",
                        earliest_obs=date(2020, 3, 31),
                        latest_obs=date(2025, 3, 31),
                        live_capable=True,
                        pit_safe=True,
                    )
                )
    assert [len(batch) for batch in store.upsert_calls] == [2, 2, 1]
    assert len(store.rows) == 5


def test_refresh_frequency_group_dual_writes_summary_and_removal(
    env_vars: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_vars[DATA_COVERAGE_PG_WRITE_ENV] = "1"
    store = _InMemoryCoverageStore()
    summary_aapl = ConsolidatedCoverageSummary(
        epoch=2,
        listing_digest="dig1",
        covered_months=((2025, 1), (2025, 2)),
        bar_start=date(2025, 1, 2),
        bar_end=date(2025, 2, 28),
        first_bar=date(2025, 1, 2),
        last_bar=date(2025, 2, 28),
    )

    monkeypatch.setattr(
        cold_store_sync,
        "read_consolidated_summary_manifest",
        lambda _backend, _freq: ConsolidatedSummaryManifest(
            entries={
                "us_equity_GONE_1d": ConsolidatedCoverageSummary(
                    epoch=1,
                    listing_digest="old",
                    covered_months=((2025, 1),),
                    bar_start=date(2025, 1, 2),
                    bar_end=date(2025, 1, 31),
                    first_bar=date(2025, 1, 2),
                    last_bar=date(2025, 1, 31),
                )
            },
            absent=frozenset(),
            dirty={},
            complete=False,
            exists=True,
        ),
    )
    monkeypatch.setattr(
        cold_store_sync,
        "derive_consolidated_summary_for_series",
        lambda _backend, target, _deps, *, options=None: (
            summary_aapl if target.instrument_id == "us_equity:AAPL" else None
        ),
    )
    monkeypatch.setattr(
        cold_store_sync,
        "write_consolidated_summary_manifest",
        lambda _backend, _freq, _patch: True,
    )
    deps = SimpleNamespace(stored_shard_epoch=lambda _iid, _freq: 1)

    with override_data_coverage_store_factory(lambda: store):
        ok = cold_store_sync._refresh_frequency_group(
            MagicMock(),
            "1d",
            (SeriesId("us_equity:AAPL", "1d"), SeriesId("us_equity:GONE", "1d")),
            deps,
            max_workers=1,
        )

    assert ok is True
    assert len(store.upsert_calls) == 1
    aapl_row = store.rows[DataCoverageKey("us_equity", "AAPL", "1d")]
    assert aapl_row.first_date == date(2025, 1, 2)
    assert aapl_row.last_date == date(2025, 2, 28)
    assert aapl_row.epoch == 2
    assert math.isclose(aapl_row.pct_covered, 1.0, abs_tol=1e-12)

    gone_row = store.rows[DataCoverageKey("us_equity", "GONE", "1d")]
    assert gone_row.first_date is None
    assert gone_row.last_date is None
    assert gone_row.epoch == 1
    assert gone_row.pct_covered == 0.0


def test_resync_on_adjustment_basis_change_dual_writes_epoch_bump(
    env_vars: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_vars[DATA_COVERAGE_PG_WRITE_ENV] = "1"
    store = _InMemoryCoverageStore()
    change = AdjustmentBasisChange(
        instrument_id="us_equity:NVDA",
        frequency="1d",
        sample_date=date(2024, 6, 7),
        cached_close=1200.0,
        fetched_close=120.0,
        rel_diff=0.9,
    )
    monkeypatch.setattr(bar_resync, "basis_change", lambda *a, **k: change)
    monkeypatch.setattr(bar_resync, "require_every_stored_month", lambda *a, **k: None)
    monkeypatch.setattr(bar_resync, "_serving_vendor", lambda *a, **k: "tiingo_iex")

    ledger = MagicMock()
    ledger.bump_epoch.return_value = SeriesPin("tiingo_iex", 3, SeriesConvention.VERIFIED)
    deps = SimpleNamespace(coverage_ledger=lambda: ledger)

    with override_data_coverage_store_factory(lambda: store):
        got = bar_resync.resync_on_adjustment_basis_change(
            "us_equity:NVDA", "1d", Path("/tmp/bars"), [], deps
        )

    assert got == change
    nvda_row = store.rows[DataCoverageKey("us_equity", "NVDA", "1d")]
    assert nvda_row.epoch == 3
    assert nvda_row.first_date is None
    assert nvda_row.last_date is None
    assert nvda_row.quarantine_reason == BASIS_RESYNC_PENDING_REASON
    assert nvda_row.quarantine_detail is not None
    assert nvda_row.quarantine_detail["sample_date"] == "2024-06-07"
    assert nvda_row.live_capable is False
    assert nvda_row.pit_safe is False


def test_write_availability_dual_writes_field_and_pit_exclusion(
    env_vars: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_vars[DATA_COVERAGE_PG_WRITE_ENV] = "1"
    store = _InMemoryCoverageStore()

    class _FakeCatalog:
        records_series_days = True

        def __init__(self) -> None:
            self.rows: list[FieldClientAvailability] = []

        def put_availability(self, row: FieldClientAvailability) -> None:
            self.rows.append(row)

        def get_definition(self, name: str) -> FieldDefinition | None:
            return FieldDefinition(
                name=name,
                cadence=FieldCadence.DAILY,
                alignment_policy=AlignmentPolicy.FFILL,
                carry=Carry(engine_max_gap_bars=None, eval_max_gap_bars=None),
                description="test field",
            )

    fake_source = SimpleNamespace(family=SimpleNamespace(value="sec_xbrl"))
    monkeypatch.setattr(catalog_writer, "get_source", lambda _client: fake_source)
    monkeypatch.setattr(catalog_writer, "record_field_days", lambda *a, **k: None)

    catalog = _FakeCatalog()
    pit_exc = FieldPitExclusion(
        latest_filing_date=date(2025, 1, 30),
        latest_filing_checked_at=datetime(2025, 2, 1, 12, 0, tzinfo=timezone.utc),
        latest_filing_reason=PitExclusionReason.RESTATED_YEAR_REFUSED,
    )
    with override_data_coverage_store_factory(lambda: store):
        catalog_writer.write_availability(
            catalog,
            catalog_writer.AvailabilityWrite(
                field_name="roe",
                instrument_id="us_equity:AAPL",
                client="sec_xbrl",
                earliest_obs=date(2020, 3, 31),
                latest_obs=date(2024, 12, 31),
                status=AvailabilityStatus.CACHED,
                fetch_field_id="sec_xbrl:roe",
                pit_exclusion=pit_exc,
            ),
        )

    row = store.rows[DataCoverageKey("sec_xbrl", "AAPL", FieldCadence.DAILY.value, "roe")]
    assert row.first_date == date(2020, 3, 31)
    assert row.last_date == date(2024, 12, 31)
    assert row.pit_safe is False
    assert row.live_capable is False
    assert row.quarantine_reason == PitExclusionReason.RESTATED_YEAR_REFUSED.value
    assert row.quarantine_detail is not None
    assert row.quarantine_detail["latest_filing_date"] == "2025-01-30"


def test_dual_write_bar_epoch_bump_respects_flag_off(env_vars: dict[str, str]) -> None:
    store = _InMemoryCoverageStore()
    with override_data_coverage_store_factory(lambda: store):
        written = dual_write_bar_epoch_bump(SeriesId("us_equity:AAPL", "1d"), epoch=2)
    assert written == 0
    assert not store.rows


def test_dual_write_catches_factory_dsn_error_non_fatally(
    env_vars: dict[str, str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    env_vars[DATA_COVERAGE_PG_WRITE_ENV] = "1"

    def _broken_factory() -> _InMemoryCoverageStore:
        raise RuntimeError("POSTGRES_DSN is unset")

    rec = DataCoverageRecord(
        venue="us_equity",
        instrument_id="AAPL",
        freq="1d",
        first_date=date(2024, 1, 2),
        last_date=date(2024, 12, 31),
        pct_covered=1.0,
        nan_share=0.0,
    )
    with (
        override_data_coverage_store_factory(_broken_factory),
        caplog.at_level(logging.WARNING),
    ):
        assert dual_write_coverage_records((rec,), source="dsn_test") == 0
        assert (
            dual_write_bar_quarantines(
                (DataCoverageQuarantine(rec.key, epoch=0, reason="invalid_vendor_bars"),),
                source="dsn_q_test",
            )
            == 0
        )
    messages = [r.message for r in caplog.records]
    assert "data_coverage_dual_write_failed" in messages
    assert "data_coverage_dual_write_quarantine_failed" in messages
