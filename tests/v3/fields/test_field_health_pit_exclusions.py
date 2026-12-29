"""Regression tests for catalog PIT exclusion wiring in runtime check_field_health()."""

from __future__ import annotations

import os
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from rivus.adapters.local.storage.local_file_backend_adapter import LocalFileBackend
from rivus.adapters.sec.constant import (
    XBRL_CFO_PS,
    XBRL_FETCH_FIELD_ID,
    XBRL_NEW_FETCH_FIELD_ID,
    XBRL_ROE,
    XBRL_SALES_PS,
)
from rivus.adapters.sec.xbrl_source import xbrl_field_definitions
from rivus.core.market_data.catalog.field_client_availability import (
    FieldClientAvailability,
    FieldPitExclusion,
    PitExclusionReason,
)
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.store import FieldStore, FieldStoreLocation
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_SEC_XBRL,
    read_storage_field_name,
)
from rivus.core.trading.engine.field.health_check import check_field_health
from rivus.core.trading.engine.field.pit_exclusions_file import (
    FIELD_PIT_EXCLUSIONS_FILE_ENV,
    read_pit_exclusions_file,
    read_pit_exclusions_from_env,
    write_pit_exclusions_file,
)
from rivus.core.trading.engine.field.readiness import verified_pit_exclusions_from_catalog

_XBRL_DEFS = {
    d.name: d for d in xbrl_field_definitions() if d.name in (XBRL_CFO_PS, XBRL_ROE, XBRL_SALES_PS)
}


def _availability_row(
    field_name: str,
    instrument_id: str,
    *,
    pit_exclusion: FieldPitExclusion | None = None,
    fetch_field_id: str | None = None,
) -> FieldClientAvailability:
    return FieldClientAvailability(
        field_name=read_storage_field_name(field_name),
        instrument_id=instrument_id,
        client=CLIENT_SEC_XBRL,
        status=AvailabilityStatus.CACHED,
        preference_rank=1,
        fetch_field_id=(
            XBRL_NEW_FETCH_FIELD_ID[field_name] if fetch_field_id is None else fetch_field_id
        ),
        pit_exclusion=pit_exclusion,
    )


def _pit(filing_date: date, checked_at: datetime) -> FieldPitExclusion:
    return FieldPitExclusion(
        latest_filing_date=filing_date,
        latest_filing_checked_at=checked_at,
        latest_filing_reason=PitExclusionReason.RESTATED_YEAR_REFUSED,
    )


def test_check_field_health_resolves_legitimate_restated_year_refused_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All 5 prod restated_year_refused shapes (EBAY, IFF x2, HIG, HON) resolve cleanly."""
    today = date(2026, 12, 29)
    checked = datetime(2026, 12, 28, 6, 0, tzinfo=timezone.utc)
    fresh_obs = datetime(2026, 11, 1, 20, 0, tzinfo=timezone.utc)

    store = FieldStore(_XBRL_DEFS, location=FieldStoreLocation(root=tmp_path / "fields"))
    catalog = FieldCatalogStore(LocalFileBackend(tmp_path / "catalog"))

    refused_cells: dict[tuple[str, str], tuple[datetime, date]] = {
        (XBRL_CFO_PS, "EBAY"): (
            datetime(2026, 4, 29, 20, 0, tzinfo=timezone.utc),
            date(2026, 10, 29),
        ),
        (XBRL_ROE, "IFF"): (
            datetime(2026, 5, 5, 20, 0, tzinfo=timezone.utc),
            date(2026, 11, 3),
        ),
        (XBRL_SALES_PS, "HIG"): (
            datetime(2026, 7, 23, 20, 0, tzinfo=timezone.utc),
            date(2026, 10, 26),
        ),
        (XBRL_SALES_PS, "HON"): (
            datetime(2026, 7, 23, 20, 0, tzinfo=timezone.utc),
            date(2026, 10, 22),
        ),
        (XBRL_SALES_PS, "IFF"): (
            datetime(2026, 5, 5, 20, 0, tzinfo=timezone.utc),
            date(2026, 11, 3),
        ),
    }
    bare_ids = ("EBAY", "HIG", "HON", "IFF")
    prefixed_ids = tuple(f"us_equity:{symbol}" for symbol in bare_ids)

    for field_name in _XBRL_DEFS:
        for symbol in bare_ids:
            if (field_name, symbol) in refused_cells:
                obs_ts, filing_date = refused_cells[(field_name, symbol)]
                store.append_many(symbol, field_name, [FieldObservation(obs_ts, 2.5)])
                catalog.put_availability(
                    _availability_row(field_name, symbol, pit_exclusion=_pit(filing_date, checked))
                )
            else:
                store.append_many(symbol, field_name, [FieldObservation(fresh_obs, 3.0)])
                catalog.put_availability(_availability_row(field_name, symbol))

    without_exclusions = check_field_health(store, _XBRL_DEFS, prefixed_ids, today)
    assert without_exclusions is not None
    assert "5 of 12 field cells not fresh" in without_exclusions.summary

    exclusions = verified_pit_exclusions_from_catalog(catalog, _XBRL_DEFS, prefixed_ids)
    assert set(exclusions) == set(refused_cells)
    assert (
        check_field_health(store, _XBRL_DEFS, prefixed_ids, today, pit_exclusions=exclusions)
        is None
    )

    snapshot_path = tmp_path / "pit_exclusions.json"
    write_pit_exclusions_file(snapshot_path, exclusions)
    monkeypatch.setenv(FIELD_PIT_EXCLUSIONS_FILE_ENV, str(snapshot_path))
    loaded = read_pit_exclusions_from_env()
    assert loaded == exclusions
    assert check_field_health(store, _XBRL_DEFS, prefixed_ids, today, pit_exclusions=loaded) is None


def test_check_field_health_still_alerts_on_real_stale_cannot_build_and_mismatched_fetch_id(
    tmp_path: Path,
) -> None:
    """Real stale cells, expired filings, mismatched fetch_field_ids, and gaps still alert."""
    today = date(2027, 1, 2)
    checked = datetime(2027, 1, 1, 6, 0, tzinfo=timezone.utc)
    fresh_obs = datetime(2026, 11, 1, 20, 0, tzinfo=timezone.utc)
    stale_obs = datetime(2026, 8, 19, 20, 0, tzinfo=timezone.utc)

    store = FieldStore(_XBRL_DEFS, location=FieldStoreLocation(root=tmp_path / "fields"))
    catalog = FieldCatalogStore(LocalFileBackend(tmp_path / "catalog"))

    # EBAY: valid restated_year_refused on xbrl_cfo_ps (must resolve cleanly).
    # EL: real stale xbrl_roe with pit_exclusion=None (must alert).
    # BAD_OLD: stale cannot_build with expired latest_filing_date (>135d) (must alert).
    # BAD_METHOD: mismatched legacy fetch_field_id despite valid pit_exclusion (must alert).
    # BAD_CLIENT: unregistered client despite valid pit_exclusion (must alert).
    # BAD_UNAVAIL: UNAVAILABLE row despite valid pit_exclusion (must alert).
    # BAD_RANK: rank-1 row has pit_exclusion=None while rank-2 has valid exclusion (must alert).
    # MISS_PARQUET: valid pit_exclusion but missing parquet file (must alert).
    symbols = (
        "EBAY",
        "EL",
        "BAD_OLD",
        "BAD_METHOD",
        "BAD_CLIENT",
        "BAD_UNAVAIL",
        "BAD_RANK",
        "MISS_PARQUET",
    )
    valid_pit = _pit(date(2026, 10, 29), checked)
    expired_pit = _pit(date(2026, 7, 1), checked)

    for symbol in symbols:
        if symbol != "MISS_PARQUET":
            store.append_many(symbol, XBRL_CFO_PS, [FieldObservation(fresh_obs, 1.0)])
            store.append_many(symbol, XBRL_ROE, [FieldObservation(fresh_obs, 1.0)])
            store.append_many(symbol, XBRL_SALES_PS, [FieldObservation(fresh_obs, 1.0)])
        for field_name in _XBRL_DEFS:
            catalog.put_availability(_availability_row(field_name, symbol))

    store.replace_series("EBAY", XBRL_CFO_PS, [FieldObservation(stale_obs, 1.0)])
    catalog.put_availability(_availability_row(XBRL_CFO_PS, "EBAY", pit_exclusion=valid_pit))

    store.replace_series("EL", XBRL_ROE, [FieldObservation(stale_obs, 1.0)])
    catalog.put_availability(_availability_row(XBRL_ROE, "EL", pit_exclusion=None))

    store.replace_series("BAD_OLD", XBRL_ROE, [FieldObservation(stale_obs, 1.0)])
    catalog.put_availability(_availability_row(XBRL_ROE, "BAD_OLD", pit_exclusion=expired_pit))

    store.replace_series("BAD_METHOD", XBRL_SALES_PS, [FieldObservation(stale_obs, 1.0)])
    catalog.put_availability(
        _availability_row(
            XBRL_SALES_PS,
            "BAD_METHOD",
            pit_exclusion=valid_pit,
            fetch_field_id=XBRL_FETCH_FIELD_ID[XBRL_SALES_PS],
        )
    )

    store.replace_series("BAD_CLIENT", XBRL_SALES_PS, [FieldObservation(stale_obs, 1.0)])
    catalog.put_availability(
        _availability_row(XBRL_SALES_PS, "BAD_CLIENT", pit_exclusion=valid_pit).model_copy(
            update={"client": "unregistered_vendor", "preference_rank": 0}
        )
    )

    store.replace_series("BAD_UNAVAIL", XBRL_CFO_PS, [FieldObservation(stale_obs, 1.0)])
    catalog.put_availability(
        _availability_row(XBRL_CFO_PS, "BAD_UNAVAIL", pit_exclusion=valid_pit).model_copy(
            update={"status": AvailabilityStatus.UNAVAILABLE}
        )
    )

    store.replace_series("BAD_RANK", XBRL_CFO_PS, [FieldObservation(stale_obs, 1.0)])
    catalog.put_availability(_availability_row(XBRL_CFO_PS, "BAD_RANK", pit_exclusion=None))
    catalog.put_availability(
        _availability_row(XBRL_CFO_PS, "BAD_RANK", pit_exclusion=valid_pit).model_copy(
            update={"client": "tiingo", "preference_rank": 2}
        )
    )

    catalog.put_availability(
        _availability_row(XBRL_CFO_PS, "MISS_PARQUET", pit_exclusion=valid_pit)
    )

    exclusions = verified_pit_exclusions_from_catalog(
        catalog, _XBRL_DEFS, tuple(f"us_equity:{s}" for s in symbols)
    )
    assert ("xbrl_cfo_ps", "EBAY") in exclusions
    assert ("xbrl_cfo_ps", "MISS_PARQUET") in exclusions
    assert ("xbrl_roe", "EL") not in exclusions
    assert ("xbrl_sales_ps", "BAD_METHOD") not in exclusions
    assert ("xbrl_sales_ps", "BAD_CLIENT") not in exclusions
    assert ("xbrl_cfo_ps", "BAD_UNAVAIL") not in exclusions
    assert ("xbrl_cfo_ps", "BAD_RANK") not in exclusions

    assert (
        check_field_health(store, _XBRL_DEFS, ("us_equity:EBAY",), today, pit_exclusions=exclusions)
        is None
    )
    for bad_symbol, expected_field in (
        ("EL", XBRL_ROE),
        ("BAD_OLD", XBRL_ROE),
        ("BAD_METHOD", XBRL_SALES_PS),
        ("BAD_CLIENT", XBRL_SALES_PS),
        ("BAD_UNAVAIL", XBRL_CFO_PS),
        ("BAD_RANK", XBRL_CFO_PS),
        ("MISS_PARQUET", XBRL_CFO_PS),
    ):
        health = check_field_health(
            store,
            _XBRL_DEFS,
            ("us_equity:EBAY", f"us_equity:{bad_symbol}"),
            today,
            pit_exclusions=exclusions,
        )
        assert health is not None, f"expected alert for {bad_symbol}"
        assert f"{expected_field}/us_equity:{bad_symbol}" in health.summary
        assert "EBAY" not in health.summary


def test_check_field_health_does_not_suppress_read_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-PIT store/I/O failures still surface as FieldHealth even with pit_exclusions."""
    from rivus.core.trading.engine.field import health_check

    store = FieldStore(_XBRL_DEFS, location=FieldStoreLocation(root=tmp_path / "fields"))

    def _boom(_store: FieldStore, _instrument: str, _field: str) -> datetime | None:
        raise OSError("disk read failed")

    monkeypatch.setattr(health_check, "latest_observation_timestamp", _boom)
    exclusions = {
        (XBRL_CFO_PS, "EBAY"): _pit(
            date(2026, 10, 29), datetime(2026, 12, 28, 6, 0, tzinfo=timezone.utc)
        )
    }
    health = check_field_health(
        store,
        {XBRL_CFO_PS: _XBRL_DEFS[XBRL_CFO_PS]},
        ("us_equity:EBAY",),
        date(2026, 12, 29),
        pit_exclusions=exclusions,
    )
    assert health is not None
    assert "field health check failed: OSError" in health.summary


def test_pit_exclusions_file_fails_closed_on_untrusted_malformed_and_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Symlinks, world-writable files, malformed JSON, and relative paths fail closed to {}."""
    valid_path = tmp_path / "valid.json"
    exclusions = {
        (XBRL_CFO_PS, "EBAY"): _pit(
            date(2026, 10, 29), datetime(2026, 12, 28, 6, 0, tzinfo=timezone.utc)
        )
    }
    write_pit_exclusions_file(valid_path, exclusions)
    assert read_pit_exclusions_file(valid_path) == exclusions

    assert read_pit_exclusions_file(tmp_path / "absent.json") == {}

    link = tmp_path / "link.json"
    link.symlink_to(valid_path)
    assert read_pit_exclusions_file(link) == {}

    writable = tmp_path / "writable.json"
    write_pit_exclusions_file(writable, exclusions)
    os.chmod(writable, 0o666)
    assert read_pit_exclusions_file(writable) == {}

    bad = tmp_path / "bad.json"
    bad.write_text(
        '{"entries":[{"field_name":"xbrl_cfo_ps","instrument_id":"EBAY",'
        '"pit_exclusion":{"latest_filing_date":"2026-10-29",'
        '"latest_filing_checked_at":"2026-12-28T06:00:00Z",'
        '"latest_filing_reason":"made_up_reason"}}]}',
        encoding="utf-8",
    )
    os.chmod(bad, 0o600)
    assert read_pit_exclusions_file(bad) == {}

    monkeypatch.setenv(FIELD_PIT_EXCLUSIONS_FILE_ENV, "relative/pit.json")
    assert read_pit_exclusions_from_env() == {}
