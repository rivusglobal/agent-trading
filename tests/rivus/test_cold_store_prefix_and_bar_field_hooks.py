"""Generic unit tests for cold-store prefix, parity venue, calendar, and bucket hooks."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.market_data.bars import cold_store_sync, shard_index
from rivus.core.market_data.bars.cold_store_prefix_hook import (
    clear_cold_store_prefix_resolvers,
    is_mirror_eligible_bar_key,
    register_cold_store_prefix_resolver,
    resolve_cold_store_prefix,
    unregister_cold_store_prefix_resolver,
)
from rivus.core.market_data.bars.provider import (
    HistoricalBarProvider,
    _dedup_shard_frame_to_feather_bytes,
    override_cold_store_backend,
)
from rivus.core.market_data.bars.shard_codec import _consolidated_shard_filename
from rivus.core.market_data.coverage_ledger import CoverageLedger, SeriesPin
from rivus.core.market_data.coverage_ledger_hook import override_coverage_ledger_factory
from rivus.core.market_data.fetch.governor import (
    ASHARE_BUCKET,
    bucket_for_instrument,
    register_bar_bucket_prefix,
    unregister_bar_bucket_prefix,
)
from rivus.core.market_data.fields.bar_field_venue import (
    bar_field_available_on_instrument,
    register_bar_field_parity_venues,
    require_bar_field_available,
    unregister_bar_field_parity_venues,
)
from rivus.core.market_data.fields.constant import BAR_FIELD_PARITY_VENUE_PREFIXES, FIELD_VWAP
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.market_data.trading_calendar import (
    MarketCalendar,
    is_calendar_bound_instrument,
    register_calendar_prefix,
    resolve_market_calendar,
    unregister_calendar_prefix,
)


class _StubCoverageLedger:
    def series(self, _series_key: str) -> SeriesPin | None:
        return None


def test_custom_cold_store_prefix_reads_isolated_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instrument_id = "custom_venue:AAA"
    series = SeriesId(instrument_id, "1d")
    custom_prefix = "isolated_bars/custom/"
    cold_root = tmp_path / "cold"
    hot_root = tmp_path / "hot"
    backend = LocalStorageBackend(cold_root)
    ledger = cast(CoverageLedger, _StubCoverageLedger())

    def _forbid_mirror(key: str, modified: float) -> Path | None:
        raise AssertionError(f"mirror must not be consulted for custom prefix key {key!r}")

    monkeypatch.setattr(cold_store_sync, "mirrored_shard", _forbid_mirror)
    monkeypatch.setattr(shard_index, "mirrored_shard", _forbid_mirror)

    frame = pd.DataFrame(
        [
            {
                "timestamp": datetime(2024, 1, 2, tzinfo=timezone.utc),
                "open": 10.0,
                "high": 11.0,
                "low": 9.5,
                "close": 10.5,
                "volume": 1000.0,
                "quote_volume": 10250.0,
                "base_volume": 1000.0,
                "vwap": 10.25,
                "split_factor": float("nan"),
                "instrument_id": instrument_id,
            }
        ]
    )
    shard_name = _consolidated_shard_filename(series.slug, "1d", "202401", epoch=0)
    backend.write_bytes(
        f"{custom_prefix}{shard_name}",
        _dedup_shard_frame_to_feather_bytes(frame, instrument_id, epoch=0),
    )

    def _resolver(identifier: str) -> str | None:
        if identifier.startswith(("custom_venue:", "custom_venue_")):
            return custom_prefix
        return None

    register_cold_store_prefix_resolver(_resolver)
    try:
        assert resolve_cold_store_prefix(instrument_id) == custom_prefix
        assert resolve_cold_store_prefix(series.slug) == custom_prefix
        assert resolve_cold_store_prefix("okx:BTC-USDT") == "bar/consolidated/"

        with override_coverage_ledger_factory(lambda: ledger), override_cold_store_backend(backend):
            bars = HistoricalBarProvider(bar_root=hot_root, fetch_missing=False).get_bars(
                instrument_id, 0, "1d"
            )
        assert len(bars) == 1
        assert bars[0].close == pytest.approx(10.5)
        assert bars[0].vwap == pytest.approx(10.25)
        staged = hot_root / "consolidated" / shard_name
        assert staged.is_file() and not staged.is_symlink()
    finally:
        unregister_cold_store_prefix_resolver(_resolver)
        clear_cold_store_prefix_resolvers()


def test_bar_field_parity_calendar_and_bucket_registration_round_trip() -> None:
    venue = "custom_vwap_venue"
    inst = f"{venue}:000001.SZ"
    assert not bar_field_available_on_instrument(FIELD_VWAP, inst)
    register_bar_field_parity_venues(FIELD_VWAP, (venue,))
    register_calendar_prefix(venue, MarketCalendar.XSHG)
    register_bar_bucket_prefix(venue, ASHARE_BUCKET)
    try:
        assert venue in BAR_FIELD_PARITY_VENUE_PREFIXES[FIELD_VWAP]
        assert bar_field_available_on_instrument(FIELD_VWAP, inst)
        require_bar_field_available(FIELD_VWAP, (inst,))
        assert resolve_market_calendar(inst) is MarketCalendar.XSHG
        assert is_calendar_bound_instrument(inst) is True
        assert bucket_for_instrument(inst) == ASHARE_BUCKET
    finally:
        unregister_bar_field_parity_venues(FIELD_VWAP, (venue,))
        unregister_calendar_prefix(venue)
        unregister_bar_bucket_prefix(venue)

    assert venue not in BAR_FIELD_PARITY_VENUE_PREFIXES[FIELD_VWAP]
    assert not bar_field_available_on_instrument(FIELD_VWAP, inst)


def test_custom_prefix_validation_stored_index_and_compact_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instrument_id = "custom_slug_only:BBB"
    series = SeriesId(instrument_id, "1d")
    custom_prefix = "isolated_bars/slug_only/"
    backend = LocalStorageBackend(tmp_path / "cold")

    for bad in ("a\\..\\b/", "./", "a/./b/", "a//b/", "a\x00b/", "a\nb/", "/abs/", "no_slash"):
        register_cold_store_prefix_resolver(lambda _id, bad=bad: bad)
        try:
            with pytest.raises(ValueError):
                resolve_cold_store_prefix(instrument_id)
        finally:
            clear_cold_store_prefix_resolvers()

    assert not is_mirror_eligible_bar_key(f"{custom_prefix}foo.feather")
    assert is_mirror_eligible_bar_key("bar/consolidated/foo.feather")

    def _forbid_mirror(key: str, _modified: float) -> Path | None:
        raise AssertionError(f"mirror must not be consulted for {key!r}")

    monkeypatch.setattr(cold_store_sync, "mirrored_shard", _forbid_mirror)
    monkeypatch.setattr(shard_index, "mirrored_shard", _forbid_mirror)

    frame = pd.DataFrame(
        [
            {
                "timestamp": datetime(2024, 1, 2, tzinfo=timezone.utc),
                "open": 10.0,
                "high": 11.0,
                "low": 9.5,
                "close": 10.5,
                "volume": 1000.0,
                "quote_volume": 10250.0,
                "base_volume": 1000.0,
                "vwap": 10.25,
                "split_factor": float("nan"),
                "instrument_id": instrument_id,
            }
        ]
    )
    shard_name = _consolidated_shard_filename(series.slug, "1d", "202401", epoch=0)
    shard_key = f"{custom_prefix}{shard_name}"
    backend.write_bytes(
        shard_key, _dedup_shard_frame_to_feather_bytes(frame, instrument_id, epoch=0)
    )

    def _slug_only_resolver(identifier: str) -> str | None:
        return custom_prefix if identifier.startswith("custom_slug_only_") else None

    register_cold_store_prefix_resolver(_slug_only_resolver)
    try:
        with shard_index.stored_shard_index(backend, instrument_id, "1d"):
            bounds = shard_index._shard_month_bounds(backend, shard_key, series.slug, "1d")
        assert (2024, 1) in bounds
        index_key = f"{shard_index._SHARD_INDEX_PREFIX}{series.slug}_1d.json"
        assert backend.exists(index_key)
        entries = shard_index._listed_consolidated_shards(backend, series.slug, "1d")
        assert shard_index._compact_known_epochs(backend, series, entries) == {}

        with pytest.raises(ValueError):
            register_calendar_prefix("bad:colon", MarketCalendar.XSHG)
        with pytest.raises(ValueError):
            register_calendar_prefix("ashare_equity", MarketCalendar.CONTINUOUS)
        with pytest.raises(ValueError):
            register_bar_bucket_prefix("bad:colon", ASHARE_BUCKET)
    finally:
        unregister_cold_store_prefix_resolver(_slug_only_resolver)
        clear_cold_store_prefix_resolvers()
