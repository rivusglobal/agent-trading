"""The delisted-series restore repins only a delisted name and can be undone exactly."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import fields
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.tiingo.adapter import TiingoIexBarFetchSource
from rivus.core.market_data import backend_hook, coverage_ledger_hook
from rivus.core.market_data.bars import delisted_restore as restore
from rivus.core.market_data.bars import provider
from rivus.core.market_data.bars.compact_shard import (
    BAR_COMPACT_PREFIX,
    CompactReconcileStatus,
)
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.bars.timestamp_convention import read_series_epoch
from rivus.core.market_data.clients.models.bar import Bar
from rivus.core.market_data.coverage_ledger import (
    CoverageInterval,
    CoverageKind,
    SeriesConvention,
    SeriesPin,
)
from rivus.core.market_data.fetch.errors import VenueHTTPError, VenueRateLimitError
from rivus.core.market_data.series.identity import SeriesId

_ID = "us_equity:TECH"
_NOW = datetime(2026, 12, 17, tzinfo=timezone.utc)
_DELISTED = date(2026, 12, 2)


def _day(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


class _Ledger:
    """One series, epoch-scoped coverage, the Postgres adapter's repin semantics."""

    def __init__(self) -> None:
        self.pin_row = SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED)
        old = CoverageInterval(
            _day(2024, 8, 1), _day(2024, 9, 1), CoverageKind.PRESENT, "yfinance_equity", _NOW, None
        )
        self.rows: dict[int, tuple[CoverageInterval, ...]] = {0: (old,)}

    def series(self, series_key: str) -> SeriesPin:
        return self.pin_row

    def current_coverage(self, series_key: str) -> tuple[CoverageInterval, ...]:
        return self.rows.get(self.pin_row.epoch, ())

    def record(self, series_key, convention, interval, now) -> SeriesPin:
        assert interval.vendor == self.pin_row.vendor
        self.rows[self.pin_row.epoch] = (interval,)
        return self.pin_row

    def repin(self, series_key: str, expected: SeriesPin, vendor: str) -> SeriesPin:
        assert self.pin_row == expected
        self.pin_row = SeriesPin(vendor, expected.epoch + 1, expected.convention)
        return self.pin_row

    def commit_repin(
        self,
        series_key: str,
        expected: SeriesPin,
        repinned: SeriesPin,
        interval: CoverageInterval | None,
        now: datetime,
    ) -> SeriesPin:
        del series_key, now
        assert self.pin_row == expected
        assert repinned.epoch == expected.epoch + 1
        self.pin_row = repinned
        if interval is not None:
            assert interval.vendor == repinned.vendor
            self.rows[repinned.epoch] = (interval,)
        return repinned

    def restore_pin(self, series_key: str, expected: SeriesPin, previous: SeriesPin) -> None:
        assert self.pin_row == expected
        self.pin_row = previous
        self.rows = {epoch: r for epoch, r in self.rows.items() if epoch <= previous.epoch}


class _Source(BarFetchSource):
    def __init__(self, closes: dict[datetime, float], *, volume: float = 100.0) -> None:
        self._closes = closes
        self._volume = volume

    def fetch_window(self, instrument_id, start, end, frequency, **kwargs) -> list[Bar]:
        return [
            Bar(
                instrument_id=instrument_id,
                timestamp=ts,
                open=close,
                high=close,
                low=close,
                close=close,
                # A real session this thin, before the delisting, is history and stays.
                volume=1.0 if ts == _day(2024, 10, 1) else self._volume,
            )
            for ts, close in self._closes.items()
            if start <= ts < end
        ]


class _PaddedSource(_Source):
    """``_TIINGO`` plus one or more rows after the delisting."""

    def __init__(
        self,
        high: float,
        volume: float,
        *,
        base_volume: float = 100.0,
        tail_close: float = 90.0,
        extra_tails: tuple[Bar, ...] = (),
    ) -> None:
        super().__init__(_TIINGO, volume=base_volume)
        self._tails = (
            extra_tails
            if extra_tails
            else (
                Bar(
                    instrument_id=_ID,
                    timestamp=_day(2026, 12, 3),
                    open=tail_close,
                    high=high,
                    low=tail_close,
                    close=tail_close,
                    volume=volume,
                ),
            )
        )

    def fetch_window(self, instrument_id, start, end, frequency, **kwargs) -> list[Bar]:
        return [*super().fetch_window(instrument_id, start, end, frequency), *self._tails]


_TIINGO = {
    _day(2024, 8, 2): 70.0,
    _day(2024, 10, 1): 71.0,
    _day(2026, 12, 1): 90.0,
}


@pytest.fixture
def ledger() -> _Ledger:
    return _Ledger()


@pytest.fixture
def cold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: _Ledger) -> LocalStorageBackend:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(provider, "_get_cold_store_backend", lambda: backend)
    monkeypatch.setattr(backend_hook, "_factory", lambda _pk: None)
    monkeypatch.setattr(coverage_ledger_hook, "_factory", lambda: ledger)
    for month, ts, close in (
        ("202408", _day(2024, 8, 2), 70.0),
        ("202612", _day(2026, 12, 1), 90.0),
    ):
        row = provider._bar_shard_row(
            _Source({ts: close}).fetch_window(
                instrument_id=_ID, start=ts, end=_NOW, frequency="1d"
            )[0],
            _ID,
            restore.pd.Timestamp(ts),
            "yfinance_equity",
        )
        backend.write_bytes(
            f"bar/consolidated/us_equity_TECH_1d_{month}_M.feather",
            provider._dedup_shard_frame_to_feather_bytes(restore.pd.DataFrame([row]), _ID, 0),
        )
    provider._invalidate_cold_store_list_cache()
    return backend


def _plan(ledger: _Ledger, delisted: date | None = _DELISTED, closes=_TIINGO):
    return restore.plan_restore(_ID, delisted, ledger=ledger, tiingo=_Source(closes), now=_NOW)


def _shards(backend: LocalStorageBackend) -> dict[str, bytes]:
    return {k: backend.read_bytes(k) for k in backend.list_keys("bar/consolidated/")}


def test_execute_repins_with_tiingo_history_and_rollback_restores_every_byte(
    cold: LocalStorageBackend, ledger: _Ledger
) -> None:
    before_shards, before_coverage = _shards(cold), ledger.current_coverage("")
    before_pin = ledger.pin_row
    plan = _plan(ledger)
    assert _shards(cold) == before_shards and ledger.pin_row == before_pin

    restore.execute_restore(plan, ledger=ledger, run_id="r1", now=_NOW)

    assert (ledger.pin_row.vendor, ledger.pin_row.epoch) == ("tiingo_iex", 1)
    frames = [restore.pd.read_feather(restore.io.BytesIO(b)) for b in _shards(cold).values()]
    closes = sorted(c for f in frames for c in f["close"])
    assert closes == [70.0, 71.0, 90.0]
    assert {s for f in frames for s in f["source"]} == {"tiingo_iex"}

    restore.rollback_restore(_ID, "r1", ledger=ledger)

    assert _shards(cold) == before_shards
    assert ledger.pin_row == before_pin
    assert ledger.current_coverage("") == before_coverage


@pytest.mark.parametrize(
    ("delisted", "closes"),
    [
        (None, _TIINGO),
        (_NOW.date(), _TIINGO),
        (_DELISTED, {_day(2026, 12, 1): 90.0}),  # a stored month is missing
        (_DELISTED, {**_TIINGO, _day(2026, 12, 10): 5.0}),  # bars after delisting
        (_DELISTED, {ts: close * 3 for ts, close in _TIINGO.items()}),  # another instrument
    ],
)
def test_plan_refuses_and_writes_nothing(cold, ledger, delisted, closes) -> None:
    before = _shards(cold)
    with pytest.raises(restore.DelistedRestoreError):
        _plan(ledger, delisted, closes)
    assert _shards(cold) == before and ledger.pin_row.vendor == "yfinance_equity"


def _plan_padded(ledger: _Ledger, high: float, volume: float):
    return restore.plan_restore(
        _ID, _DELISTED, ledger=ledger, tiingo=_PaddedSource(high, volume), now=_NOW
    )


@pytest.mark.parametrize("volume", [0.0, 1.0])
def test_vendor_filler_after_delisting_is_dropped(cold, ledger, volume) -> None:
    plan = _plan_padded(ledger, 90.0, volume)
    assert [bar.timestamp for bar in plan.bars] == list(_TIINGO)
    assert plan.filler_dropped == ((date(2026, 12, 3), 90.0),)


@pytest.mark.parametrize(("high", "volume"), [(90.5, 1.0), (90.0, 2.0)])
def test_traded_row_after_delisting_refuses(cold, ledger, high, volume) -> None:
    with pytest.raises(restore.DelistedRestoreError):
        _plan_padded(ledger, high, volume)


def test_post_delisting_flat_carry_at_last_close_with_tiny_volume_share_is_dropped(
    cold, ledger
) -> None:
    tails = (
        Bar(_ID, _day(2026, 12, 3), 90.0, 90.0, 90.0, 90.0, 40.0),
        Bar(_ID, _day(2026, 12, 9), 90.0, 90.0, 90.0, 90.0, 5326.0),
    )
    source = _PaddedSource(90.0, 40.0, base_volume=50_000_000.0, extra_tails=tails)
    plan = restore.plan_restore(_ID, _DELISTED, ledger=ledger, tiingo=source, now=_NOW)
    assert [bar.timestamp for bar in plan.bars] == list(_TIINGO)
    assert plan.filler_dropped == ((date(2026, 12, 3), 90.0), (date(2026, 12, 9), 90.0))


@pytest.mark.parametrize(
    ("tail_close", "high", "volume"),
    [
        (91.0, 91.0, 40.0),  # flat tiny volume at a different close: possible reused ticker
        (90.0, 90.5, 40.0),  # non-flat intraday range after delisting
        (90.0, 90.0, 100_000.0),  # > 0.1% of 50M final session volume
    ],
)
def test_post_delisting_non_carry_row_refuses_even_on_liquid_name(
    cold, ledger, tail_close, high, volume
) -> None:
    source = _PaddedSource(high, volume, base_volume=50_000_000.0, tail_close=tail_close)
    with pytest.raises(restore.DelistedRestoreError):
        restore.plan_restore(_ID, _DELISTED, ledger=ledger, tiingo=source, now=_NOW)


def test_tiingo_pinned_series_with_post_delisting_next_month_shard_restores_and_rolls_back(
    cold: LocalStorageBackend, ledger: _Ledger
) -> None:
    ledger.pin_row = SeriesPin("tiingo_iex", 0, SeriesConvention.VERIFIED)
    # Without stored post-delisting rows, an already-Tiingo-pinned series is refused.
    with pytest.raises(restore.DelistedRestoreError):
        _plan(ledger)

    # Add a post-delisting-only next-month shard (like DISH 2024-01 after 2023-12-29).
    post_bar = Bar(_ID, _day(2027, 1, 4), 90.0, 90.0, 90.0, 90.0, 8.0)
    post_row = provider._bar_shard_row(
        post_bar, _ID, restore.pd.Timestamp(post_bar.timestamp), "tiingo_iex"
    )
    post_key = "bar/consolidated/us_equity_TECH_1d_202701_M.feather"
    cold.write_bytes(
        post_key,
        provider._dedup_shard_frame_to_feather_bytes(restore.pd.DataFrame([post_row]), _ID, 0),
    )
    provider._invalidate_cold_store_list_cache()

    before_shards, before_coverage = _shards(cold), ledger.current_coverage("")
    before_pin = ledger.pin_row
    source = _PaddedSource(
        90.0,
        8.0,
        base_volume=50_000_000.0,
        extra_tails=(post_bar,),
    )
    restore_now = _day(2027, 1, 15)
    plan = restore.plan_restore(_ID, _DELISTED, ledger=ledger, tiingo=source, now=restore_now)
    assert plan.days_only_stored == (date(2027, 1, 4),)
    assert plan.filler_dropped == ((date(2027, 1, 4), 90.0),)

    restore.execute_restore(plan, ledger=ledger, run_id="r_tiingo", now=restore_now)

    assert (ledger.pin_row.vendor, ledger.pin_row.epoch) == ("tiingo_iex", 1)
    assert sorted(restore._stored_closes(cold, restore._series(_ID))) == [
        date(2024, 8, 2),
        date(2024, 10, 1),
        date(2026, 12, 1),
    ]

    restore.rollback_restore(_ID, "r_tiingo", ledger=ledger)
    assert _shards(cold) == before_shards
    assert ledger.pin_row == before_pin
    assert ledger.current_coverage("") == before_coverage


def test_execute_replaces_stored_rows_dated_after_the_delisting(cold, ledger) -> None:
    key = "bar/consolidated/us_equity_TECH_1d_202612_M.feather"
    frame = restore.pd.read_feather(restore.io.BytesIO(cold.read_bytes(key)))
    junk = frame.assign(timestamp=frame["timestamp"] + restore.pd.Timedelta(days=3))
    cold.write_bytes(
        key,
        provider._dedup_shard_frame_to_feather_bytes(restore.pd.concat([frame, junk]), _ID, 0),
    )
    provider._invalidate_cold_store_list_cache()
    plan = _plan_padded(ledger, 90.0, 1.0)
    assert plan.days_only_stored == (date(2026, 12, 4),)

    restore.execute_restore(plan, ledger=ledger, run_id="r1", now=_NOW)

    live_key = "bar/consolidated/us_equity_TECH_1d_e1_202612_M.feather"
    live = restore.pd.read_feather(restore.io.BytesIO(cold.read_bytes(live_key)))
    assert [stamp.date() for stamp in live["timestamp"]] == [date(2026, 12, 1)]


class _MultiLedger:
    """In-memory multi-series ledger matching ``RepinLedger`` for cohort tests."""

    def __init__(self, initial_pins: dict[str, SeriesPin]) -> None:
        self.pins: dict[str, SeriesPin] = dict(initial_pins)
        self.rows: dict[tuple[str, int], list[CoverageInterval]] = {}

    def series(self, series_key: str) -> SeriesPin | None:
        return self.pins.get(series_key)

    def current_coverage(self, series_key: str) -> tuple[CoverageInterval, ...]:
        pin = self.pins.get(series_key)
        if pin is None:
            return ()
        return tuple(self.rows.get((series_key, pin.epoch), ()))

    def record(
        self,
        series_key: str,
        convention: SeriesConvention,
        interval: CoverageInterval,
        now: datetime,
    ) -> SeriesPin:
        del convention, now
        pin = self.pins[series_key]
        assert interval.vendor == pin.vendor
        self.rows[(series_key, pin.epoch)] = [interval]
        return pin

    def repin(self, series_key: str, expected: SeriesPin, vendor: str) -> SeriesPin:
        assert self.pins[series_key] == expected
        updated = SeriesPin(vendor, expected.epoch + 1, expected.convention)
        self.pins[series_key] = updated
        return updated

    def commit_repin(
        self,
        series_key: str,
        expected: SeriesPin,
        repinned: SeriesPin,
        interval: CoverageInterval | None,
        now: datetime,
    ) -> SeriesPin:
        del now
        assert self.pins[series_key] == expected
        assert repinned.epoch == expected.epoch + 1
        self.pins[series_key] = repinned
        if interval is not None:
            assert interval.vendor == repinned.vendor
            self.rows[(series_key, repinned.epoch)] = [interval]
        return repinned

    def restore_pin(self, series_key: str, expected: SeriesPin, previous: SeriesPin) -> None:
        assert self.pins[series_key] == expected
        self.pins[series_key] = previous
        self.rows = {
            (k, epoch): rows
            for (k, epoch), rows in self.rows.items()
            if k != series_key or epoch <= previous.epoch
        }


class _RoutedTiingoSource(BarFetchSource):
    """Per-symbol Tiingo stub counting fetches and simulating 404/rate-limits cleanly."""

    def __init__(
        self,
        by_symbol: dict[str, dict[datetime, float] | Exception],
    ) -> None:
        self._by_symbol = by_symbol
        self.calls: list[str] = []

    def fetch_window(self, instrument_id, start, end, frequency, **kwargs) -> list[Bar]:
        del frequency, kwargs
        symbol = instrument_id.partition(":")[2]
        self.calls.append(symbol)
        payload = self._by_symbol.get(symbol, {})
        if isinstance(payload, Exception):
            raise payload
        return [
            Bar(
                instrument_id=instrument_id,
                timestamp=ts,
                open=close,
                high=close,
                low=close,
                close=close,
                volume=1000.0,
            )
            for ts, close in sorted(payload.items())
            if start <= ts < end
        ]


def _write_yahoo_shard(
    backend: LocalStorageBackend,
    instrument_id: str,
    bars_by_month: dict[str, tuple[tuple[datetime, float], ...]],
    *,
    epoch: int = 0,
) -> None:
    series = SeriesId(instrument_id, "1d")
    for month, points in bars_by_month.items():
        rows = [
            provider._bar_shard_row(
                Bar(instrument_id, ts, close, close, close, close, 500.0),
                instrument_id,
                restore.pd.Timestamp(ts),
                "yfinance_equity",
            )
            for ts, close in points
        ]
        key = f"bar/consolidated/{provider._consolidated_shard_filename(series.slug, '1d', month)}"
        backend.write_bytes(
            key,
            provider._dedup_shard_frame_to_feather_bytes(
                restore.pd.DataFrame(rows), instrument_id, epoch
            ),
        )
    provider._invalidate_cold_store_list_cache()


def test_live_yfinance_repin_rewrites_shards_rebuilds_compact_updates_legacy_record_and_rolls_back(
    cold: LocalStorageBackend, ledger: _Ledger
) -> None:
    # Seed two extra Yahoo months so 4 months exist and reconcile_series_compact_shards stages a
    # real settled epoch-0 compact file in bar/compact/.
    _write_yahoo_shard(
        cold,
        _ID,
        {
            "202409": ((_day(2024, 9, 3), 70.5),),
            "202410": ((_day(2024, 10, 1), 71.0),),
        },
        epoch=0,
    )
    series = SeriesId(_ID, "1d")
    monthly_keys = sorted(cold.list_keys("bar/consolidated/"))
    monthly_refs = [
        provider.MonthlyShardRef(
            month,
            key,
            float(idx + 1),
        )
        for idx, key in enumerate(monthly_keys)
        if (month := provider.parse_monthly_shard_month(Path(key).name, series.shard_prefix))
        is not None
    ]
    built = provider._build_epoch_compact_candidate(cold, series, monthly_refs, epoch=0)
    assert built is not None
    compact_key_epoch0, compact_bytes_epoch0 = built
    cold.write_bytes(compact_key_epoch0, compact_bytes_epoch0)

    legacy_key = f"series_record/{series.coverage_key}.json"
    legacy_payload = {
        "series_slug": series.slug,
        "frequency": "1d",
        "vendor": "yfinance_equity",
    }
    cold.write_bytes(legacy_key, (json.dumps(legacy_payload) + "\n").encode("utf-8"))
    provider._invalidate_cold_store_list_cache()

    before_shards = _shards(cold)
    before_compacts = {k: cold.read_bytes(k) for k in cold.list_keys(BAR_COMPACT_PREFIX)}
    before_legacy = cold.read_bytes(legacy_key)
    before_pin = ledger.pin_row
    before_coverage = ledger.current_coverage(series.coverage_key)

    # At 2026-12-17T15:00Z, US equity session 2026-12-16 is final (horizon=2026-12-16 00:00Z),
    # while 2026-12-17 is in the mutable tail and must NOT be persisted or claimed.
    live_now = datetime(2026, 12, 17, 15, 0, tzinfo=timezone.utc)
    tiingo_bars = {
        _day(2024, 8, 2): 70.0,
        _day(2024, 9, 3): 70.5,
        _day(2024, 10, 1): 71.0,
        _day(2026, 12, 1): 90.0,
        _day(2026, 12, 17): 95.0,
    }
    plan = restore.plan_live_repin(
        _ID,
        ledger=ledger,
        tiingo=_Source(tiingo_bars),
        now=live_now,
    )
    assert plan.delisting_date is None
    assert "live, pinned yfinance_equity epoch 0" in plan.summary()
    assert [bar.timestamp for bar in plan.bars] == [
        _day(2024, 8, 2),
        _day(2024, 9, 3),
        _day(2024, 10, 1),
        _day(2026, 12, 1),
    ]

    restore.execute_restore(plan, ledger=ledger, run_id="live_r1", now=live_now)

    assert ledger.pin_row == SeriesPin("tiingo_iex", 1, SeriesConvention.VERIFIED)
    assert ledger.current_coverage(series.coverage_key) == (
        CoverageInterval(
            _day(2024, 8, 2),
            _day(2026, 12, 2),
            CoverageKind.PRESENT,
            "tiingo_iex",
            live_now,
            None,
        ),
    )
    for key, raw in _shards(cold).items():
        assert read_series_epoch(raw) == 1, key
        frame = restore.pd.read_feather(restore.io.BytesIO(raw))
        assert set(frame["source"]) == {"tiingo_iex"}
        assert _day(2026, 12, 17) not in set(frame["timestamp"])

    assert (
        provider.reconcile_series_compact_shards(_ID, "1d").status is CompactReconcileStatus.CURRENT
    )
    after_compacts = {k: cold.read_bytes(k) for k in cold.list_keys(BAR_COMPACT_PREFIX)}
    assert len(after_compacts) == 1
    assert all(read_series_epoch(raw) == 1 for raw in after_compacts.values())

    updated_legacy = json.loads(cold.read_bytes(legacy_key))
    assert updated_legacy["vendor"] == "tiingo_iex"

    restore.rollback_restore(_ID, "live_r1", ledger=ledger)

    assert _shards(cold) == before_shards
    assert {k: cold.read_bytes(k) for k in cold.list_keys(BAR_COMPACT_PREFIX)} == before_compacts
    assert cold.read_bytes(legacy_key) == before_legacy
    assert ledger.pin_row == before_pin
    assert ledger.current_coverage(series.coverage_key) == before_coverage


def test_live_yfinance_plan_refuses_bad_parity_missing_month_zero_close_and_other_pins(
    cold: LocalStorageBackend, ledger: _Ledger
) -> None:
    live_now = datetime(2026, 12, 17, 15, 0, tzinfo=timezone.utc)
    matching = {_day(2024, 8, 2): 70.0, _day(2026, 12, 1): 90.0}

    # plan_restore requires a delisting date; live series use plan_live_repin.
    with pytest.raises(restore.DelistedRestoreError):
        restore.plan_restore(_ID, None, ledger=ledger, tiingo=_Source(matching), now=live_now)

    # Wide close discrepancy (>2%).
    with pytest.raises(restore.DelistedRestoreError, match="differ"):
        restore.plan_live_repin(
            _ID,
            ledger=ledger,
            tiingo=_Source({_day(2024, 8, 2): 100.0, _day(2026, 12, 1): 140.0}),
            now=live_now,
        )

    # Missing stored month.
    with pytest.raises(restore.DelistedRestoreError, match="lacks stored months"):
        restore.plan_live_repin(
            _ID,
            ledger=ledger,
            tiingo=_Source({_day(2026, 12, 1): 90.0}),
            now=live_now,
        )

    # Non-Yahoo pin refused cleanly.
    ledger.pin_row = SeriesPin("alpaca", 0, SeriesConvention.VERIFIED)
    with pytest.raises(restore.DelistedRestoreError, match="not pinned to yfinance_equity"):
        restore.plan_live_repin(_ID, ledger=ledger, tiingo=_Source(matching), now=live_now)

    # Stored zero close does not ZeroDivisionError; refuses parity cleanly.
    ledger.pin_row = SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED)
    _write_yahoo_shard(cold, _ID, {"202408": ((_day(2024, 8, 2), 0.0),)}, epoch=0)
    with pytest.raises(restore.DelistedRestoreError, match="differ"):
        restore.plan_live_repin(_ID, ledger=ledger, tiingo=_Source(matching), now=live_now)


def test_repin_yfinance_to_tiingo_cohort_handles_mixed_cohort_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    multi = _MultiLedger(
        {
            "us_equity_AAPL_1d": SeriesPin("tiingo_iex", 1, SeriesConvention.VERIFIED),
            "us_equity_A_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_POST_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_EMPTY_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_BAD_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
        }
    )
    monkeypatch.setattr(provider, "_get_cold_store_backend", lambda: backend)
    monkeypatch.setattr(backend_hook, "_factory", lambda _pk: None)
    monkeypatch.setattr(coverage_ledger_hook, "_factory", lambda: multi)

    for sym, price in (("A", 120.0), ("POST", 45.0), ("EMPTY", 30.0), ("BAD", 50.0)):
        _write_yahoo_shard(
            backend,
            f"us_equity:{sym}",
            {
                "202408": ((_day(2024, 8, 2), price),),
                "202612": ((_day(2026, 12, 1), price + 10.0),),
            },
            epoch=0,
        )

    tiingo = _RoutedTiingoSource(
        {
            "A": {_day(2024, 8, 2): 120.0, _day(2026, 12, 1): 130.0},
            "POST": VenueHTTPError("404 not found", http_status=404),
            "EMPTY": {},
            "BAD": {_day(2024, 8, 2): 240.0, _day(2026, 12, 1): 260.0},
        }
    )
    sleeps: list[float] = []
    instruments = (
        "us_equity:AAPL",
        "us_equity:A",
        "us_equity:POST",
        "us_equity:EMPTY",
        "us_equity:BAD",
    )

    dry = restore.repin_yfinance_to_tiingo_cohort(
        instruments,
        ledger=multi,
        tiingo=tiingo,
        config=restore.CohortRunConfig(
            run_id="cohort_dry",
            now=_NOW,
            execute=False,
            pause_seconds=0.25,
            sleep=sleeps.append,
        ),
    )
    assert [r.status for r in dry] == [
        restore.CohortStatus.ALREADY_TIINGO,
        restore.CohortStatus.PLANNED,
        restore.CohortStatus.SKIPPED_TIINGO_UNSERVED,
        restore.CohortStatus.SKIPPED_TIINGO_UNSERVED,
        restore.CohortStatus.REFUSED,
    ]
    # AAPL skipped before touching Tiingo; 4 remaining targets -> 3 pauses between calls.
    assert tiingo.calls == ["A", "POST", "EMPTY", "BAD"]
    assert sleeps == [0.25, 0.25, 0.25]
    assert multi.pins["us_equity_A_1d"] == SeriesPin(
        "yfinance_equity", 0, SeriesConvention.VERIFIED
    )

    tiingo.calls.clear()
    executed = restore.repin_yfinance_to_tiingo_cohort(
        ("us_equity:AAPL", "us_equity:A", "us_equity:POST"),
        ledger=multi,
        tiingo=tiingo,
        config=restore.CohortRunConfig(run_id="cohort_exec_1", now=_NOW, execute=True),
    )
    assert [r.status for r in executed] == [
        restore.CohortStatus.ALREADY_TIINGO,
        restore.CohortStatus.REPINNED,
        restore.CohortStatus.SKIPPED_TIINGO_UNSERVED,
    ]
    assert multi.pins["us_equity_A_1d"] == SeriesPin("tiingo_iex", 1, SeriesConvention.VERIFIED)
    assert multi.pins["us_equity_POST_1d"] == SeriesPin(
        "yfinance_equity", 0, SeriesConvention.VERIFIED
    )

    # Re-running cleanly skips both AAPL and freshly repinned A with zero Tiingo calls for them.
    tiingo.calls.clear()
    rerun = restore.repin_yfinance_to_tiingo_cohort(
        ("us_equity:AAPL", "us_equity:A", "us_equity:POST"),
        ledger=multi,
        tiingo=tiingo,
        config=restore.CohortRunConfig(run_id="cohort_exec_2", now=_NOW, execute=True),
    )
    assert [r.status for r in rerun] == [
        restore.CohortStatus.ALREADY_TIINGO,
        restore.CohortStatus.ALREADY_TIINGO,
        restore.CohortStatus.SKIPPED_TIINGO_UNSERVED,
    ]
    assert tiingo.calls == ["POST"]

    # Transient rate-limit error propagates loudly rather than being disguised as unserved.
    with pytest.raises(VenueRateLimitError):
        restore.repin_yfinance_to_tiingo_cohort(
            ("us_equity:POST",),
            ledger=multi,
            tiingo=_RoutedTiingoSource({"POST": VenueRateLimitError("429")}),
            config=restore.CohortRunConfig(run_id="cohort_exec_3", now=_NOW, execute=False),
        )


def test_restore_mode_discriminated_union_makes_invalid_combinations_unrepresentable(
    ledger: _Ledger,
) -> None:
    delisted = restore._DelistedMode(delisting_date=_DELISTED)
    live = restore._LiveMode()

    assert delisted.kind is restore._RestoreKind.DELISTED
    assert delisted.delisting_date == _DELISTED
    assert live.kind is restore._RestoreKind.LIVE
    assert {f.name for f in fields(restore._DelistedMode)} == {"delisting_date", "kind"}
    assert {f.name for f in fields(restore._LiveMode)} == {
        "kind",
        "listing_date",
        "min_repin_date",
        "allow_corporate_action_rebasis",
        "audit_source",
    }

    delisted_ctor: Callable[..., object] = restore._DelistedMode
    live_ctor: Callable[..., object] = restore._LiveMode
    with pytest.raises(TypeError):
        delisted_ctor(delisting_date=_DELISTED, allow_live=True)
    with pytest.raises(TypeError):
        delisted_ctor(delisting_date=_DELISTED, listing_date=date(2020, 1, 1))
    with pytest.raises(TypeError):
        delisted_ctor(delisting_date=_DELISTED, min_repin_date=date(2019, 6, 3))
    with pytest.raises(TypeError):
        live_ctor(delisting_date=_DELISTED)

    series = restore._series(_ID)
    stored_with_post = {date(2026, 12, 1): 90.0, date(2026, 12, 5): 90.0}

    # Live mode bypasses the delisting window check and requires yfinance_equity.
    restore._check_restore_window(_ID, live, _NOW)
    assert (
        restore._check_pin_eligible(series, live, ledger=ledger, stored=stored_with_post)
        == ledger.pin_row
    )
    ledger.pin_row = SeriesPin("tiingo_iex", 0, SeriesConvention.VERIFIED)
    with pytest.raises(restore.DelistedRestoreError, match="not pinned to yfinance_equity"):
        restore._check_pin_eligible(series, live, ledger=ledger, stored=stored_with_post)

    # Delisted mode enforces the delisting window and allows tiingo_iex only with post-delisting.
    restore._check_restore_window(_ID, delisted, _NOW)
    assert (
        restore._check_pin_eligible(series, delisted, ledger=ledger, stored=stored_with_post)
        == ledger.pin_row
    )
    with pytest.raises(restore.DelistedRestoreError, match="not delisted"):
        restore._check_restore_window(_ID, restore._DelistedMode(delisting_date=_NOW.date()), _NOW)
    with pytest.raises(restore.DelistedRestoreError, match="post-delisting bars"):
        restore._check_pin_eligible(
            series, delisted, ledger=ledger, stored={date(2026, 12, 1): 90.0}
        )


def _tiingo_source_from_eod_rows(
    rows_by_symbol: dict[str, list[dict[str, object]]],
) -> TiingoIexBarFetchSource:
    """Build a real ``TiingoIexBarFetchSource`` backed by mocked HTTP EOD JSON payloads."""
    session = MagicMock()

    def fake_get(url: str, *, params=None, headers=None, timeout=None):
        del params, headers, timeout
        symbol = url.rstrip("/").split("/")[-2]
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = rows_by_symbol[symbol]
        return resp

    session.get.side_effect = fake_get
    return TiingoIexBarFetchSource(api_key="test-tiingo-key", session=session)


def _eod_row(
    day: date,
    raw_close: float,
    adj_close: float,
    *,
    adj_volume: float = 1_000_000.0,
    factors: tuple[float, float] = (1.0, 0.0),
) -> dict[str, object]:
    split_factor, div_cash = factors
    return {
        "date": f"{day.isoformat()}T00:00:00.000Z",
        "open": raw_close,
        "high": raw_close,
        "low": raw_close,
        "close": raw_close,
        "volume": 1_000_000.0,
        "adjClose": adj_close,
        "adjVolume": adj_volume,
        "splitFactor": split_factor,
        "divCash": div_cash,
    }


@pytest.mark.parametrize(
    ("symbol", "listing_date", "months_pair"),
    [
        (
            "AMCR",
            date(2019, 6, 11),
            (
                {
                    "201205": ((_day(2012, 5, 15), 40.0),),
                    "201905": ((_day(2019, 5, 31), 11.0),),
                    "201906": ((_day(2019, 6, 3), 11.05), (_day(2019, 6, 11), 11.20)),
                },
                {
                    "201906": ((_day(2019, 6, 11), 11.20),),
                    "202612": ((_day(2026, 12, 1), 10.50),),
                },
            ),
        ),
        (
            "EVRG",
            date(2018, 6, 4),
            (
                {
                    "201001": ((_day(2010, 1, 4), 22.0),),
                    "201805": ((_day(2018, 5, 31), 55.0),),
                    "201806": ((_day(2018, 6, 1), 55.08), (_day(2018, 6, 4), 54.50)),
                },
                {
                    "201806": ((_day(2018, 6, 4), 54.50),),
                    "202612": ((_day(2026, 12, 1), 62.0),),
                },
            ),
        ),
        (
            "MTCH",
            date(2015, 11, 19),
            (
                {
                    "201001": ((_day(2010, 1, 4), 6.0),),
                    "201510": ((_day(2015, 10, 30), 17.50),),
                    "201511": ((_day(2015, 11, 18), 17.76), (_day(2015, 11, 19), 14.74)),
                },
                {
                    "201511": ((_day(2015, 11, 19), 14.74),),
                    "202612": ((_day(2026, 12, 1), 32.0),),
                },
            ),
        ),
        (
            "VTRS",
            date(2020, 11, 16),
            (
                {
                    "201001": ((_day(2010, 1, 4), 18.0),),
                    "202010": ((_day(2020, 10, 30), 14.80),),
                    "202011": ((_day(2020, 11, 13), 15.55), (_day(2020, 11, 16), 16.10)),
                },
                {
                    "202011": ((_day(2020, 11, 16), 16.10),),
                    "202612": ((_day(2026, 12, 1), 12.20),),
                },
            ),
        ),
        (
            "WTW",
            date(2016, 1, 5),
            (
                {
                    "201001": ((_day(2010, 1, 4), 70.0),),
                    "201512": ((_day(2015, 12, 31), 124.50),),
                    "201601": ((_day(2016, 1, 4), 124.98), (_day(2016, 1, 5), 123.0)),
                },
                {
                    "201601": ((_day(2016, 1, 5), 123.0),),
                    "202612": ((_day(2026, 12, 1), 310.0),),
                },
            ),
        ),
    ],
)
def test_group1_listing_date_scopes_lost_months_drops_pre_listing_junk_and_rolls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    symbol: str,
    listing_date: date,
    months_pair: tuple[
        dict[str, tuple[tuple[datetime, float], ...]],
        dict[str, tuple[tuple[datetime, float], ...]],
    ],
) -> None:
    pre_months, post_months = months_pair
    inst = f"us_equity:{symbol}"
    backend = LocalStorageBackend(root_dir=tmp_path)
    multi = _MultiLedger(
        {f"us_equity_{symbol}_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED)}
    )
    monkeypatch.setattr(provider, "_get_cold_store_backend", lambda: backend)
    monkeypatch.setattr(backend_hook, "_factory", lambda _pk: None)
    monkeypatch.setattr(coverage_ledger_hook, "_factory", lambda: multi)

    merged_yahoo = dict(pre_months)
    merged_yahoo.update(post_months)
    listing_month = listing_date.strftime("%Y%m")
    if listing_month in pre_months and listing_month in post_months:
        merged_yahoo[listing_month] = tuple(
            dict((*pre_months[listing_month], *post_months[listing_month])).items()
        )
    _write_yahoo_shard(backend, inst, merged_yahoo, epoch=0)

    tiingo_bars = {ts: c for pts in post_months.values() for ts, c in pts}
    tiingo_bars[_NOW] = 999.0
    tiingo = _RoutedTiingoSource({symbol: tiingo_bars})
    live_now = datetime(2026, 12, 17, 15, 0, tzinfo=timezone.utc)

    with pytest.raises(restore.DelistedRestoreError, match="lacks stored months"):
        restore.plan_live_repin(inst, ledger=multi, tiingo=tiingo, now=live_now)

    expected_dropped = sum(
        1 for pts in merged_yahoo.values() for ts, _c in pts if ts.date() < listing_date
    )
    assert expected_dropped >= 3
    before_shards = _shards(backend)
    opts = restore.LiveRepinOptions(listing_date=listing_date)
    plan = restore.plan_live_repin(inst, ledger=multi, tiingo=tiingo, now=live_now, options=opts)
    assert plan.pre_listing_days_dropped == expected_dropped
    assert f"pre_listing_days_dropped={expected_dropped}" in plan.summary()
    assert all(bar.timestamp.date() >= listing_date for bar in plan.bars)
    assert all(bar.timestamp < live_now for bar in plan.bars)

    restore.execute_restore(plan, ledger=multi, run_id=f"g1_{symbol}", now=live_now)
    assert multi.series(f"us_equity_{symbol}_1d") == SeriesPin(
        "tiingo_iex", 1, SeriesConvention.VERIFIED
    )
    written_days = sorted(restore._stored_closes(backend, restore._series(inst)))
    assert min(written_days) >= listing_date

    restore.rollback_restore(inst, f"g1_{symbol}", ledger=multi)
    assert _shards(backend) == before_shards
    partial_post = {ts: c for ts, c in tiingo_bars.items() if ts.year < 2026}
    with pytest.raises(restore.DelistedRestoreError, match="lacks stored months"):
        restore.plan_live_repin(
            inst,
            ledger=multi,
            tiingo=_RoutedTiingoSource({symbol: partial_post}),
            now=live_now,
            options=opts,
        )


def _seed_ip_group2(backend: LocalStorageBackend) -> list[dict[str, object]]:
    pre = [date(2026, 11, d) for d in (16, 17, 18, 19, 20, 23, 24, 25, 27, 30)] + [
        date(2026, 12, d) for d in (1, 2, 3, 4)
    ]
    post = [date(2026, 12, d) for d in (7, 8, 9, 10, 11, 14, 15, 16, 17)]
    pre_px = [31.5 + 0.1 * i for i in range(len(pre) - 1)] + [32.73]
    post_px = [32.05 + 0.1 * i for i in range(len(post))]
    _write_yahoo_shard(
        backend,
        "us_equity:IP",
        {
            "202611": tuple(
                (_day(d.year, d.month, d.day), p)
                for d, p in zip(pre[:10], pre_px[:10], strict=True)
            ),
            "202612": tuple(
                (_day(d.year, d.month, d.day), p)
                for d, p in zip(pre[10:] + post, pre_px[10:] + post_px, strict=True)
            ),
        },
    )
    return [
        _eod_row(d, p, p / 1.118, adj_volume=1_118_000.0) for d, p in zip(pre, pre_px, strict=True)
    ] + [
        _eod_row(d, p, p, factors=(1.118 if i == 0 else 1.0, 0.0))
        for i, (d, p) in enumerate(zip(post, post_px, strict=True))
    ]


def _seed_rtx_group2(backend: LocalStorageBackend) -> list[dict[str, object]]:
    pre = [date(2020, 3, d) for d in (20, 23, 24, 25, 26, 27, 30, 31)] + [
        date(2020, 4, 1),
        date(2020, 4, 2),
    ]
    post = [date(2020, 4, d) for d in (3, 6, 7, 8, 9, 13)]
    pre_px = [82.0 + 0.4 * i for i in range(len(pre) - 1)] + [86.01]
    post_px = [49.93 + 0.5 * i for i in range(len(post))]
    factor = (49.93 + 40.58) / 49.93
    _write_yahoo_shard(
        backend,
        "us_equity:RTX",
        {
            "202003": tuple(
                (_day(d.year, d.month, d.day), p / 1.589)
                for d, p in zip(pre[:8], pre_px[:8], strict=True)
            ),
            "202004": tuple(
                [
                    (_day(d.year, d.month, d.day), p / 1.589)
                    for d, p in zip(pre[8:], pre_px[8:], strict=True)
                ]
                + [(_day(d.year, d.month, d.day), p) for d, p in zip(post, post_px, strict=True)]
            ),
        },
    )
    return [
        _eod_row(d, p, p / factor, adj_volume=round(1_000_000.0 * factor))
        for d, p in zip(pre, pre_px, strict=True)
    ] + [
        _eod_row(d, p, p, factors=(1.0, 40.58 if i == 0 else 0.0))
        for i, (d, p) in enumerate(zip(post, post_px, strict=True))
    ]


def _seed_fmc_negative(backend: LocalStorageBackend) -> list[dict[str, object]]:
    # More than half the days precede 2019-02-22 so median_close_diff > 0.02 like prod FMC.
    pre = [date(2019, 1, d) for d in (2, 3, 4, 7, 8, 9, 10, 11, 14, 15)] + [
        date(2019, 2, d) for d in (11, 12, 13, 14, 15, 19, 20, 21)
    ]
    mid = [date(2019, 2, d) for d in (22, 25, 26, 27, 28)] + [date(2019, 3, 1)]
    post = [date(2019, 3, d) for d in (4, 5, 6, 7, 8)]
    pre_px = [84.0 + 0.2 * i for i in range(len(pre) - 1)] + [88.20]
    mid_px = [88.51, 89.0, 89.4, 89.9, 90.2, 90.44]
    post_px = [78.96, 79.3, 79.6, 80.0, 80.4]
    div_factor = (88.51 + 12.5) / 88.51
    _write_yahoo_shard(
        backend,
        "us_equity:FMC",
        {
            "201901": tuple(
                (_day(d.year, d.month, d.day), p / 1.153)
                for d, p in zip(pre[:10], pre_px[:10], strict=True)
            ),
            "201902": tuple(
                (_day(d.year, d.month, d.day), p / 1.153)
                for d, p in zip(pre[10:] + mid[:5], pre_px[10:] + mid_px[:5], strict=True)
            ),
            "201903": tuple(
                [(_day(2019, 3, 1), 90.44 / 1.153)]
                + [(_day(d.year, d.month, d.day), p) for d, p in zip(post, post_px, strict=True)]
            ),
        },
    )
    return (
        [
            _eod_row(
                d,
                p,
                p / (1.153 * div_factor),
                adj_volume=round(1_000_000.0 * 1.153 * div_factor),
            )
            for d, p in zip(pre, pre_px, strict=True)
        ]
        + [
            _eod_row(
                d,
                p,
                p / 1.153,
                adj_volume=round(1_000_000.0 * 1.153),
                factors=(1.0, 12.5 if i == 0 else 0.0),
            )
            for i, (d, p) in enumerate(zip(mid, mid_px, strict=True))
        ]
        + [
            _eod_row(d, p, p, factors=(1.153 if i == 0 else 1.0, 0.0))
            for i, (d, p) in enumerate(zip(post, post_px, strict=True))
        ]
    )


def _seed_dd_negatives(
    backend: LocalStorageBackend,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    early = [date(2016, 12, d) for d in (1, 2, 5, 6, 7, 8)]
    pre = [date(2019, 4, d) for d in (1, 2, 3, 4, 5)] + [
        date(2019, 5, d) for d in (24, 28, 29, 30, 31)
    ]
    post = [date(2019, 6, d) for d in (3, 4, 5, 6, 7)]
    ctva_factor = (76.10 + 27.0) / 76.10
    yahoo_early = tuple(
        (_day(d.year, d.month, d.day), px)
        for d, px in zip(early, [50.0, 42.0, 51.0, 43.0, 52.0, 44.0], strict=True)
    )
    yahoo_pre_apr = tuple((_day(d.year, d.month, d.day), 75.0) for d in pre[:5])
    yahoo_pre_may = tuple((_day(d.year, d.month, d.day), 75.0) for d in pre[5:])
    yahoo_post = tuple((_day(d.year, d.month, d.day), 76.10) for d in post)
    _write_yahoo_shard(
        backend,
        "us_equity:DD",
        {
            "201612": yahoo_early,
            "201904": yahoo_pre_apr,
            "201905": yahoo_pre_may,
            "201906": yahoo_post,
        },
    )
    _write_yahoo_shard(
        backend,
        "us_equity:DDPOST",
        {"201904": yahoo_pre_apr, "201905": yahoo_pre_may, "201906": yahoo_post},
    )
    eod_early = [
        _eod_row(d, 30.0, 30.0 * 3.0 / ctva_factor, adj_volume=round(1_000_000.0 / 3.0))
        for d in early
    ]
    eod_post_break = [
        _eod_row(d, 30.52, 30.52 * 3.0 / ctva_factor, adj_volume=round(1_000_000.0 / 3.0))
        for d in pre
    ] + [
        _eod_row(
            d,
            76.10,
            76.10,
            factors=(0.333333 if i == 0 else 1.0, 27.0 if i == 0 else 0.0),
        )
        for i, d in enumerate(post)
    ]
    return eod_early + eod_post_break, eod_post_break


def test_group2_ip_and_rtx_pass_corporate_action_rebasis_while_fmc_and_dd_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(provider, "_get_cold_store_backend", lambda: backend)
    monkeypatch.setattr(backend_hook, "_factory", lambda _pk: None)

    live_now = datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)
    multi = _MultiLedger(
        {
            "us_equity_IP_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_RTX_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_FMC_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_DD_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_DDPOST_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
        }
    )
    monkeypatch.setattr(coverage_ledger_hook, "_factory", lambda: multi)

    dd_full, dd_post = _seed_dd_negatives(backend)
    tiingo = _tiingo_source_from_eod_rows(
        {
            "IP": _seed_ip_group2(backend),
            "RTX": _seed_rtx_group2(backend),
            "FMC": _seed_fmc_negative(backend),
            "DD": dd_full,
            "DDPOST": dd_post,
        }
    )

    for sym in ("IP", "RTX"):
        with pytest.raises(restore.DelistedRestoreError, match="differ"):
            restore.plan_live_repin(f"us_equity:{sym}", ledger=multi, tiingo=tiingo, now=live_now)

    reports = restore.repin_yfinance_to_tiingo_cohort(
        ("us_equity:IP", "us_equity:RTX", "us_equity:FMC", "us_equity:DD", "us_equity:DDPOST"),
        ledger=multi,
        tiingo=tiingo,
        config=restore.CohortRunConfig(
            run_id="g2_test",
            now=live_now,
            execute=True,
            allow_corporate_action_rebasis=True,
            audit_source=tiingo,
        ),
    )
    assert [r.status for r in reports] == [
        restore.CohortStatus.REPINNED,
        restore.CohortStatus.REPINNED,
        restore.CohortStatus.REFUSED,
        restore.CohortStatus.REFUSED,
        restore.CohortStatus.REFUSED,
    ]
    assert "without ex-date raw-price drop" in reports[2].detail
    assert "return-outlier days > 2%" in reports[3].detail
    assert "adjClose continuity" in reports[4].detail
    assert multi.series("us_equity_IP_1d") == SeriesPin("tiingo_iex", 1, SeriesConvention.VERIFIED)
    assert multi.series("us_equity_RTX_1d") == SeriesPin("tiingo_iex", 1, SeriesConvention.VERIFIED)
    assert multi.series("us_equity_FMC_1d") == SeriesPin(
        "yfinance_equity", 0, SeriesConvention.VERIFIED
    )
    assert multi.series("us_equity_DD_1d") == SeriesPin(
        "yfinance_equity", 0, SeriesConvention.VERIFIED
    )
    ip_stored = restore._stored_closes(backend, restore._series("us_equity:IP"))
    assert ip_stored[date(2026, 12, 4)] == pytest.approx(32.73 / 1.118, rel=1e-4)
    assert ip_stored[date(2026, 12, 7)] == pytest.approx(32.05, rel=1e-4)


def test_corporate_action_rebasis_boundary_negative_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(provider, "_get_cold_store_backend", lambda: backend)
    monkeypatch.setattr(backend_hook, "_factory", lambda _pk: None)
    live_now = datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)
    multi = _MultiLedger(
        {
            "us_equity_DRIFT_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_UNEXP_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_TAIL_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_SHORT_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_PLAIN_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
        }
    )
    monkeypatch.setattr(coverage_ledger_hook, "_factory", lambda: multi)

    # 45 weekday drift at 0.09%/day: passes tail parity and <=0.1% median return diff,
    # yet builds a >2% median level shift with zero >2% corporate-action jump days.
    drift_days = [
        d for offset in range(65) if (d := date(2026, 10, 1) + timedelta(days=offset)).weekday() < 5
    ][:45]
    _write_yahoo_shard(
        backend,
        "us_equity:DRIFT",
        {
            month: tuple(
                (
                    _day(d.year, d.month, d.day),
                    100.0 * (0.9991 ** (len(drift_days) - 1 - idx)),
                )
                for idx, d in enumerate(drift_days)
                if d.strftime("%Y%m") == month
            )
            for month in sorted({d.strftime("%Y%m") for d in drift_days})
        },
    )
    days = [date(2026, 11, 30)] + [date(2026, 12, d) for d in (1, 2, 3, 4, 7, 8, 9, 10, 11, 14)]
    for sym, post_fn in (
        ("UNEXP", lambda i: 100.0),
        ("TAIL", lambda i: 110.0 if i == 10 else 100.0),
        ("PLAIN", lambda i: 100.0),
    ):
        _write_yahoo_shard(
            backend,
            f"us_equity:{sym}",
            {
                "202611": ((_day(2026, 11, 30), 120.0),),
                "202612": tuple(
                    (_day(d.year, d.month, d.day), 120.0 if i < 6 else post_fn(i))
                    for i, d in enumerate(days)
                    if i >= 1
                ),
            },
        )
    _write_yahoo_shard(
        backend,
        "us_equity:SHORT",
        {
            "202612": tuple(
                (_day(d.year, d.month, d.day), 120.0 if i < 2 else 100.0)
                for i, d in enumerate(days[1:5])
            )
        },
    )

    base_eod = [_eod_row(d, 100.0, 100.0) for d in days]
    tiingo = _tiingo_source_from_eod_rows(
        {
            "DRIFT": [_eod_row(d, 100.0, 100.0) for d in drift_days],
            "UNEXP": base_eod,
            "TAIL": base_eod,
            "SHORT": base_eod[1:5],
        }
    )
    rebasis_opts = restore.LiveRepinOptions(
        allow_corporate_action_rebasis=True,
        audit_source=tiingo,
    )
    for sym, pattern in (
        ("DRIFT", "without a >2% corporate-action"),
        ("UNEXP", "without Tiingo corporate action"),
        ("TAIL", "tail-close parity"),
        ("SHORT", "lacks >= 5 shared days"),
    ):
        with pytest.raises(restore.DelistedRestoreError, match=pattern):
            restore.plan_live_repin(
                f"us_equity:{sym}", ledger=multi, tiingo=tiingo, now=live_now, options=rebasis_opts
            )

    plain = _RoutedTiingoSource({"PLAIN": {_day(d.year, d.month, d.day): 100.0 for d in days}})
    with pytest.raises(restore.DelistedRestoreError, match="requires Tiingo adjClose audit"):
        restore.plan_live_repin(
            "us_equity:PLAIN",
            ledger=multi,
            tiingo=plain,
            now=live_now,
            options=restore.LiveRepinOptions(allow_corporate_action_rebasis=True),
        )


def test_empty_stored_in_range_after_listing_date_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(provider, "_get_cold_store_backend", lambda: backend)
    monkeypatch.setattr(backend_hook, "_factory", lambda _pk: None)

    live_now = datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)
    multi = _MultiLedger(
        {
            "us_equity_PREONLY_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_TODAYONLY_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
        }
    )
    monkeypatch.setattr(coverage_ledger_hook, "_factory", lambda: multi)

    _write_yahoo_shard(
        backend,
        "us_equity:PREONLY",
        {"201805": ((_day(2018, 5, 31), 500.0),), "201806": ((_day(2018, 6, 1), 505.0),)},
    )
    _write_yahoo_shard(
        backend,
        "us_equity:TODAYONLY",
        {"202612": ((_day(2026, 12, 18), 99.0),)},
    )
    tiingo = _RoutedTiingoSource(
        {
            "PREONLY": {_day(2018, 6, 4): 54.5, _day(2026, 12, 1): 62.0},
            "TODAYONLY": {_day(2026, 12, 1): 25.0, _day(2026, 12, 17): 25.5},
        }
    )

    with pytest.raises(restore.DelistedRestoreError, match="no stored bars in verification range"):
        restore.plan_live_repin(
            "us_equity:PREONLY",
            ledger=multi,
            tiingo=tiingo,
            now=live_now,
            options=restore.LiveRepinOptions(listing_date=date(2018, 6, 4)),
        )
    with pytest.raises(restore.DelistedRestoreError, match="no stored bars in verification range"):
        restore.plan_live_repin(
            "us_equity:TODAYONLY",
            ledger=multi,
            tiingo=tiingo,
            now=live_now,
        )


def test_null_and_non_numeric_tiingo_audit_fields_refuse_per_symbol_without_crashing_cohort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(provider, "_get_cold_store_backend", lambda: backend)
    monkeypatch.setattr(backend_hook, "_factory", lambda _pk: None)

    live_now = datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)
    multi = _MultiLedger(
        {
            "us_equity_NULLADJ_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_NULLDIV_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_BADSPLIT_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_OK_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
        }
    )
    monkeypatch.setattr(coverage_ledger_hook, "_factory", lambda: multi)

    days = [date(2026, 11, 30)] + [date(2026, 12, d) for d in (1, 2, 3, 4, 7, 8, 9, 10, 11, 14)]
    pre_rows = [_eod_row(d, 111.8, 100.0, adj_volume=1_118_000.0) for d in days[:6]]
    post_rows = [
        _eod_row(d, 100.0, 100.0, factors=(1.118 if i == 0 else 1.0, 0.0))
        for i, d in enumerate(days[6:])
    ]

    for sym in ("NULLADJ", "NULLDIV", "BADSPLIT"):
        _write_yahoo_shard(
            backend,
            f"us_equity:{sym}",
            {
                "202611": ((_day(2026, 11, 30), 111.8),),
                "202612": tuple(
                    (_day(d.year, d.month, d.day), 111.8 if i < 6 else 100.0)
                    for i, d in enumerate(days)
                    if i >= 1
                ),
            },
        )
        rows = [dict(r) for r in pre_rows] + [dict(r) for r in post_rows]
        if sym == "NULLADJ":
            rows[6]["adjClose"] = None
        elif sym == "NULLDIV":
            rows[6]["divCash"] = None
        else:
            rows[6]["splitFactor"] = True
        locals_rows = rows
        if sym == "NULLADJ":
            null_adj_rows = locals_rows
        elif sym == "NULLDIV":
            null_div_rows = locals_rows
        else:
            bad_split_rows = locals_rows

    _write_yahoo_shard(
        backend,
        "us_equity:OK",
        {
            "202611": ((_day(2026, 11, 30), 100.0),),
            "202612": tuple((_day(d.year, d.month, d.day), 100.0) for d in days[1:]),
        },
    )
    tiingo = _tiingo_source_from_eod_rows(
        {
            "NULLADJ": null_adj_rows,
            "NULLDIV": null_div_rows,
            "BADSPLIT": bad_split_rows,
            "OK": [_eod_row(d, 100.0, 100.0) for d in days],
        }
    )

    with pytest.raises(ValueError, match="non-numeric corporate-action audit field 'adjClose'"):
        tiingo.fetch_corporate_action_audit("tiingo_iex:NULLADJ", restore._HISTORY_START, live_now)

    reports = restore.repin_yfinance_to_tiingo_cohort(
        ("us_equity:NULLADJ", "us_equity:NULLDIV", "us_equity:BADSPLIT", "us_equity:OK"),
        ledger=multi,
        tiingo=tiingo,
        config=restore.CohortRunConfig(
            run_id="null_audit_test",
            now=live_now,
            execute=True,
            allow_corporate_action_rebasis=True,
            audit_source=tiingo,
        ),
    )
    assert [r.status for r in reports] == [
        restore.CohortStatus.REFUSED,
        restore.CohortStatus.REFUSED,
        restore.CohortStatus.REFUSED,
        restore.CohortStatus.REPINNED,
    ]
    assert "adjClose" in reports[0].detail
    assert "divCash" in reports[1].detail
    assert "splitFactor" in reports[2].detail
    assert multi.pins["us_equity_OK_1d"].vendor == "tiingo_iex"
    assert multi.pins["us_equity_NULLADJ_1d"].vendor == "yfinance_equity"


def test_non_material_split_factor_and_unexplained_residual_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(provider, "_get_cold_store_backend", lambda: backend)
    monkeypatch.setattr(backend_hook, "_factory", lambda _pk: None)

    live_now = datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)
    multi = _MultiLedger(
        {
            "us_equity_TRIVSPLIT_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_INCONSIST_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_RESIDUAL_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
        }
    )
    monkeypatch.setattr(coverage_ledger_hook, "_factory", lambda: multi)

    pre = [date(2026, 11, d) for d in (23, 24, 25, 27, 30)] + [
        date(2026, 12, d) for d in (1, 2, 3, 4)
    ]
    post = [date(2026, 12, d) for d in (7, 8, 9, 10, 11, 14)]

    # 1) Trivial splitFactor=1.0001 trying to excuse a 20% return jump.
    _write_yahoo_shard(
        backend,
        "us_equity:TRIVSPLIT",
        {
            "202611": tuple((_day(d.year, d.month, d.day), 120.0) for d in pre[:5]),
            "202612": tuple((_day(d.year, d.month, d.day), 120.0) for d in pre[5:])
            + tuple((_day(d.year, d.month, d.day), 100.0) for d in post),
        },
    )
    triv_eod = [_eod_row(d, 100.0, 100.0, adj_volume=1_000_000.0) for d in pre] + [
        _eod_row(d, 100.0, 100.0, factors=(1.0001 if i == 0 else 1.0, 0.0))
        for i, d in enumerate(post)
    ]

    # 2) Nominal splitFactor=1.03 (>2%), adjClose matches r_tiingo (+20%), implied CA is +3%.
    _write_yahoo_shard(
        backend,
        "us_equity:INCONSIST",
        {
            "202611": tuple((_day(d.year, d.month, d.day), 100.0) for d in pre[:5]),
            "202612": tuple((_day(d.year, d.month, d.day), 100.0) for d in pre[5:])
            + tuple((_day(d.year, d.month, d.day), 100.0) for d in post),
        },
    )
    inconsist_eod = [_eod_row(d, 100.0, 83.333333, adj_volume=1_200_000.0) for d in pre] + [
        _eod_row(d, 100.0, 100.0, factors=(1.03 if i == 0 else 1.0, 0.0))
        for i, d in enumerate(post)
    ]

    # 3) Implied CA and adjClose match +25% on splitFactor=1.03, leaving +21.36% stored gap.
    _write_yahoo_shard(
        backend,
        "us_equity:RESIDUAL",
        {
            "202611": tuple((_day(d.year, d.month, d.day), 121.3592) for d in pre[:5]),
            "202612": tuple((_day(d.year, d.month, d.day), 121.3592) for d in pre[5:])
            + tuple((_day(d.year, d.month, d.day), 121.3592) for d in post),
        },
    )
    residual_eod = [_eod_row(d, 100.0, 97.087379, adj_volume=1_030_000.0) for d in pre] + [
        _eod_row(
            d,
            121.3592,
            121.3592,
            adj_volume=1_000_000.0,
            factors=(1.03 if i == 0 else 1.0, 0.0),
        )
        for i, d in enumerate(post)
    ]

    tiingo = _tiingo_source_from_eod_rows(
        {"TRIVSPLIT": triv_eod, "INCONSIST": inconsist_eod, "RESIDUAL": residual_eod}
    )
    opts = restore.LiveRepinOptions(allow_corporate_action_rebasis=True, audit_source=tiingo)
    for sym, pattern in (
        ("TRIVSPLIT", "without Tiingo corporate action"),
        ("INCONSIST", "corporate-action total-return consistency"),
        ("RESIDUAL", "unexplained residual after splitFactor=1.03"),
    ):
        with pytest.raises(restore.DelistedRestoreError, match=pattern):
            restore.plan_live_repin(
                f"us_equity:{sym}", ledger=multi, tiingo=tiingo, now=live_now, options=opts
            )


def test_wave2_fmc_and_dd_repin_cleanly_under_verified_post_spinoff_min_repin_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(provider, "_get_cold_store_backend", lambda: backend)
    monkeypatch.setattr(backend_hook, "_factory", lambda _pk: None)

    live_now = datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)
    multi = _MultiLedger(
        {
            "us_equity_FMC_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_DD_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
        }
    )
    monkeypatch.setattr(coverage_ledger_hook, "_factory", lambda: multi)

    dd_full, _dd_post = _seed_dd_negatives(backend)
    tiingo = _tiingo_source_from_eod_rows({"FMC": _seed_fmc_negative(backend), "DD": dd_full})

    fmc_opts = restore.LiveRepinOptions(min_repin_date=date(2019, 3, 4))
    dd_opts = restore.LiveRepinOptions(min_repin_date=date(2019, 6, 3))
    fmc_plan = restore.plan_live_repin(
        "us_equity:FMC", ledger=multi, tiingo=tiingo, now=live_now, options=fmc_opts
    )
    dd_plan = restore.plan_live_repin(
        "us_equity:DD", ledger=multi, tiingo=tiingo, now=live_now, options=dd_opts
    )
    assert fmc_plan.min_repin_date == date(2019, 3, 4)
    assert fmc_plan.pre_min_repin_days_dropped == 24
    assert all(bar.timestamp.date() >= date(2019, 3, 4) for bar in fmc_plan.bars)
    assert "min_repin_date=2019-03-04" in fmc_plan.summary()
    assert "pre_min_repin_days_dropped=24" in fmc_plan.summary()

    assert dd_plan.min_repin_date == date(2019, 6, 3)
    assert dd_plan.pre_min_repin_days_dropped == 16
    assert all(bar.timestamp.date() >= date(2019, 6, 3) for bar in dd_plan.bars)

    reports = restore.repin_yfinance_to_tiingo_cohort(
        ("us_equity:FMC", "us_equity:DD"),
        ledger=multi,
        tiingo=tiingo,
        config=restore.CohortRunConfig(
            run_id="wave2_fmc_dd",
            now=live_now,
            execute=True,
            min_repin_dates={
                "us_equity:FMC": date(2019, 3, 4),
                "us_equity:DD": date(2019, 6, 3),
            },
        ),
    )
    assert [r.status for r in reports] == [
        restore.CohortStatus.REPINNED,
        restore.CohortStatus.REPINNED,
    ]
    assert reports[0].pre_min_repin_days_dropped == 24
    assert reports[1].pre_min_repin_days_dropped == 16

    fmc_stored = restore._stored_closes(backend, restore._series("us_equity:FMC"))
    dd_stored = restore._stored_closes(backend, restore._series("us_equity:DD"))
    assert min(fmc_stored) == date(2019, 3, 4)
    assert fmc_stored[date(2019, 3, 4)] == pytest.approx(78.96, rel=1e-6)
    assert min(dd_stored) == date(2019, 6, 3)
    assert dd_stored[date(2019, 6, 3)] == pytest.approx(76.10, rel=1e-6)

    fmc_cov = multi.current_coverage("us_equity_FMC_1d")
    dd_cov = multi.current_coverage("us_equity_DD_1d")
    assert len(fmc_cov) == 1 and fmc_cov[0].start == _day(2019, 3, 4)
    assert len(dd_cov) == 1 and dd_cov[0].start == _day(2019, 6, 3)

    for inst in ("us_equity:FMC", "us_equity:DD"):
        restore.rollback_restore(inst, "wave2_fmc_dd", ledger=multi)
    assert multi.series("us_equity_FMC_1d") == SeriesPin(
        "yfinance_equity", 0, SeriesConvention.VERIFIED
    )
    assert min(restore._stored_closes(backend, restore._series("us_equity:FMC"))) == date(
        2019, 1, 2
    )
    assert min(restore._stored_closes(backend, restore._series("us_equity:DD"))) == date(
        2016, 12, 1
    )


def test_wave2_min_repin_date_negative_controls_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(provider, "_get_cold_store_backend", lambda: backend)
    monkeypatch.setattr(backend_hook, "_factory", lambda _pk: None)

    live_now = datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)
    multi = _MultiLedger(
        {
            "us_equity_DDDILUTE_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_TINY_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
            "us_equity_MISS_1d": SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED),
        }
    )
    monkeypatch.setattr(coverage_ledger_hook, "_factory", lambda: multi)

    # Corrupt April/May 2019 regime diluted by many clean post-spinoff days so median_diff == 0.
    pre = [date(2019, 4, d) for d in (1, 2, 3, 4, 5)] + [
        date(2019, 5, d) for d in (24, 28, 29, 30, 31)
    ]
    post = [date(2019, 6, d) for d in range(3, 28) if date(2019, 6, d).weekday() < 5]
    ctva_factor = (76.10 + 27.0) / 76.10
    _write_yahoo_shard(
        backend,
        "us_equity:DDDILUTE",
        {
            "201904": tuple((_day(d.year, d.month, d.day), 75.0) for d in pre[:5]),
            "201905": tuple((_day(d.year, d.month, d.day), 75.0) for d in pre[5:]),
            "201906": tuple((_day(d.year, d.month, d.day), 76.10) for d in post),
        },
    )
    dd_dilute_eod = [
        _eod_row(d, 30.52, 30.52 * 3.0 / ctva_factor, adj_volume=round(1_000_000.0 / 3.0))
        for d in pre
    ] + [
        _eod_row(
            d,
            76.10,
            76.10,
            factors=(0.333333 if i == 0 else 1.0, 27.0 if i == 0 else 0.0),
        )
        for i, d in enumerate(post)
    ]

    tiny_days = [date(2026, 12, d) for d in (1, 2, 3, 4, 7, 8, 9, 10)]
    _write_yahoo_shard(
        backend,
        "us_equity:TINY",
        {"202612": tuple((_day(d.year, d.month, d.day), 50.0) for d in tiny_days)},
    )
    _write_yahoo_shard(
        backend,
        "us_equity:MISS",
        {
            "202611": ((_day(2026, 11, 30), 50.0),),
            "202612": tuple((_day(d.year, d.month, d.day), 50.0) for d in tiny_days),
        },
    )

    tiingo = _tiingo_source_from_eod_rows(
        {
            "DDDILUTE": dd_dilute_eod,
            "TINY": [_eod_row(d, 50.0, 50.0) for d in tiny_days],
            "MISS": [_eod_row(d, 50.0, 50.0) for d in tiny_days],
        }
    )

    # Too-early min_repin_date fails closed both with and without allow_corporate_action_rebasis.
    with pytest.raises(restore.DelistedRestoreError, match="differ from the stored ones"):
        restore.plan_live_repin(
            "us_equity:DDDILUTE",
            ledger=multi,
            tiingo=tiingo,
            now=live_now,
            options=restore.LiveRepinOptions(min_repin_date=date(2019, 4, 1)),
        )
    with pytest.raises(restore.DelistedRestoreError, match="fails Tiingo adjClose continuity"):
        restore.plan_live_repin(
            "us_equity:DDDILUTE",
            ledger=multi,
            tiingo=tiingo,
            now=live_now,
            options=restore.LiveRepinOptions(
                min_repin_date=date(2019, 4, 1),
                allow_corporate_action_rebasis=True,
                audit_source=tiingo,
            ),
        )

    # Valid cutoff works cleanly on DDDILUTE.
    clean_plan = restore.plan_live_repin(
        "us_equity:DDDILUTE",
        ledger=multi,
        tiingo=tiingo,
        now=live_now,
        options=restore.LiveRepinOptions(min_repin_date=date(2019, 6, 3)),
    )
    assert clean_plan.pre_min_repin_days_dropped == 10

    # Window shrunk below 5 shared days refuses.
    with pytest.raises(restore.DelistedRestoreError, match="lacks >= 5 shared days"):
        restore.plan_live_repin(
            "us_equity:TINY",
            ledger=multi,
            tiingo=tiingo,
            now=live_now,
            options=restore.LiveRepinOptions(min_repin_date=date(2026, 12, 8)),
        )

    # Future min_repin_date past immutable cutoff refuses.
    with pytest.raises(restore.DelistedRestoreError, match="exceeds immutable cutoff"):
        restore.plan_live_repin(
            "us_equity:TINY",
            ledger=multi,
            tiingo=tiingo,
            now=live_now,
            options=restore.LiveRepinOptions(min_repin_date=date(2026, 12, 20)),
        )

    # Missing post-cutoff month refuses.
    with pytest.raises(restore.DelistedRestoreError, match="lacks stored months"):
        restore.plan_live_repin(
            "us_equity:MISS",
            ledger=multi,
            tiingo=tiingo,
            now=live_now,
            options=restore.LiveRepinOptions(min_repin_date=date(2026, 11, 1)),
        )


def _seed_jem_tiingo_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[LocalStorageBackend, _Ledger, dict[datetime, float], dict[datetime, float]]:
    """Seed epoch-0 Tiingo-pinned ``us_equity:JEM`` across Nov+Dec 2026 pre-split and return
    (backend, ledger, stored_closes, post_split_truncated_closes)."""
    jem_id = "us_equity:JEM"
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    nov_days = [
        _day(2026, 11, 16),
        _day(2026, 11, 17),
        _day(2026, 11, 20),
        _day(2026, 11, 30),
    ]
    dec_pre_cutoff = [
        _day(2026, 12, 1),
        _day(2026, 12, 10),
        _day(2026, 12, 16),
    ]
    dec_overlap = [
        _day(2026, 12, 17),
        _day(2026, 12, 18),
        _day(2026, 12, 21),
        _day(2026, 12, 22),
        _day(2026, 12, 23),
        _day(2026, 12, 24),
        _day(2026, 12, 28),
    ]
    stored_closes = {
        **{d: 2.50 for d in nov_days},
        **{d: 0.40 for d in dec_pre_cutoff},
        _day(2026, 12, 17): 0.30,
        _day(2026, 12, 18): 0.29,
        _day(2026, 12, 21): 0.28,
        _day(2026, 12, 22): 0.27,
        _day(2026, 12, 23): 0.26,
        _day(2026, 12, 24): 0.25,
        _day(2026, 12, 28): 0.2476,
    }
    post_split = {
        **{d: round(stored_closes[d] * 20.0, 2) for d in dec_overlap},
        _day(2026, 12, 29): 5.88,
    }

    ledger = _Ledger()
    ledger.pin_row = SeriesPin("tiingo_iex", 0, SeriesConvention.VERIFIED)
    ledger.rows = {
        0: (
            CoverageInterval(
                _day(2026, 11, 16),
                _day(2026, 12, 29),
                CoverageKind.PRESENT,
                "tiingo_iex",
                now,
                None,
            ),
        )
    }
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(provider, "_get_cold_store_backend", lambda: backend)
    monkeypatch.setattr(backend_hook, "_factory", lambda _pk: None)
    monkeypatch.setattr(coverage_ledger_hook, "_factory", lambda: ledger)

    by_month: dict[str, list[dict[str, object]]] = {"202611": [], "202612": []}
    for ts, close in stored_closes.items():
        bar = Bar(
            instrument_id=jem_id,
            timestamp=ts,
            open=close,
            high=close,
            low=close,
            close=close,
            volume=1_000_000.0,
        )
        by_month[ts.strftime("%Y%m")].append(
            provider._bar_shard_row(bar, jem_id, restore.pd.Timestamp(ts), "tiingo_iex")
        )
    for month, rows in by_month.items():
        backend.write_bytes(
            f"bar/consolidated/us_equity_JEM_1d_{month}_M.feather",
            provider._dedup_shard_frame_to_feather_bytes(restore.pd.DataFrame(rows), jem_id, 0),
        )
    provider._invalidate_cold_store_list_cache()
    return backend, ledger, stored_closes, post_split


def test_truncated_tiingo_rebase_rebuilds_epoch_and_supports_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit operator truncated-rebase bumps epoch 0 -> 1 from the vendor start date after
    snapshot, writes post-split bars, deletes stale epoch-0 shards, and rolls back byte-for-byte."""
    backend, ledger, stored_closes, post_split = _seed_jem_tiingo_series(tmp_path, monkeypatch)
    jem_id = "us_equity:JEM"
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    before_shards = _shards(backend)
    before_pin = ledger.pin_row
    before_coverage = ledger.current_coverage("")

    # Normal basis-refetch month check STILL refuses and preserves epoch-0 shards untouched.
    post_bars = _Source(post_split).fetch_window(
        instrument_id=jem_id,
        start=_day(2026, 12, 17),
        end=now,
        frequency="1d",
    )
    with pytest.raises(provider.RebasedHistoryIncompleteError) as exc_info:
        provider._require_every_stored_month(jem_id, "1d", tmp_path / "hot", post_bars)
    assert exc_info.value.instrument_id == jem_id
    assert exc_info.value.suppressed_by_cooldown is False
    assert _shards(backend) == before_shards
    assert ledger.pin_row == before_pin

    # Explicit operator plan + execute succeeds cleanly.
    plan = restore.plan_truncated_tiingo_rebase(
        jem_id,
        truncated_from=date(2026, 12, 17),
        ledger=ledger,
        tiingo=_Source(post_split),
        now=now,
    )
    assert plan.pin == before_pin
    assert plan.min_repin_date == date(2026, 12, 17)
    assert plan.pre_min_repin_days_dropped == sum(
        1 for ts in stored_closes if ts.date() < date(2026, 12, 17)
    )
    assert [bar.timestamp for bar in plan.bars] == sorted(post_split)
    assert _shards(backend) == before_shards

    restore.execute_restore(plan, ledger=ledger, run_id="jem-cusip-1", now=now)

    assert ledger.pin_row == SeriesPin("tiingo_iex", 1, SeriesConvention.VERIFIED)
    after_shards = _shards(backend)
    assert sorted(after_shards) == ["bar/consolidated/us_equity_JEM_1d_e1_202612_M.feather"]
    rebuilt = restore.pd.read_feather(restore.io.BytesIO(next(iter(after_shards.values()))))
    assert list(rebuilt["close"].astype(float)) == pytest.approx(
        [post_split[d] for d in sorted(post_split)]
    )
    assert read_series_epoch(next(iter(after_shards.values()))) == 1
    assert ledger.current_coverage("")[0].start == _day(2026, 12, 17)
    assert ledger.current_coverage("")[0].end == _day(2026, 12, 30)

    # Snapshot rollback restores exact epoch-0 shards, pin, and coverage.
    restore.rollback_restore(jem_id, "jem-cusip-1", ledger=ledger)
    assert _shards(backend) == before_shards
    assert ledger.pin_row == before_pin
    assert ledger.current_coverage("") == before_coverage


def test_truncated_tiingo_rebase_refuses_unsafe_inputs_and_outages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guard checks reject non-Tiingo pins, missing basis break, partial outages, earlier
    vendor history, inconsistent split ratios, invalid OHLC bars, and future cutoffs."""
    _backend, ledger, stored_closes, post_split = _seed_jem_tiingo_series(tmp_path, monkeypatch)
    jem_id = "us_equity:JEM"
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

    # Refuses non-Tiingo pin (never auto-switches vendors).
    ledger.pin_row = SeriesPin("yfinance_equity", 0, SeriesConvention.VERIFIED)
    with pytest.raises(restore.DelistedRestoreError, match="must be pinned to tiingo_iex"):
        restore.plan_truncated_tiingo_rebase(
            jem_id,
            truncated_from=date(2026, 12, 17),
            ledger=ledger,
            tiingo=_Source(post_split),
            now=now,
        )
    ledger.pin_row = SeriesPin("tiingo_iex", 0, SeriesConvention.VERIFIED)

    # Refuses when no basis break occurred (identical closes on overlap).
    same_basis = {
        **{ts: c for ts, c in stored_closes.items() if ts.date() >= date(2026, 12, 17)},
        _day(2026, 12, 29): 0.25,
    }
    with pytest.raises(restore.DelistedRestoreError, match="no adjustment basis change"):
        restore.plan_truncated_tiingo_rebase(
            jem_id,
            truncated_from=date(2026, 12, 17),
            ledger=ledger,
            tiingo=_Source(same_basis),
            now=now,
        )

    # Refuses partial vendor outage omitting stored days on or after truncated_from.
    partial_outage = {
        _day(2026, 12, 28): post_split[_day(2026, 12, 28)],
        _day(2026, 12, 29): post_split[_day(2026, 12, 29)],
    }
    with pytest.raises(restore.DelistedRestoreError, match="omits 6 stored day"):
        restore.plan_truncated_tiingo_rebase(
            jem_id,
            truncated_from=date(2026, 12, 17),
            ledger=ledger,
            tiingo=_Source(partial_outage),
            now=now,
        )

    # Refuses when Tiingo actually serves bars earlier than truncated_from.
    stitched = {**{ts: c * 20.0 for ts, c in stored_closes.items()}, _day(2026, 12, 29): 5.88}
    with pytest.raises(restore.DelistedRestoreError, match="before truncated_from"):
        restore.plan_truncated_tiingo_rebase(
            jem_id,
            truncated_from=date(2026, 12, 17),
            ledger=ledger,
            tiingo=_Source(stitched),
            now=now,
        )

    # Refuses inconsistent overlap split ratios (unrelated/corrupt price series).
    wild_ratios = dict(post_split)
    wild_ratios[_day(2026, 12, 28)] = 99.0
    with pytest.raises(restore.DelistedRestoreError, match="vary too widely"):
        restore.plan_truncated_tiingo_rebase(
            jem_id,
            truncated_from=date(2026, 12, 17),
            ledger=ledger,
            tiingo=_Source(wild_ratios),
            now=now,
        )

    # Refuses future truncated_from past immutable cutoff.
    with pytest.raises(restore.DelistedRestoreError, match="exceeds immutable cutoff"):
        restore.plan_truncated_tiingo_rebase(
            jem_id,
            truncated_from=date(2026, 12, 31),
            ledger=ledger,
            tiingo=_Source(post_split),
            now=now,
        )

    # Refuses invalid OHLC bars returned by vendor.
    class _BrokenOhlcSource(BarFetchSource):
        def fetch_window(self, instrument_id, start, end, frequency, **kwargs) -> list[Bar]:
            bars = _Source(post_split).fetch_window(instrument_id, start, end, frequency)
            bad = bars[0]
            bars[0] = Bar(
                instrument_id=bad.instrument_id,
                timestamp=bad.timestamp,
                open=bad.open,
                high=bad.close * 0.5,
                low=bad.low,
                close=bad.close,
                volume=bad.volume,
            )
            return bars

    with pytest.raises(restore.DelistedRestoreError, match="high below max"):
        restore.plan_truncated_tiingo_rebase(
            jem_id,
            truncated_from=date(2026, 12, 17),
            ledger=ledger,
            tiingo=_BrokenOhlcSource(),
            now=now,
        )

    # Refuses single-day overlap (never skips split-ratio constancy check).
    single_day_tail = {
        _day(2026, 12, 28): 999.0,
        _day(2026, 12, 29): 1.0,
    }
    with pytest.raises(restore.DelistedRestoreError, match="lacks >= 2 stored days"):
        restore.plan_truncated_tiingo_rebase(
            jem_id,
            truncated_from=date(2026, 12, 28),
            ledger=ledger,
            tiingo=_Source(single_day_tail),
            now=now,
        )

    # Refuses single-day price glitch on newest stored day where median ratio stays 1.0.
    glitch_only = {
        **{ts: c for ts, c in stored_closes.items() if ts.date() >= date(2026, 12, 17)},
        _day(2026, 12, 28): stored_closes[_day(2026, 12, 28)] * 1.035,
        _day(2026, 12, 29): 0.26,
    }
    with pytest.raises(restore.DelistedRestoreError, match="within basis tolerance of 1.0"):
        restore.plan_truncated_tiingo_rebase(
            jem_id,
            truncated_from=date(2026, 12, 17),
            ledger=ledger,
            tiingo=_Source(glitch_only),
            now=now,
        )

    # Refuses when no stored days are actually truncated (pre_truncated_days == 0).
    with pytest.raises(restore.DelistedRestoreError, match="no stored bars before"):
        restore.plan_truncated_tiingo_rebase(
            jem_id,
            truncated_from=date(2026, 11, 16),
            ledger=ledger,
            tiingo=_Source(stitched),
            now=now,
        )

    # Refuses malformed US equity symbol to prevent slug collision.
    with pytest.raises(restore.DelistedRestoreError, match="invalid US equity symbol"):
        restore.plan_truncated_tiingo_rebase(
            "us_equity:BRK/B",
            truncated_from=date(2026, 12, 17),
            ledger=ledger,
            tiingo=_Source(post_split),
            now=now,
        )


def test_truncated_rebase_unverified_rollback_toctou_and_key_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """UNVERIFIED pin rolls back cleanly, TOCTOU moved pin aborts before snapshot/shard write,
    and invalid run_id / tampered manifest keys are refused."""
    backend, ledger, _stored_closes, post_split = _seed_jem_tiingo_series(tmp_path, monkeypatch)
    jem_id = "us_equity:JEM"
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    ledger.pin_row = SeriesPin("tiingo_iex", 0, SeriesConvention.UNVERIFIED)
    before_shards = _shards(backend)
    before_pin = ledger.pin_row

    plan = restore.plan_truncated_tiingo_rebase(
        jem_id,
        truncated_from=date(2026, 12, 17),
        ledger=ledger,
        tiingo=_Source(post_split),
        now=now,
    )

    # Invalid run_id tokens are rejected before touching storage.
    for bad_run_id in ("", "../escape", "a/b", "run with space"):
        with pytest.raises(restore.DelistedRestoreError, match="invalid restore run_id"):
            restore.execute_restore(plan, ledger=ledger, run_id=bad_run_id, now=now)
        with pytest.raises(restore.DelistedRestoreError, match="invalid restore run_id"):
            restore.rollback_restore(jem_id, bad_run_id, ledger=ledger)

    # TOCTOU: concurrent epoch bump between plan and execute aborts before snapshot or shard write.
    ledger.pin_row = SeriesPin("tiingo_iex", 1, SeriesConvention.VERIFIED)
    with pytest.raises(restore.DelistedRestoreError, match="moved on before execute"):
        restore.execute_restore(plan, ledger=ledger, run_id="toctou-1", now=now)
    assert _shards(backend) == before_shards
    assert backend.list_keys("bar/restore_snapshots/toctou-1/") == []
    ledger.pin_row = before_pin

    # UNVERIFIED pin -> execute commits VERIFIED epoch 1 -> rollback restores UNVERIFIED epoch 0.
    restore.execute_restore(plan, ledger=ledger, run_id="unver-1", now=now)
    assert ledger.pin_row == SeriesPin("tiingo_iex", 1, SeriesConvention.VERIFIED)
    restore.rollback_restore(jem_id, "unver-1", ledger=ledger)
    assert ledger.pin_row == before_pin
    assert _shards(backend) == before_shards

    # Tampered manifest referencing a foreign series key is refused on rollback.
    series = SeriesId(jem_id, "1d")
    manifest_key = restore._manifest_key("unver-1", series)
    tampered = restore.SnapshotManifest.model_validate_json(backend.read_bytes(manifest_key))
    bad_manifest = tampered.model_copy(
        update={
            "files": {**tampered.files, "bar/consolidated/us_equity_AAPL_1d_202612_M.feather": "0"}
        }
    )
    backend.write_bytes(manifest_key, bad_manifest.model_dump_json().encode())
    with pytest.raises(restore.DelistedRestoreError, match="unexpected key"):
        restore.rollback_restore(jem_id, "unver-1", ledger=ledger)


def test_basis_refetch_refused_cooldown_marks_suppressed_by_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Active REFUSED cooldown raises RebasedHistoryIncompleteError tagged with instrument_id
    and suppressed_by_cooldown=True so batch isolation never overwrites the real cause."""
    from rivus.core.market_data.rate_limit_cooldown import (
        HeadDepthRateLimitErrorClass,
        RateLimitCooldown,
        RefetchBranch,
    )

    jem_id = "us_equity:JEM"
    now = datetime(2026, 12, 30, 6, 50, 11, tzinfo=timezone.utc)
    cooldown = RateLimitCooldown(
        branch=RefetchBranch.BASIS_REFETCH,
        instrument_id=jem_id,
        frequency="1d",
        error_class=HeadDepthRateLimitErrorClass.REFUSED,
        recorded_at=now - timedelta(seconds=1),
        expires_at=now + timedelta(seconds=299),
    )
    monkeypatch.setattr(provider, "_read_rate_limit_cooldown", lambda *_a, **_k: cooldown)
    monkeypatch.setattr(provider, "_now_utc", lambda: now)

    with pytest.raises(provider.RebasedHistoryIncompleteError) as exc_info:
        provider._raise_if_basis_refetch_cooling_down(jem_id, "1d")

    assert exc_info.value.instrument_id == jem_id
    assert exc_info.value.suppressed_by_cooldown is True
    assert "suppressed by an active cooldown" in str(exc_info.value)
