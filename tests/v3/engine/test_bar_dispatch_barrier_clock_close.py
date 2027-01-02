"""Clock-close release and hold-window protection for ``BarDispatchBarrier``."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone, tzinfo
from types import SimpleNamespace
from typing import cast
from zoneinfo import ZoneInfo

import pytest

from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.market.bar_data_producer import BarDataProducer
from rivus.core.trading.realtime.bar_dispatch_barrier import BarDispatchBarrier
from rivus.core.trading.realtime.live_bar_producer import (
    bar_dispatch_clock_closed_through,
    bar_dispatch_timeout,
)

STEP_1M = datetime(2027, 1, 1, 23, 8, 0, tzinfo=timezone.utc)


def _bar(instrument_id: str, end_ts: datetime, frequency: Frequency) -> Bar:
    delta = timedelta(seconds=60) if frequency == Frequency.M_1 else timedelta(seconds=15)
    return Bar(
        instrument_id=instrument_id,
        timestamp=end_ts - delta,
        frequency=frequency,
        open=0.5,
        high=0.5,
        low=0.5,
        close=0.5,
        volume=1.0,
        is_sealed=True,
    )


def _trade(
    instrument_id: str, ts: datetime, *, sequence: int, price: float = 0.5, size: float = 1.0
) -> MarketEvent:
    return MarketEvent(
        event_id=f"{instrument_id}-{sequence}",
        event_type=EventType.TRADE,
        timestamp=ts,
        instrument_id=instrument_id,
        sequence=sequence,
        payload={"price": price, "size": size},
    )


@pytest.mark.parametrize(
    ("frequency", "bar_s", "hold_s", "universe_size", "trading_count"),
    [
        ("1m", 60, 30, 167, 3),
        ("15s", 15, 30, 10, 2),
    ],
)
def test_partial_step_releases_when_clock_closes_hold_window(
    frequency: str,
    bar_s: int,
    hold_s: int,
    universe_size: int,
    trading_count: int,
) -> None:
    freq_enum = Frequency(frequency)
    expected = {f"INST-{i:03d}" for i in range(universe_size)}
    producer = BarDataProducer(
        instrument_ids=sorted(expected),
        frequencies=[frequency],
        primary_frequency=frequency,
        sealing_delay_seconds_by_prefix={"INST-": hold_s},
    )
    timeout = bar_dispatch_timeout(frequency, producer)
    assert timeout == timedelta(seconds=bar_s + hold_s)

    barrier = BarDispatchBarrier(
        primary_instrument_ids_provider=lambda: set(expected),
        primary_frequency=frequency,
        timeout=timeout,
    )
    step_end = STEP_1M
    step_bars = [_bar(f"INST-{i:03d}", step_end, freq_enum) for i in range(trading_count)]

    released_at: int | None = None
    for s in range(hold_s, bar_s + hold_s + 5):
        now = step_end + timedelta(seconds=s)
        bars = step_bars if s == hold_s else []
        cutoff = bar_dispatch_clock_closed_through(now, producer)
        releases, late = barrier.feed(bars, now=now, clock_closed_through=cutoff)
        assert late == []
        if releases:
            assert len(releases) == 1
            release = releases[0]
            assert release.step_timestamp == step_end
            assert release.force_advanced is True
            assert [b.instrument_id for b in release.bars] == [b.instrument_id for b in step_bars]
            assert len(release.missing_instrument_ids) == universe_size - trading_count
            released_at = s
            break

    assert released_at == hold_s


@pytest.mark.parametrize(
    ("frequency", "freq_enum", "hold_s", "count"),
    [
        ("1m", Frequency.M_1, 30, 3),
        ("15s", Frequency.S_15, 30, 2),
    ],
)
def test_full_participation_releases_without_force_advance(
    frequency: str,
    freq_enum: Frequency,
    hold_s: int,
    count: int,
) -> None:
    expected = {f"INST-{i}" for i in range(count)}
    producer = BarDataProducer(
        instrument_ids=sorted(expected),
        frequencies=[frequency],
        primary_frequency=frequency,
        sealing_delay_seconds_by_prefix={"INST-": hold_s},
    )
    barrier = BarDispatchBarrier(
        primary_instrument_ids_provider=lambda: set(expected),
        primary_frequency=frequency,
        timeout=bar_dispatch_timeout(frequency, producer),
    )
    now = STEP_1M + timedelta(seconds=hold_s)
    bars = [_bar(f"INST-{i}", STEP_1M, freq_enum) for i in range(count)]

    releases, late = barrier.feed(bars, now=now)

    assert late == []
    assert len(releases) == 1
    assert releases[0].step_timestamp == STEP_1M
    assert releases[0].force_advanced is False
    assert releases[0].missing_instrument_ids == frozenset()
    assert [b.instrument_id for b in releases[0].bars] == sorted(expected)


def test_early_single_instrument_close_preserves_siblings_across_hold_boundary() -> None:
    expected = {"INST-A", "INST-B", "INST-C"}
    producer = BarDataProducer(
        instrument_ids=sorted(expected),
        frequencies=["1m"],
        primary_frequency="1m",
        sealing_delay_seconds_by_prefix={"INST-": 30},
    )
    barrier = BarDispatchBarrier(
        primary_instrument_ids_provider=lambda: set(expected),
        primary_frequency="1m",
        timeout=bar_dispatch_timeout("1m", producer),
    )

    # Event-time close just before the clock tick must not release alone.
    early_now = STEP_1M + timedelta(seconds=29, milliseconds=800)
    releases, late = barrier.feed([_bar("INST-A", STEP_1M, Frequency.M_1)], now=early_now)
    assert releases == [] and late == []

    # An event-driven call right after T + hold (before on_clock sweeps) also waits.
    race_now = STEP_1M + timedelta(seconds=30, milliseconds=50)
    releases, late = barrier.feed([], now=race_now)
    assert releases == [] and late == []

    # Clock sweep seals the remaining sibling and releases both in one step.
    clock_now = STEP_1M + timedelta(seconds=30, milliseconds=100)
    cutoff = bar_dispatch_clock_closed_through(clock_now, producer)
    releases, late = barrier.feed(
        [_bar("INST-B", STEP_1M, Frequency.M_1)],
        now=clock_now,
        clock_closed_through=cutoff,
    )
    assert late == []
    assert len(releases) == 1
    assert releases[0].step_timestamp == STEP_1M
    assert releases[0].force_advanced is True
    assert [b.instrument_id for b in releases[0].bars] == ["INST-A", "INST-B"]
    assert releases[0].missing_instrument_ids == frozenset({"INST-C"})


def test_zero_hold_producer_keeps_timeout_protection_for_siblings() -> None:
    expected = {"INST-A", "INST-B"}
    producer = BarDataProducer(
        instrument_ids=sorted(expected),
        frequencies=["1m"],
        primary_frequency="1m",
    )
    now = STEP_1M + timedelta(milliseconds=100)
    assert bar_dispatch_clock_closed_through(now, producer) == now
    assert bar_dispatch_clock_closed_through(now, None) == now

    barrier = BarDispatchBarrier(
        primary_instrument_ids_provider=lambda: set(expected),
        primary_frequency="1m",
        timeout=bar_dispatch_timeout("1m", producer),
    )
    # Event-driven path leaves clock_closed_through=None so siblings are not dropped.
    releases, late = barrier.feed([_bar("INST-A", STEP_1M, Frequency.M_1)], now=now)
    assert releases == [] and late == []

    sibling_now = STEP_1M + timedelta(seconds=1)
    releases, late = barrier.feed(
        [_bar("INST-B", STEP_1M, Frequency.M_1)],
        now=sibling_now,
    )
    assert late == []
    assert len(releases) == 1
    assert releases[0].force_advanced is False
    assert [b.instrument_id for b in releases[0].bars] == ["INST-A", "INST-B"]


@pytest.mark.parametrize(("traded_count", "expected_forced"), [(48, False), (42, True), (47, True)])
def test_zero_hold_hourly_partial_step_releases_on_clock_close(
    traded_count: int, expected_forced: bool
) -> None:
    expected = {f"INST-{i:02d}" for i in range(48)}
    producer = BarDataProducer(
        instrument_ids=sorted(expected),
        frequencies=["1h"],
        primary_frequency="1h",
    )
    timeout = bar_dispatch_timeout("1h", producer)
    assert timeout == timedelta(hours=1)
    barrier = BarDispatchBarrier(
        primary_instrument_ids_provider=lambda: set(expected),
        primary_frequency="1h",
        timeout=timeout,
    )
    hour_end = datetime(2027, 1, 1, 21, 0, 0, tzinfo=timezone.utc)
    hour_bars = [
        Bar(
            instrument_id=f"INST-{i:02d}",
            timestamp=hour_end - timedelta(hours=1),
            frequency=Frequency.H_1,
            open=1.0,
            high=1.0,
            low=1.0,
            close=1.0,
            volume=1.0,
            is_sealed=True,
        )
        for i in range(traded_count)
    ]

    released_at: int | None = None
    for s in range(0, 3 * 3600, 5):
        now = hour_end + timedelta(seconds=s)
        bars = hour_bars if s == 0 else []
        cutoff = bar_dispatch_clock_closed_through(now, producer)
        releases, late = barrier.feed(bars, now=now, clock_closed_through=cutoff)
        assert late == []
        if releases:
            assert len(releases) == 1
            release = releases[0]
            assert release.step_timestamp == hour_end
            assert release.force_advanced is expected_forced
            assert len(release.bars) == traded_count
            assert len(release.missing_instrument_ids) == 48 - traded_count
            released_at = s
            break

    assert released_at == 0


@pytest.mark.parametrize("bad_delay", [-1, -0.5, True, False, float("nan"), float("inf"), "30"])
def test_bar_dispatch_clock_closed_through_rejects_invalid_hold(bad_delay: object) -> None:
    fake_producer = cast(BarDataProducer, SimpleNamespace(max_sealing_delay_seconds=bad_delay))
    with pytest.raises(ValueError):
        bar_dispatch_clock_closed_through(STEP_1M, fake_producer)


def test_bar_dispatch_clock_closed_through_normalizes_non_utc_dst_instant() -> None:
    ny = ZoneInfo("America/New_York")
    # 01:00 EST (fold=1) is 06:00 UTC; subtracting 30s must yield 05:59:30 UTC (not 04:59:30 UTC).
    local_now = datetime(2026, 11, 1, 1, 0, tzinfo=ny, fold=1)
    producer = BarDataProducer(
        instrument_ids=["INST-A"],
        frequencies=["1m"],
        primary_frequency="1m",
        sealing_delay_seconds_by_prefix={"INST-": 30},
    )
    cutoff = bar_dispatch_clock_closed_through(local_now, producer)
    assert cutoff == datetime(2026, 11, 1, 5, 59, 30, tzinfo=timezone.utc)
    assert cutoff.tzinfo is timezone.utc

    with pytest.raises(ValueError, match="timezone-aware"):
        bar_dispatch_clock_closed_through(datetime(2026, 11, 1, 1, 0), producer)


def test_bar_dispatch_clock_closed_through_rejects_tzinfo_with_none_utcoffset() -> None:
    class _NullOffsetTz(tzinfo):
        def utcoffset(self, dt: datetime | None) -> timedelta | None:
            return None

        def dst(self, dt: datetime | None) -> timedelta | None:
            return None

        def tzname(self, dt: datetime | None) -> str | None:
            return None

    ambiguous_now = datetime(2026, 11, 1, 12, 0, tzinfo=_NullOffsetTz())
    with pytest.raises(ValueError, match="timezone-aware"):
        bar_dispatch_clock_closed_through(ambiguous_now, None)


def test_late_bar_after_clock_close_is_rejected_without_corrupting_release() -> None:
    expected = {"INST-A", "INST-B", "INST-C"}
    producer = BarDataProducer(
        instrument_ids=sorted(expected),
        frequencies=["1m"],
        primary_frequency="1m",
        sealing_delay_seconds_by_prefix={"INST-": 30},
    )
    barrier = BarDispatchBarrier(
        primary_instrument_ids_provider=lambda: set(expected),
        primary_frequency="1m",
        timeout=bar_dispatch_timeout("1m", producer),
    )
    close_now = STEP_1M + timedelta(seconds=30)
    releases, late = barrier.feed(
        [_bar("INST-A", STEP_1M, Frequency.M_1)],
        now=close_now,
        clock_closed_through=bar_dispatch_clock_closed_through(close_now, producer),
    )
    assert late == []
    assert len(releases) == 1
    assert barrier.released_through == STEP_1M

    late_bar = _bar("INST-B", STEP_1M, Frequency.M_1)
    releases, late = barrier.feed([late_bar], now=STEP_1M + timedelta(seconds=35))
    assert releases == []
    assert late == [late_bar]
    assert barrier.late_bars_total == 1
    assert barrier.released_through == STEP_1M


def test_clock_sweep_releases_closed_steps_and_holds_open_step() -> None:
    expected = {"INST-A", "INST-B", "INST-C"}
    step_1 = STEP_1M
    step_2 = STEP_1M + timedelta(seconds=15)
    step_3 = STEP_1M + timedelta(seconds=30)
    barrier = BarDispatchBarrier(
        primary_instrument_ids_provider=lambda: set(expected),
        primary_frequency="15s",
        timeout=timedelta(seconds=45),
    )
    bars = [
        _bar("INST-A", step_1, Frequency.S_15),
        _bar("INST-B", step_2, Frequency.S_15),
        _bar("INST-A", step_3, Frequency.S_15),
    ]
    clock_now = step_2 + timedelta(seconds=30)
    releases, late = barrier.feed(bars, now=clock_now, clock_closed_through=step_2)

    assert late == []
    assert [r.step_timestamp for r in releases] == [step_1, step_2]
    assert all(r.force_advanced for r in releases)
    assert barrier.released_through == step_2

    next_now = step_3 + timedelta(seconds=30)
    releases, late = barrier.feed([], now=next_now, clock_closed_through=step_3)
    assert late == []
    assert [r.step_timestamp for r in releases] == [step_3]
    assert [b.instrument_id for b in releases[0].bars] == ["INST-A"]


def test_mixed_sealing_delays_and_producer_end_to_end() -> None:
    expected = {"FAST:A", "HELD:B", "HELD:C"}
    producer = BarDataProducer(
        instrument_ids=sorted(expected),
        frequencies=["1m"],
        primary_frequency="1m",
        sealing_delay_seconds_by_prefix={"FAST:": 0, "HELD:": 30},
    )
    barrier = BarDispatchBarrier(
        primary_instrument_ids_provider=lambda: set(expected),
        primary_frequency="1m",
        timeout=bar_dispatch_timeout("1m", producer),
    )

    trade_time = STEP_1M - timedelta(seconds=20)
    assert producer.process_event(_trade("FAST:A", trade_time, sequence=1)) == []
    assert producer.process_event(_trade("HELD:B", trade_time, sequence=2)) == []

    # Next trade on FAST:A seals FAST:A immediately at T + 1s; HELD:B is still open.
    early_now = STEP_1M + timedelta(seconds=1)
    early_sealed = producer.process_event(_trade("FAST:A", early_now, sequence=3))
    assert [b.instrument_id for b in early_sealed] == ["FAST:A"]
    releases, late = barrier.feed(early_sealed, now=early_now)
    assert releases == [] and late == []

    # Clock tick at T + 15s uses max hold (30s), so cutoff is still before STEP_1M.
    mid_now = STEP_1M + timedelta(seconds=15)
    mid_cutoff = bar_dispatch_clock_closed_through(mid_now, producer)
    assert mid_cutoff == STEP_1M - timedelta(seconds=15)
    assert producer.seal_through(mid_now) == []
    releases, late = barrier.feed([], now=mid_now, clock_closed_through=mid_cutoff)
    assert releases == [] and late == []

    # Clock tick at T + 30s seals HELD:B and dispatches FAST:A + HELD:B together.
    close_now = STEP_1M + timedelta(seconds=30)
    close_sealed = producer.seal_through(close_now)
    assert [b.instrument_id for b in close_sealed] == ["HELD:B"]
    releases, late = barrier.feed(
        close_sealed,
        now=close_now,
        clock_closed_through=bar_dispatch_clock_closed_through(close_now, producer),
    )
    assert late == []
    assert len(releases) == 1
    assert releases[0].step_timestamp == STEP_1M
    assert [b.instrument_id for b in releases[0].bars] == ["FAST:A", "HELD:B"]
    assert releases[0].missing_instrument_ids == frozenset({"HELD:C"})


def test_dst_fallback_and_restart_state() -> None:
    ny = ZoneInfo("America/New_York")
    # 01:00 EST after fall-back is 06:00 UTC; 01:59 EDT earlier is 05:59 UTC.
    local_end = datetime(2026, 11, 1, 1, 0, tzinfo=ny, fold=1)
    utc_end = local_end.astimezone(timezone.utc)
    expected = {"INST-A", "INST-B"}
    barrier = BarDispatchBarrier(
        primary_instrument_ids_provider=lambda: set(expected),
        primary_frequency="1m",
        timeout=timedelta(seconds=90),
    )
    assert barrier.released_through is None

    bar_a = _bar("INST-A", utc_end, Frequency.M_1)
    before_close = utc_end + timedelta(seconds=29)
    assert barrier.feed(
        [bar_a], now=before_close, clock_closed_through=utc_end - timedelta(seconds=1)
    ) == ([], [])

    at_close = utc_end + timedelta(seconds=30)
    releases, late = barrier.feed(
        [], now=at_close, clock_closed_through=at_close - timedelta(seconds=30)
    )
    assert late == []
    assert len(releases) == 1
    assert releases[0].step_timestamp == utc_end
    assert releases[0].bars == (bar_a,)
    assert barrier.released_through == utc_end
