"""TickBarProducer _observe() TOCTOU, dwell-lockout logging, and monotonic late-trade totals."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import pytest

from rivus.core.contracts.market_event import EventHeader, MarketEvent
from rivus.core.market_data.bar_stream.shard_writer import ProducerShard, ShardPosition
from rivus.core.market_data.bar_stream.shared.bar_record import SealedBarRecord
from rivus.core.market_data.bar_stream.tick import bar_producer as bar_producer_module
from rivus.core.market_data.bar_stream.tick.bar_producer import TickBarProducer
from rivus.core.market_data.bar_stream.tick.producer_constant import (
    BUCKET_HOLD_SECONDS,
    FEED_MAX_SILENCE_SECONDS,
    MIN_RECOVERY_DWELL_SECONDS,
    STUCK_WARNING_INTERVAL_SECONDS,
)

INSTRUMENT = "okx_perp:BTC-USDT-SWAP"
T0 = datetime(2026, 12, 20, 13, 0, 0, tzinfo=timezone.utc)


class _RecordingPublisher:
    def __init__(self) -> None:
        self.bars: list[SealedBarRecord] = []
        self._tokens = 0
        self._watermark_positions: dict[tuple[str, str, int], int] = {}

    def _token(self) -> int:
        self._tokens += 1
        return self._tokens

    def publish_bar(self, record, *, expected_last_seq):
        self.bars.append(record)
        return self._token()

    def publish_watermark(self, watermark, *, expected_last_seq):
        token = self._token()
        key = (watermark.feed, watermark.frequency, watermark.shard_index)
        self._watermark_positions[key] = token
        return token

    def claim_bar_stream(self, claim, *, expected_last_seq):
        return self._token()

    def publish_retired(self, retired, *, expected_last_seq):
        return self._token()

    def last_bar_position(self, stream):
        return 0

    def last_bar_entry(self, stream):
        return 0, None

    def bar_entry_before(self, stream, position):
        return 0, None

    def last_watermark_entry(self, feed, frequency, shard_index):
        return 0, None

    def last_watermark_position(self, feed, frequency, shard_index):
        return self._watermark_positions.get((feed, frequency, shard_index), 0)


class _RacingFeedHealth:
    """Flips ``alive`` after a configured number of ``is_alive`` reads."""

    def __init__(self, *, flip_after_reads: int | None = None) -> None:
        self.alive = True
        self.reads = 0
        self._flip_after_reads = flip_after_reads

    def is_alive(self, now: datetime) -> bool:
        self.reads += 1
        current = self.alive
        if self._flip_after_reads is not None and self.reads == self._flip_after_reads:
            self.alive = False
        return current


def _producer(health: _RacingFeedHealth, frequencies: list[str] | None = None) -> TickBarProducer:
    freqs = frequencies or ["1m"]
    producer = TickBarProducer(
        publisher=_RecordingPublisher(),
        frequencies_by_instrument={INSTRUMENT: freqs},
        shard=ProducerShard(feed="okx_perp", frequencies=freqs, position=ShardPosition(0, 1)),
        feed_health=health,
    )
    producer.start(T0)
    return producer


def _trade(stamped: datetime, arrived: datetime, trade_id: str) -> MarketEvent:
    return MarketEvent.create_trade_event(
        EventHeader(
            instrument_id=INSTRUMENT, timestamp=stamped, sequence=0, arrival_timestamp=arrived
        ),
        price=100.0,
        size=1.0,
        side="buy",
        trade_id=trade_id,
    )


def test_observe_reads_feed_health_once_so_ws_close_mid_call_never_triggers_phantom_recovery() -> (
    None
):
    health = _RacingFeedHealth()
    producer = _producer(health)
    t_live = T0 + timedelta(seconds=5)
    producer.keepalive(t_live)
    assert producer.recovery_count == 0
    partial_before = producer._partial_buckets_total

    # Next keepalive simulates WS closing microseconds after the initial is_alive() check.
    health._flip_after_reads = health.reads + 1
    t_race = T0 + timedelta(seconds=10)
    reads_before = health.reads
    producer.keepalive(t_race)

    assert health.reads - reads_before == 1
    assert producer.recovery_count == 0
    assert producer.restart_gaps == ()
    assert producer._partial_buckets_total == partial_before

    # Because no phantom recovery occurred, an actual drop and reconnect 5s later recovers
    # immediately without a 60s MIN_RECOVERY_DWELL_SECONDS lockout.
    producer.tick(t_race + timedelta(seconds=1))
    health.alive = True
    producer.keepalive(t_race + timedelta(seconds=6))
    assert producer.recovery_count == 1


def test_dwell_lockout_logs_dwell_reason_past_silence_window_while_socket_alive(
    caplog: pytest.LogCaptureFixture,
) -> None:
    health = _RacingFeedHealth()
    producer = _producer(health)

    # First outage + recovery starts the MIN_RECOVERY_DWELL_SECONDS clock at T0 + 25s.
    health.alive = False
    producer.tick(T0 + timedelta(seconds=15))
    health.alive = True
    t_recover_1 = T0 + timedelta(seconds=25)
    producer.keepalive(t_recover_1)
    assert producer.recovery_count == 1

    # Second drop 5s later, followed by fast reconnect 5s after that (inside 60s dwell).
    t_drop_2 = t_recover_1 + timedelta(seconds=5)
    health.alive = False
    with caplog.at_level(logging.WARNING, logger=bar_producer_module.logger.name):
        producer.tick(t_drop_2)
    health.alive = True

    # Keep ticking past FEED_MAX_SILENCE_SECONDS + STUCK_WARNING_INTERVAL_SECONDS while dwell holds.
    t_stuck_dwell = t_drop_2 + timedelta(seconds=STUCK_WARNING_INTERVAL_SECONDS + 1)
    assert (t_stuck_dwell - t_recover_1).total_seconds() > FEED_MAX_SILENCE_SECONDS
    assert (t_stuck_dwell - t_recover_1).total_seconds() < MIN_RECOVERY_DWELL_SECONDS

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=bar_producer_module.logger.name):
        producer.keepalive(t_stuck_dwell)
        producer.tick(t_stuck_dwell)

    stuck = [r for r in caplog.records if r.getMessage() == "bar_log_producer_stuck_dead"]
    assert len(stuck) == 1
    assert "dwell" in stuck[0].__dict__["reason"]
    assert producer.recovery_count == 1

    # Once dwell expires and the socket reconnects, the next keepalive recovers cleanly.
    health.alive = True
    t_recover_2 = t_recover_1 + timedelta(seconds=MIN_RECOVERY_DWELL_SECONDS + 1)
    producer.keepalive(t_recover_2)
    assert producer.recovery_count == 2

    # Negative control: if the socket genuinely drops again inside dwell, tick logs dead-feed.
    health.alive = False
    t_drop_again = t_recover_2 + timedelta(seconds=STUCK_WARNING_INTERVAL_SECONDS + 1)
    assert (t_drop_again - t_recover_2).total_seconds() < MIN_RECOVERY_DWELL_SECONDS
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=bar_producer_module.logger.name):
        producer.tick(t_drop_again)
    stuck_closed = [r for r in caplog.records if r.getMessage() == "bar_log_producer_stuck_dead"]
    assert len(stuck_closed) == 1
    assert stuck_closed[0].__dict__["reason"] == "no fresh evidence the feed lives"


def test_late_trades_rejected_total_is_monotonic_across_fold_reset_recoveries(
    caplog: pytest.LogCaptureFixture,
) -> None:
    health = _RacingFeedHealth()
    producer = _producer(health, frequencies=["1m", "5m"])

    # Open and seal T0..T0+1m at T0 + 60s + BUCKET_HOLD_SECONDS.
    producer.on_event(
        _trade(T0 + timedelta(seconds=10), T0 + timedelta(seconds=10), "open-1"),
        T0 + timedelta(seconds=10),
    )
    for sec in (15, 30, 45, 60):
        producer.keepalive(T0 + timedelta(seconds=sec))
    t_seal_1 = T0 + timedelta(minutes=1, seconds=BUCKET_HOLD_SECONDS)
    producer.keepalive(t_seal_1)
    producer.tick(t_seal_1)

    # Late trade for the already-sealed 1m bucket (still open on 5m, so passes behind-published).
    producer.on_event(_trade(T0 + timedelta(seconds=30), t_seal_1, "late-1"), t_seal_1)
    assert producer.late_trades_rejected_total == 1

    # Outage + recovery resets the inner BarDataProducer fold.
    health.alive = False
    t_drop = t_seal_1 + timedelta(seconds=5)
    producer.tick(t_drop)
    health.alive = True
    t_recover = t_drop + timedelta(seconds=5)
    producer.keepalive(t_recover)
    assert producer.recovery_count == 1
    assert producer.late_trades_rejected_total == 1

    # Open and seal T0+2m..T0+3m on the new fold, keeping keepalives within the silence bound.
    t_m3 = T0 + timedelta(minutes=3)
    t_open_2 = T0 + timedelta(minutes=2, seconds=10)
    beat = t_recover + timedelta(seconds=10)
    while beat < t_open_2:
        producer.keepalive(beat)
        beat += timedelta(seconds=10)
    producer.on_event(_trade(t_open_2, t_open_2, "open-2"), t_open_2)
    t_seal_2 = t_m3 + timedelta(seconds=BUCKET_HOLD_SECONDS)
    beat = t_open_2 + timedelta(seconds=10)
    while beat <= t_seal_2:
        producer.keepalive(beat)
        beat += timedelta(seconds=10)
    producer.keepalive(t_seal_2)
    producer.tick(t_seal_2)
    producer.on_event(_trade(t_m3 - timedelta(seconds=30), t_seal_2, "late-2"), t_seal_2)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=bar_producer_module.logger.name):
        producer.tick(t_seal_2 + timedelta(seconds=1))

    statuses = [r for r in caplog.records if r.getMessage() == "shared_bar_producer_status"]
    assert len(statuses) == 1
    assert statuses[0].__dict__["late_trades_rejected"] == 1
    assert statuses[0].__dict__["late_trades_rejected_total"] == 2
    assert producer.late_trades_rejected_total == 2
