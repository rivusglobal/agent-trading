"""The shared bar producer keeps buckets open past their end so late-arriving prints land."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import pytest

from rivus.core.contracts.market_event import EventHeader, MarketEvent
from rivus.core.market_data.bar_stream.shard_writer import ProducerShard, ShardPosition
from rivus.core.market_data.bar_stream.shared.bar_record import SealedBarRecord
from rivus.core.market_data.bar_stream.tick import bar_producer as bar_producer_module
from rivus.core.market_data.bar_stream.tick.bar_producer import TickBarProducer
from rivus.core.market_data.bar_stream.tick.producer_constant import BUCKET_HOLD_SECONDS

INSTRUMENT = "okx_perp:BTC-USDT-SWAP"
T0 = datetime(2026, 12, 12, 12, 30, 10, tzinfo=timezone.utc)
MINUTE = datetime(2026, 12, 12, 12, 31, tzinfo=timezone.utc)
NEXT_MINUTE = MINUTE + timedelta(minutes=1)


class _RecordingPublisher:
    """Accepts every publish and remembers bars and watermark horizons in publish order."""

    def __init__(self) -> None:
        self.bars: list[SealedBarRecord] = []
        self.horizons: list[datetime] = []
        self._tokens = 0
        self._watermark_positions: dict[tuple[str, str, int], int] = {}

    def _token(self) -> int:
        self._tokens += 1
        return self._tokens

    def publish_bar(self, record, *, expected_last_seq):
        self.bars.append(record)
        return self._token()

    def publish_watermark(self, watermark, *, expected_last_seq):
        self.horizons.append(watermark.sealed_through)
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


class _AliveFeed:
    def is_alive(self, now: datetime) -> bool:
        return True


def _producer() -> tuple[TickBarProducer, _RecordingPublisher]:
    publisher = _RecordingPublisher()
    producer = TickBarProducer(
        publisher=publisher,
        frequencies_by_instrument={INSTRUMENT: ["1m"]},
        shard=ProducerShard(feed="okx_perp", frequencies=["1m"], position=ShardPosition(0, 1)),
        feed_health=_AliveFeed(),
    )
    producer.start(T0)
    return producer, publisher


def _trade(stamped: datetime, arrived: datetime, price: float, size: float) -> MarketEvent:
    return MarketEvent.create_trade_event(
        EventHeader(
            instrument_id=INSTRUMENT, timestamp=stamped, sequence=0, arrival_timestamp=arrived
        ),
        price=price,
        size=size,
        side="buy",
        trade_id=f"{stamped.isoformat()}-{price}",
    )


def _drive_to_boundary_tick(producer: TickBarProducer) -> None:
    mid = MINUTE + timedelta(seconds=30)
    for beat in range(10, 90, 10):
        producer.keepalive(T0 + timedelta(seconds=beat))
    producer.on_event(_trade(mid, mid, 100.0, 1.0), mid)
    producer.keepalive(NEXT_MINUTE - timedelta(seconds=10))
    producer.tick(NEXT_MINUTE + timedelta(milliseconds=100))


def _finish_after_hold(producer: TickBarProducer) -> None:
    stamped = NEXT_MINUTE - timedelta(milliseconds=30)
    arrived = NEXT_MINUTE + timedelta(milliseconds=200)
    producer.on_event(_trade(stamped, arrived, 101.0, 2.0), arrived)
    producer.tick(NEXT_MINUTE + timedelta(seconds=BUCKET_HOLD_SECONDS))


def _drive_late_print(producer: TickBarProducer) -> None:
    _drive_to_boundary_tick(producer)
    _finish_after_hold(producer)


def test_print_stamped_in_last_50ms_that_arrives_after_the_boundary_lands_in_its_bar() -> None:
    producer, publisher = _producer()
    _drive_late_print(producer)

    (bar,) = [record for record in publisher.bars if record.start == MINUTE]
    assert float(bar.close) == 101.0
    assert bar.volume == 3.0
    assert float(bar.high) == 101.0


def test_watermark_never_claims_a_bucket_closed_before_its_bar_is_published() -> None:
    producer, publisher = _producer()
    _drive_to_boundary_tick(producer)

    assert publisher.bars == []
    assert publisher.horizons[-1] == MINUTE

    stamped = NEXT_MINUTE - timedelta(milliseconds=30)
    arrived = NEXT_MINUTE + timedelta(milliseconds=200)
    producer.on_event(_trade(stamped, arrived, 101.0, 2.0), arrived)
    producer.tick(
        NEXT_MINUTE + timedelta(seconds=BUCKET_HOLD_SECONDS) - timedelta(milliseconds=100)
    )
    assert publisher.bars == []
    assert publisher.horizons[-1] == MINUTE

    producer.tick(NEXT_MINUTE + timedelta(seconds=BUCKET_HOLD_SECONDS))

    assert [r.start for r in publisher.bars] == [MINUTE]
    assert publisher.horizons[-1] == NEXT_MINUTE


def test_zero_hold_seals_at_the_boundary_and_rejects_the_late_print(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bar_producer_module, "BUCKET_HOLD_SECONDS", 0)
    producer, publisher = _producer()
    _drive_late_print(producer)

    (bar,) = [record for record in publisher.bars if record.start == MINUTE]
    assert bar.volume == 1.0
    assert float(bar.close) == 100.0
    assert NEXT_MINUTE in publisher.horizons


def test_gap_causes_name_why_the_producer_is_gapped(caplog: pytest.LogCaptureFixture) -> None:
    producer, _ = _producer()

    assert producer.gapped
    assert producer.gap_causes == ("partial_buckets",)

    with caplog.at_level(logging.WARNING, logger=bar_producer_module.logger.name):
        producer.tick(T0 + timedelta(seconds=1))

    (status,) = [r for r in caplog.records if r.getMessage() == "shared_bar_producer_status"]
    assert status.__dict__["gapped"] is True
    assert status.__dict__["gap_causes"] == ["partial_buckets"]
