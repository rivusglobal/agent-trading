"""The writer-side state of one bar stream shard, shared by every producer of it.

Single-threaded, like the producers that compose it.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from functools import partial
from typing import Callable, Mapping, Optional, Sequence

from rivus.core.market_data.bar_stream.bar.stream_publisher import BarStreamPublisher
from rivus.core.market_data.bar_stream.bar.stream_subject import (
    bar_subject,
    feed_of,
    watermark_subject,
)
from rivus.core.market_data.bar_stream.constant import (
    HEARTBEAT_INTERVAL_SECONDS,
    MAX_HEARTBEAT_FUTURE_SKEW_SECONDS,
    NO_WATERMARK_TIME,
)
from rivus.core.market_data.bar_stream.errors import (
    WriterFencedAfterEvictionError,
    WriterFencedError,
)
from rivus.core.market_data.bar_stream.feed.errors import FeedHeartbeatWriteError
from rivus.core.market_data.bar_stream.feed.heartbeat_sink import FeedHeartbeatSink
from rivus.core.market_data.bar_stream.feed.types import FeedWatermark
from rivus.core.market_data.bar_stream.shard_history import ShardHistory, read_shard_history
from rivus.core.market_data.bar_stream.shared.bar_record import SHARED_BAR_SCHEMA_VERSION
from rivus.core.market_data.bar_stream.shared.errors import SharedBarError
from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.stream.types import StreamClaim
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bar_stream.types import LatchReason, PriceAdjustment
from rivus.core.market_data.bars.bar_builder import (
    FREQUENCY_DELTAS,
    Frequency,
    bar_interval,
    bucket_start_for_timestamp,
)
from rivus.core.market_data.errors.code import stored_class_name

logger = logging.getLogger(__name__)
_monotonic = time.monotonic


@dataclass(frozen=True)
class WriterIdentity:
    """The owner's name and alert anchors: ``name`` is the owner's class, ``failure_event`` its
    publish-failure log event, ``log_context`` the fields every one of its events carries."""

    name: str
    failure_event: str
    log_context: Mapping[str, object]
    producer_logger: logging.Logger


@dataclass(frozen=True)
class ShardPosition:
    """One shard of a feed: its index among ``count`` shards."""

    index: int
    count: int


@dataclass(frozen=True)
class ProducerShard:
    """What a producer shard is before it holds any instrument: its feed, the frequencies it
    publishes watermarks for, and its place."""

    feed: str
    frequencies: Sequence[str]
    position: ShardPosition


@dataclass(frozen=True)
class ShardLayout:
    """What one shard writes: its feed, its place, and the streams and frequencies it seals."""

    feed: str
    position: ShardPosition
    streams: Sequence[StreamKey]
    frequencies: Sequence[Frequency]


@dataclass(frozen=True)
class FoldStamp:
    """The fold, schema and price adjustment a published watermark declares."""

    fold_version: int
    schema_version: int = SHARED_BAR_SCHEMA_VERSION
    adjustment: Optional[PriceAdjustment] = None


class ShardWriter:
    """Epoch, fence tokens, latch and watermark rule of one shard. ``name`` is the owner's class."""

    def __init__(
        self,
        *,
        publisher: BarStreamPublisher,
        identity: WriterIdentity,
        layout: ShardLayout,
        heartbeats: Optional[FeedHeartbeatSink] = None,
    ) -> None:
        self._publisher = publisher
        self._heartbeats = heartbeats
        self._name = identity.name
        self._failure_event = identity.failure_event
        self._log_context = dict(identity.log_context)
        self._producer_logger = identity.producer_logger
        self._feed = layout.feed
        self._shard_index = layout.position.index
        self._shard_count = layout.position.count
        self._streams = list(layout.streams)
        self._frequencies = list(layout.frequencies)
        self._epoch = 0
        self._started = False
        self._failed: Optional[Exception] = None
        self._tokens: dict[str, int] = {}
        self._last_seq: dict[StreamKey, int] = {}
        self._last_start: dict[StreamKey, datetime] = {}
        self._watermarks: dict[Frequency, FeedWatermark] = {}
        self._claimed_at: Optional[datetime] = None
        self._claimed_sealed_through: dict[Frequency, datetime] = {}
        self._refusals = 0
        self._latched_by_reason = dict.fromkeys(LatchReason, 0)
        self._epoch_rises = 0
        self._longest_publish_seconds = 0.0
        self._dead_after_publish_blocks = 0

    @property
    def latched_by_reason(self) -> dict[LatchReason, int]:
        """How many times this writer latched, per reason (monotonic, zero for a reason never
        seen)."""
        return dict(self._latched_by_reason)

    @property
    def epoch_rises(self) -> int:
        """How many takeovers this writer announced (``announce_takeover``)."""
        return self._epoch_rises

    @property
    def refusals(self) -> int:
        """How many claims this writer refused for a future-dated last bar."""
        return self._refusals

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def last_seq(self) -> dict[StreamKey, int]:
        return self._last_seq

    @property
    def last_start(self) -> dict[StreamKey, datetime]:
        return self._last_start

    @property
    def watermarks(self) -> dict[Frequency, FeedWatermark]:
        """The last watermark this writer published (or adopted at start) per frequency."""
        return self._watermarks

    def read_history(self) -> ShardHistory:
        return read_shard_history(
            self._publisher,
            self._streams,
            self._feed,
            [frequency.value for frequency in self._frequencies],
            self._shard_index,
        )

    def claim(
        self, history: ShardHistory, now: datetime, gap_start: Optional[datetime] = None
    ) -> None:
        """Take epoch ``history.epoch + 1`` and claim every unretired bar subject, each fenced by
        the position just read.

        A refused claim raises and leaves the writer unstarted. ``gap_start`` is carried on
        subjects with history only.
        """
        self._refuse_future_bars(history, now)
        epoch = history.epoch + 1
        tokens = dict(history.positions)
        for stream in self._streams:
            if stream not in history.retired:
                subject = bar_subject(stream)
                tokens[subject] = self._publisher.claim_bar_stream(
                    StreamClaim(
                        stream=stream,
                        claimed_at=now,
                        producer_epoch=epoch,
                        gap_start=gap_start if tokens[subject] != 0 else None,
                    ),
                    expected_last_seq=tokens[subject],
                )
        self._tokens = tokens
        self._last_seq = history.last_seq
        self._last_start = history.last_start
        self._epoch = epoch
        self._claimed_at = now

    def add_stream(self, stream: StreamKey, now: datetime) -> None:
        """Claim one more bar subject under the CURRENT epoch (a bump would halt every consumer).

        The watermark fence is re-checked first, which stops a stale writer. A stream already
        owned, without a watermark frequency, retired (permanent) or ending beyond clock skew
        raises and leaves the writer running; a failed read or claim latches.

        Callers must catch ``SharedBarError``: one poisoned subject must not kill a producer.
        """
        self.require_running()
        subject = bar_subject(stream)
        if feed_of(stream.instrument_id) != self._feed:
            raise SharedBarError(f"{self._name}: {stream} is not on feed {self._feed!r}")
        if stream in self._streams:
            raise SharedBarError(f"{self._name}: {stream} is already a stream of this shard")
        if Frequency(stream.frequency) not in self._frequencies:
            raise SharedBarError(
                f"{self._name}: {stream} has a frequency without a watermark on this shard"
            )
        self.verify_shard_unmoved("before adding a stream")
        history = self.refuse_future_bars_for([stream], now)
        if stream in history.retired:
            raise SharedBarError(f"{self._name}: {stream} is retired and cannot be added")
        if history.epoch > self._epoch:
            failure = WriterFencedError(
                f"{safe_log_text(subject)}: holds epoch {history.epoch}, above this producer's "
                f"{self._epoch}"
            )
            self.latch(failure, subject)
            raise failure
        try:
            token = self._publisher.claim_bar_stream(
                StreamClaim(stream=stream, claimed_at=now, producer_epoch=self._epoch),
                expected_last_seq=history.positions[subject],
            )
        except Exception as exc:  # latched and re-raised: the producer ends loudly
            self.latch(exc, subject)
            raise
        self._tokens[subject] = token
        self._streams.append(stream)
        self._last_seq.update(history.last_seq)
        self._last_start.update(history.last_start)

    def refuse_future_bars_for(self, streams: Sequence[StreamKey], now: datetime) -> ShardHistory:
        """Preflight for adding ``streams``: read the shard history of ALL of them and refuse (log,
        count, raise ONCE) if any last bar ends beyond the clock-skew bound, before anything is
        claimed. A multi-stream caller runs this first so a refusal never leaves it half-added.
        Returns the history read. A failed read latches like any publish failure."""
        if not streams:
            raise SharedBarError(f"{self._name}: refuse_future_bars_for needs at least one stream")
        try:
            history = read_shard_history(
                self._publisher, list(streams), self._feed, [], self._shard_index
            )
        except Exception as exc:  # latched and re-raised: a read that failed proves nothing
            self.latch(exc, bar_subject(streams[0]), LatchReason.REREAD_FAILED)
            raise
        for stream in streams:
            self._refuse_future_bar(stream, history.last_start.get(stream), now)
        return history

    def adopt_watermark(self, frequency: Frequency, entry: FeedWatermark) -> None:
        """Treat the previous epoch's last watermark as this writer's own last one, its
        ``sealed_through`` capped as ``claim_watermarks`` caps it."""
        self._watermarks[frequency] = replace(
            entry, sealed_through=self._capped_sealed_through(frequency, entry)
        )

    def _capped_sealed_through(self, frequency: Frequency, previous: FeedWatermark) -> datetime:
        """The predecessor's ``sealed_through`` capped at the claim time's bucket start (nothing is
        final beyond what has happened)."""
        if self._claimed_at is None:
            raise SharedBarError(f"{self._name}: needs claim() first")
        return min(
            previous.sealed_through,
            bucket_start_for_timestamp(self._claimed_at, FREQUENCY_DELTAS[frequency]),
        )

    def _refuse_future_bars(self, history: ShardHistory, now: datetime) -> None:
        """Refuse a start when an owned stream's last bar ends beyond the clock-skew bound.

        Runs before anything is published: a refused start must leave no claim, or retries
        would burn epochs until the claim walk cap makes the shard unreadable.
        """
        for stream in self._streams:
            self._refuse_future_bar(stream, history.last_start.get(stream), now)

    def _refuse_future_bar(
        self, stream: StreamKey, start: Optional[datetime], now: datetime
    ) -> None:
        """Raise when ``start`` (the last published bar of ``stream``) ends beyond the skew bound.
        Every refusal is logged at ERROR (the alert keys on it) and counted in ``refusals``."""
        if start is None:
            return
        bar_end = bar_interval(start, Frequency(stream.frequency))[1]
        if bar_end <= now + timedelta(seconds=MAX_HEARTBEAT_FUTURE_SKEW_SECONDS):
            return
        self._refusals += 1
        logger.error(
            "shard_claim_refused_future_bar",
            extra={
                "shard": self._shard_index,
                "instrument_id": safe_log_text(stream.instrument_id),
                "frequency": stream.frequency,
                "bar_end": bar_end.isoformat(),
                "now": now.isoformat(),
            },
        )
        raise SharedBarError(
            f"{self._name}: the last bar of {stream} ends at "
            f"{bar_end.isoformat()}, beyond the claim clock {now.isoformat()}"
        )

    def claim_watermarks(
        self,
        history: ShardHistory,
        *,
        fold_version: int,
        schema_version: int = SHARED_BAR_SCHEMA_VERSION,
        adjustment: Optional[PriceAdjustment] = None,
    ) -> None:
        """Publish a new-epoch watermark on every watermark subject that asserts nothing new.

        Used when there is no real watermark yet; without it the fence does not advance and a
        stale predecessor could still publish a heartbeat. Carries the previous capped
        ``sealed_through`` and heartbeat (``NO_WATERMARK_TIME`` if none, or a future beat), so
        consumers read stale. Not recorded in ``watermarks``; the first real publish never goes
        behind the carried ``sealed_through``.
        """
        if self._claimed_at is None:
            raise SharedBarError(f"{self._name}.claim_watermarks() needs claim() first")
        for frequency in self._frequencies:
            previous = history.watermarks.get(frequency.value)
            watermark = FeedWatermark(
                feed=self._feed,
                frequency=frequency.value,
                shard_index=self._shard_index,
                shard_count=self._shard_count,
                sealed_through=(
                    NO_WATERMARK_TIME
                    if previous is None
                    else self._capped_sealed_through(frequency, previous)
                ),
                heartbeat_at=(
                    NO_WATERMARK_TIME
                    if previous is None
                    or previous.heartbeat_at
                    > self._claimed_at + timedelta(seconds=MAX_HEARTBEAT_FUTURE_SKEW_SECONDS)
                    else previous.heartbeat_at
                ),
                producer_epoch=self._epoch,
                fold_version=fold_version,
                schema_version=schema_version,
                adjustment=adjustment,
            )
            subject = watermark_subject(self._feed, frequency.value, self._shard_index)
            self.publish(subject, partial(self._publisher.publish_watermark, watermark))
            self._claimed_sealed_through[frequency] = watermark.sealed_through

    def mark_started(self) -> None:
        self._started = True

    def bump_epoch(self) -> None:
        self._epoch += 1

    def require_running(self) -> None:
        if self._failed is not None:
            raise self._failed
        if not self._started:
            raise SharedBarError(f"{self._name}.start() has not been called")

    def publish(self, subject: str, send: Callable[..., int]) -> None:
        """``send`` is a publisher method with its entry bound; it takes ``expected_last_seq``."""
        started = _monotonic()
        try:
            self._tokens[subject] = send(expected_last_seq=self._tokens[subject])
            self._longest_publish_seconds = max(
                self._longest_publish_seconds, _monotonic() - started
            )
        except Exception as exc:  # latched and re-raised: the producer ends loudly
            self.latch(exc, subject)
            raise

    def take_longest_publish_seconds(self) -> float:
        """The longest successful publish since the last call, then reset to zero."""
        longest, self._longest_publish_seconds = self._longest_publish_seconds, 0.0
        return longest

    @property
    def dead_after_publish_blocks(self) -> int:
        return self._dead_after_publish_blocks

    def announce_dead_after_publish_block(
        self, blocked_seconds: float, evidence_age_seconds: float, threshold_seconds: float
    ) -> None:
        """Log ``bar_log_feed_dead_after_publish_block``: a publish that blocked this thread let
        the liveness evidence go stale while the venue connection lived. Logged before the epoch
        rises, so the later ``bar_log_takeover_claimed`` is explained by it."""
        self._dead_after_publish_blocks += 1
        self._producer_logger.error(
            "bar_log_feed_dead_after_publish_block",
            extra={
                "feed": self._feed,
                "shard": self._shard_index,
                "epoch": self._epoch,
                "blocked_ms": round(blocked_seconds * 1000),
                "evidence_age_ms": round(evidence_age_seconds * 1000),
                "threshold_ms": round(threshold_seconds * 1000),
            },
        )

    def latch(self, exc: Exception, subject: str, reason: Optional[LatchReason] = None) -> None:
        """Every later ``require_running`` re-raises ``exc``.

        Pages ``bar_log_producer_latched`` once; a later call logs but does not page again.
        ``reason`` names a latch the exception type cannot. Only ``exc``'s type is logged.
        """
        already_latched = self._failed is not None
        self._failed = exc
        logger.error(
            self._failure_event,
            extra={
                **self._log_context,
                "subject": subject,
                "producer_epoch": self._epoch,
                "error": stored_class_name(exc),
            },
        )
        if already_latched:
            return
        latch_reason = LatchReason.of(exc) if reason is None else reason
        self._latched_by_reason[latch_reason] += 1
        self._producer_logger.error(
            "bar_log_producer_latched",
            extra={
                "feed": self._feed,
                "shard": self._shard_index,
                "epoch": self._epoch,
                "subject": subject,
                "reason": latch_reason.value,
                "exc_type": stored_class_name(exc),
                "expected_last_seq": self._tokens.get(subject),
            },
        )

    def announce_takeover(
        self, previous_epoch: int, gap_start: Optional[datetime], subjects_claimed: int
    ) -> None:
        """Log ``bar_log_takeover_claimed``: this writer's epoch rose over a predecessor's."""
        self._epoch_rises += 1
        self._producer_logger.warning(
            "bar_log_takeover_claimed",
            extra={
                "feed": self._feed,
                "shard": self._shard_index,
                "previous_epoch": previous_epoch,
                "new_epoch": self._epoch,
                "gap_start": None if gap_start is None else gap_start.isoformat(),
                "subjects_claimed": subjects_claimed,
            },
        )

    def verify_shard_unmoved(self, when: str) -> None:
        """Latch if another writer advanced any watermark subject of this shard past our token."""
        for frequency in self._frequencies:
            subject = watermark_subject(self._feed, frequency.value, self._shard_index)
            try:
                position = self._publisher.last_watermark_position(
                    self._feed, frequency.value, self._shard_index
                )
            except Exception as exc:  # latched and re-raised: a read that failed proves nothing
                self.latch(exc, subject, LatchReason.REREAD_FAILED)
                raise
            if position == 0 and self._tokens[subject] != 0:
                logger.warning(
                    "bar_log_fence_evicted",
                    extra={"subject": subject, "expected_last_seq": self._tokens[subject]},
                )
                evicted = WriterFencedAfterEvictionError(
                    f"{safe_log_text(subject)}: the subject is empty {when} although this "
                    f"producer holds "
                    f"{self._tokens[subject]} (retention evicted it). Restart the producer: "
                    "start() re-claims from the empty subject"
                )
                self.latch(evicted, subject)
                raise evicted
            if position != self._tokens[subject]:
                failure = WriterFencedError(
                    f"{safe_log_text(subject)}: another writer advanced the shard to "
                    f"{position} {when}; "
                    f"this producer holds {self._tokens[subject]}"
                )
                self.latch(failure, subject)
                raise failure

    def publish_watermark(
        self,
        frequency: Frequency,
        horizon: datetime,
        now: datetime,
        *,
        fold: FoldStamp,
    ) -> None:
        """Publish ``horizon`` as the shard's ``sealed_through`` if it moved, the epoch is new or
        a heartbeat is due; never publish a horizon behind the last one."""
        previous = self._watermarks.get(frequency)
        if previous is not None:
            beat_due = (now - previous.heartbeat_at).total_seconds() >= HEARTBEAT_INTERVAL_SECONDS
            new_epoch = previous.producer_epoch != self._epoch
            if not beat_due and not new_epoch and horizon <= previous.sealed_through:
                return
            horizon = max(horizon, previous.sealed_through)
        elif frequency in self._claimed_sealed_through:
            horizon = max(horizon, self._claimed_sealed_through[frequency])
        watermark = FeedWatermark(
            feed=self._feed,
            frequency=frequency.value,
            shard_index=self._shard_index,
            shard_count=self._shard_count,
            sealed_through=horizon,
            heartbeat_at=now,
            producer_epoch=self._epoch,
            fold_version=fold.fold_version,
            schema_version=fold.schema_version,
            adjustment=fold.adjustment,
        )
        subject = watermark_subject(self._feed, frequency.value, self._shard_index)
        self.publish(subject, partial(self._publisher.publish_watermark, watermark))
        self._watermarks[frequency] = watermark
        self._record_heartbeat(now)

    def _record_heartbeat(self, now: datetime) -> None:
        """Tell the rollout store the feed is alive. A store outage must not latch the producer
        (the stream and its consumers are healthy): the heartbeat just ages, an engine that joins
        meanwhile waits for a fresh one, and the next beat (every
        ``HEARTBEAT_INTERVAL_SECONDS``, well inside ``STALE_HEARTBEAT_SECONDS``) retries. Any other
        sink error is a programming error: it propagates after the watermark publish stood, and
        does not latch."""
        if self._heartbeats is None:
            return
        write_failed = False
        try:
            self._heartbeats.record_heartbeat(self._feed, now)
        except FeedHeartbeatWriteError:
            write_failed = True
        if write_failed:
            logger.error(
                "bar_log_feed_heartbeat_write_failed",
                extra={"feed": self._feed, "shard": self._shard_index, "epoch": self._epoch},
            )
