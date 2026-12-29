"""The standalone producer of a bar stream shard. Transport-agnostic.

Single-threaded, no locking: one thread (or one caller-held lock) drives ``start``,
``on_event``, ``keepalive``, ``tick`` and ``retire``.

Trades are folded by the engine's ``BarDataProducer`` (``fold_version`` unchanged); each
sealed bar is published fenced by ``expected_last_seq``. ANY publish failure latches: every
later call re-raises, no bar is skipped and no watermark passes it.

``start`` reads each subject's LAST entry with its position (no history scan). ``seq`` and
start come from the last BAR, walking back over claims (``bar_entry_before``). The successor
takes epoch ``previous + 1`` and CLAIMS every non-retired bar subject, fencing a stale
predecessor, returns the ``RestartGap`` and publishes watermarks. A refused claim fails
``start``. Watermark positions are re-read before each batch, on outage recovery and before
retirement; movement or a failed read latches. Recoveries are rate limited and bounded.

A shard may start with no instrument: its ``ProducerShard`` alone gives it watermarks, so it
beats while the venue connection lives and ``add_instrument`` can join it later.

Partial buckets: the bucket that began before a join (``start``, ``add_instrument``, a
recovery's fold rebuild) is never published, only recorded as a ``NeededFillRange`` hole.
The producer does no REST and nothing fills holes (the stream is monotonic with one writer);
``shared_bar_producer_status`` reports ``gapped`` and counters for the consumer warm-up gate.

Feed health must come from the venue connection's own frames, or the watermark advances on a
dead feed. On reconnect partial buckets drop, the epoch bumps and subjects are re-claimed
with ``gap_start``.
"""

from __future__ import annotations

import logging
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import replace
from datetime import datetime, timedelta
from functools import partial
from typing import Optional

from rivus.core.contracts.market_event import MarketEvent
from rivus.core.market_data.bar_stream.bar.stream_publisher import BarStreamPublisher
from rivus.core.market_data.bar_stream.bar.stream_subject import bar_subject, feed_of
from rivus.core.market_data.bar_stream.constant import BAR_FOLD_VERSION
from rivus.core.market_data.bar_stream.feed.health import FeedHealth
from rivus.core.market_data.bar_stream.feed.heartbeat_sink import FeedHeartbeatSink
from rivus.core.market_data.bar_stream.needed_fill_range import NeededFillRange
from rivus.core.market_data.bar_stream.shard import shard_of
from rivus.core.market_data.bar_stream.shard_writer import (
    FoldStamp,
    ProducerShard,
    ShardLayout,
    ShardWriter,
    WriterIdentity,
)
from rivus.core.market_data.bar_stream.shared.bar_producer_constant import (
    QUARANTINE_LOG_EVERY,
    QUARANTINE_LOG_FIRST_PER_REASON,
)
from rivus.core.market_data.bar_stream.shared.bar_record import SealedBarRecord
from rivus.core.market_data.bar_stream.shared.errors import SharedBarError
from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.stream.retired import StreamRetired
from rivus.core.market_data.bar_stream.stream.types import StreamClaim
from rivus.core.market_data.bar_stream.tick.producer_constant import (
    BUCKET_HOLD_SECONDS,
    DEDUP_WINDOW_EVENTS,
    EARLIEST_START,
    EVENT_ID_MAX_CHARS,
    FEED_MAX_SILENCE_SECONDS,
    GAP_LOG_SIZE,
    MAX_RECOVERIES_PER_WINDOW,
    MIN_RECOVERY_DWELL_SECONDS,
    PUBLISH_BLOCK_MIN_SECONDS,
    RECOVERY_WINDOW_SECONDS,
    RETIRED_DROP_LOG_EVERY,
    STUCK_WARNING_INTERVAL_SECONDS,
    TICK_BAR_NUMERIC_KIND,
)
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text, screen_trade
from rivus.core.market_data.bar_stream.types import LatchReason, PrintQuarantineReason, RestartGap
from rivus.core.market_data.bars.bar_builder import (
    FREQUENCY_DELTAS,
    Bar,
    Frequency,
    bucket_start_for_timestamp,
)
from rivus.core.trading.engine.market.bar_data_producer import FREQUENCY_MAP, BarDataProducer

logger = logging.getLogger(__name__)


class TickBarProducer:
    """Folds trade events into sealed bars and publishes them to a bar stream as one shard."""

    def __init__(
        self,
        *,
        publisher: BarStreamPublisher,
        frequencies_by_instrument: dict[str, list[str]],
        shard: ProducerShard,
        feed_health: FeedHealth,
        heartbeats: Optional[FeedHeartbeatSink] = None,
    ) -> None:
        position, feed, frequencies = shard.position, shard.feed, shard.frequencies
        shard_index: int = position.index
        shard_count = position.count
        feeds = {feed_of(instrument_id) for instrument_id in frequencies_by_instrument}
        if not feeds <= {feed}:
            raise ValueError(
                f"a producer shard writes exactly one feed ({safe_log_text(feed)}), "
                f"got {safe_log_text(str(sorted(feeds)))}"
            )
        foreign = [
            instrument_id
            for instrument_id in frequencies_by_instrument
            if shard_of(instrument_id, shard_count) != shard_index
        ]
        if foreign:
            raise ValueError(
                f"instruments {safe_log_text(str(foreign))} do not belong to shard {shard_index}"
            )
        self._publisher = publisher
        self._feed = feed
        self._shard_index = shard_index
        self._shard_count = shard_count
        self._feed_health = feed_health
        self._frequencies_by_instrument = {k: list(v) for k, v in frequencies_by_instrument.items()}
        self._primary_frequency = frequencies[0]
        self._bar_producer = self._new_fold()
        self._streams = [
            StreamKey(instrument_id, FREQUENCY_MAP[freq].value)
            for instrument_id, freqs in frequencies_by_instrument.items()
            for freq in freqs
        ]
        self._frequencies = sorted({FREQUENCY_MAP[freq] for freq in frequencies})
        if not {Frequency(stream.frequency) for stream in self._streams} <= set(self._frequencies):
            raise ValueError(f"an instrument asks for a frequency outside {list(frequencies)}")
        self._writer = ShardWriter(
            publisher=publisher,
            identity=WriterIdentity(
                name="TickBarProducer",
                failure_event="bar_log_publish_failed",
                log_context={"shard": shard_index},
                producer_logger=logger,
            ),
            layout=ShardLayout(
                feed=self._feed,
                position=position,
                streams=self._streams,
                frequencies=self._frequencies,
            ),
            heartbeats=heartbeats,
        )
        self._dead = False
        self._last_evidence = EARLIEST_START
        self._retired: set[StreamKey] = set()
        self._retired_instruments: set[str] = set()
        self._dropped_retired = 0
        self._dropped_replayed_bars = 0
        self._streams_by_instrument: dict[str, list[tuple[StreamKey, timedelta]]] = defaultdict(
            list
        )
        for stream in self._streams:
            self._streams_by_instrument[stream.instrument_id].append(
                (stream, FREQUENCY_DELTAS[Frequency(stream.frequency)])
            )
        self._gaps: deque[RestartGap] = deque(maxlen=GAP_LOG_SIZE)
        self._recovery_times: deque[datetime] = deque(maxlen=MAX_RECOVERIES_PER_WINDOW)
        self._recovery_count = 0
        self._last_stuck_warning: Optional[datetime] = None
        self._declared_instruments = set(frequencies_by_instrument)
        self._quarantined: Counter[PrintQuarantineReason] = Counter()
        self._reported_quarantine = (0, 0, 0, 0, 0, 0, 0, 0)
        self._reported_dropped_replayed_bars = 0
        self._late_trades_rejected_prior = 0
        self._seen_prints: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._joined_at: dict[StreamKey, datetime] = {}
        self._needed_fills: list[NeededFillRange] = []
        self._dropped_partial_bars = 0
        self._partial_buckets_total = 0
        self._restart_gaps_total = 0

    @property
    def _epoch(self) -> int:
        return self._writer.epoch

    @property
    def _last_seq(self) -> dict[StreamKey, int]:
        return self._writer.last_seq

    @property
    def _last_start(self) -> dict[StreamKey, datetime]:
        return self._writer.last_start

    @property
    def restart_gaps(self) -> tuple[RestartGap, ...]:
        """The most recent outages this producer recorded after ``start`` (a feed returning)."""
        return tuple(self._gaps)

    @property
    def recovery_count(self) -> int:
        return self._recovery_count

    @property
    def dropped_retired_events(self) -> int:
        return self._dropped_retired

    @property
    def dropped_replayed_bars(self) -> int:
        """Sealed bars not published because their start is not after the stream's last start."""
        return self._dropped_replayed_bars

    @property
    def dropped_partial_bars(self) -> int:
        """Sealed bars not published because their bucket began before the series was joined."""
        return self._dropped_partial_bars

    @property
    def late_trades_rejected_total(self) -> int:
        """Trades refused by the builders as behind ``_sealed_through``, across all folds."""
        return self._late_trades_rejected_prior + self._bar_producer.late_trades_rejected

    @property
    def gapped(self) -> bool:
        """True once this producer recorded a hole (partial bucket or restart gap) no one fills."""
        return self._partial_buckets_total > 0 or self._restart_gaps_total > 0

    @property
    def gap_causes(self) -> tuple[str, ...]:
        """Why ``gapped`` is true: ``restart_gaps`` and/or ``partial_buckets``; empty if not."""
        return tuple(
            cause
            for cause, total in (
                ("restart_gaps", self._restart_gaps_total),
                ("partial_buckets", self._partial_buckets_total),
            )
            if total > 0
        )

    def take_needed_fills(self) -> tuple[NeededFillRange, ...]:
        """The partial buckets recorded since the last call, oldest first; the caller owns them.
        Nothing fills them (see the module docstring); ``gapped`` already reports them."""
        fills = tuple(self._needed_fills)
        self._needed_fills.clear()
        return fills

    @property
    def quarantined_print_count(self) -> int:
        """Events refused at ingest, all reasons."""
        return sum(self._quarantined.values())

    @property
    def quarantined_prints_by_reason(self) -> dict[PrintQuarantineReason, int]:
        return dict(self._quarantined)

    def start(self, now: datetime) -> Optional[RestartGap]:
        """Read the shard's last entries, take the next epoch and claim every subject.

        ``gap_start`` None means the outage start is unknown, never a zero-width gap.
        """
        history = self._writer.read_history()
        gap: Optional[RestartGap] = None
        claim_gap_start: Optional[datetime] = None
        if history.last_heartbeat is not None:
            claim_gap_start = history.takeover_gap_start(now)
            gap = RestartGap(
                shard_index=self._shard_index,
                previous_epoch=history.epoch,
                new_epoch=history.epoch + 1,
                gap_start=claim_gap_start,
                gap_end=now,
            )
        self._writer.claim(history, now, claim_gap_start)
        for stream in history.retired:
            self._evict(stream.instrument_id)
        self._retired |= history.retired
        self._join([s for s in self._streams if s not in self._retired], now)
        self._writer.mark_started()
        self._last_evidence = now
        logger.info(
            "bar_log_producer_started",
            extra={"shard": self._shard_index, "producer_epoch": self._epoch},
        )
        if gap is not None:
            self._log_gap(gap)
        if self._feed_health.is_alive(now):
            for frequency in self._frequencies:
                self._publish_watermark(frequency, now)
        else:
            self._writer.claim_watermarks(history, fold_version=BAR_FOLD_VERSION)
        return gap

    def on_event(self, event: MarketEvent, now: datetime) -> list[Bar]:
        """Fold one event; publish whatever it sealed.

        Only a print within ``FEED_MAX_SILENCE_SECONDS`` of ``now`` is liveness evidence; an
        older one folds only while already fresh. A repeated ``event_id`` is quarantined.
        Declared-instrument TRADE events only; ``now`` must be a real wall clock (5 s future
        skew). Single-threaded by contract.
        """
        self._writer.require_running()
        screened = screen_trade(event, self._declared_instruments, TICK_BAR_NUMERIC_KIND, now)
        if isinstance(screened, PrintQuarantineReason):
            self._quarantine(event, screened)
            return []
        if event.instrument_id in self._retired_instruments:
            self._dropped_retired += 1
            if self._dropped_retired % RETIRED_DROP_LOG_EVERY == 1:
                logger.warning(
                    "bar_log_retired_event_dropped",
                    extra={
                        "instrument_id": event.instrument_id,
                        "dropped": self._dropped_retired,
                    },
                )
            return []
        if self._is_behind_published_bars(event):
            self._quarantine(event, PrintQuarantineReason.BEHIND_PUBLISHED_BARS)
            return []
        if type(event.event_id) is not str or len(event.event_id) > EVENT_ID_MAX_CHARS:
            self._quarantine(event, PrintQuarantineReason.MALFORMED_PAYLOAD)
            return []
        print_key = (event.instrument_id, event.event_id)
        if print_key in self._seen_prints:
            self._quarantine(event, PrintQuarantineReason.DUPLICATE_EVENT_ID)
            return []
        if (now - event.timestamp).total_seconds() <= FEED_MAX_SILENCE_SECONDS:
            if not self._observe(now):
                return []
        elif self._dead or not self._is_fresh(now):
            # A replayed print is not evidence and cannot revive a dead producer.
            self._quarantine(event, PrintQuarantineReason.STALE_PRINT_WHILE_NOT_LIVE)
            return []
        self._seen_prints[print_key] = None
        if len(self._seen_prints) > DEDUP_WINDOW_EVENTS:
            self._seen_prints.popitem(last=False)
        price, size = screened
        bars = self._bar_producer.process_event(
            replace(event, payload={**event.payload, "price": price, "size": size})
        )
        self._publish_bars(bars)
        return bars

    def keepalive(self, now: datetime) -> None:
        """The venue connection is alive at ``now`` (a quiet market still proves liveness)."""
        self._writer.require_running()
        self._observe(now)

    def tick(self, now: datetime) -> list[Bar]:
        """Seal by the clock, publish, and publish the shard
        watermark of each frequency when due.
        """
        self._report_quarantine()  # before the latch check: a latched producer still reports it
        self._writer.require_running()
        if not self._feed_health.is_alive(now):
            self._declare_dead(now, connection_alive=False)
            self._warn_stuck(now, "no fresh evidence the feed lives")
            return []
        if self._dead and self._recovery_blocked(now):
            self._warn_stuck(now, "recovery blocked by the dwell time or a future-dated recovery")
            return []
        if not self._evidence_fresh(now):
            self._log_dead_after_publish_block(now, connection_alive=True)
            self._declare_dead(now, connection_alive=True)
            self._warn_stuck(now, "no fresh evidence the feed lives")
            return []
        if self._dead and not self._try_recover(now):
            self._warn_stuck(now, "recovery blocked by the dwell time or a future-dated recovery")
            return []
        bars = self._bar_producer.seal_through(now)
        self._publish_bars(bars)
        for frequency in self._frequencies:
            self._publish_watermark(frequency, now)
        return bars

    def retire(self, instrument_id: str, now: datetime) -> None:
        """Mark every stream of ``instrument_id`` retired; it produces no more
        bars."""
        self._writer.require_running()
        self._writer.verify_shard_unmoved("before retiring")
        for stream in self._streams:
            if stream.instrument_id != instrument_id or stream in self._retired:
                continue
            self._writer.publish(
                bar_subject(stream),
                partial(
                    self._publisher.publish_retired,
                    StreamRetired(stream=stream, retired_at=now, producer_epoch=self._epoch),
                ),
            )
            self._retired.add(stream)
        self._evict(instrument_id)

    def add_instrument(self, instrument_id: str, frequencies: list[str], now: datetime) -> None:
        """Declare one more instrument of a running producer and claim its streams."""
        self._writer.require_running()
        shown = safe_log_text(instrument_id)
        if feed_of(instrument_id) != self._feed:
            raise ValueError(f"{shown} is not on feed {self._feed!r}")
        if shard_of(instrument_id, self._shard_count) != self._shard_index:
            raise ValueError(f"{shown} does not belong to shard {self._shard_index}")
        if (
            instrument_id in self._declared_instruments
            or instrument_id in self._retired_instruments
        ):
            raise ValueError(f"{shown} is already declared or retired on this producer")
        if not frequencies:
            raise ValueError(f"{shown}: needs at least one frequency")
        unknown = [freq for freq in frequencies if freq not in FREQUENCY_MAP]
        if unknown:
            raise ValueError(f"{shown}: unknown frequencies {safe_log_text(str(unknown))}")
        streams = [StreamKey(instrument_id, FREQUENCY_MAP[freq].value) for freq in frequencies]
        if len(set(streams)) != len(streams):
            raise ValueError(
                f"{shown}: frequencies {safe_log_text(str(frequencies))} repeat a stream"
            )
        unpublished = [s for s in streams if Frequency(s.frequency) not in self._frequencies]
        if unpublished:
            raise ValueError(f"{shown}: {unpublished} have no watermark on this shard")
        # The future-bar check for ALL streams runs before the first claim, so that refusal leaves
        # the declared set, the stream maps and the writer's owned set unchanged. add_stream still
        # runs, per stream, verify_shard_unmoved, the retired check and the epoch fence: a failure
        # of those on stream 2 or later (another writer moved the shard, a retired or
        # higher-epoch subject) latches the writer loudly and ends the producer, with the earlier
        # streams already claimed, appended and the instrument not declared.
        self._writer.refuse_future_bars_for(streams, now)
        for stream in streams:
            self._writer.add_stream(stream, now)
            self._streams.append(stream)
            self._streams_by_instrument[instrument_id].append(
                (stream, FREQUENCY_DELTAS[Frequency(stream.frequency)])
            )
        self._join(streams, now)
        self._frequencies_by_instrument[instrument_id] = list(frequencies)
        self._declared_instruments.add(instrument_id)

    def _new_fold(self) -> BarDataProducer:
        return BarDataProducer(
            instrument_ids=list(self._frequencies_by_instrument),
            primary_frequency=self._primary_frequency,
            frequencies_by_instrument=self._frequencies_by_instrument,
            sealing_delay_seconds_by_prefix={f"{self._feed}:": BUCKET_HOLD_SECONDS},
        )

    def _join(self, streams: list[StreamKey], now: datetime) -> None:
        """Start observing ``streams`` at ``now``; a bucket that began earlier is partial."""
        for stream in streams:
            self._joined_at[stream] = now
            delta = FREQUENCY_DELTAS[Frequency(stream.frequency)]
            start = bucket_start_for_timestamp(now, delta)
            if start < now:
                self._needed_fills.append(NeededFillRange(stream, start, start + delta))
                self._partial_buckets_total += 1
                logger.info(
                    "bar_log_partial_bucket_dropped",
                    extra={
                        "stream": str(stream),
                        "fill_start": start.isoformat(),
                        "fill_end": (start + delta).isoformat(),
                    },
                )

    def _evict(self, instrument_id: str) -> None:
        self._retired_instruments.add(instrument_id)
        self._streams_by_instrument.pop(instrument_id, None)
        self._bar_producer.evict_instrument(instrument_id)
        self._frequencies_by_instrument.pop(instrument_id, None)

    def _is_behind_published_bars(self, event: MarketEvent) -> bool:
        """Every stream of the instrument already published a bar at or after this trade's bucket.

        Such a trade can only rebuild bars the stream holds (a venue replay after a restart). A
        trade a stream has NOT published past is still folded: the stream that has would drop
        its rebuilt bar in ``_publish_bars``.
        """
        streams = self._streams_by_instrument[event.instrument_id]
        return bool(streams) and all(
            stream in self._last_start
            and self._last_start[stream] >= bucket_start_for_timestamp(event.timestamp, delta)
            for stream, delta in streams
        )

    def _quarantine(self, event: MarketEvent, reason: PrintQuarantineReason) -> None:
        self._quarantined[reason] += 1
        count = self._quarantined[reason]
        if count > QUARANTINE_LOG_FIRST_PER_REASON and count % QUARANTINE_LOG_EVERY:
            return
        logger.warning(
            "bar_log_event_quarantined",
            extra={
                "reason": reason.value,
                "reason_count": count,
                "instrument_id": safe_log_text(event.instrument_id),
                "event_id": safe_log_text(event.event_id),
            },
        )

    def _report_quarantine(self) -> None:
        """The `shared_bar_producer_status` event the quarantine alerts read (name is their
        contract)."""
        total = sum(self._quarantined.values())
        late = self._bar_producer.late_trades_rejected
        late_total = self._late_trades_rejected_prior + late
        latched = self._writer.latched_by_reason
        latched_total = sum(latched.values())
        epoch_rises = self._writer.epoch_rises
        dead_after_publish_blocks = self._writer.dead_after_publish_blocks
        counters = (
            total,
            late,
            late_total,
            latched_total,
            epoch_rises,
            dead_after_publish_blocks,
            self._partial_buckets_total,
            self._restart_gaps_total,
        )
        if (
            counters == self._reported_quarantine
            and self._dropped_replayed_bars == self._reported_dropped_replayed_bars
        ):
            return
        self._reported_quarantine = counters
        self._reported_dropped_replayed_bars = self._dropped_replayed_bars
        logger.warning(
            "shared_bar_producer_status",
            extra={
                "late_trades_rejected": late,
                "late_trades_rejected_total": late_total,
                "dropped_replayed_bars": self._dropped_replayed_bars,
                "quarantined_total": total,
                "quarantined_by_reason": {r.value: n for r, n in self._quarantined.items()},
                "producer_latched_total": latched_total,
                "producer_latched_by_reason": {r.value: n for r, n in latched.items()},
                "producer_epoch_rises_total": epoch_rises,
                "dead_after_publish_block_total": dead_after_publish_blocks,
                "gapped": self.gapped,
                "gap_causes": list(self.gap_causes),
                "partial_buckets_total": self._partial_buckets_total,
                "restart_gaps_total": self._restart_gaps_total,
            },
        )

    def _evidence_fresh(self, now: datetime) -> bool:
        age = (now - self._last_evidence).total_seconds()
        return 0 <= age <= FEED_MAX_SILENCE_SECONDS  # evidence from the future is stale

    def _is_fresh(self, now: datetime) -> bool:
        return self._feed_health.is_alive(now) and self._evidence_fresh(now)

    def _observe(self, now: datetime) -> bool:
        """Record evidence the feed lives; a feed returning from an outage starts a new epoch."""
        if not self._feed_health.is_alive(now):
            self._declare_dead(now, connection_alive=False)
            return False
        fresh = self._evidence_fresh(now)
        if not fresh:
            # before the recovery's epoch bump
            self._log_dead_after_publish_block(now, connection_alive=True)
        if (self._dead or not fresh) and not self._try_recover(now):
            self._declare_dead(now, connection_alive=True)
            return False
        self._last_evidence = now
        self._writer.take_longest_publish_seconds()  # a block is measured from the last evidence
        return True

    def _declare_dead(self, now: datetime, *, connection_alive: bool | None = None) -> None:
        """Latch ``_dead``; the first trip logs whether the connection still lived (a stalled
        producer thread) or had gone silent (the venue), the fact that names the cause."""
        if not self._dead:
            alive = (
                self._feed_health.is_alive(now) if connection_alive is None else connection_alive
            )
            logger.warning(
                "bar_log_feed_dead",
                extra={
                    "shard": self._shard_index,
                    "epoch": self._epoch,
                    "connection_alive": alive,
                    "evidence_age_seconds": (now - self._last_evidence).total_seconds(),
                },
            )
        self._dead = True

    def _log_dead_after_publish_block(
        self, now: datetime, *, connection_alive: bool | None = None
    ) -> None:
        """Log ``bar_log_feed_dead_after_publish_block``: the connection lives and the evidence was
        fresh until a publish blocked this thread past the silence limit (not a dead venue)."""
        if self._dead:  # this trip was already judged
            return
        blocked = self._writer.take_longest_publish_seconds()
        age = (now - self._last_evidence).total_seconds()
        alive = self._feed_health.is_alive(now) if connection_alive is None else connection_alive
        if (
            not alive
            or blocked < PUBLISH_BLOCK_MIN_SECONDS
            or not 0 <= age - blocked <= FEED_MAX_SILENCE_SECONDS
        ):
            return
        self._writer.announce_dead_after_publish_block(blocked, age, FEED_MAX_SILENCE_SECONDS)

    def _recovery_blocked(self, now: datetime) -> bool:
        return bool(
            self._recovery_times
            and (now - self._recovery_times[-1]).total_seconds() < MIN_RECOVERY_DWELL_SECONDS
        )

    def _try_recover(self, now: datetime) -> bool:
        """Start a new epoch after an outage; ``False`` while a recent recovery blocks it."""
        if self._recovery_blocked(now):
            return False
        if len(self._recovery_times) == MAX_RECOVERIES_PER_WINDOW and (
            (now - self._recovery_times[0]).total_seconds() < RECOVERY_WINDOW_SECONDS
        ):
            failure = SharedBarError(
                f"feed flapping: {MAX_RECOVERIES_PER_WINDOW} recoveries within "
                f"{RECOVERY_WINDOW_SECONDS:.0f}s on shard {self._shard_index}"
            )
            self._writer.latch(failure, "recovery", LatchReason.FLAPPING)
            raise failure
        self._writer.verify_shard_unmoved("during the outage")
        previous = max(
            (w.heartbeat_at for w in self._writer.watermarks.values()),
            default=self._last_evidence,
        )
        gap = RestartGap(
            shard_index=self._shard_index,
            previous_epoch=self._epoch,
            new_epoch=self._epoch + 1,
            gap_start=min(previous, now),
            gap_end=now,
        )
        self._writer.bump_epoch()
        self._mark_gap_in_streams(gap)
        self._late_trades_rejected_prior += self._bar_producer.late_trades_rejected
        self._bar_producer = self._new_fold()
        self._join([s for s in self._streams if s not in self._retired], now)
        self._seen_prints.clear()  # the venue replays what the dropped fold held
        self._dead = False
        self._gaps.append(gap)
        self._recovery_times.append(now)
        self._recovery_count += 1
        self._log_gap(gap)
        return True

    def _mark_gap_in_streams(self, gap: RestartGap) -> None:
        """Publish the outage on every live bar subject as a claim of the new epoch carrying
        ``gap_start``, so a consumer replaying across the epoch change reads the interval. Each
        claim is fenced by the writer's own token; a refusal latches the producer."""
        for stream in self._streams:
            if stream not in self._retired:
                claim = StreamClaim(
                    stream=stream,
                    claimed_at=gap.gap_end,
                    producer_epoch=gap.new_epoch,
                    gap_start=gap.gap_start,
                )
                self._writer.publish(
                    bar_subject(stream), partial(self._publisher.claim_bar_stream, claim)
                )

    def _warn_stuck(self, now: datetime, reason: str) -> None:
        last = self._last_stuck_warning
        if last is None or not 0 <= (now - last).total_seconds() < STUCK_WARNING_INTERVAL_SECONDS:
            self._last_stuck_warning = now
            logger.warning(
                "bar_log_producer_stuck_dead",
                extra={"shard": self._shard_index, "reason": reason, "epoch": self._epoch},
            )

    def _log_gap(self, gap: RestartGap) -> None:
        self._restart_gaps_total += 1
        self._writer.announce_takeover(
            gap.previous_epoch,
            gap.gap_start,
            sum(1 for stream in self._streams if stream not in self._retired),
        )
        logger.warning(
            "bar_log_restart_gap",
            extra={
                "shard": gap.shard_index,
                "previous_epoch": gap.previous_epoch,
                "new_epoch": gap.new_epoch,
                "gap_start": None if gap.gap_start is None else gap.gap_start.isoformat(),
                "gap_end": gap.gap_end.isoformat(),
            },
        )

    def _publish_bars(self, bars: list[Bar]) -> None:
        if bars:
            self._writer.verify_shard_unmoved("before publishing bars")
        by_stream: dict[StreamKey, list[Bar]] = defaultdict(list)
        for bar in bars:
            by_stream[StreamKey(bar.instrument_id, bar.frequency.value)].append(bar)
        for stream, stream_bars in by_stream.items():
            if stream in self._retired:
                failure = SharedBarError(f"{stream} is retired but produced a bar")
                self._writer.latch(failure, bar_subject(stream))
                raise failure
            stream_bars.sort(key=lambda b: b.timestamp)
            for bar in stream_bars:
                if bar.timestamp < self._joined_at[stream]:
                    self._dropped_partial_bars += 1
                    continue
                last_start = self._last_start.get(stream)
                if last_start is not None and bar.timestamp <= last_start:
                    self._drop_replayed_bar(stream, bar, last_start)
                    continue
                seq = self._last_seq.get(stream, 0) + 1
                record = SealedBarRecord.from_bar(
                    bar, seq=seq, producer_epoch=self._epoch, fold_version=BAR_FOLD_VERSION
                )
                self._writer.publish(
                    bar_subject(stream), partial(self._publisher.publish_bar, record)
                )
                self._last_seq[stream] = seq
                self._last_start[stream] = bar.timestamp

    def _drop_replayed_bar(self, stream: StreamKey, bar: Bar, last_start: datetime) -> None:
        """A rebuilt bar for a bucket the stream already holds is
        counted and dropped, never fatal.
        """
        first_of_episode = self._dropped_replayed_bars == self._reported_dropped_replayed_bars
        self._dropped_replayed_bars += 1
        if first_of_episode:
            logger.warning(
                "bar_log_replayed_bar_dropped",
                extra={
                    "stream": str(stream),
                    "bar_start": bar.timestamp.isoformat(),
                    "last_published_start": last_start.isoformat(),
                    "dropped": self._dropped_replayed_bars,
                },
            )

    def _publish_watermark(self, frequency: Frequency, now: datetime) -> None:
        closed_through = bucket_start_for_timestamp(
            now - timedelta(seconds=BUCKET_HOLD_SECONDS), FREQUENCY_DELTAS[frequency]
        )
        self._writer.publish_watermark(
            frequency, closed_through, now, fold=FoldStamp(BAR_FOLD_VERSION)
        )
