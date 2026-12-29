"""The NATS JetStream implementation of ``BarStreamPublisher``.

* Writes: every publish carries ``Nats-Expected-Last-Subject-Sequence``; JetStream err_code
  10071 (the subject moved) is ``WriterFencedError``. Any other broker error, a timeout
  included, propagates: an unacknowledged publish may or may not have landed, so the writer
  must stop rather than guess. An entry that does not encode is a producer bug and raises
  ``BarStreamDecodeError``; it is never skipped.
* Fail closed: a 10071 is ALWAYS a ``WriterFencedError``. When the broker reports last
  sequence 0 for a token above 0 the subject is empty (retention evicted the writer's last
  message, or the token was never written) and the error is the subclass
  ``WriterFencedAfterEvictionError``, logged as ``bar_log_fence_evicted``. The publish is never
  retried against token 0: a zombie holding the old token is indistinguishable from the live
  sole writer there, so a retry would let the zombie fence the real successor. The recovery is a
  restart, whose ``start()`` reads the empty subject and re-claims from token 0.
* Fence reads (``last_*_position``, ``last_*_entry``) use the stream's ``STREAM.MSG.GET`` API,
  which the stream LEADER answers, never a direct get (any replica may answer that, and a lagging
  replica would hand a successor a stale fence token). One round trip per call; nothing cached.
* ``bar_entry_before`` is a history walk below a position already read from the leader, so it
  uses a direct ``multi_last`` get bounded by ``up_to_seq`` (nats-server 2.11+). A lagging
  replica could answer "no bar" there, so construction refuses any stream with more than one
  replica. That is a stopgap: the proper fix (R3) is to carry the previous bar's ``seq`` and
  start in ``StreamClaim``, so a successor never needs the walk. Migrating a stream from 1 to 3
  replicas therefore needs R3 first.
The caller owns the connection and loop; no credential is taken here.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Coroutine
from typing import Any, Optional, TypeVar

from nats.errors import NoRespondersError
from nats.js.errors import APIError, NotFoundError

from rivus.core.market_data.bar_stream.bar.stream_subject import (
    bar_subject,
    feed_of,
    watermark_subject,
)
from rivus.core.market_data.bar_stream.broker.loop_runner import NatsLoopRunner
from rivus.core.market_data.bar_stream.broker.types import (
    NatsBarStreamPublisherConfig,
    NatsConnection,
)
from rivus.core.market_data.bar_stream.constant import (
    NATS_DIRECT_GET_SUFFIX,
    NATS_ERR_WRONG_LAST_SEQUENCE,
    NATS_EXPECTED_LAST_SUBJECT_SEQUENCE_HEADER,
    NATS_HEADER_SEQUENCE,
    NATS_HEADER_SUBJECT,
    NATS_RUN_SLACK_SECONDS,
    NATS_STATUS_HEADER,
    NATS_STATUS_NOT_FOUND,
    NATS_WRONG_LAST_SEQUENCE_PATTERN,
    UNASSIGNED_STREAM_SEQ,
)
from rivus.core.market_data.bar_stream.errors import (
    WriterFencedAfterEvictionError,
    WriterFencedError,
)
from rivus.core.market_data.bar_stream.feed.types import FeedWatermark
from rivus.core.market_data.bar_stream.shared.bar_producer_constant import MAX_LOG_DETAIL_CHARS
from rivus.core.market_data.bar_stream.shared.bar_record import SealedBarRecord
from rivus.core.market_data.bar_stream.shared.errors import SharedBarError
from rivus.core.market_data.bar_stream.stream.entry import (
    BarEntry,
    ClaimEntry,
    RetiredEntry,
    StreamEntry,
    WatermarkEntry,
)
from rivus.core.market_data.bar_stream.stream.entry_codec import decode_entry, encode_entry
from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.stream.retired import StreamRetired
from rivus.core.market_data.bar_stream.stream.types import StreamClaim
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.errors.code import stored_class_name

logger = logging.getLogger(__name__)

T = TypeVar("T")


class NatsBarStreamPublisher:
    _fenced_total = 0  # class-level zero: an instance made without __init__ (tests) still counts

    def __init__(
        self,
        runner: NatsLoopRunner,
        connection: NatsConnection,
        config: NatsBarStreamPublisherConfig,
    ) -> None:
        self._runner = runner
        self._connection = connection
        self._config = config
        for stream in sorted(set(config.stream_for_feed.values())):
            self._run(self._require_single_replica(stream))

    @property
    def publisher_fenced_total(self) -> int:
        """Plain fences (err_code 10071 with a non-empty subject) this publisher has met."""
        return self._fenced_total

    async def _require_single_replica(self, stream: str) -> None:
        try:
            info = await self._connection.jetstream.stream_info(stream)
        except (TimeoutError, NotFoundError, NoRespondersError) as exc:
            raise SharedBarError(
                f"{stream}: STREAM.INFO.{stream} did not answer ({stored_class_name(exc)}); the "
                "stream does not exist or the producer account lacks publish permission on "
                f"$JS.API.STREAM.INFO.{stream}"
            ) from exc
        if info.config.num_replicas != 1:
            raise SharedBarError(
                f"{stream} has {info.config.num_replicas} replicas; the bar stream walk-back reads "
                "a replica and may answer 'no bar' while lagging, so the publisher needs "
                "exactly one replica until StreamClaim carries the previous bar's seq and "
                "start (R3)"
            )

    def publish_bar(self, record: SealedBarRecord, *, expected_last_seq: int) -> int:
        subject = bar_subject(record.stream)
        entry = BarEntry(subject, UNASSIGNED_STREAM_SEQ, record)
        return self._publish(feed_of(record.instrument_id), entry, expected_last_seq)

    def publish_retired(self, retired: StreamRetired, *, expected_last_seq: int) -> int:
        subject = bar_subject(retired.stream)
        entry = RetiredEntry(subject, UNASSIGNED_STREAM_SEQ, retired)
        return self._publish(feed_of(retired.stream.instrument_id), entry, expected_last_seq)

    def claim_bar_stream(self, claim: StreamClaim, *, expected_last_seq: int) -> int:
        subject = bar_subject(claim.stream)
        entry = ClaimEntry(subject, UNASSIGNED_STREAM_SEQ, claim)
        return self._publish(feed_of(claim.stream.instrument_id), entry, expected_last_seq)

    def publish_watermark(self, watermark: FeedWatermark, *, expected_last_seq: int) -> int:
        subject = watermark_subject(watermark.feed, watermark.frequency, watermark.shard_index)
        entry = WatermarkEntry(subject, UNASSIGNED_STREAM_SEQ, watermark)
        return self._publish(watermark.feed, entry, expected_last_seq)

    def _publish(self, feed: str, entry: StreamEntry, expected_last_seq: int) -> int:
        if expected_last_seq < 0:  # a None token is a TypeError here, never a skipped fence
            raise ValueError(f"expected_last_seq must be a position token, got {expected_last_seq}")
        payload = encode_entry(entry)
        return self._run(
            self._publish_async(self._stream(feed), entry.subject, payload, expected_last_seq)
        )

    async def _publish_async(
        self, stream: str, subject: str, payload: bytes, expected_last_seq: int
    ) -> int:
        fence_message: str
        fence_broker_last_seq: int
        try:
            return await self._send(stream, subject, payload, expected_last_seq)
        except APIError as exc:
            if exc.err_code != NATS_ERR_WRONG_LAST_SEQUENCE:
                raise
            matched = re.search(NATS_WRONG_LAST_SEQUENCE_PATTERN, str(exc.description))
            if matched is None:
                raise SharedBarError(
                    f"{safe_log_text(subject)}: unreadable wrong-last-sequence reply: "
                    f"{safe_log_text(str(exc.description), MAX_LOG_DETAIL_CHARS)}"
                ) from None
            message = (
                f"{safe_log_text(subject)}: writer expected last seq {expected_last_seq}; "
                f"{safe_log_text(str(exc.description), MAX_LOG_DETAIL_CHARS)}"
            )
            broker_last_seq = int(matched.group(1))
            if broker_last_seq == 0 and expected_last_seq:
                logger.warning(
                    "bar_log_fence_evicted",
                    extra={"subject": subject, "expected_last_seq": expected_last_seq},
                )
                raise WriterFencedAfterEvictionError(
                    f"{message}; the subject is empty (retention evicted the writer's last "
                    "message or the token was never written). Restart the producer: "
                    "start() re-claims from the empty subject"
                ) from None
            self._fenced_total += 1
            fence_message = message
            fence_broker_last_seq = broker_last_seq
        logger.error(
            "bar_log_writer_fenced",
            extra={
                "subject": subject,
                "expected_last_seq": expected_last_seq,
                "broker_last_seq": fence_broker_last_seq,
                "err_code": NATS_ERR_WRONG_LAST_SEQUENCE,
            },
        )
        raise WriterFencedError(fence_message) from None

    async def _send(self, stream: str, subject: str, payload: bytes, expected_last_seq: int) -> int:
        headers = {NATS_EXPECTED_LAST_SUBJECT_SEQUENCE_HEADER: str(expected_last_seq)}
        ack = await self._connection.jetstream.publish(
            subject,
            payload,
            timeout=self._config.timeout_seconds,
            stream=stream,
            headers=headers,
        )
        return int(ack.seq)

    def last_bar_position(self, stream: StreamKey) -> int:
        return self._last_position(feed_of(stream.instrument_id), bar_subject(stream))

    def last_watermark_position(self, feed: str, frequency: str, shard_index: int) -> int:
        return self._last_position(feed, watermark_subject(feed, frequency, shard_index))

    def last_bar_entry(self, stream: StreamKey) -> tuple[int, Optional[StreamEntry]]:
        return self._last_entry(feed_of(stream.instrument_id), bar_subject(stream))

    def last_watermark_entry(
        self, feed: str, frequency: str, shard_index: int
    ) -> tuple[int, Optional[StreamEntry]]:
        return self._last_entry(feed, watermark_subject(feed, frequency, shard_index))

    def _last_position(self, feed: str, subject: str) -> int:
        position, _ = self._read_last(feed, subject)
        return position

    def _last_entry(self, feed: str, subject: str) -> tuple[int, Optional[StreamEntry]]:
        position, data = self._read_last(feed, subject)
        if position == 0:
            return 0, None
        return position, decode_entry(subject, position, data)

    def _read_last(self, feed: str, subject: str) -> tuple[int, bytes]:
        return self._run(self._read_last_async(self._stream(feed), subject))

    async def _read_last_async(self, stream: str, subject: str) -> tuple[int, bytes]:
        try:
            message = await asyncio.wait_for(
                self._connection.jetstream.get_msg(stream, subject=subject),
                self._config.timeout_seconds,
            )
        except NotFoundError:
            return 0, b""
        if message.subject != subject:
            raise SharedBarError(
                f"{stream} answered {safe_log_text(message.subject)} for a read of "
                f"{safe_log_text(subject)}"
            )
        return int(message.seq), message.data

    def bar_entry_before(
        self, stream: StreamKey, position: int
    ) -> tuple[int, Optional[StreamEntry]]:
        if position <= 1:
            return 0, None
        subject = bar_subject(stream)
        name = self._stream(feed_of(stream.instrument_id))
        return self._run(self._entry_before_async(name, subject, position))

    async def _entry_before_async(
        self, stream: str, subject: str, position: int
    ) -> tuple[int, Optional[StreamEntry]]:
        request = json.dumps({"multi_last": [subject], "up_to_seq": position - 1})
        reply: Any = await self._connection.client.request(
            f"{self._connection.api_prefix}.{NATS_DIRECT_GET_SUFFIX}.{stream}",
            request.encode(),
            timeout=self._config.timeout_seconds,
        )
        headers = reply.headers or {}
        status = headers.get(NATS_STATUS_HEADER)
        if status == NATS_STATUS_NOT_FOUND:
            return 0, None
        if status is not None:
            raise SharedBarError(
                f"{stream} refused a read before {position} of {safe_log_text(subject)}: "
                f"{safe_log_text(status)}"
            )
        if headers.get(NATS_HEADER_SUBJECT) != subject:
            raise SharedBarError(
                f"{stream} answered another subject for a read of {safe_log_text(subject)}"
            )
        raw = headers.get(NATS_HEADER_SEQUENCE)
        if raw is None or not str(raw).isdigit():
            raise SharedBarError(
                f"{stream} answered a read of {safe_log_text(subject)} with sequence {raw!r}"
            )
        found = int(raw)
        if found >= position:
            raise SharedBarError(
                f"{safe_log_text(subject)}: a read below {position} returned position {found}"
            )
        return found, decode_entry(subject, found, reply.data)

    def _stream(self, feed: str) -> str:
        if feed not in self._config.stream_for_feed:
            raise SharedBarError(f"no bar stream is configured for feed {safe_log_text(feed)}")
        return self._config.stream_for_feed[feed]

    def _run(self, coroutine: Coroutine[Any, Any, T]) -> T:
        return self._runner.run(coroutine, self._config.timeout_seconds + NATS_RUN_SLACK_SECONDS)
