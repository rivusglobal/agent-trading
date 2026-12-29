"""One feed's durable pull slot on its JetStream stream. Runs on the subscriber's loop."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Mapping

from rivus.core.market_data.bar_stream.constant import (
    NATS_CATCH_UP_SECONDS,
    NATS_EXCLUSIVE_RECHECK_SECONDS,
    NATS_FETCH_BATCH,
    NATS_MIN_FETCH_SECONDS,
)
from rivus.core.market_data.bar_stream.shared.bar_record import SealedBarRecord
from rivus.core.market_data.bar_stream.shared.errors import SharedBarError
from rivus.core.market_data.bar_stream.stream.entry import BarEntry, StreamEntry, WatermarkEntry
from rivus.core.market_data.bar_stream.stream.entry_codec import decode_entry
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text

if TYPE_CHECKING:
    from nats.aio.msg import Msg
    from nats.js import JetStreamContext


@dataclass
class NatsFeedReader:
    """``floors`` maps each requested bar subject to its ``from_time``; ``watermark_prefixes`` are
    the covered ``barwm.<feed>.<frequency>.`` prefixes and ``watermark_seqs`` the sequence already
    delivered per watermark subject. The slot filters the whole feed, so unrequested subjects and
    uncovered watermarks are dropped.

    ``backlog`` is the history pending at consumer creation: while any is undelivered a read
    waits (up to ``NATS_CATCH_UP_SECONDS``) and never reports "nothing"; getting none raises.

    The server does not make a bind exclusive, so ``consumer_seq`` must be gapless (a gap means
    another reader or a recreated slot: fail closed); ``created`` is compared after every pull to
    catch a slot recreated before its first read. A reader starved by another gets one grace
    read, then fails. An identical bar repeated on a subject is dropped; same start with
    different content is delivered for the data client to reject.
    State is one record per subject, never per bar.
    """

    stream: str
    created: datetime
    pull: JetStreamContext.PullSubscription
    floors: Mapping[str, datetime]
    watermark_prefixes: frozenset[str]
    watermark_seqs: dict[str, int]
    backlog: int = 0
    consumer_seq: int = 0
    _last_bar: dict[str, SealedBarRecord] = field(default_factory=dict)

    def wait_seconds(self, requested: float) -> float:
        """How long a read may block: the caller's wait, or the catch-up bound while history is
        owed."""
        return max(requested, NATS_CATCH_UP_SECONDS) if self.backlog > 0 else requested

    async def fetch(self, timeout_seconds: float) -> list[StreamEntry]:
        """Wanted entries, or ``[]`` once the stream is caught
        up and nothing arrived in the wait.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.wait_seconds(timeout_seconds)
        # A message missing from a timed-out read arms ONE read past the deadline.
        grace_armed = False
        grace_spent = False
        while True:
            if self.backlog > 0 and loop.time() > deadline and (grace_spent or not grace_armed):
                raise SharedBarError(
                    f"{self.stream}: {self.backlog} retained messages were not delivered "
                    f"within {NATS_CATCH_UP_SECONDS}s of opening"
                )
            try:
                messages = await self.pull.fetch(
                    NATS_FETCH_BATCH,
                    timeout=max(
                        deadline - loop.time(),
                        NATS_EXCLUSIVE_RECHECK_SECONDS if grace_armed else NATS_MIN_FETCH_SECONDS,
                    ),
                )
            except asyncio.TimeoutError:  # nats-py raises the builtin as well as its own subclass
                await self._assert_same_slot()
                if await self._missing_messages():
                    if grace_armed:
                        raise self._other_reader() from None
                    grace_armed = True
                    continue
                grace_spent = grace_armed
                if await self._settle_backlog():
                    continue  # the server still holds some: read again until the deadline
                return []
            grace_spent = grace_armed
            self._assert_contiguous(messages)
            await self._assert_same_slot()
            self.backlog = max(0, self.backlog - len(messages))
            entries: list[StreamEntry] = []
            for message in messages:
                entry = decode_entry(
                    message.subject, message.metadata.sequence.stream, message.data
                )
                if self._wanted(entry):
                    entries.append(entry)
            if entries or self.backlog == 0:
                return entries

    async def _assert_same_slot(self) -> None:
        info = await self.pull.consumer_info()
        if info.created != self.created:
            raise SharedBarError(
                f"{safe_log_text(self.stream)} slot was deleted and recreated since it was bound; "
                "reopen on an unread slot"
            )

    def _assert_contiguous(self, messages: list[Msg]) -> None:
        for message in messages:
            self.consumer_seq += 1
            if message.metadata.sequence.consumer != self.consumer_seq:
                raise self._other_reader()

    def _other_reader(self) -> SharedBarError:
        return SharedBarError(
            f"{safe_log_text(self.stream)} slot was also read by another consumer; "
            "reopen on an unread slot"
        )

    async def _missing_messages(self) -> bool:
        """The server delivered more than this reader received (in flight to it, or taken by
        another reader)."""
        info = await self.pull.consumer_info()
        if info.delivered is None:
            raise SharedBarError(
                f"{safe_log_text(self.stream)} consumer info has no delivered count"
            )
        return info.delivered.consumer_seq > self.consumer_seq

    async def _settle_backlog(self) -> bool:
        """A read timed out: retention may have dropped part of the history owed at open, so ask
        the server what is really pending. True if it still holds some (a message that landed
        meanwhile counts: the caller reads again and the deadline decides, never this call).
        """
        if self.backlog == 0:
            return False
        info = await self.pull.consumer_info()
        if info.num_pending is None:
            raise SharedBarError(f"{safe_log_text(self.stream)} consumer info has no pending count")
        self.backlog = min(self.backlog, info.num_pending)
        return self.backlog > 0

    def _wanted(self, entry: StreamEntry) -> bool:
        if isinstance(entry, WatermarkEntry):
            head, _, _ = entry.subject.rpartition(".")
            if f"{head}." not in self.watermark_prefixes:
                return False
            return entry.stream_seq > self.watermark_seqs.get(entry.subject, 0)
        floor = self.floors.get(entry.subject)
        if floor is None or entry.event_time < floor:
            return False
        if isinstance(entry, BarEntry):
            bar = entry.bar
            if self._last_bar.get(entry.subject) == bar:
                return False
            self._last_bar[entry.subject] = bar
        return True
