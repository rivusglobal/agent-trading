"""One open bar stream subscription shared by the partitions of a mixed-fold engine.

Each feed belongs to one partition (one fold). A partition view returns ``()`` only
when the subscription did, preserving "history in flight is never empty". An entry
for an unread feed raises.
"""

from __future__ import annotations

from typing import Mapping

from rivus.core.market_data.bar_stream.bar.stream_subject import feed_of
from rivus.core.market_data.bar_stream.bar.stream_subscription import BarStreamSubscription
from rivus.core.market_data.bar_stream.shared.errors import SharedBarError
from rivus.core.market_data.bar_stream.stream.entry import (
    BarEntry,
    ClaimEntry,
    StreamEntry,
    WatermarkEntry,
)
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text


def entry_feed(entry: StreamEntry) -> str:
    if isinstance(entry, WatermarkEntry):
        return entry.watermark.feed
    if isinstance(entry, BarEntry):
        return feed_of(entry.bar.instrument_id)
    if isinstance(entry, ClaimEntry):
        return feed_of(entry.claim.stream.instrument_id)
    return feed_of(entry.retired.stream.instrument_id)


class BarStreamDemux:
    def __init__(
        self, inner: BarStreamSubscription, partition_of_feed: Mapping[str, int], partitions: int
    ) -> None:
        self._inner = inner
        self._partition_of_feed = dict(partition_of_feed)
        self._queues: list[list[StreamEntry]] = [[] for _ in range(partitions)]

    def pull(self, partition: int, max_wait_seconds: float) -> tuple[StreamEntry, ...]:
        queue = self._queues[partition]
        while not queue:
            entries = self._inner.next_entries(max_wait_seconds)
            if not entries:
                break
            for entry in entries:
                feed = entry_feed(entry)
                if feed not in self._partition_of_feed:
                    raise SharedBarError(
                        f"{safe_log_text(entry.subject)}: entry for a feed no partition reads"
                    )
                self._queues[self._partition_of_feed[feed]].append(entry)
        taken = tuple(queue)
        queue.clear()
        return taken
