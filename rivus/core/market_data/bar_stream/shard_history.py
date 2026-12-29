"""What a successor producer learns about the shard it takes over, from the LAST entry of
each subject (fixed reads, survives retention). A claim tail is walked back to the last
bar, since only bars carry ``seq`` and ``start``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, Sequence

from rivus.core.market_data.bar_stream.bar.stream_publisher import BarStreamPublisher
from rivus.core.market_data.bar_stream.bar.stream_subject import bar_subject, watermark_subject
from rivus.core.market_data.bar_stream.constant import (
    MAX_HEARTBEAT_FUTURE_SKEW_SECONDS,
    NO_WATERMARK_TIME,
)
from rivus.core.market_data.bar_stream.feed.types import FeedWatermark
from rivus.core.market_data.bar_stream.shared.errors import SharedBarError
from rivus.core.market_data.bar_stream.stream.entry import (
    BarEntry,
    ClaimEntry,
    RetiredEntry,
    WatermarkEntry,
)
from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.tick.producer_constant import MAX_CLAIM_WALK_STEPS
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text


@dataclass(frozen=True)
class ShardHistory:
    epoch: int
    last_heartbeat: Optional[datetime]
    last_seq: dict[StreamKey, int]
    last_start: dict[StreamKey, datetime]
    retired: frozenset[StreamKey]
    # Position of the last entry of every bar and watermark subject: the writer fence tokens,
    # read together with the entries above so they describe the same moment.
    positions: dict[str, int]
    # The last real watermark of each frequency (``Frequency.value`` -> watermark); a claim-only
    # watermark (``sealed_through == NO_WATERMARK_TIME``) is not one.
    watermarks: dict[str, FeedWatermark]

    def takeover_gap_start(
        self, now: datetime, *, data_horizon: bool = False
    ) -> Optional[datetime]:
        """The interval start a takeover's claims carry: the predecessor's last heartbeat
        (``now`` if within skew ahead).

        A heartbeat beyond the skew bound is untrusted: use the earliest ``sealed_through``,
        or ``None`` if that is also ahead (clamping would publish a zero-width gap that
        repairs nothing). ``None`` with no predecessor heartbeat. ``data_horizon`` feeds
        (vendor pollers) always anchor at the earliest ``sealed_through``.
        """
        if self.last_heartbeat is None:
            return None
        if self.last_heartbeat <= now + timedelta(seconds=MAX_HEARTBEAT_FUTURE_SKEW_SECONDS):
            start = min(self.last_heartbeat, now)
            if data_horizon:
                start = min(start, self._earliest_sealed_through())
            return start
        sealed = self._earliest_sealed_through()
        return sealed if sealed <= now else None

    def _earliest_sealed_through(self) -> datetime:
        return min(mark.sealed_through for mark in self.watermarks.values())


def read_shard_history(
    publisher: BarStreamPublisher,
    streams: Sequence[StreamKey],
    feed: str,
    frequencies: Sequence[str],
    shard_index: int,
) -> ShardHistory:
    epoch = 0
    heartbeat: Optional[datetime] = None
    positions: dict[str, int] = {}
    last_seq: dict[StreamKey, int] = {}
    last_start: dict[StreamKey, datetime] = {}
    retired: set[StreamKey] = set()
    watermarks: dict[str, FeedWatermark] = {}
    for stream in streams:
        position, entry = publisher.last_bar_entry(stream)
        positions[bar_subject(stream)] = position
        claims = 0
        while entry is not None:
            if isinstance(entry, ClaimEntry):
                claims += 1
                if claims > MAX_CLAIM_WALK_STEPS:
                    raise SharedBarError(
                        f"{bar_subject(stream)}: more than {MAX_CLAIM_WALK_STEPS} consecutive "
                        "claims before the last bar; refusing to walk further"
                    )
                epoch = max(epoch, entry.claim.producer_epoch)
            elif isinstance(entry, BarEntry):
                bar = entry.bar
                last_seq[stream] = bar.seq
                last_start[stream] = bar.start
                epoch = max(epoch, bar.producer_epoch)
                break
            elif isinstance(entry, RetiredEntry):
                retired.add(stream)
                epoch = max(epoch, entry.retired.producer_epoch)
                break
            else:
                raise SharedBarError(
                    f"{safe_log_text(entry.subject)} holds a {entry.kind.value} entry"
                )
            position, entry = publisher.bar_entry_before(stream, position)
    for frequency in frequencies:
        position, entry = publisher.last_watermark_entry(feed, frequency, shard_index)
        positions[watermark_subject(feed, frequency, shard_index)] = position
        if entry is not None:
            if not isinstance(entry, WatermarkEntry):
                raise SharedBarError(
                    f"{safe_log_text(entry.subject)} holds a {entry.kind.value} entry"
                )
            mark = entry.watermark
            epoch = max(epoch, mark.producer_epoch)
            if mark.sealed_through == NO_WATERMARK_TIME:
                continue  # a claim that asserts nothing: no watermark was ever published
            watermarks[frequency] = mark
            # A claim of a never-alive predecessor has no beat: its carried sealed_through is
            # the latest proof of life, so the gap is over-reported rather than lost.
            beat = (
                mark.sealed_through if mark.heartbeat_at == NO_WATERMARK_TIME else mark.heartbeat_at
            )
            heartbeat = max(heartbeat or beat, beat)
    return ShardHistory(
        epoch=epoch,
        last_heartbeat=heartbeat,
        last_seq=last_seq,
        last_start=last_start,
        retired=frozenset(retired),
        positions=positions,
        watermarks=watermarks,
    )
