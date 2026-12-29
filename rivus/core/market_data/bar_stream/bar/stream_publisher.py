"""The producing side of a bar stream, broker-agnostic.

``expected_last_seq`` is the writer fence: exactly the token the previous publish to
that subject returned (``0`` if never written), never skippable or computed; a
mismatch raises ``WriterFencedError``. Every method returns the new token.
"""

from __future__ import annotations

from typing import Optional, Protocol

from rivus.core.market_data.bar_stream.feed.types import FeedWatermark
from rivus.core.market_data.bar_stream.shared.bar_record import SealedBarRecord
from rivus.core.market_data.bar_stream.stream.entry import StreamEntry
from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.stream.retired import StreamRetired
from rivus.core.market_data.bar_stream.stream.types import StreamClaim


class BarStreamPublisher(Protocol):
    def publish_bar(self, record: SealedBarRecord, *, expected_last_seq: int) -> int: ...

    def publish_retired(self, retired: StreamRetired, *, expected_last_seq: int) -> int: ...

    def publish_watermark(self, watermark: FeedWatermark, *, expected_last_seq: int) -> int: ...

    def claim_bar_stream(self, claim: StreamClaim, *, expected_last_seq: int) -> int:
        """Publish ``claim`` on the stream's bar subject, advancing its writer fence without a
        bar. A successor claims every stream it will write before it publishes a bar, so a stale
        predecessor holding the old position token is fenced even on a stream the successor has
        not written yet. Returns the new position token."""
        ...

    def last_bar_position(self, stream: StreamKey) -> int:
        """Position token of the last entry (bar or retirement) on the stream's subject, ``0``
        if never written. The value to pass as ``expected_last_seq`` to continue the subject."""
        ...

    def last_bar_entry(self, stream: StreamKey) -> tuple[int, Optional[StreamEntry]]:
        """``(position, entry)`` of the last entry on the bar subject, ``(0, None)`` if never
        written.

        The entry may be a bar, retirement or claim; only a bar carries ``seq`` and
        ``start``, so a successor finding a claim reads back to the last bar.
        """
        ...

    def bar_entry_before(
        self, stream: StreamKey, position: int
    ) -> tuple[int, Optional[StreamEntry]]:
        """``(position, entry)`` of the last entry on the stream's bar subject at a position
        below ``position``, ``(0, None)`` if there is none. A successor that finds a claim last
        walks back with this to the last bar. Walk only below a position ``last_bar_entry`` has
        returned."""
        ...

    def last_watermark_entry(
        self, feed: str, frequency: str, shard_index: int
    ) -> tuple[int, Optional[StreamEntry]]:
        """Like ``last_bar_entry`` for one shard's watermark subject."""
        ...

    def last_watermark_position(self, feed: str, frequency: str, shard_index: int) -> int:
        """Position token of the last watermark of one shard, ``0`` if never written."""
        ...
