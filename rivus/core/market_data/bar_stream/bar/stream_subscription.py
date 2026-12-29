"""An open read of a bar stream, as an iterator.

* ``statuses`` has one entry per requested stream, known at open; a non-``OK`` stream
  delivers nothing.
* Delivers retained bar and retirement entries from ``from_time`` (earlier may also
  arrive), in order per subject, then live.
* The latest watermark of every shard of every requested ``(feed, frequency)`` comes
  first, then later ones.
* ``next_entries`` returns ``()`` on timeout but never for history still in flight: it
  waits at least the catch-up bound (NATS: ``NATS_CATCH_UP_SECONDS`` per feed still
  catching up) and raises ``SharedBarError`` if history cannot arrive.
"""

from __future__ import annotations

from typing import Mapping, Protocol

from rivus.core.market_data.bar_stream.stream.entry import StreamEntry
from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.stream.status import StreamStatus


class BarStreamSubscription(Protocol):
    @property
    def statuses(self) -> Mapping[StreamKey, StreamStatus]: ...

    def next_entries(self, max_wait_seconds: float) -> tuple[StreamEntry, ...]: ...

    def close(self) -> None: ...
