"""One partition's read of a shared subscription; the demux owns the subscription's
close."""

from __future__ import annotations

from typing import Mapping

from rivus.core.market_data.bar_stream.bar.stream_demux import BarStreamDemux
from rivus.core.market_data.bar_stream.stream.entry import StreamEntry
from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.stream.status import StreamStatus


class BarStreamPartitionView:
    def __init__(
        self, demux: BarStreamDemux, partition: int, statuses: Mapping[StreamKey, StreamStatus]
    ) -> None:
        self._demux = demux
        self._partition = partition
        self._statuses = statuses

    @property
    def statuses(self) -> Mapping[StreamKey, StreamStatus]:
        return self._statuses

    def next_entries(self, max_wait_seconds: float) -> tuple[StreamEntry, ...]:
        return self._demux.pull(self._partition, max_wait_seconds)

    def close(self) -> None:
        """The partitioned client closes the one underlying subscription; a view holds none."""
