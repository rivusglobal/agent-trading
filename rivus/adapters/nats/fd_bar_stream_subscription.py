"""An open read of the bar stream through the inherited socketpair
(``BarStreamSubscription`` for the sandboxed child).

The contract forbids ``()`` while history is in flight, so until the parent's
CAUGHT_UP frame a call waits up to the feeds' catch-up bound (counted from open) and
raises if the parent said nothing. EOF is the parent's death and raises.
"""

from __future__ import annotations

import selectors
import socket
import time
from functools import partial
from typing import Mapping, Optional

from rivus.core.market_data.bar_stream.bar.errors import BarStreamWireError
from rivus.core.market_data.bar_stream.bar.stream_frame import (
    BarStreamFrame,
    CaughtUpFrame,
    EntryFrame,
    FailureFrame,
)
from rivus.core.market_data.bar_stream.bar.stream_frame_codec import read_frame, write_frame
from rivus.core.market_data.bar_stream.constant import (
    BAR_STREAM_MAX_ENTRIES_PER_READ,
    BAR_STREAM_WRITE_TIMEOUT_SECONDS,
)
from rivus.core.market_data.bar_stream.shared.errors import SharedBarError
from rivus.core.market_data.bar_stream.stream.entry import StreamEntry
from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.stream.status import StreamStatus


def socket_recv(sock: socket.socket, count: int, timeout: Optional[float]) -> bytes:
    sock.settimeout(timeout)
    return sock.recv(count)


def socket_readable(sock: socket.socket, wait_seconds: Optional[float]) -> bool:
    with selectors.DefaultSelector() as selector:
        selector.register(sock, selectors.EVENT_READ)
        return bool(selector.select(wait_seconds))


def socket_send_all(sock: socket.socket, data: bytes) -> None:
    sock.settimeout(BAR_STREAM_WRITE_TIMEOUT_SECONDS)
    sock.sendall(data)


def read_socket_frame(
    sock: socket.socket, wait_seconds: Optional[float]
) -> Optional[BarStreamFrame]:
    return read_frame(partial(socket_recv, sock), partial(socket_readable, sock), wait_seconds)


def write_socket_frame(sock: socket.socket, frame: BarStreamFrame) -> None:
    write_frame(partial(socket_send_all, sock), frame)


class FdBarStreamSubscription:
    def __init__(
        self,
        sock: socket.socket,
        statuses: Mapping[StreamKey, StreamStatus],
        catch_up_seconds: float,
    ) -> None:
        self._sock = sock
        self._statuses = dict(statuses)
        self._catch_up_deadline = time.monotonic() + catch_up_seconds
        self._caught_up = False
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def statuses(self) -> Mapping[StreamKey, StreamStatus]:
        return self._statuses

    def next_entries(self, max_wait_seconds: float) -> tuple[StreamEntry, ...]:
        """Any failure closes the pipe: a frame may be half read, so it is never read again."""
        try:
            return self._read(max_wait_seconds)
        except BaseException:
            self._sock.close()
            raise

    def _read(self, max_wait_seconds: float) -> tuple[StreamEntry, ...]:
        entries: list[StreamEntry] = []
        wait = max_wait_seconds
        while len(entries) < BAR_STREAM_MAX_ENTRIES_PER_READ:
            if not entries and not self._caught_up:
                wait = max(wait, self._catch_up_deadline - time.monotonic())
            frame = read_socket_frame(self._sock, wait)
            if frame is None:
                if entries or self._caught_up:
                    break
                raise SharedBarError("the parent delivered no retained history within the bound")
            wait = 0.0
            if isinstance(frame, EntryFrame):
                entries.append(frame.entry)
            elif isinstance(frame, CaughtUpFrame) and not self._caught_up:
                self._caught_up = True
            elif isinstance(frame, FailureFrame):
                raise SharedBarError(f"the parent's bar stream read failed: {frame.message}")
            else:
                raise BarStreamWireError(f"unexpected {frame.kind.name} frame after open")
        return tuple(entries)

    def close(self) -> None:
        """End this subscription; the pipe stays open for the subscriber's next ``open``."""
        self._closed = True
