"""``BarStreamSubscriber`` for a sandboxed engine child.

The child holds one inherited, already-connected unix stream socket to the trusted parent and
sends exactly one thing down it: the ``SubscriptionRequest``. No broker address, user,
password or CA ever crosses the pipe or sits in the child's env or args; the parent
holds them. There is no "no fd" mode: a missing or invalid descriptor raises, and a client
built on this subscriber never falls back to another bar source.
"""

from __future__ import annotations

import logging
import os
import socket
import stat
import time
from typing import Mapping

from rivus.adapters.nats.fd_bar_stream_subscription import (
    FdBarStreamSubscription,
    read_socket_frame,
    write_socket_frame,
)
from rivus.core.market_data.bar_stream.bar.errors import BarStreamWireError
from rivus.core.market_data.bar_stream.bar.stream_frame import (
    BarStreamFrame,
    CaughtUpFrame,
    EntryFrame,
    FailureFrame,
    RequestFrame,
    StatusesFrame,
)
from rivus.core.market_data.bar_stream.bar.stream_subject import feed_of
from rivus.core.market_data.bar_stream.constant import (
    BAR_STREAM_FD_ENV,
    BAR_STREAM_MAX_FD_DIGITS,
    BAR_STREAM_MIN_FD,
    BAR_STREAM_OPEN_WAIT_SECONDS,
    NATS_CATCH_UP_SECONDS,
    NATS_RUN_SLACK_SECONDS,
)
from rivus.core.market_data.bar_stream.shared.bar_producer_constant import MAX_LOG_DETAIL_CHARS
from rivus.core.market_data.bar_stream.shared.errors import SharedBarError
from rivus.core.market_data.bar_stream.subscription_request import SubscriptionRequest
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text

logger = logging.getLogger(__name__)


class FdBarStreamSubscriber:
    def __init__(
        self,
        sock: socket.socket,
        catch_up_seconds_per_feed: float,
        relay_slack_seconds: float,
    ) -> None:
        self._sock = sock
        self._catch_up_seconds_per_feed = catch_up_seconds_per_feed
        self._relay_slack_seconds = relay_slack_seconds
        self._subscription: FdBarStreamSubscription | None = None

    @classmethod
    def from_environ(cls, environ: Mapping[str, str]) -> FdBarStreamSubscriber:
        """The subscriber over the descriptor the parent named; raises if there is none."""
        if BAR_STREAM_FD_ENV not in environ:
            raise SharedBarError(
                f"{BAR_STREAM_FD_ENV} is not set: no bar stream pipe was inherited"
            )
        return cls.from_fd(_fd_number(environ[BAR_STREAM_FD_ENV]))

    @classmethod
    def from_fd(cls, fd: int) -> FdBarStreamSubscriber:
        if fd < BAR_STREAM_MIN_FD:
            raise SharedBarError(f"bar stream fd {fd} is a standard descriptor")
        try:
            info = os.fstat(fd)
        except OSError as error:
            raise SharedBarError(
                f"bar stream fd {fd} is not open: {safe_log_text(str(error), MAX_LOG_DETAIL_CHARS)}"
            ) from None
        if not stat.S_ISSOCK(info.st_mode):
            raise SharedBarError(f"bar stream fd {fd} is not a socket")
        # dup: this subscriber owns its own descriptor, so closing it never closes the inherited
        # one.
        sock = socket.socket(fileno=os.dup(fd))
        if sock.family != socket.AF_UNIX or sock.type != socket.SOCK_STREAM:
            sock.close()
            raise SharedBarError(f"bar stream fd {fd} is not a unix stream socket")
        return cls(sock, NATS_CATCH_UP_SECONDS, NATS_RUN_SLACK_SECONDS)

    def open(self, request: SubscriptionRequest) -> FdBarStreamSubscription:
        """Send the request and read the statuses; any failure closes the pipe for good.

        One subscription is live per pipe. After the previous one is closed (a rejoin after a
        producer takeover) the same pipe serves the next request: the parent's relay swaps its
        broker subscription, and this side drops what the old one left in flight up to the new
        STATUSES frame.
        """
        previous = self._subscription
        if self._sock.fileno() == -1:
            raise SharedBarError("this bar stream pipe is closed: it failed and is not reopened")
        if previous is not None and not previous.closed:
            raise SharedBarError("this bar stream pipe is already open: close it before reopening")
        try:
            write_socket_frame(self._sock, RequestFrame(request))
            reply = self._read_statuses(skip_stale=previous is not None)
            if isinstance(reply, FailureFrame):
                raise SharedBarError(f"the parent refused the subscription: {reply.message}")
            if not isinstance(reply, StatusesFrame):
                raise BarStreamWireError(f"expected STATUSES, got {reply.kind.name}")
            if set(reply.statuses) != set(request.streams):
                raise BarStreamWireError("the status table does not match the requested streams")
            feeds = {feed_of(stream.instrument_id) for stream in request.streams}
            catch_up = self._catch_up_seconds_per_feed * len(feeds) + self._relay_slack_seconds
            self._subscription = FdBarStreamSubscription(self._sock, reply.statuses, catch_up)
        except BaseException:
            self._sock.close()
            raise
        if previous is not None:
            logger.info("bar_stream_pipe_resubscribed", extra={"streams": len(request.streams)})
        return self._subscription

    def _read_statuses(self, *, skip_stale: bool) -> BarStreamFrame:
        deadline = time.monotonic() + BAR_STREAM_OPEN_WAIT_SECONDS
        while True:
            reply = read_socket_frame(self._sock, max(deadline - time.monotonic(), 0.0))
            if reply is None:
                raise SharedBarError("the parent did not answer the subscription request in time")
            if skip_stale and isinstance(reply, (EntryFrame, CaughtUpFrame)):
                continue
            return reply


def _fd_number(raw: str) -> int:
    if not raw.isascii() or not raw.isdigit() or len(raw) > BAR_STREAM_MAX_FD_DIGITS:
        raise SharedBarError(f"{BAR_STREAM_FD_ENV}={raw!r} is not a file descriptor number")
    return int(raw)
