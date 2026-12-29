"""An engine's rejoin after a producer takeover reuses its one inherited bar stream pipe."""

from __future__ import annotations

import socket
import threading
import time
from datetime import datetime, timezone

import pytest

from rivus.adapters.nats import fd_bar_stream_subscriber
from rivus.adapters.nats.fd_bar_stream_subscriber import FdBarStreamSubscriber
from rivus.adapters.nats.fd_bar_stream_subscription import (
    read_socket_frame,
    write_socket_frame,
)
from rivus.core.market_data.bar_stream.bar.errors import BarStreamWireError
from rivus.core.market_data.bar_stream.bar.stream_frame import (
    CaughtUpFrame,
    EntryFrame,
    FailureFrame,
    RequestFrame,
    StatusesFrame,
)
from rivus.core.market_data.bar_stream.bar.stream_subject import bar_subject
from rivus.core.market_data.bar_stream.shared.errors import SharedBarError
from rivus.core.market_data.bar_stream.stream.entry import RetiredEntry
from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.stream.retired import StreamRetired
from rivus.core.market_data.bar_stream.stream.start import StreamStart
from rivus.core.market_data.bar_stream.stream.status import StreamStatus
from rivus.core.market_data.bar_stream.subscription_request import SubscriptionRequest

STREAM = StreamKey("okx_perp:AAVE-USDT-SWAP", "1h")
REQUEST = SubscriptionRequest((StreamStart(STREAM, datetime(2026, 12, 11, tzinfo=timezone.utc)),))
WAIT_SECONDS = 5.0
STALE_ENTRY = EntryFrame(
    RetiredEntry(
        bar_subject(STREAM),
        1,
        StreamRetired(STREAM, datetime(2026, 12, 11, tzinfo=timezone.utc), 1),
    )
)


def _relay(sock: socket.socket, answers: int, stale_before_reply: bool) -> threading.Thread:
    """The parent's end: answers each REQUEST with STATUSES, after in-flight leftovers."""

    def serve() -> None:
        for answer in range(answers):
            frame = read_socket_frame(sock, WAIT_SECONDS)
            assert isinstance(frame, RequestFrame)
            if stale_before_reply and answer > 0:
                write_socket_frame(sock, STALE_ENTRY)
                write_socket_frame(sock, CaughtUpFrame())
            write_socket_frame(sock, StatusesFrame({STREAM: StreamStatus.OK}))

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return thread


def test_a_closed_subscription_is_replaced_over_the_same_pipe() -> None:
    engine_end, relay_end = socket.socketpair()
    relay = _relay(relay_end, answers=2, stale_before_reply=True)
    subscriber = FdBarStreamSubscriber(engine_end, 1.0, 1.0)

    first = subscriber.open(REQUEST)
    first.close()
    second = subscriber.open(REQUEST)

    relay.join(WAIT_SECONDS)
    assert second is not first
    assert dict(second.statuses) == {STREAM: StreamStatus.OK}
    relay_end.close()
    engine_end.close()


def test_a_second_open_while_the_first_is_live_is_refused() -> None:
    engine_end, relay_end = socket.socketpair()
    relay = _relay(relay_end, answers=1, stale_before_reply=False)
    subscriber = FdBarStreamSubscriber(engine_end, 1.0, 1.0)
    subscriber.open(REQUEST)

    with pytest.raises(SharedBarError, match="already open"):
        subscriber.open(REQUEST)

    relay.join(WAIT_SECONDS)
    relay_end.close()
    engine_end.close()


def test_a_failed_reopen_closes_the_pipe_for_good() -> None:
    engine_end, relay_end = socket.socketpair()
    relay = _relay(relay_end, answers=1, stale_before_reply=False)
    subscriber = FdBarStreamSubscriber(engine_end, 1.0, 1.0)
    subscriber.open(REQUEST).close()
    relay.join(WAIT_SECONDS)
    relay_end.close()

    with pytest.raises(SharedBarError):
        subscriber.open(REQUEST)
    with pytest.raises(SharedBarError, match="closed"):
        subscriber.open(REQUEST)


def test_a_stale_frame_before_the_first_statuses_is_a_protocol_violation() -> None:
    engine_end, relay_end = socket.socketpair()
    subscriber = FdBarStreamSubscriber(engine_end, 1.0, 1.0)
    write_socket_frame(relay_end, CaughtUpFrame())

    with pytest.raises(BarStreamWireError, match="expected STATUSES"):
        subscriber.open(REQUEST)

    relay_end.close()


def test_a_silent_parent_fails_the_open_within_the_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fd_bar_stream_subscriber, "BAR_STREAM_OPEN_WAIT_SECONDS", 0.2)
    engine_end, relay_end = socket.socketpair()
    subscriber = FdBarStreamSubscriber(engine_end, 1.0, 1.0)

    with pytest.raises(SharedBarError, match="did not answer"):
        subscriber.open(REQUEST)

    relay_end.close()


def test_stale_frames_trickling_past_the_open_deadline_fail_the_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fd_bar_stream_subscriber, "BAR_STREAM_OPEN_WAIT_SECONDS", 0.3)
    engine_end, relay_end = socket.socketpair()

    def serve() -> None:
        for round_ in range(2):
            assert isinstance(read_socket_frame(relay_end, WAIT_SECONDS), RequestFrame)
            if round_ == 0:
                write_socket_frame(relay_end, StatusesFrame({STREAM: StreamStatus.OK}))
        try:
            for _ in range(20):
                write_socket_frame(relay_end, CaughtUpFrame())
                time.sleep(0.05)
            write_socket_frame(relay_end, StatusesFrame({STREAM: StreamStatus.OK}))
        except BarStreamWireError:
            return  # the engine gave up and closed its end

    relay = threading.Thread(target=serve, daemon=True)
    relay.start()
    subscriber = FdBarStreamSubscriber(engine_end, 1.0, 1.0)
    subscriber.open(REQUEST).close()

    with pytest.raises(SharedBarError, match="did not answer"):
        subscriber.open(REQUEST)

    relay.join(WAIT_SECONDS)
    relay_end.close()


def test_a_refusal_after_a_rejoin_still_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fd_bar_stream_subscriber, "BAR_STREAM_OPEN_WAIT_SECONDS", 0.5)
    engine_end, relay_end = socket.socketpair()

    def serve() -> None:
        assert isinstance(read_socket_frame(relay_end, WAIT_SECONDS), RequestFrame)
        write_socket_frame(relay_end, StatusesFrame({STREAM: StreamStatus.OK}))
        assert isinstance(read_socket_frame(relay_end, WAIT_SECONDS), RequestFrame)
        write_socket_frame(relay_end, FailureFrame("takeover refused"))

    relay = threading.Thread(target=serve, daemon=True)
    relay.start()
    subscriber = FdBarStreamSubscriber(engine_end, 1.0, 1.0)
    subscriber.open(REQUEST).close()

    with pytest.raises(SharedBarError, match="takeover refused"):
        subscriber.open(REQUEST)

    relay.join(WAIT_SECONDS)
    relay_end.close()
