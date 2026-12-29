"""Wire form of the parent-staged bar stream pipe over a length-prefixed frame (byte
transport injected).

One kind byte per body; entry bodies carry the exact ``encode_entry`` bytes; request
and status bodies are JSON. Unknown or duplicate keys, wrong types, unknown kinds,
oversize, truncated or stalled frames and EOF raise ``BarStreamWireError``: the pipe
never ends quietly (the parent's death means stop).
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Callable, Optional, TypeVar

from rivus.core.market_data.bar_stream.bar.errors import BarStreamDecodeError, BarStreamWireError
from rivus.core.market_data.bar_stream.bar.stream_frame import (
    BarStreamFrame,
    CaughtUpFrame,
    EntryFrame,
    FailureFrame,
    RequestFrame,
    StatusesFrame,
)
from rivus.core.market_data.bar_stream.bar.types import BarStreamFrameKind
from rivus.core.market_data.bar_stream.constant import (
    BAR_STREAM_ENTRY_SEQ_BYTES,
    BAR_STREAM_ENTRY_SUBJECT_LENGTH_BYTES,
    BAR_STREAM_FRAME_DEADLINE_SECONDS,
    BAR_STREAM_MAX_FRAME_BYTES,
    BAR_STREAM_MAX_REQUEST_STREAMS,
    MAX_ENTRY_YEAR,
    MAX_SUBJECT_TOKEN_LENGTH,
    MIN_ENTRY_YEAR,
)
from rivus.core.market_data.bar_stream.length_prefixed_frame import (
    LengthPrefixedFrame,
    RecvWithin,
    SendAll,
)
from rivus.core.market_data.bar_stream.shared.bar_producer_constant import MAX_LOG_DETAIL_CHARS
from rivus.core.market_data.bar_stream.stream.entry import StreamEntry
from rivus.core.market_data.bar_stream.stream.entry_codec import decode_entry, encode_entry
from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.stream.start import StreamStart
from rivus.core.market_data.bar_stream.stream.status import StreamStatus
from rivus.core.market_data.bar_stream.subscription_request import SubscriptionRequest
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.errors.code import stored_class_name

_T = TypeVar("_T")
_START_KEYS = frozenset({"instrument_id", "frequency", "from_time"})
_STATUS_KEYS = frozenset({"instrument_id", "frequency", "status"})


def encode_frame(frame: BarStreamFrame) -> bytes:
    kind = bytes([frame.kind.value])
    if isinstance(frame, RequestFrame):
        starts = [
            {
                "instrument_id": start.stream.instrument_id,
                "frequency": start.stream.frequency,
                "from_time": start.from_time.isoformat(),
            }
            for start in frame.request.starts
        ]
        return kind + _json({"starts": starts})
    if isinstance(frame, StatusesFrame):
        statuses = [
            {
                "instrument_id": stream.instrument_id,
                "frequency": stream.frequency,
                "status": status.value,
            }
            for stream, status in frame.statuses.items()
        ]
        return kind + _json({"statuses": statuses})
    if isinstance(frame, EntryFrame):
        subject = frame.entry.subject.encode("utf-8")
        return (
            kind
            + frame.entry.stream_seq.to_bytes(BAR_STREAM_ENTRY_SEQ_BYTES, "big")
            + len(subject).to_bytes(BAR_STREAM_ENTRY_SUBJECT_LENGTH_BYTES, "big")
            + subject
            + encode_entry(frame.entry)
        )
    if isinstance(frame, FailureFrame):
        return kind + frame.message.encode("utf-8")
    return kind


def decode_frame(payload: bytes) -> BarStreamFrame:
    if not payload:
        raise BarStreamWireError("empty frame")
    try:
        kind = BarStreamFrameKind(payload[0])
    except ValueError:
        raise BarStreamWireError(f"unknown frame kind byte {payload[0]}") from None
    body = payload[1:]
    try:
        if kind is BarStreamFrameKind.REQUEST:
            return RequestFrame(_decode_request(body))
        if kind is BarStreamFrameKind.STATUSES:
            return StatusesFrame(_decode_statuses(body))
        if kind is BarStreamFrameKind.ENTRY:
            return EntryFrame(_decode_entry(body))
        if kind is BarStreamFrameKind.FAILURE:
            return FailureFrame(body.decode("utf-8"))
    except BarStreamWireError:
        raise
    except (
        BarStreamDecodeError,
        KeyError,
        TypeError,
        AttributeError,
        RecursionError,
        ValueError,
    ) as error:
        raise BarStreamWireError(
            f"{kind.name} frame: {stored_class_name(error)}: "
            f"{safe_log_text(str(error), MAX_LOG_DETAIL_CHARS)}"
        ) from None
    if body:
        raise BarStreamWireError(f"CAUGHT_UP frame carries {len(body)} unexpected bytes")
    return CaughtUpFrame()


def write_frame(send_all: SendAll, frame: BarStreamFrame) -> None:
    payload = encode_frame(frame)
    if len(payload) > BAR_STREAM_MAX_FRAME_BYTES:
        raise BarStreamWireError(
            f"{frame.kind.name} frame of {len(payload)} bytes exceeds the "
            f"{BAR_STREAM_MAX_FRAME_BYTES} byte cap"
        )
    try:
        LengthPrefixedFrame.write(send_all, payload, BAR_STREAM_MAX_FRAME_BYTES)
    except OSError as error:
        raise BarStreamWireError(
            f"writing a {frame.kind.name} frame: {safe_log_text(str(error), MAX_LOG_DETAIL_CHARS)}"
        ) from None


def read_frame(
    recv: RecvWithin,
    readable: Callable[[Optional[float]], bool],
    wait_seconds: Optional[float],
) -> Optional[BarStreamFrame]:
    """The next frame, or ``None`` if none starts within ``wait_seconds`` (``None``: wait for ever).

    ``readable(wait)`` is the injected readiness poll, so a frame that has started is read whole
    under the framing's own stall timeout. EOF at a frame boundary or inside a frame raises.
    """
    if not readable(wait_seconds):
        return None
    try:
        payload = LengthPrefixedFrame.read(
            recv,
            BAR_STREAM_MAX_FRAME_BYTES,
            wait_timeout=None,
            frame_deadline_s=BAR_STREAM_FRAME_DEADLINE_SECONDS,
        )
    except (ValueError, OSError) as error:
        raise BarStreamWireError(
            f"reading a frame: {stored_class_name(error)}: "
            f"{safe_log_text(str(error), MAX_LOG_DETAIL_CHARS)}"
        ) from None
    if payload is None:
        raise BarStreamWireError("the peer closed the bar stream pipe")
    return decode_frame(payload)


def _json(body: dict[str, Any]) -> bytes:
    return json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _load(body: bytes, key: str, keys: frozenset[str]) -> list[dict[str, Any]]:
    if not body.startswith(b"{"):
        raise BarStreamWireError("body must be a JSON object")
    loaded = json.loads(body.decode("utf-8"), object_pairs_hook=_no_duplicate_keys)
    if not isinstance(loaded, dict) or set(loaded) != {key}:
        raise BarStreamWireError(f"body must be an object with exactly the key {key!r}")
    rows = loaded[key]
    if not isinstance(rows, list):
        raise BarStreamWireError(f"{key} must be a list")
    for row in rows:
        if not isinstance(row, dict) or set(row) != keys:
            raise BarStreamWireError(f"every {key} row needs exactly the keys {sorted(keys)}")
        if any(type(value) is not str for value in row.values()):
            raise BarStreamWireError(f"every {key} value must be a string")
    return rows


def _parsed(parse: Callable[[str], _T], text: str, field: str) -> _T:
    """``parse(text)``; a value it refuses names the field and error type, never the value."""
    try:
        return parse(text)
    except ValueError as error:
        raise BarStreamWireError(f"bad frame {field} ({stored_class_name(error)})") from None


def _decode_request(body: bytes) -> SubscriptionRequest:
    rows = _load(body, "starts", _START_KEYS)
    if len(rows) > BAR_STREAM_MAX_REQUEST_STREAMS:
        raise BarStreamWireError(
            f"request lists {len(rows)} streams; the limit is {BAR_STREAM_MAX_REQUEST_STREAMS}"
        )
    starts = []
    for row in rows:
        if max(len(row["instrument_id"]), len(row["frequency"])) > MAX_SUBJECT_TOKEN_LENGTH:
            raise BarStreamWireError("a stream token is longer than a subject token may be")
        from_time = _parsed(datetime.fromisoformat, row["from_time"], "from_time")
        if not MIN_ENTRY_YEAR <= from_time.year <= MAX_ENTRY_YEAR:
            raise BarStreamWireError(
                f"from_time {safe_log_text(row['from_time'])} is outside the entry window"
            )
        stream = StreamKey(
            row["instrument_id"], _parsed(Frequency, row["frequency"], "frequency").value
        )
        starts.append(StreamStart(stream, from_time))
    return SubscriptionRequest(tuple(starts))


def _decode_statuses(body: bytes) -> dict[StreamKey, StreamStatus]:
    rows = _load(body, "statuses", _STATUS_KEYS)
    statuses = {
        StreamKey(row["instrument_id"], row["frequency"]): _parsed(
            StreamStatus, row["status"], "status"
        )
        for row in rows
    }
    if len(statuses) != len(rows):
        raise BarStreamWireError("a stream is listed twice in the status table")
    return statuses


def _decode_entry(body: bytes) -> StreamEntry:
    head = BAR_STREAM_ENTRY_SEQ_BYTES + BAR_STREAM_ENTRY_SUBJECT_LENGTH_BYTES
    if len(body) < head:
        raise BarStreamWireError(f"ENTRY frame of {len(body)} bytes is shorter than its header")
    stream_seq = int.from_bytes(body[:BAR_STREAM_ENTRY_SEQ_BYTES], "big")
    subject_length = int.from_bytes(body[BAR_STREAM_ENTRY_SEQ_BYTES:head], "big")
    if len(body) < head + subject_length:
        raise BarStreamWireError("ENTRY frame ends inside its subject")
    subject = body[head : head + subject_length].decode("utf-8")
    return decode_entry(subject, stream_seq, body[head + subject_length :])


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise BarStreamWireError("duplicate key in body")
    return dict(pairs)
