import struct
import time
from typing import Callable, Optional

# Frame: 4-byte big-endian length, then that many bytes of payload. Once the first header byte has
# arrived the rest of the frame must follow within this long; the wait for a NEW frame is unbounded.
FRAME_HEADER_BYTES = 4
FRAME_COMPLETION_TIMEOUT_S = 10.0

_HEADER = struct.Struct(">I")

SendAll = Callable[[bytes], None]
# ``recv(count, timeout)``: up to ``count`` bytes, waiting at most ``timeout`` seconds (``None``:
# for ever); ``b""`` is EOF. The transport owns the timeout mechanics.
RecvWithin = Callable[[int, Optional[float]], bytes]


class LengthPrefixedFrame:
    """Length-prefixed frames over an injected byte transport (no HTTP, no token).

    The length is capped before any body byte is read and a stalled frame times out.
    """

    @staticmethod
    def write(send_all: SendAll, payload: bytes, max_bytes: int) -> None:
        if len(payload) > max_bytes:
            raise ValueError(f"frame of {len(payload)} bytes exceeds the {max_bytes} byte cap")
        send_all(_HEADER.pack(len(payload)) + payload)

    @staticmethod
    def read(
        recv: RecvWithin,
        max_bytes: int,
        *,
        wait_timeout: Optional[float],
        frame_deadline_s: Optional[float] = None,
    ) -> Optional[bytes]:
        """The next payload, or ``None`` on a clean EOF at a frame boundary.

        ``wait_timeout`` bounds only the wait for the first header byte;
        ``frame_deadline_s`` bounds the whole rest of the frame (against a dripping peer),
        else each receive has the completion timeout. Raises ``ValueError`` (zero or over-cap
        length), ``TimeoutError`` (stall), ``ConnectionError`` (EOF mid-frame).
        """
        first = recv(1, wait_timeout)
        if not first:
            return None
        deadline = None if frame_deadline_s is None else time.monotonic() + frame_deadline_s
        header = first + LengthPrefixedFrame._exact(recv, FRAME_HEADER_BYTES - 1, deadline)
        (length,) = _HEADER.unpack(header)
        if length == 0 or length > max_bytes:
            raise ValueError(f"frame length {length} is outside 1..{max_bytes}")
        return LengthPrefixedFrame._exact(recv, length, deadline)

    @staticmethod
    def _exact(recv: RecvWithin, count: int, deadline: Optional[float]) -> bytes:
        chunks: list[bytes] = []
        remaining = count
        while remaining:
            if deadline is None:
                timeout = FRAME_COMPLETION_TIMEOUT_S
            else:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    raise TimeoutError("frame did not complete within its deadline")
            chunk = recv(min(remaining, 1 << 20), timeout)
            if not chunk:
                raise ConnectionError("peer closed mid-frame")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)
