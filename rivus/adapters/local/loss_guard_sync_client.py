"""Unix-socketpair client transport for the pre-send loss-guard persistence fence.

Lives in ``rivus.adapters.local`` so ``rivus.core`` stays free of socket and OS descriptor I/O.
Installed via ``set_loss_guard_sync_opener`` by ``compose_local`` or the engine child entry point.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import socket
import stat
import struct
import threading
import time
from contextlib import suppress
from typing import Final, Mapping, Optional

from rivus.core.trading.engine.orders.loss_guard_fence import (
    LOSS_GUARD_SYNC_MAX_FD,
    LOSS_GUARD_SYNC_MAX_FRAME_BYTES,
    LOSS_GUARD_SYNC_MAX_JSON_DEPTH,
    LOSS_GUARD_SYNC_MIN_FD,
    LOSS_GUARD_SYNC_TIMEOUT_SECS,
    LossGuardSyncUnavailableError,
)

_HEADER_STRUCT: Final = struct.Struct("!I")
_PERSIST_OP: Final = "persist_loss_guard"


def _validate_timeout(timeout_seconds: float) -> float:
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise TypeError(
            f"timeout_seconds must be a finite positive number, got {timeout_seconds!r}"
        )
    value = float(timeout_seconds)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"timeout_seconds must be a finite positive number, got {timeout_seconds!r}"
        )
    return value


def _validate_fd_int(fd: object) -> int:
    if type(fd) is not int:
        raise LossGuardSyncUnavailableError(f"loss-guard sync fd must be an int, got {fd!r}")
    if fd < LOSS_GUARD_SYNC_MIN_FD or fd > LOSS_GUARD_SYNC_MAX_FD:
        raise LossGuardSyncUnavailableError(
            f"loss-guard sync fd {fd} must be in "
            f"[{LOSS_GUARD_SYNC_MIN_FD}, {LOSS_GUARD_SYNC_MAX_FD}]"
        )
    return fd


def _check_payload_depth(root: object, max_depth: int = LOSS_GUARD_SYNC_MAX_JSON_DEPTH) -> None:
    """Iteratively reject containers deeper than ``max_depth`` before ``json.dumps``."""
    stack: list[tuple[object, int]] = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        if isinstance(current, Mapping):
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError(f"loss-guard sync payload exceeds max nesting depth {max_depth}")
            for item in current.values():
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append((item, next_depth))
        elif isinstance(current, (list, tuple)):
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError(f"loss-guard sync payload exceeds max nesting depth {max_depth}")
            for item in current:
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append((item, next_depth))


def _check_json_text_depth(text: str, max_depth: int = LOSS_GUARD_SYNC_MAX_JSON_DEPTH) -> None:
    """Iteratively bound JSON object/array nesting before ``json.loads``."""
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise LossGuardSyncUnavailableError(
                    f"loss-guard sync reply exceeds max nesting depth {max_depth}"
                )
        elif ch in "}]":
            if depth > 0:
                depth -= 1


def pack_loss_guard_frame(payload: Mapping[str, object]) -> bytes:
    """Encode one length-prefixed JSON object frame for the loss-guard socketpair."""
    _check_payload_depth(payload)
    try:
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except RecursionError as exc:
        raise ValueError("loss-guard sync payload exceeds recursion limit") from exc
    if len(body) == 0 or len(body) > LOSS_GUARD_SYNC_MAX_FRAME_BYTES:
        raise ValueError(f"loss-guard sync frame length out of bounds: {len(body)}")
    return _HEADER_STRUCT.pack(len(body)) + body


def _send_all_before(sock: socket.socket, data: bytes, deadline: float) -> None:
    """Write every byte of ``data`` before monotonic ``deadline`` expires."""
    view = memoryview(data)
    sent = 0
    total = len(data)
    while sent < total:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise LossGuardSyncUnavailableError("loss-guard sync send deadline exceeded")
        sock.settimeout(remaining)
        written = sock.send(view[sent:])
        if written <= 0:
            raise LossGuardSyncUnavailableError("loss-guard sync link closed during send")
        sent += written


def _recv_exact(
    sock: socket.socket,
    size: int,
    *,
    allow_clean_eof: bool,
    deadline: Optional[float] = None,
) -> Optional[bytes]:
    chunks: list[bytes] = []
    remaining_bytes = size
    while remaining_bytes > 0:
        if deadline is not None:
            remaining_secs = deadline - time.monotonic()
            if remaining_secs <= 0:
                raise LossGuardSyncUnavailableError("loss-guard sync reply deadline exceeded")
            sock.settimeout(remaining_secs)
        chunk = sock.recv(remaining_bytes)
        if not chunk:
            if allow_clean_eof and not chunks:
                return None
            raise LossGuardSyncUnavailableError("loss-guard sync link closed mid-frame")
        chunks.append(chunk)
        remaining_bytes -= len(chunk)
    return b"".join(chunks)


def recv_loss_guard_frame(
    sock: socket.socket,
    *,
    deadline: Optional[float] = None,
) -> Optional[dict[str, object]]:
    """Read one length-prefixed JSON object frame; returns ``None`` on clean EOF before header."""
    header = _recv_exact(
        sock,
        _HEADER_STRUCT.size,
        allow_clean_eof=True,
        deadline=deadline,
    )
    if header is None:
        return None
    (length,) = _HEADER_STRUCT.unpack(header)
    if length == 0 or length > LOSS_GUARD_SYNC_MAX_FRAME_BYTES:
        raise LossGuardSyncUnavailableError(f"loss-guard sync reply length out of bounds: {length}")
    body = _recv_exact(sock, length, allow_clean_eof=False, deadline=deadline)
    if body is None:
        raise LossGuardSyncUnavailableError("loss-guard sync link closed before frame body")
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise LossGuardSyncUnavailableError("loss-guard sync reply is not valid UTF-8") from exc
    _check_json_text_depth(text)
    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise LossGuardSyncUnavailableError("loss-guard sync reply is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise LossGuardSyncUnavailableError("loss-guard sync reply must be a JSON object")
    return {str(key): value for key, value in parsed.items()}


def _probe_unix_stream_socket(fd: int) -> bool:
    """Inspect ``fd`` via a temporary dup without closing ``fd`` on validation failure."""
    try:
        probe_fd = os.dup(fd)
    except (OSError, OverflowError) as exc:
        raise LossGuardSyncUnavailableError(f"loss-guard sync fd {fd} cannot be duped") from exc
    probe_sock: Optional[socket.socket] = None
    try:
        probe_sock = socket.socket(fileno=probe_fd)
        return probe_sock.family == socket.AF_UNIX and probe_sock.type == socket.SOCK_STREAM
    except OSError as exc:
        if probe_sock is None:
            with suppress(OSError):
                os.close(probe_fd)
        raise LossGuardSyncUnavailableError(
            f"loss-guard sync fd {fd} could not be inspected"
        ) from exc
    finally:
        if probe_sock is not None:
            with suppress(OSError):
                probe_sock.close()


class FdLossGuardSyncClient:
    """Child-side ``LossGuardSyncPort`` over an inherited Unix stream socketpair."""

    def __init__(
        self,
        sock: socket.socket,
        *,
        timeout_seconds: float = LOSS_GUARD_SYNC_TIMEOUT_SECS,
    ) -> None:
        self._timeout_seconds = _validate_timeout(timeout_seconds)
        sock.settimeout(self._timeout_seconds)
        self._sock = sock
        self._lock = threading.Lock()
        self._next_id = secrets.randbits(48)
        self._poisoned = False

    @classmethod
    def from_fd(
        cls,
        fd: int,
        *,
        timeout_seconds: float = LOSS_GUARD_SYNC_TIMEOUT_SECS,
    ) -> "FdLossGuardSyncClient":
        """Adopt an inherited Unix stream socket fd, owning and closing it on ``close()``."""
        validated_timeout = _validate_timeout(timeout_seconds)
        valid_fd = _validate_fd_int(fd)
        try:
            info = os.fstat(valid_fd)
        except (OSError, OverflowError) as exc:
            raise LossGuardSyncUnavailableError(
                f"loss-guard sync fd {valid_fd} is not open"
            ) from exc
        if not stat.S_ISSOCK(info.st_mode):
            raise LossGuardSyncUnavailableError(f"loss-guard sync fd {valid_fd} is not a socket")
        if not _probe_unix_stream_socket(valid_fd):
            raise LossGuardSyncUnavailableError(
                f"loss-guard sync fd {valid_fd} is not a Unix stream socket"
            )
        try:
            sock = socket.socket(fileno=valid_fd)
        except (OSError, OverflowError) as exc:
            raise LossGuardSyncUnavailableError(
                f"loss-guard sync fd {valid_fd} could not be adopted"
            ) from exc
        return cls(sock, timeout_seconds=validated_timeout)

    def persist(self, state: Mapping[str, object]) -> None:
        """Send ``state`` to the parent and wait for an explicit ``ok: true`` reply."""
        with self._lock:
            if self._poisoned:
                raise LossGuardSyncUnavailableError("loss-guard sync link is closed or poisoned")
            self._next_id += 1
            request_id = self._next_id
            try:
                frame = pack_loss_guard_frame(
                    {"id": request_id, "op": _PERSIST_OP, "state": dict(state)}
                )
            except (TypeError, ValueError, RecursionError) as exc:
                raise LossGuardSyncUnavailableError(
                    f"loss-guard state cannot be serialized: {exc}"
                ) from exc
            deadline = time.monotonic() + self._timeout_seconds
            try:
                _send_all_before(self._sock, frame, deadline)
                reply = recv_loss_guard_frame(self._sock, deadline=deadline)
            except (OSError, LossGuardSyncUnavailableError, RecursionError) as exc:
                self._poisoned = True
                raise LossGuardSyncUnavailableError(f"loss-guard sync link failed: {exc}") from exc
            reply_id = None if reply is None else reply.get("id")
            if reply is None or type(reply_id) is not int or reply_id != request_id:
                self._poisoned = True
                raise LossGuardSyncUnavailableError(
                    "loss-guard sync link closed or answered another request"
                )
        if reply.get("ok") is True:
            return
        err = reply.get("err")
        detail = reply.get("message")
        raise LossGuardSyncUnavailableError(
            f"loss-guard server persist refused ({err or 'unknown'}): {detail or 'no detail'}"
        )

    def close(self) -> None:
        """Close the adopted descriptor; safe to call more than once."""
        with self._lock:
            self._poisoned = True
            with suppress(OSError):
                self._sock.close()


def open_loss_guard_sync_fd(fd: int) -> FdLossGuardSyncClient:
    """Default ``LossGuardSyncOpener`` installed by ``compose_local``."""
    return FdLossGuardSyncClient.from_fd(fd)
