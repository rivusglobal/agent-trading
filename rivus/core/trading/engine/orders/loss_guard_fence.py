"""Send-time loss-guard persistence fence for live engines.

A sandboxed engine child holds no store credentials; before a live order leaves the process,
``LossGuardFencedAdmission`` hands the current loss-guard state over an inherited Unix stream
socketpair to the trusted parent (``FdLossGuardSyncClient``), waits for durable persistence,
and refuses new risk with ``OrderDeclineReason.LOSS_GUARD_STATE_UNSAVED`` on any failure,
timeout, broken link, or stopped/close-only state. Reduce-only exits attempt a best-effort
synchronous push and are never blocked by a store outage.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import socket
import stat
import struct
import threading
from contextlib import suppress
from typing import Callable, Final, Mapping, Optional, Protocol

from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.trading.engine.orders.admission import OrderAdmissionGate, OrderAdmissionRequest

logger = logging.getLogger(__name__)

LOSS_GUARD_SYNC_FD_ENV: Final = "RIVUS_LOSS_GUARD_SYNC_FD"
LOSS_GUARD_SYNC_REQUIRED_ENV: Final = "RIVUS_LOSS_GUARD_SYNC_REQUIRED"
LOSS_GUARD_SYNC_TIMEOUT_SECS: Final = 5.0
LOSS_GUARD_SYNC_MAX_FRAME_BYTES: Final = 256 * 1024
_MIN_INHERITED_FD: Final = 3
_HEADER_STRUCT: Final = struct.Struct("!I")
_PERSIST_OP: Final = "persist_loss_guard"


class LossGuardSyncUnavailableError(RuntimeError):
    """The parent persistence link failed, timed out, returned an error, or was not wired."""


class LossGuardSyncPort(Protocol):
    """Synchronous pre-send persistence sink for live loss-guard state."""

    def persist(self, state: Mapping[str, object]) -> None:
        """Durably persist ``state``, raising ``LossGuardSyncUnavailableError`` on failure."""
        ...


def pack_loss_guard_frame(payload: Mapping[str, object]) -> bytes:
    """Encode one length-prefixed JSON object frame for the loss-guard socketpair."""
    body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(body) == 0 or len(body) > LOSS_GUARD_SYNC_MAX_FRAME_BYTES:
        raise ValueError(f"loss-guard sync frame length out of bounds: {len(body)}")
    return _HEADER_STRUCT.pack(len(body)) + body


def _recv_exact(sock: socket.socket, size: int, *, allow_clean_eof: bool) -> Optional[bytes]:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            if allow_clean_eof and not chunks:
                return None
            raise LossGuardSyncUnavailableError("loss-guard sync link closed mid-frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_loss_guard_frame(sock: socket.socket) -> Optional[dict[str, object]]:
    """Read one length-prefixed JSON object frame; returns ``None`` on clean EOF before header."""
    header = _recv_exact(sock, _HEADER_STRUCT.size, allow_clean_eof=True)
    if header is None:
        return None
    (length,) = _HEADER_STRUCT.unpack(header)
    if length == 0 or length > LOSS_GUARD_SYNC_MAX_FRAME_BYTES:
        raise LossGuardSyncUnavailableError(f"loss-guard sync reply length out of bounds: {length}")
    body = _recv_exact(sock, length, allow_clean_eof=False)
    if body is None:
        raise LossGuardSyncUnavailableError("loss-guard sync link closed before frame body")
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise LossGuardSyncUnavailableError("loss-guard sync reply is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise LossGuardSyncUnavailableError("loss-guard sync reply must be a JSON object")
    return {str(key): value for key, value in parsed.items()}


class FdLossGuardSyncClient:
    """Child-side ``LossGuardSyncPort`` over an inherited Unix stream socketpair."""

    def __init__(
        self,
        sock: socket.socket,
        *,
        timeout_seconds: float = LOSS_GUARD_SYNC_TIMEOUT_SECS,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
        sock.settimeout(timeout_seconds)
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
        """Adopt an inherited Unix stream socket descriptor by duplicating it."""
        if fd < _MIN_INHERITED_FD:
            raise LossGuardSyncUnavailableError(
                f"loss-guard sync fd {fd} must be >= {_MIN_INHERITED_FD}"
            )
        try:
            info = os.fstat(fd)
        except OSError as exc:
            raise LossGuardSyncUnavailableError(f"loss-guard sync fd {fd} is not open") from exc
        if not stat.S_ISSOCK(info.st_mode):
            raise LossGuardSyncUnavailableError(f"loss-guard sync fd {fd} is not a socket")
        sock = socket.socket(fileno=os.dup(fd))
        if sock.family != socket.AF_UNIX or sock.type != socket.SOCK_STREAM:
            sock.close()
            raise LossGuardSyncUnavailableError(
                f"loss-guard sync fd {fd} is not a Unix stream socket"
            )
        return cls(sock, timeout_seconds=timeout_seconds)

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
            except (TypeError, ValueError) as exc:
                raise LossGuardSyncUnavailableError(
                    f"loss-guard state cannot be serialized: {exc}"
                ) from exc
            try:
                self._sock.sendall(frame)
                reply = recv_loss_guard_frame(self._sock)
            except (OSError, LossGuardSyncUnavailableError) as exc:
                self._poisoned = True
                raise LossGuardSyncUnavailableError(f"loss-guard sync link failed: {exc}") from exc
            if reply is None or reply.get("id") != request_id:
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
        """Close this client's socket; safe to call more than once."""
        with self._lock:
            self._poisoned = True
            with suppress(OSError):
                self._sock.close()


def loss_guard_sync_from_env(
    fd_value: Optional[str],
    required_value: Optional[str],
) -> tuple[Optional[FdLossGuardSyncClient], bool]:
    """Build ``(client, required)`` from process env; fails closed when required without an fd."""
    required = bool((required_value or "").strip())
    raw_fd = (fd_value or "").strip()
    if not raw_fd:
        if required:
            raise LossGuardSyncUnavailableError(
                f"{LOSS_GUARD_SYNC_REQUIRED_ENV} is set without {LOSS_GUARD_SYNC_FD_ENV}"
            )
        return None, False
    try:
        fd = int(raw_fd)
    except ValueError as exc:
        raise LossGuardSyncUnavailableError(
            f"{LOSS_GUARD_SYNC_FD_ENV} must be an integer fd, got {raw_fd!r}"
        ) from exc
    return FdLossGuardSyncClient.from_fd(fd), True


def _state_blocks_new_risk(state: Mapping[str, object]) -> bool:
    return (
        state.get("close_only") is True
        or state.get("overall_stopped") is True
        or state.get("daily_stopped") is True
    )


class LossGuardFencedAdmission:
    """An ``OrderAdmissionGate`` that syncs loss-limit state before any live order leaves."""

    def __init__(
        self,
        inner: OrderAdmissionGate,
        sync: Optional[LossGuardSyncPort],
        *,
        required: bool = False,
        state_provider: Optional[Callable[[], Mapping[str, object]]] = None,
    ) -> None:
        self._inner = inner
        self._sync = sync
        self._required = required
        self._state_provider = state_provider

    def bind_state_provider(self, provider: Callable[[], Mapping[str, object]]) -> None:
        """Bind the engine's live loss-guard state reader."""
        self._state_provider = provider

    def admit(self, request: OrderAdmissionRequest) -> Optional[OrderDeclineReason]:
        if self._sync is None and not self._required:
            return self._inner.admit(request)
        if request.reduce_only:
            self._best_effort_sync_exit(request)
            return self._inner.admit(request)
        if self._sync is None or self._state_provider is None:
            logger.error(
                "live_order_refused_loss_guard_unwired",
                extra={"instrument_id": request.instrument_id},
            )
            return OrderDeclineReason.LOSS_GUARD_STATE_UNSAVED
        state = dict(self._state_provider())
        if _state_blocks_new_risk(state):
            logger.warning(
                "live_order_refused_loss_guard_stopped",
                extra={"instrument_id": request.instrument_id},
            )
            return OrderDeclineReason.LOSS_GUARD_STATE_UNSAVED
        payload = {**state, "server_synced": True}
        try:
            self._sync.persist(payload)
        except LossGuardSyncUnavailableError as exc:
            logger.exception(
                "live_order_refused_loss_guard_unsaved",
                extra={"instrument_id": request.instrument_id, "reason": str(exc)},
            )
            return OrderDeclineReason.LOSS_GUARD_STATE_UNSAVED
        return self._inner.admit(request)

    def _best_effort_sync_exit(self, request: OrderAdmissionRequest) -> None:
        if self._sync is None or self._state_provider is None:
            return
        payload = {**dict(self._state_provider()), "server_synced": True}
        try:
            self._sync.persist(payload)
        except LossGuardSyncUnavailableError as exc:
            logger.exception(
                "live_exit_loss_guard_sync_failed",
                extra={"instrument_id": request.instrument_id, "reason": str(exc)},
            )
