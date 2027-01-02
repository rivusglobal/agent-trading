"""Child-side Alpaca REST signing gateway client and managed-env direct-signing fence.

When a live Alpaca engine runs under host-side signing custody, the child process holds no
OAuth bearer token or API key/secret. All order submissions, cancellations, position closes,
and authenticated Alpaca v2 Trading REST reads travel over an inherited Unix stream socketpair
to the trusted parent relay, which attaches either OAuth ``Bearer`` or ``APCA-API-*`` headers
and forwards them. Direct local authenticated REST signing is refused when managed-env
fencing is active.

This port is credential-isolation-only and REST-only (no private WebSocket login proxy).
"""

from __future__ import annotations

import json
import logging
import math
import os
import socket
import stat
import struct
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final, Protocol

from rivus.adapters.alpaca.constant import (
    ALPACA_ACCOUNT_PATH,
    ALPACA_ACTIVITIES_FILL_PATH,
    ALPACA_ORDER_BY_CLIENT_ID_PATH,
    ALPACA_ORDERS_PATH,
    ALPACA_POSITIONS_PATH,
)
from rivus.core.infra.process import env_hook
from rivus.core.infra.process.deployed_env import require_deployed_env_for
from rivus.core.trading.engine.structured_logger import scrub_telemetry_text
from rivus.core.trading.live.execution_engine import OrderStateUnknownError

logger = logging.getLogger(__name__)

ALPACA_SIGNING_GATEWAY_FD_ENV: Final[str] = "RIVUS_ALPACA_SIGNING_GATEWAY_FD"
ALPACA_MANAGED_ENV_FENCE_ENV: Final[str] = "RIVUS_ALPACA_MANAGED_ENV_FENCE"
ALPACA_GATEWAY_REQUIRED_ENV: Final[str] = "RIVUS_ALPACA_GATEWAY_REQUIRED"
ALPACA_GATEWAY_MAX_FRAME_BYTES: Final[int] = 1_048_576
ALPACA_GATEWAY_SOCKET_TIMEOUT_SECONDS: Final[float] = 20.0

_HEADER_STRUCT: Final = struct.Struct(">I")
_HTTP_OK_DEFAULT: Final[int] = 200
_HTTP_NOT_FOUND: Final[int] = 404
_FORBIDDEN_PATH_CHARS: Final[frozenset[str]] = frozenset({"/", "\\", "?", "#"})
_ADOPTED_GATEWAY_FDS_LOCK: Final = threading.Lock()
_ADOPTED_GATEWAY_FDS: set[int] = set()


class AlpacaGatewayMutationStatus(StrEnum):
    """Typed outcome of a gateway-mediated Alpaca REST mutation."""

    ACCEPTED = "accepted"
    DECLINED = "declined"
    AMBIGUOUS = "ambiguous"
    AUTHORITY_LOST = "authority_lost"


class AlpacaGatewayReadKind(StrEnum):
    """Closed set of authenticated Alpaca v2 Trading REST GET reads permitted over the gateway."""

    ACCOUNT = "account"
    POSITIONS = "positions"
    POSITION = "position"
    ORDERS = "orders"
    ORDER = "order"
    ORDER_BY_CLIENT_ID = "order_by_client_id"
    ACTIVITIES_FILL = "activities_fill"


ALPACA_GATEWAY_READ_PATHS: Final[dict[AlpacaGatewayReadKind, str]] = {
    AlpacaGatewayReadKind.ACCOUNT: ALPACA_ACCOUNT_PATH,
    AlpacaGatewayReadKind.POSITIONS: ALPACA_POSITIONS_PATH,
    AlpacaGatewayReadKind.POSITION: f"{ALPACA_POSITIONS_PATH}/{{symbol}}",
    AlpacaGatewayReadKind.ORDERS: ALPACA_ORDERS_PATH,
    AlpacaGatewayReadKind.ORDER: f"{ALPACA_ORDERS_PATH}/{{order_id}}",
    AlpacaGatewayReadKind.ORDER_BY_CLIENT_ID: ALPACA_ORDER_BY_CLIENT_ID_PATH,
    AlpacaGatewayReadKind.ACTIVITIES_FILL: ALPACA_ACTIVITIES_FILL_PATH,
}

ALPACA_GATEWAY_READ_REQUIRED_PATH_PARAMS: Final[dict[AlpacaGatewayReadKind, frozenset[str]]] = {
    AlpacaGatewayReadKind.ACCOUNT: frozenset(),
    AlpacaGatewayReadKind.POSITIONS: frozenset(),
    AlpacaGatewayReadKind.POSITION: frozenset({"symbol"}),
    AlpacaGatewayReadKind.ORDERS: frozenset(),
    AlpacaGatewayReadKind.ORDER: frozenset({"order_id"}),
    AlpacaGatewayReadKind.ORDER_BY_CLIENT_ID: frozenset(),
    AlpacaGatewayReadKind.ACTIVITIES_FILL: frozenset(),
}


class ManagedEnvSigningDeniedError(RuntimeError):
    """Raised when direct local Alpaca signing or invalid gateway adoption is attempted."""

    def __init__(self, caller: str, reason: str = "direct_signing_blocked") -> None:
        self.caller = caller
        self.reason = reason
        super().__init__(
            f"{caller} refused: direct Alpaca authenticated signing is blocked under managed-env "
            f"fencing ({reason}); authenticated REST requests must execute exclusively through "
            "the signing gateway"
        )


class AlpacaGatewayAuthorityLostError(RuntimeError):
    """Raised when the gateway denies an operation due to lost authority, rotation, or halt."""

    def __init__(self, detail: str, *, quarantined: bool = False) -> None:
        safe_detail = scrub_telemetry_text(detail) or ""
        self.detail = safe_detail
        self.quarantined = quarantined
        super().__init__(f"Alpaca gateway authority lost ({safe_detail})")


class AlpacaGatewayTransportError(RuntimeError):
    """Raised when the child-to-parent Alpaca gateway link fails on framing or read boundaries."""


def _require_safe_path_segment(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{field_name} must be a non-empty string without outer whitespace")
    if value in (".", "..") or ".." in value or any(ch in _FORBIDDEN_PATH_CHARS for ch in value):
        raise ValueError(f"{field_name} contains disallowed path characters")
    if any(ch.isspace() for ch in value):
        raise ValueError(f"{field_name} must not contain whitespace")


@dataclass(frozen=True)
class AlpacaGatewaySubmitOrderRequest:
    """Typed Alpaca v2 create-order instruction sent from an unprivileged engine child."""

    operation_id: str
    client_order_id: str
    symbol: str
    qty: str
    side: str
    order_type: str
    time_in_force: str = "day"
    limit_price: str | None = None
    paper: bool = False


@dataclass(frozen=True)
class AlpacaGatewayCancelOrderRequest:
    """Typed Alpaca v2 cancel-order instruction sent to the gateway."""

    operation_id: str
    venue_order_id: str
    paper: bool = False

    def __post_init__(self) -> None:
        _require_safe_path_segment(self.venue_order_id, "venue_order_id")


@dataclass(frozen=True)
class AlpacaGatewayClosePositionRequest:
    """Typed Alpaca v2 close-position instruction sent to the gateway."""

    operation_id: str
    symbol: str
    qty: str
    paper: bool = False

    def __post_init__(self) -> None:
        _require_safe_path_segment(self.symbol, "symbol")
        if not isinstance(self.qty, str) or not self.qty.strip():
            raise ValueError("qty is required for Alpaca gateway close_position")


@dataclass(frozen=True)
class AlpacaGatewayReadRequest:
    """Typed authenticated Alpaca v2 GET request restricted to the closed read-kind enum."""

    kind: AlpacaGatewayReadKind
    params: Mapping[str, str] = field(default_factory=dict)
    path_params: Mapping[str, str] = field(default_factory=dict)
    paper: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.kind, AlpacaGatewayReadKind):
            raise TypeError(f"unsupported Alpaca gateway read kind: {self.kind!r}")
        expected_path_keys = ALPACA_GATEWAY_READ_REQUIRED_PATH_PARAMS[self.kind]
        actual_path_keys = frozenset(self.path_params.keys())
        if actual_path_keys != expected_path_keys:
            raise ValueError(
                f"Alpaca gateway read kind {self.kind.value!r} requires path_params "
                f"{sorted(expected_path_keys)}, got {sorted(actual_path_keys)}"
            )
        for key, value in self.path_params.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise TypeError("Alpaca gateway read path_params must be string key/value pairs")
            _require_safe_path_segment(value, key)
        for key, value in self.params.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise TypeError("Alpaca gateway read params must be string key/value pairs")


@dataclass(frozen=True)
class AlpacaGatewayMutationOutcome:
    """Typed response returned by the gateway for a submit, cancel, or close-position mutation."""

    status: AlpacaGatewayMutationStatus
    venue_order_id: str | None
    http_status: int | None
    detail: str
    quarantined: bool = False
    raw_response: object = None


@dataclass(frozen=True)
class AlpacaGatewayReadPayload:
    """Typed envelope wrapping a gateway-proxied authenticated Alpaca v2 GET response."""

    payload: dict[str, object] | list[object] | None
    http_status: int = _HTTP_OK_DEFAULT


class AlpacaMutationGateway(Protocol):
    """Exclusive mutation and authenticated-read boundary for a managed Alpaca engine."""

    def submit_mutation(
        self, request: AlpacaGatewaySubmitOrderRequest
    ) -> AlpacaGatewayMutationOutcome: ...

    def cancel_mutation(
        self, request: AlpacaGatewayCancelOrderRequest
    ) -> AlpacaGatewayMutationOutcome: ...

    def close_position_mutation(
        self, request: AlpacaGatewayClosePositionRequest
    ) -> AlpacaGatewayMutationOutcome: ...

    def read(self, request: AlpacaGatewayReadRequest) -> AlpacaGatewayReadPayload: ...

    def close(self) -> None: ...


def _read_env(name: str) -> str | None:
    if env_hook._reader is not None:
        return env_hook.read_process_env(name)
    return os.environ.get(name)


def _claim_adopted_gateway_fd(fd: int) -> None:
    with _ADOPTED_GATEWAY_FDS_LOCK:
        if fd in _ADOPTED_GATEWAY_FDS:
            raise ManagedEnvSigningDeniedError(
                "adopted_alpaca_mutation_gateway",
                reason="gateway_fd_already_adopted",
            )
        _ADOPTED_GATEWAY_FDS.add(fd)


def _release_adopted_gateway_fd(fd: int) -> None:
    with _ADOPTED_GATEWAY_FDS_LOCK:
        _ADOPTED_GATEWAY_FDS.discard(fd)


def alpaca_direct_signing_blocked() -> bool:
    """True when the current process is fenced off from direct Alpaca authenticated signing."""
    fence = (_read_env(ALPACA_MANAGED_ENV_FENCE_ENV) or "").strip()
    required = (_read_env(ALPACA_GATEWAY_REQUIRED_ENV) or "").strip()
    gateway_fd = _read_env(ALPACA_SIGNING_GATEWAY_FD_ENV) or ""
    return fence == "1" or required == "1" or bool(gateway_fd)


def require_unmanaged_alpaca_direct_signing(caller: str) -> None:
    """Fail closed if direct Alpaca signing is attempted while managed-env fencing is active."""
    if alpaca_direct_signing_blocked():
        raise ManagedEnvSigningDeniedError(caller)


def pack_alpaca_gateway_frame(payload: Mapping[str, object]) -> bytes:
    """Serialize one JSON frame with a 4-byte big-endian unsigned length prefix."""
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(encoded) > ALPACA_GATEWAY_MAX_FRAME_BYTES:
        raise ValueError(
            f"gateway frame exceeds {ALPACA_GATEWAY_MAX_FRAME_BYTES} bytes ({len(encoded)})"
        )
    return _HEADER_STRUCT.pack(len(encoded)) + encoded


def _remaining_timeout(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise AlpacaGatewayTransportError("gateway socket deadline exceeded")
    return remaining


def _send_all_with_deadline(sock: socket.socket, data: bytes, deadline: float) -> None:
    view = memoryview(data)
    offset = 0
    total = len(data)
    while offset < total:
        remaining = _remaining_timeout(deadline)
        sock.settimeout(remaining)
        sent = sock.send(view[offset:])
        if sent <= 0:
            raise AlpacaGatewayTransportError("gateway socket send made no progress")
        offset += sent


def _recv_exact(
    sock: socket.socket,
    size: int,
    *,
    deadline: float | None = None,
) -> bytes | None:
    chunks: list[bytes] = []
    remaining_bytes = size
    while remaining_bytes > 0:
        remaining = _remaining_timeout(deadline)
        if remaining is not None:
            sock.settimeout(remaining)
        chunk = sock.recv(remaining_bytes)
        if not chunk:
            if not chunks:
                return None
            raise AlpacaGatewayTransportError("unexpected EOF mid-frame on gateway socket")
        chunks.append(chunk)
        remaining_bytes -= len(chunk)
    return b"".join(chunks)


def recv_alpaca_gateway_frame(
    sock: socket.socket,
    *,
    deadline: float | None = None,
) -> dict[str, object] | None:
    """Read one length-prefixed JSON object frame from *sock*, or ``None`` on clean EOF."""
    header = _recv_exact(sock, _HEADER_STRUCT.size, deadline=deadline)
    if header is None:
        return None
    (length,) = _HEADER_STRUCT.unpack(header)
    if length == 0 or length > ALPACA_GATEWAY_MAX_FRAME_BYTES:
        raise AlpacaGatewayTransportError(f"invalid gateway frame length: {length}")
    raw = _recv_exact(sock, length, deadline=deadline)
    if raw is None:
        raise AlpacaGatewayTransportError("unexpected EOF reading gateway frame payload")
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise AlpacaGatewayTransportError("gateway frame payload is not valid UTF-8 JSON") from exc
    if not isinstance(decoded, dict):
        raise AlpacaGatewayTransportError("gateway frame payload must be a JSON object")
    return decoded


def _parse_mutation_outcome(reply: Mapping[str, object]) -> AlpacaGatewayMutationOutcome:
    raw_status = reply.get("status")
    if not isinstance(raw_status, str):
        return AlpacaGatewayMutationOutcome(
            status=AlpacaGatewayMutationStatus.AMBIGUOUS,
            venue_order_id=None,
            http_status=None,
            detail="malformed_gateway_status",
            quarantined=True,
        )
    try:
        status = AlpacaGatewayMutationStatus(raw_status)
    except ValueError:
        return AlpacaGatewayMutationOutcome(
            status=AlpacaGatewayMutationStatus.AMBIGUOUS,
            venue_order_id=None,
            http_status=None,
            detail="unknown_gateway_status",
            quarantined=True,
        )
    raw_venue_id = reply.get("venue_order_id")
    venue_order_id = raw_venue_id if isinstance(raw_venue_id, str) and raw_venue_id else None
    raw_http = reply.get("http_status")
    http_status = raw_http if isinstance(raw_http, int) and not isinstance(raw_http, bool) else None
    raw_detail = reply.get("detail")
    detail = scrub_telemetry_text(raw_detail) or "" if isinstance(raw_detail, str) else ""
    quarantined = bool(reply.get("quarantined", False))
    return AlpacaGatewayMutationOutcome(
        status=status,
        venue_order_id=venue_order_id,
        http_status=http_status,
        detail=detail,
        quarantined=quarantined,
        raw_response=reply.get("raw_response"),
    )


def _validate_unix_stream_socket_fd(raw_fd: str) -> int:
    if not raw_fd.isascii() or not raw_fd.isdigit():
        raise ManagedEnvSigningDeniedError(
            "adopted_alpaca_mutation_gateway",
            reason="malformed_gateway_fd",
        )
    fd = int(raw_fd)
    if fd < 3:
        raise ManagedEnvSigningDeniedError(
            "adopted_alpaca_mutation_gateway",
            reason="invalid_gateway_fd",
        )
    try:
        file_stat = os.fstat(fd)
    except OSError as exc:
        raise ManagedEnvSigningDeniedError(
            "adopted_alpaca_mutation_gateway",
            reason="invalid_gateway_fd",
        ) from exc
    if not stat.S_ISSOCK(file_stat.st_mode):
        raise ManagedEnvSigningDeniedError(
            "adopted_alpaca_mutation_gateway",
            reason="gateway_fd_not_socket",
        )
    try:
        probe_fd = os.dup(fd)
    except OSError as exc:
        raise ManagedEnvSigningDeniedError(
            "adopted_alpaca_mutation_gateway",
            reason="invalid_gateway_fd",
        ) from exc
    with socket.socket(fileno=probe_fd) as probe:
        if probe.family != socket.AF_UNIX:
            raise ManagedEnvSigningDeniedError(
                "adopted_alpaca_mutation_gateway",
                reason="gateway_fd_not_unix_socket",
            )
        sock_type = probe.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE)
        if sock_type != socket.SOCK_STREAM:
            raise ManagedEnvSigningDeniedError(
                "adopted_alpaca_mutation_gateway",
                reason="gateway_fd_not_stream_socket",
            )
    return fd


class SocketAlpacaMutationGateway:
    """Child-side Alpaca REST gateway client over an inherited Unix stream socketpair.

    Holds zero signing material and zero API credentials. Any transport disruption during
    a mutation poisons the socket and raises ``OrderStateUnknownError`` (never retries).
    """

    def __init__(
        self,
        sock: socket.socket,
        *,
        timeout_seconds: float = ALPACA_GATEWAY_SOCKET_TIMEOUT_SECONDS,
    ) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
            raise ValueError(f"timeout_seconds must be finite and positive, got {timeout_seconds}")
        self._sock: socket.socket | None = sock
        self._timeout_seconds = timeout_seconds
        self._sock.settimeout(timeout_seconds)
        self._lock = threading.Lock()
        self._next_id = 0
        self._closed = False
        self._poisoned_reason: str | None = None
        self._adopted_fd: int | None = None

    @classmethod
    def from_fd(
        cls,
        fd: int,
        *,
        timeout_seconds: float = ALPACA_GATEWAY_SOCKET_TIMEOUT_SECONDS,
    ) -> SocketAlpacaMutationGateway:
        return cls(socket.socket(fileno=fd), timeout_seconds=timeout_seconds)

    def _close_socket_locked(self) -> None:
        sock = self._sock
        if sock is None:
            return
        self._sock = None
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            logger.debug("alpaca_gateway_socket_shutdown_skipped")
        sock.close()

    def _poison_and_close(self, reason: str) -> None:
        with self._lock:
            self._poisoned_reason = reason
            self._close_socket_locked()

    def close(self) -> None:
        adopted_fd: int | None = None
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._close_socket_locked()
            adopted_fd = self._adopted_fd
            self._adopted_fd = None
        if adopted_fd is not None:
            _release_adopted_gateway_fd(adopted_fd)

    def _roundtrip(
        self,
        op: str,
        args: Mapping[str, object],
        *,
        is_mutation: bool,
        operation_id: str | None = None,
    ) -> dict[str, object]:
        with self._lock:
            if self._closed:
                raise AlpacaGatewayTransportError("gateway socket is closed")
            sock = self._sock
            if sock is None:
                reason = self._poisoned_reason or "socket_closed"
                raise AlpacaGatewayTransportError(f"gateway socket is poisoned ({reason})")
            self._next_id += 1
            request_id = self._next_id
            frame = pack_alpaca_gateway_frame({"id": request_id, "op": op, "args": dict(args)})
            deadline = time.monotonic() + self._timeout_seconds
            transport_exc: BaseException | None = None
            try:
                _send_all_with_deadline(sock, frame, deadline)
                reply = recv_alpaca_gateway_frame(sock, deadline=deadline)
            except (OSError, AlpacaGatewayTransportError, ValueError) as exc:
                self._poisoned_reason = type(exc).__name__
                self._close_socket_locked()
                transport_exc = exc
            if transport_exc is not None:
                error_type = type(transport_exc).__name__
                if is_mutation:
                    logger.error(
                        f"alpaca_gateway_{op}_transport_unknown",
                        extra={"operation_id": operation_id, "error_type": error_type},
                    )
                    raise OrderStateUnknownError(
                        f"Alpaca gateway {op} transport failure ({error_type}); "
                        "order state is unknown"
                    ) from transport_exc
                raise AlpacaGatewayTransportError(
                    f"Alpaca gateway {op} transport failure ({error_type})"
                ) from transport_exc
            if reply is None:
                self._poisoned_reason = "eof_before_reply"
                self._close_socket_locked()
                if is_mutation:
                    logger.error(
                        f"alpaca_gateway_{op}_eof_unknown",
                        extra={"operation_id": operation_id},
                    )
                    raise OrderStateUnknownError(
                        f"Alpaca gateway {op} closed before reply; order state is unknown"
                    )
                raise AlpacaGatewayTransportError("gateway socket closed before reply")
            reply_id = reply.get("id")
            if type(reply_id) is not int or reply_id != request_id:
                self._poisoned_reason = "reply_id_mismatch"
                self._close_socket_locked()
                if is_mutation:
                    logger.error(
                        f"alpaca_gateway_{op}_reply_id_mismatch",
                        extra={"operation_id": operation_id},
                    )
                    raise OrderStateUnknownError(
                        f"Alpaca gateway {op} reply id mismatch; order state is unknown"
                    )
                raise AlpacaGatewayTransportError("gateway reply id mismatch")
            return reply

    def _mutation_roundtrip(
        self,
        op: str,
        args: Mapping[str, object],
        *,
        operation_id: str,
    ) -> AlpacaGatewayMutationOutcome:
        reply = self._roundtrip(op, args, is_mutation=True, operation_id=operation_id)
        outcome = _parse_mutation_outcome(reply)
        if outcome.status is AlpacaGatewayMutationStatus.AUTHORITY_LOST:
            raise AlpacaGatewayAuthorityLostError(outcome.detail, quarantined=outcome.quarantined)
        return outcome

    def submit_mutation(
        self, request: AlpacaGatewaySubmitOrderRequest
    ) -> AlpacaGatewayMutationOutcome:
        """Submit one Alpaca order through the trusted parent/server signing gateway."""
        require_deployed_env_for("SocketAlpacaMutationGateway.submit_mutation")
        args: dict[str, object] = {
            "operation_id": request.operation_id,
            "client_order_id": request.client_order_id,
            "symbol": request.symbol,
            "qty": request.qty,
            "side": request.side,
            "order_type": request.order_type,
            "time_in_force": request.time_in_force,
            "paper": request.paper,
        }
        if request.limit_price is not None:
            args["limit_price"] = request.limit_price
        return self._mutation_roundtrip("submit", args, operation_id=request.operation_id)

    def cancel_mutation(
        self, request: AlpacaGatewayCancelOrderRequest
    ) -> AlpacaGatewayMutationOutcome:
        """Cancel one Alpaca order through the trusted parent/server signing gateway."""
        require_deployed_env_for("SocketAlpacaMutationGateway.cancel_mutation")
        args: dict[str, object] = {
            "operation_id": request.operation_id,
            "venue_order_id": request.venue_order_id,
            "paper": request.paper,
        }
        return self._mutation_roundtrip("cancel", args, operation_id=request.operation_id)

    def close_position_mutation(
        self, request: AlpacaGatewayClosePositionRequest
    ) -> AlpacaGatewayMutationOutcome:
        """Close one Alpaca position through the trusted parent/server signing gateway."""
        require_deployed_env_for("SocketAlpacaMutationGateway.close_position_mutation")
        args: dict[str, object] = {
            "operation_id": request.operation_id,
            "symbol": request.symbol,
            "qty": request.qty,
            "paper": request.paper,
        }
        return self._mutation_roundtrip("close_position", args, operation_id=request.operation_id)

    def read(self, request: AlpacaGatewayReadRequest) -> AlpacaGatewayReadPayload:
        """Execute one allowlisted authenticated Alpaca v2 GET through the gateway."""
        if not isinstance(request.kind, AlpacaGatewayReadKind):
            raise TypeError(f"unsupported Alpaca gateway read kind: {request.kind!r}")
        reply = self._roundtrip(
            "read",
            {
                "kind": request.kind.value,
                "path_params": dict(request.path_params),
                "params": dict(request.params),
                "paper": request.paper,
            },
            is_mutation=False,
        )
        if reply.get("status") == AlpacaGatewayMutationStatus.AUTHORITY_LOST.value:
            raw_detail = reply.get("detail")
            detail = raw_detail if isinstance(raw_detail, str) else "authority_lost"
            raise AlpacaGatewayAuthorityLostError(
                detail, quarantined=bool(reply.get("quarantined", False))
            )
        if reply.get("err"):
            raw_message = str(reply.get("message") or reply.get("err"))
            raise AlpacaGatewayTransportError(scrub_telemetry_text(raw_message) or "gateway error")
        raw_http = reply.get("http_status")
        if raw_http is None:
            http_status = _HTTP_OK_DEFAULT
        elif isinstance(raw_http, int) and not isinstance(raw_http, bool):
            http_status = raw_http
        else:
            self._poison_and_close("invalid_read_http_status")
            raise AlpacaGatewayTransportError("gateway read http_status must be an integer")
        payload = reply.get("payload")
        if http_status == _HTTP_NOT_FOUND and payload is None:
            return AlpacaGatewayReadPayload(payload=None, http_status=http_status)
        if not isinstance(payload, (dict, list)):
            self._poison_and_close("invalid_read_payload")
            raise AlpacaGatewayTransportError("gateway read payload must be a JSON object or array")
        return AlpacaGatewayReadPayload(payload=payload, http_status=http_status)


def adopted_alpaca_mutation_gateway() -> SocketAlpacaMutationGateway | None:
    """Adopt the inherited Alpaca signing gateway socket FD when running in a fenced child."""
    raw_fd = _read_env(ALPACA_SIGNING_GATEWAY_FD_ENV)
    required = (_read_env(ALPACA_GATEWAY_REQUIRED_ENV) or "").strip() == "1"
    if raw_fd is None or raw_fd == "":
        if required:
            raise ManagedEnvSigningDeniedError(
                "adopted_alpaca_mutation_gateway",
                reason="gateway_fd_missing",
            )
        return None
    fd = _validate_unix_stream_socket_fd(raw_fd)
    _claim_adopted_gateway_fd(fd)
    gateway: SocketAlpacaMutationGateway | None = None
    try:
        os.set_inheritable(fd, False)
        gateway = SocketAlpacaMutationGateway.from_fd(fd)
    finally:
        if gateway is None:
            _release_adopted_gateway_fd(fd)
    gateway._adopted_fd = fd
    return gateway
