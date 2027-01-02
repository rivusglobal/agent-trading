"""Child-side OKX REST signing gateway client and managed-env direct-signing fence.

When a live OKX engine runs under host-side signing custody, the child process holds no
API key, secret, or passphrase. All order submissions, cancellations, and authenticated
OKX v5 REST reads travel over an inherited Unix stream socketpair to the trusted parent
relay, which signs and forwards them. Direct local authenticated REST signing is refused
when managed-env fencing is active.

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

from rivus.core.infra.process import env_hook
from rivus.core.infra.process.deployed_env import require_deployed_env_for
from rivus.core.trading.live.execution_engine import OrderStateUnknownError

logger = logging.getLogger(__name__)

OKX_SIGNING_GATEWAY_FD_ENV: Final[str] = "RIVUS_OKX_SIGNING_GATEWAY_FD"
OKX_MANAGED_ENV_FENCE_ENV: Final[str] = "RIVUS_OKX_MANAGED_ENV_FENCE"
OKX_GATEWAY_REQUIRED_ENV: Final[str] = "RIVUS_OKX_GATEWAY_REQUIRED"
OKX_GATEWAY_MAX_FRAME_BYTES: Final[int] = 1_048_576
OKX_GATEWAY_SOCKET_TIMEOUT_SECONDS: Final[float] = 20.0

_HEADER_STRUCT: Final = struct.Struct(">I")
_ADOPTED_GATEWAY_FDS_LOCK: Final = threading.Lock()
_ADOPTED_GATEWAY_FDS: set[int] = set()


class OkxGatewayMutationStatus(StrEnum):
    """Typed outcome of a gateway-mediated OKX REST mutation."""

    ACCEPTED = "accepted"
    DECLINED = "declined"
    AMBIGUOUS = "ambiguous"
    AUTHORITY_LOST = "authority_lost"


class OkxGatewayReadKind(StrEnum):
    """Closed set of authenticated OKX v5 REST GET reads permitted over the gateway."""

    ACCOUNT_CONFIG = "account_config"
    ACCOUNT_BALANCE = "account_balance"
    ACCOUNT_POSITIONS = "account_positions"
    TRADE_ORDER = "trade_order"
    ORDERS_PENDING = "orders_pending"
    TRADE_FILLS = "trade_fills"


OKX_GATEWAY_READ_PATHS: Final[dict[OkxGatewayReadKind, str]] = {
    OkxGatewayReadKind.ACCOUNT_CONFIG: "/api/v5/account/config",
    OkxGatewayReadKind.ACCOUNT_BALANCE: "/api/v5/account/balance",
    OkxGatewayReadKind.ACCOUNT_POSITIONS: "/api/v5/account/positions",
    OkxGatewayReadKind.TRADE_ORDER: "/api/v5/trade/order",
    OkxGatewayReadKind.ORDERS_PENDING: "/api/v5/trade/orders-pending",
    OkxGatewayReadKind.TRADE_FILLS: "/api/v5/trade/fills",
}

OKX_PATH_TO_READ_KIND: Final[dict[str, OkxGatewayReadKind]] = {
    path: kind for kind, path in OKX_GATEWAY_READ_PATHS.items()
}

OKX_PUBLIC_GET_PATHS: Final[frozenset[str]] = frozenset(
    {
        "/api/v5/market/ticker",
        "/api/v5/public/instruments",
    }
)


class ManagedEnvSigningDeniedError(RuntimeError):
    """Raised when direct local OKX signing or invalid gateway adoption is attempted."""

    def __init__(self, caller: str, reason: str = "direct_signing_blocked") -> None:
        self.caller = caller
        self.reason = reason
        super().__init__(
            f"{caller} refused: direct OKX authenticated signing is blocked under managed-env "
            f"fencing ({reason}); authenticated REST requests must execute exclusively through "
            "the signing gateway"
        )


class OkxGatewayAuthorityLostError(RuntimeError):
    """Raised when the gateway denies an operation due to lost authority, rotation, or halt."""

    def __init__(self, detail: str, *, quarantined: bool = False) -> None:
        self.detail = detail
        self.quarantined = quarantined
        super().__init__(f"OKX gateway authority lost ({detail})")


class OkxGatewayTransportError(RuntimeError):
    """Raised when the child-to-parent OKX gateway link fails on framing or read boundaries."""


@dataclass(frozen=True)
class OkxGatewaySubmitOrderRequest:
    """Typed OKX v5 place-order instruction sent from an unprivileged engine child."""

    operation_id: str
    client_order_id: str
    inst_id: str
    td_mode: str
    side: str
    ord_type: str
    sz: str
    px: str | None = None
    tgt_ccy: str | None = None
    reduce_only: bool | None = None
    simulated: bool = False


@dataclass(frozen=True)
class OkxGatewayCancelOrderRequest:
    """Typed OKX v5 single-order cancel instruction sent to the gateway."""

    operation_id: str
    inst_id: str
    client_order_id: str = ""
    venue_order_id: str | None = None
    simulated: bool = False

    def __post_init__(self) -> None:
        if not self.inst_id:
            raise ValueError("inst_id is required for OKX gateway cancel")
        if not self.venue_order_id and not self.client_order_id:
            raise ValueError("venue_order_id or client_order_id is required for OKX cancel")


@dataclass(frozen=True)
class OkxGatewayReadRequest:
    """Typed authenticated OKX v5 GET request restricted to the closed read-kind enum."""

    kind: OkxGatewayReadKind
    params: Mapping[str, str] = field(default_factory=dict)
    simulated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.kind, OkxGatewayReadKind):
            raise TypeError(f"unsupported OKX gateway read kind: {self.kind!r}")
        for key, value in self.params.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise TypeError("OKX gateway read params must be string key/value pairs")


@dataclass(frozen=True)
class OkxGatewayMutationOutcome:
    """Typed response returned by the gateway for a submit or cancel mutation."""

    status: OkxGatewayMutationStatus
    venue_order_id: str | None
    http_status: int | None
    detail: str
    quarantined: bool = False
    raw_response: object = None


@dataclass(frozen=True)
class OkxGatewayReadPayload:
    """Typed envelope wrapping a gateway-proxied authenticated OKX v5 GET response."""

    payload: dict[str, object]


class OkxMutationGateway(Protocol):
    """Exclusive mutation and authenticated-read boundary for a managed OKX engine."""

    def submit_mutation(
        self, request: OkxGatewaySubmitOrderRequest
    ) -> OkxGatewayMutationOutcome: ...

    def cancel_mutation(
        self, request: OkxGatewayCancelOrderRequest
    ) -> OkxGatewayMutationOutcome: ...

    def read(self, request: OkxGatewayReadRequest) -> OkxGatewayReadPayload: ...

    def close(self) -> None: ...


def _read_env(name: str) -> str | None:
    if env_hook._reader is not None:
        return env_hook.read_process_env(name)
    return os.environ.get(name)


def _claim_adopted_gateway_fd(fd: int) -> None:
    with _ADOPTED_GATEWAY_FDS_LOCK:
        if fd in _ADOPTED_GATEWAY_FDS:
            raise ManagedEnvSigningDeniedError(
                "adopted_okx_mutation_gateway",
                reason="gateway_fd_already_adopted",
            )
        _ADOPTED_GATEWAY_FDS.add(fd)


def _release_adopted_gateway_fd(fd: int) -> None:
    with _ADOPTED_GATEWAY_FDS_LOCK:
        _ADOPTED_GATEWAY_FDS.discard(fd)


def okx_direct_signing_blocked() -> bool:
    """True when the current process is fenced off from direct OKX authenticated signing."""
    fence = (_read_env(OKX_MANAGED_ENV_FENCE_ENV) or "").strip()
    required = (_read_env(OKX_GATEWAY_REQUIRED_ENV) or "").strip()
    gateway_fd = _read_env(OKX_SIGNING_GATEWAY_FD_ENV) or ""
    return fence == "1" or required == "1" or bool(gateway_fd)


def require_unmanaged_okx_direct_signing(caller: str) -> None:
    """Fail closed if direct OKX signing is attempted while managed-env fencing is active."""
    if okx_direct_signing_blocked():
        raise ManagedEnvSigningDeniedError(caller)


def pack_okx_gateway_frame(payload: Mapping[str, object]) -> bytes:
    """Serialize one JSON frame with a 4-byte big-endian unsigned length prefix."""
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(encoded) > OKX_GATEWAY_MAX_FRAME_BYTES:
        raise ValueError(
            f"gateway frame exceeds {OKX_GATEWAY_MAX_FRAME_BYTES} bytes ({len(encoded)})"
        )
    return _HEADER_STRUCT.pack(len(encoded)) + encoded


def _remaining_timeout(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise OkxGatewayTransportError("gateway socket deadline exceeded")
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
            raise OkxGatewayTransportError("gateway socket send made no progress")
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
            raise OkxGatewayTransportError("unexpected EOF mid-frame on gateway socket")
        chunks.append(chunk)
        remaining_bytes -= len(chunk)
    return b"".join(chunks)


def recv_okx_gateway_frame(
    sock: socket.socket,
    *,
    deadline: float | None = None,
) -> dict[str, object] | None:
    """Read one length-prefixed JSON object frame from *sock*, or ``None`` on clean EOF."""
    header = _recv_exact(sock, _HEADER_STRUCT.size, deadline=deadline)
    if header is None:
        return None
    (length,) = _HEADER_STRUCT.unpack(header)
    if length == 0 or length > OKX_GATEWAY_MAX_FRAME_BYTES:
        raise OkxGatewayTransportError(f"invalid gateway frame length: {length}")
    raw = _recv_exact(sock, length, deadline=deadline)
    if raw is None:
        raise OkxGatewayTransportError("unexpected EOF reading gateway frame payload")
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise OkxGatewayTransportError("gateway frame payload is not valid UTF-8 JSON") from exc
    if not isinstance(decoded, dict):
        raise OkxGatewayTransportError("gateway frame payload must be a JSON object")
    return decoded


def _parse_mutation_outcome(reply: Mapping[str, object]) -> OkxGatewayMutationOutcome:
    raw_status = reply.get("status")
    if not isinstance(raw_status, str):
        return OkxGatewayMutationOutcome(
            status=OkxGatewayMutationStatus.AMBIGUOUS,
            venue_order_id=None,
            http_status=None,
            detail="malformed_gateway_status",
            quarantined=True,
        )
    try:
        status = OkxGatewayMutationStatus(raw_status)
    except ValueError:
        return OkxGatewayMutationOutcome(
            status=OkxGatewayMutationStatus.AMBIGUOUS,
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
    detail = raw_detail if isinstance(raw_detail, str) else ""
    quarantined = bool(reply.get("quarantined", False))
    return OkxGatewayMutationOutcome(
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
            "adopted_okx_mutation_gateway",
            reason="malformed_gateway_fd",
        )
    fd = int(raw_fd)
    if fd < 3:
        raise ManagedEnvSigningDeniedError(
            "adopted_okx_mutation_gateway",
            reason="invalid_gateway_fd",
        )
    try:
        file_stat = os.fstat(fd)
    except OSError as exc:
        raise ManagedEnvSigningDeniedError(
            "adopted_okx_mutation_gateway",
            reason="invalid_gateway_fd",
        ) from exc
    if not stat.S_ISSOCK(file_stat.st_mode):
        raise ManagedEnvSigningDeniedError(
            "adopted_okx_mutation_gateway",
            reason="gateway_fd_not_socket",
        )
    try:
        probe_fd = os.dup(fd)
    except OSError as exc:
        raise ManagedEnvSigningDeniedError(
            "adopted_okx_mutation_gateway",
            reason="invalid_gateway_fd",
        ) from exc
    with socket.socket(fileno=probe_fd) as probe:
        if probe.family != socket.AF_UNIX:
            raise ManagedEnvSigningDeniedError(
                "adopted_okx_mutation_gateway",
                reason="gateway_fd_not_unix_socket",
            )
        sock_type = probe.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE)
        if sock_type != socket.SOCK_STREAM:
            raise ManagedEnvSigningDeniedError(
                "adopted_okx_mutation_gateway",
                reason="gateway_fd_not_stream_socket",
            )
    return fd


class SocketOkxMutationGateway:
    """Child-side OKX REST gateway client over an inherited Unix stream socketpair.

    Holds zero signing material and zero API credentials. Any transport disruption during
    a mutation poisons the socket and raises ``OrderStateUnknownError`` (never retries).
    """

    def __init__(
        self,
        sock: socket.socket,
        *,
        timeout_seconds: float = OKX_GATEWAY_SOCKET_TIMEOUT_SECONDS,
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
        timeout_seconds: float = OKX_GATEWAY_SOCKET_TIMEOUT_SECONDS,
    ) -> SocketOkxMutationGateway:
        return cls(socket.socket(fileno=fd), timeout_seconds=timeout_seconds)

    def _close_socket_locked(self) -> None:
        sock = self._sock
        if sock is None:
            return
        self._sock = None
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            logger.debug("okx_gateway_socket_shutdown_skipped")
        sock.close()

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
                raise OkxGatewayTransportError("gateway socket is closed")
            sock = self._sock
            if sock is None:
                reason = self._poisoned_reason or "socket_closed"
                raise OkxGatewayTransportError(f"gateway socket is poisoned ({reason})")
            self._next_id += 1
            request_id = self._next_id
            frame = pack_okx_gateway_frame({"id": request_id, "op": op, "args": dict(args)})
            deadline = time.monotonic() + self._timeout_seconds
            transport_exc: BaseException | None = None
            try:
                _send_all_with_deadline(sock, frame, deadline)
                reply = recv_okx_gateway_frame(sock, deadline=deadline)
            except (OSError, OkxGatewayTransportError, ValueError) as exc:
                self._poisoned_reason = type(exc).__name__
                self._close_socket_locked()
                transport_exc = exc
            if transport_exc is not None:
                error_type = type(transport_exc).__name__
                if is_mutation:
                    logger.error(
                        f"okx_gateway_{op}_transport_unknown",
                        extra={"operation_id": operation_id, "error_type": error_type},
                    )
                    raise OrderStateUnknownError(
                        f"OKX gateway {op} transport failure ({error_type}); order state is unknown"
                    ) from transport_exc
                raise OkxGatewayTransportError(
                    f"OKX gateway {op} transport failure ({error_type})"
                ) from transport_exc
            if reply is None:
                self._poisoned_reason = "eof_before_reply"
                self._close_socket_locked()
                if is_mutation:
                    logger.error(
                        f"okx_gateway_{op}_eof_unknown",
                        extra={"operation_id": operation_id},
                    )
                    raise OrderStateUnknownError(
                        f"OKX gateway {op} closed before reply; order state is unknown"
                    )
                raise OkxGatewayTransportError("gateway socket closed before reply")
            reply_id = reply.get("id")
            if type(reply_id) is not int or reply_id != request_id:
                self._poisoned_reason = "reply_id_mismatch"
                self._close_socket_locked()
                if is_mutation:
                    logger.error(
                        f"okx_gateway_{op}_reply_id_mismatch",
                        extra={"operation_id": operation_id},
                    )
                    raise OrderStateUnknownError(
                        f"OKX gateway {op} reply id mismatch; order state is unknown"
                    )
                raise OkxGatewayTransportError("gateway reply id mismatch")
            return reply

    def _mutation_roundtrip(
        self,
        op: str,
        args: Mapping[str, object],
        *,
        operation_id: str,
    ) -> OkxGatewayMutationOutcome:
        reply = self._roundtrip(op, args, is_mutation=True, operation_id=operation_id)
        outcome = _parse_mutation_outcome(reply)
        if outcome.status is OkxGatewayMutationStatus.AUTHORITY_LOST:
            raise OkxGatewayAuthorityLostError(outcome.detail, quarantined=outcome.quarantined)
        return outcome

    def submit_mutation(self, request: OkxGatewaySubmitOrderRequest) -> OkxGatewayMutationOutcome:
        """Submit one OKX order through the trusted parent/server signing gateway."""
        require_deployed_env_for("SocketOkxMutationGateway.submit_mutation")
        args: dict[str, object] = {
            "operation_id": request.operation_id,
            "client_order_id": request.client_order_id,
            "inst_id": request.inst_id,
            "td_mode": request.td_mode,
            "side": request.side,
            "ord_type": request.ord_type,
            "sz": request.sz,
            "simulated": request.simulated,
        }
        if request.px is not None:
            args["px"] = request.px
        if request.tgt_ccy is not None:
            args["tgt_ccy"] = request.tgt_ccy
        if request.reduce_only is not None:
            args["reduce_only"] = request.reduce_only
        return self._mutation_roundtrip("submit", args, operation_id=request.operation_id)

    def cancel_mutation(self, request: OkxGatewayCancelOrderRequest) -> OkxGatewayMutationOutcome:
        """Cancel one OKX order through the trusted parent/server signing gateway."""
        require_deployed_env_for("SocketOkxMutationGateway.cancel_mutation")
        args: dict[str, object] = {
            "operation_id": request.operation_id,
            "inst_id": request.inst_id,
            "simulated": request.simulated,
        }
        if request.client_order_id:
            args["client_order_id"] = request.client_order_id
        if request.venue_order_id is not None:
            args["venue_order_id"] = request.venue_order_id
        return self._mutation_roundtrip("cancel", args, operation_id=request.operation_id)

    def read(self, request: OkxGatewayReadRequest) -> OkxGatewayReadPayload:
        """Execute one allowlisted authenticated OKX v5 GET through the gateway."""
        if not isinstance(request.kind, OkxGatewayReadKind):
            raise TypeError(f"unsupported OKX gateway read kind: {request.kind!r}")
        reply = self._roundtrip(
            "read",
            {
                "kind": request.kind.value,
                "params": dict(request.params),
                "simulated": request.simulated,
            },
            is_mutation=False,
        )
        if reply.get("status") == OkxGatewayMutationStatus.AUTHORITY_LOST.value:
            raw_detail = reply.get("detail")
            detail = raw_detail if isinstance(raw_detail, str) else "authority_lost"
            raise OkxGatewayAuthorityLostError(
                detail, quarantined=bool(reply.get("quarantined", False))
            )
        if reply.get("err"):
            raise OkxGatewayTransportError(str(reply.get("message") or reply.get("err")))
        payload = reply.get("payload")
        if not isinstance(payload, dict):
            with self._lock:
                self._poisoned_reason = "invalid_read_payload"
                self._close_socket_locked()
            raise OkxGatewayTransportError("gateway read payload must be a JSON object")
        return OkxGatewayReadPayload(payload=payload)


def adopted_okx_mutation_gateway() -> SocketOkxMutationGateway | None:
    """Adopt the inherited OKX signing gateway socket FD when running in a fenced child."""
    raw_fd = _read_env(OKX_SIGNING_GATEWAY_FD_ENV)
    required = (_read_env(OKX_GATEWAY_REQUIRED_ENV) or "").strip() == "1"
    if raw_fd is None or raw_fd == "":
        if required:
            raise ManagedEnvSigningDeniedError(
                "adopted_okx_mutation_gateway",
                reason="gateway_fd_missing",
            )
        return None
    fd = _validate_unix_stream_socket_fd(raw_fd)
    _claim_adopted_gateway_fd(fd)
    gateway: SocketOkxMutationGateway | None = None
    try:
        os.set_inheritable(fd, False)
        gateway = SocketOkxMutationGateway.from_fd(fd)
    finally:
        if gateway is None:
            _release_adopted_gateway_fd(fd)
    gateway._adopted_fd = fd
    return gateway
