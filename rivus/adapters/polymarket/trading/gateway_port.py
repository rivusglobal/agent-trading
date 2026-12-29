"""Child-side Polymarket mutation gateway client and managed-wallet direct-mutation fence.

When a live Polymarket engine runs under server-side proxy-lease custody, the child
process holds no signing key or CLOB API secret. All order submissions, cancellations,
and authenticated CLOB reads travel over an inherited socketpair to the trusted parent
relay, which forwards them to the server-side gateway. Direct CLOB mutations from child
or legacy clients are refused on managed wallets.
"""

from __future__ import annotations

import json
import logging
import socket
import struct
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Protocol

from rivus.core.infra.process.deployed_env import require_deployed_env_for
from rivus.core.infra.process.env_hook import read_process_env

logger = logging.getLogger(__name__)

POLYMARKET_MUTATION_GATEWAY_FD_ENV: Final[str] = "RIVUS_POLYMARKET_MUTATION_GATEWAY_FD"
POLYMARKET_MANAGED_WALLET_FENCE_ENV: Final[str] = "RIVUS_POLYMARKET_MANAGED_WALLET_FENCE"
POLYMARKET_GATEWAY_REQUIRED_ENV: Final[str] = "RIVUS_POLYMARKET_GATEWAY_REQUIRED"
POLYMARKET_GATEWAY_MAX_FRAME_BYTES: Final[int] = 1_048_576
POLYMARKET_GATEWAY_SOCKET_TIMEOUT_SECONDS: Final[float] = 20.0

_HEADER_STRUCT: Final = struct.Struct(">I")
_ADOPTED_GATEWAY_FDS_LOCK: Final = threading.Lock()
_ADOPTED_GATEWAY_FDS: set[int] = set()


def _claim_adopted_gateway_fd(fd: int) -> None:
    with _ADOPTED_GATEWAY_FDS_LOCK:
        if fd in _ADOPTED_GATEWAY_FDS:
            raise ManagedWalletMutationDeniedError(
                "adopted_polymarket_mutation_gateway",
                reason="gateway_fd_already_adopted",
            )
        _ADOPTED_GATEWAY_FDS.add(fd)


def _release_adopted_gateway_fd(fd: int) -> None:
    with _ADOPTED_GATEWAY_FDS_LOCK:
        _ADOPTED_GATEWAY_FDS.discard(fd)


class GatewayMutationStatus(StrEnum):
    """Typed outcome of a gateway-mediated Polymarket mutation."""

    ACCEPTED = "accepted"
    DECLINED = "declined"
    AMBIGUOUS = "ambiguous"
    AUTHORITY_LOST = "authority_lost"


class ManagedWalletMutationDeniedError(RuntimeError):
    """Raised when an unfenced direct CLOB mutation is attempted on a managed wallet."""

    def __init__(self, caller: str, reason: str = "direct_mutation_blocked") -> None:
        self.caller = caller
        self.reason = reason
        super().__init__(
            f"{caller} refused: direct Polymarket CLOB mutation is blocked on managed wallets "
            f"({reason}); mutations must execute exclusively through the proxy-lease gateway"
        )


class GatewayAuthorityLostError(RuntimeError):
    """Raised when the gateway denies an operation due to lost/stale lease, rotation, or halt."""

    def __init__(self, detail: str, *, quarantined: bool = False) -> None:
        self.detail = detail
        self.quarantined = quarantined
        super().__init__(f"Polymarket gateway authority lost ({detail})")


class GatewayTransportError(RuntimeError):
    """Raised when the child-to-parent gateway link fails on a read or framing boundary."""


@dataclass(frozen=True)
class GatewaySubmitOrderRequest:
    """Typed submit instruction sent from an unprivileged engine child to the gateway."""

    operation_id: str
    client_order_id: str
    token_id: str
    side: str
    price: str
    size: str
    order_type: str = "GTC"
    tick_size: str | None = None
    neg_risk: bool | None = None


@dataclass(frozen=True)
class GatewayCancelOrderRequest:
    """Typed single-order cancel instruction sent to the gateway."""

    operation_id: str
    client_order_id: str
    venue_order_id: str


@dataclass(frozen=True)
class GatewayMutationOutcome:
    """Typed response returned by the gateway for a submit or cancel mutation."""

    status: GatewayMutationStatus
    venue_order_id: str | None
    http_status: int | None
    detail: str
    quarantined: bool = False
    raw_response: object = None


@dataclass(frozen=True)
class GatewayReadPayload:
    """Typed envelope wrapping a gateway-proxied authenticated CLOB read."""

    payload: object


class PolymarketMutationGateway(Protocol):
    """Exclusive mutation and authenticated-read boundary for a managed Polymarket engine."""

    def submit_mutation(self, request: GatewaySubmitOrderRequest) -> GatewayMutationOutcome: ...

    def cancel_mutation(self, request: GatewayCancelOrderRequest) -> GatewayMutationOutcome: ...

    def read_open_orders(self) -> GatewayReadPayload: ...

    def read_order(self, venue_order_id: str) -> GatewayReadPayload: ...

    def read_trades_paginated(
        self,
        *,
        maker_address: str | None,
        market: str | None,
        asset_id: str | None,
        cursor: str,
    ) -> GatewayReadPayload: ...

    def read_balance_allowance(
        self,
        *,
        asset_type: str,
        token_id: str | None,
    ) -> GatewayReadPayload: ...

    def close(self) -> None: ...


def managed_wallet_direct_mutation_blocked() -> bool:
    """True when the current process is fenced off from direct Polymarket CLOB mutations."""
    fence = (read_process_env(POLYMARKET_MANAGED_WALLET_FENCE_ENV) or "").strip()
    required = (read_process_env(POLYMARKET_GATEWAY_REQUIRED_ENV) or "").strip()
    gateway_fd = (read_process_env(POLYMARKET_MUTATION_GATEWAY_FD_ENV) or "").strip()
    return fence == "1" or required == "1" or bool(gateway_fd)


def require_unmanaged_direct_mutation(caller: str) -> None:
    """Fail closed if direct CLOB mutation is attempted while managed-wallet fencing is active."""
    if managed_wallet_direct_mutation_blocked():
        raise ManagedWalletMutationDeniedError(caller)


def pack_gateway_frame(payload: Mapping[str, object]) -> bytes:
    """Serialize one JSON frame with a 4-byte big-endian length prefix."""
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(encoded) > POLYMARKET_GATEWAY_MAX_FRAME_BYTES:
        raise ValueError(
            f"gateway frame exceeds {POLYMARKET_GATEWAY_MAX_FRAME_BYTES} bytes ({len(encoded)})"
        )
    return _HEADER_STRUCT.pack(len(encoded)) + encoded


def _recv_exact(sock: socket.socket, size: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            if not chunks:
                return None
            raise GatewayTransportError("unexpected EOF mid-frame on gateway socket")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_gateway_frame(sock: socket.socket) -> dict[str, object] | None:
    """Read one length-prefixed JSON object frame from *sock*, or ``None`` on clean EOF."""
    header = _recv_exact(sock, _HEADER_STRUCT.size)
    if header is None:
        return None
    (length,) = _HEADER_STRUCT.unpack(header)
    if length == 0 or length > POLYMARKET_GATEWAY_MAX_FRAME_BYTES:
        raise GatewayTransportError(f"invalid gateway frame length: {length}")
    raw = _recv_exact(sock, length)
    if raw is None:
        raise GatewayTransportError("unexpected EOF reading gateway frame payload")
    decoded = json.loads(raw.decode("utf-8"))
    if not isinstance(decoded, dict):
        raise GatewayTransportError("gateway frame payload must be a JSON object")
    return decoded


def _parse_mutation_outcome(reply: Mapping[str, object]) -> GatewayMutationOutcome:
    raw_status = reply.get("status")
    if not isinstance(raw_status, str):
        return GatewayMutationOutcome(
            status=GatewayMutationStatus.AMBIGUOUS,
            venue_order_id=None,
            http_status=None,
            detail="malformed_gateway_status",
            quarantined=True,
        )
    try:
        status = GatewayMutationStatus(raw_status)
    except ValueError:
        return GatewayMutationOutcome(
            status=GatewayMutationStatus.AMBIGUOUS,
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
    return GatewayMutationOutcome(
        status=status,
        venue_order_id=venue_order_id,
        http_status=http_status,
        detail=detail,
        quarantined=quarantined,
        raw_response=reply.get("raw_response"),
    )


class SocketPolymarketMutationGateway:
    """Child-side gateway client over an inherited Unix socketpair.

    Holds zero signing material and zero API credentials. Any transport disruption during
    a mutation returns ``AMBIGUOUS`` (never ``DECLINED``), preventing blind retries.
    """

    def __init__(
        self,
        sock: socket.socket,
        *,
        timeout_seconds: float = POLYMARKET_GATEWAY_SOCKET_TIMEOUT_SECONDS,
    ) -> None:
        self._sock: socket.socket | None = sock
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
        timeout_seconds: float = POLYMARKET_GATEWAY_SOCKET_TIMEOUT_SECONDS,
    ) -> SocketPolymarketMutationGateway:
        return cls(socket.socket(fileno=fd), timeout_seconds=timeout_seconds)

    def _close_socket_locked(self) -> None:
        sock = self._sock
        if sock is None:
            return
        self._sock = None
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            logger.debug("polymarket_gateway_socket_shutdown_skipped")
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

    def _roundtrip(self, op: str, args: Mapping[str, object]) -> dict[str, object]:
        with self._lock:
            if self._closed:
                raise GatewayTransportError("gateway socket is closed")
            sock = self._sock
            if sock is None:
                reason = self._poisoned_reason or "socket_closed"
                raise GatewayTransportError(f"gateway socket is poisoned ({reason})")
            self._next_id += 1
            request_id = self._next_id
            frame = pack_gateway_frame({"id": request_id, "op": op, "args": dict(args)})
            try:
                sock.sendall(frame)
                reply = recv_gateway_frame(sock)
            except (OSError, GatewayTransportError, ValueError) as exc:
                self._poisoned_reason = type(exc).__name__
                self._close_socket_locked()
                raise
            if reply is None:
                self._poisoned_reason = "eof_before_reply"
                self._close_socket_locked()
                raise GatewayTransportError("gateway socket closed before reply")
            if reply.get("id") != request_id:
                self._poisoned_reason = "reply_id_mismatch"
                self._close_socket_locked()
                raise GatewayTransportError("gateway reply id mismatch")
            return reply

    def _mutation_roundtrip(
        self,
        op: str,
        args: Mapping[str, object],
        *,
        operation_id: str,
        ambiguous_venue_order_id: str | None = None,
    ) -> GatewayMutationOutcome:
        transport_error: str | None = None
        reply: dict[str, object] | None = None
        try:
            reply = self._roundtrip(op, args)
        except (OSError, GatewayTransportError, ValueError) as exc:
            transport_error = type(exc).__name__
        if transport_error is not None or reply is None:
            logger.error(
                f"polymarket_gateway_{op}_transport_ambiguous",
                extra={"operation_id": operation_id, "error_type": transport_error},
            )
            return GatewayMutationOutcome(
                status=GatewayMutationStatus.AMBIGUOUS,
                venue_order_id=ambiguous_venue_order_id,
                http_status=None,
                detail=f"gateway_transport_error:{transport_error}",
                quarantined=True,
            )
        outcome = _parse_mutation_outcome(reply)
        if outcome.status is GatewayMutationStatus.AUTHORITY_LOST:
            raise GatewayAuthorityLostError(outcome.detail, quarantined=outcome.quarantined)
        return outcome

    def submit_mutation(self, request: GatewaySubmitOrderRequest) -> GatewayMutationOutcome:
        """Submit one GTC order through the trusted parent/server gateway."""
        require_deployed_env_for("SocketPolymarketMutationGateway.submit_mutation")
        args: dict[str, object] = {
            "operation_id": request.operation_id,
            "client_order_id": request.client_order_id,
            "token_id": request.token_id,
            "side": request.side,
            "price": request.price,
            "size": request.size,
            "order_type": request.order_type,
        }
        if request.tick_size is not None:
            args["tick_size"] = request.tick_size
        if request.neg_risk is not None:
            args["neg_risk"] = request.neg_risk
        return self._mutation_roundtrip("submit", args, operation_id=request.operation_id)

    def cancel_mutation(self, request: GatewayCancelOrderRequest) -> GatewayMutationOutcome:
        """Cancel one order through the trusted parent/server gateway."""
        require_deployed_env_for("SocketPolymarketMutationGateway.cancel_mutation")
        args: dict[str, object] = {
            "operation_id": request.operation_id,
            "client_order_id": request.client_order_id,
            "venue_order_id": request.venue_order_id,
        }
        return self._mutation_roundtrip(
            "cancel",
            args,
            operation_id=request.operation_id,
            ambiguous_venue_order_id=request.venue_order_id,
        )

    def _read_op(self, op: str, args: Mapping[str, object]) -> GatewayReadPayload:
        reply = self._roundtrip(op, args)
        if reply.get("err"):
            raise GatewayTransportError(str(reply.get("message") or reply.get("err")))
        return GatewayReadPayload(payload=reply.get("payload"))

    def read_open_orders(self) -> GatewayReadPayload:
        return self._read_op("get_open_orders", {})

    def read_order(self, venue_order_id: str) -> GatewayReadPayload:
        return self._read_op("get_order", {"venue_order_id": venue_order_id})

    def read_trades_paginated(
        self,
        *,
        maker_address: str | None,
        market: str | None,
        asset_id: str | None,
        cursor: str,
    ) -> GatewayReadPayload:
        return self._read_op(
            "get_trades_paginated",
            {
                "maker_address": maker_address,
                "market": market,
                "asset_id": asset_id,
                "cursor": cursor,
            },
        )

    def read_balance_allowance(
        self,
        *,
        asset_type: str,
        token_id: str | None,
    ) -> GatewayReadPayload:
        return self._read_op(
            "get_balance_allowance",
            {"asset_type": asset_type, "token_id": token_id},
        )


def adopted_polymarket_mutation_gateway() -> SocketPolymarketMutationGateway | None:
    """Adopt the inherited gateway socket FD when running in a fenced engine child."""
    raw_fd = (read_process_env(POLYMARKET_MUTATION_GATEWAY_FD_ENV) or "").strip()
    required = (read_process_env(POLYMARKET_GATEWAY_REQUIRED_ENV) or "").strip() == "1"
    if not raw_fd:
        if required:
            raise ManagedWalletMutationDeniedError(
                "adopted_polymarket_mutation_gateway",
                reason="gateway_fd_missing",
            )
        return None
    try:
        fd = int(raw_fd)
    except ValueError as exc:
        raise ManagedWalletMutationDeniedError(
            "adopted_polymarket_mutation_gateway",
            reason="malformed_gateway_fd",
        ) from exc
    if fd < 3:
        raise ManagedWalletMutationDeniedError(
            "adopted_polymarket_mutation_gateway",
            reason="invalid_gateway_fd",
        )
    _claim_adopted_gateway_fd(fd)
    gateway: SocketPolymarketMutationGateway | None = None
    try:
        gateway = SocketPolymarketMutationGateway.from_fd(fd)
    finally:
        if gateway is None:
            _release_adopted_gateway_fd(fd)
    gateway._adopted_fd = fd
    return gateway
