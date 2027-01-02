"""Tests for the OKX REST signing gateway port and managed-env direct-signing fence."""

from __future__ import annotations

import json
import os
import socket
import struct
import threading
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import pytest
import requests

from rivus.adapters.okx.market_data.exchange import (
    OKX_ACCOUNT_CONFIG_PATH,
    OKX_BALANCE_PATH,
    OKX_FILLS_PATH,
    OKX_ORDER_PATH,
    OKX_PENDING_ORDERS_PATH,
    OKX_POSITIONS_PATH,
    OKX_TICKER_PATH,
    OKXApiError,
    OKXAuthenticationError,
    OKXExchangeAdapter,
)
from rivus.adapters.okx.trading.gateway_port import (
    OKX_GATEWAY_MAX_FRAME_BYTES,
    OKX_GATEWAY_READ_PATHS,
    OKX_GATEWAY_REQUIRED_ENV,
    OKX_MANAGED_ENV_FENCE_ENV,
    OKX_SIGNING_GATEWAY_FD_ENV,
    ManagedEnvSigningDeniedError,
    OkxGatewayAuthorityLostError,
    OkxGatewayCancelOrderRequest,
    OkxGatewayMutationOutcome,
    OkxGatewayMutationStatus,
    OkxGatewayReadKind,
    OkxGatewayReadPayload,
    OkxGatewayReadRequest,
    OkxGatewaySubmitOrderRequest,
    OkxGatewayTransportError,
    SocketOkxMutationGateway,
    adopted_okx_mutation_gateway,
    okx_direct_signing_blocked,
    pack_okx_gateway_frame,
    recv_okx_gateway_frame,
)
from rivus.adapters.okx.types import OkxRequest
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.infra.process import deployed_env, env_hook
from rivus.core.infra.process.deployed_env import set_rivus_env_reader
from rivus.core.infra.process.env_hook import set_process_env_reader
from rivus.core.trading.exchange import Order
from rivus.core.trading.live.execution_engine import OrderStateUnknownError

_HEADER = struct.Struct(">I")


@pytest.fixture(autouse=True)
def _restore_process_hooks() -> Iterator[None]:
    prev_env_reader = env_hook._reader
    prev_rivus_env_reader = deployed_env._reader
    try:
        yield
    finally:
        env_hook._reader = prev_env_reader
        deployed_env._reader = prev_rivus_env_reader


def _install_env(env: dict[str, str]) -> None:
    set_process_env_reader(env.get)
    set_rivus_env_reader(lambda: env.get("RIVUS_ENV", "").strip().lower())


def _sample_submit(order_id: str = "ord-1") -> OkxGatewaySubmitOrderRequest:
    return OkxGatewaySubmitOrderRequest(
        operation_id=f"op-sub-{order_id}",
        client_order_id=order_id,
        inst_id="BTC-USDT-SWAP",
        td_mode="cross",
        side="buy",
        ord_type="limit",
        sz="2",
        px="50000",
        reduce_only=False,
        simulated=True,
    )


def _sample_cancel(
    order_id: str = "ord-1",
    *,
    venue_order_id: str | None = "12345",
    client_order_id: str = "",
) -> OkxGatewayCancelOrderRequest:
    return OkxGatewayCancelOrderRequest(
        operation_id=f"op-cxl-{order_id}",
        inst_id="BTC-USDT-SWAP",
        client_order_id=client_order_id,
        venue_order_id=venue_order_id,
        simulated=True,
    )


class _JsonResponse:
    def __init__(self, payload: dict[str, object], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)

    def json(self) -> dict[str, object]:
        return dict(self._payload)


class _RecordingHttpSession:
    def __init__(self, responses: dict[str, dict[str, object]]) -> None:
        self._responses = responses
        self.calls: list[tuple[str, str, dict[str, str]]] = []
        self.closed = False

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str],
        timeout: float | tuple[float, float],
    ) -> _JsonResponse:
        path = urlsplit(url).path
        self.calls.append(("GET", path, dict(headers)))
        return _JsonResponse(self._responses[path])

    def post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        data: str,
        timeout: float | tuple[float, float],
    ) -> _JsonResponse:
        path = urlsplit(url).path
        self.calls.append(("POST", path, dict(headers)))
        return _JsonResponse(self._responses[path])

    def close(self) -> None:
        self.closed = True


class _FakeOkxGateway:
    def __init__(self) -> None:
        self.submits: list[OkxGatewaySubmitOrderRequest] = []
        self.cancels: list[OkxGatewayCancelOrderRequest] = []
        self.reads: list[OkxGatewayReadRequest] = []
        self.closed = False
        self.next_submit = OkxGatewayMutationOutcome(
            status=OkxGatewayMutationStatus.ACCEPTED,
            venue_order_id="venue-9001",
            http_status=200,
            detail="ok",
        )
        self.next_cancel = OkxGatewayMutationOutcome(
            status=OkxGatewayMutationStatus.ACCEPTED,
            venue_order_id="venue-9001",
            http_status=200,
            detail="ok",
        )
        self.read_replies: dict[OkxGatewayReadKind, dict[str, object]] = {
            OkxGatewayReadKind.ACCOUNT_CONFIG: {"code": "0", "data": [{"posMode": "net_mode"}]},
            OkxGatewayReadKind.ACCOUNT_BALANCE: {
                "code": "0",
                "data": [{"totalEq": "1000", "details": []}],
            },
            OkxGatewayReadKind.ACCOUNT_POSITIONS: {"code": "0", "data": []},
            OkxGatewayReadKind.TRADE_ORDER: {
                "code": "0",
                "data": [
                    {
                        "ordId": "venue-9001",
                        "clOrdId": "ord-1",
                        "instId": "BTC-USDT-SWAP",
                        "instType": "SWAP",
                        "side": "buy",
                        "sz": "2",
                        "px": "50000",
                        "accFillSz": "0",
                        "avgPx": "",
                        "state": "live",
                    }
                ],
            },
            OkxGatewayReadKind.ORDERS_PENDING: {"code": "0", "data": []},
            OkxGatewayReadKind.TRADE_FILLS: {"code": "0", "data": []},
        }
        self.read_error: Exception | None = None

    def submit_mutation(self, request: OkxGatewaySubmitOrderRequest) -> OkxGatewayMutationOutcome:
        self.submits.append(request)
        if self.next_submit.status is OkxGatewayMutationStatus.AUTHORITY_LOST:
            raise OkxGatewayAuthorityLostError(
                self.next_submit.detail, quarantined=self.next_submit.quarantined
            )
        return self.next_submit

    def cancel_mutation(self, request: OkxGatewayCancelOrderRequest) -> OkxGatewayMutationOutcome:
        self.cancels.append(request)
        if self.next_cancel.status is OkxGatewayMutationStatus.AUTHORITY_LOST:
            raise OkxGatewayAuthorityLostError(
                self.next_cancel.detail, quarantined=self.next_cancel.quarantined
            )
        return self.next_cancel

    def read(self, request: OkxGatewayReadRequest) -> OkxGatewayReadPayload:
        self.reads.append(request)
        if self.read_error is not None:
            raise self.read_error
        return OkxGatewayReadPayload(payload=self.read_replies[request.kind])

    def close(self) -> None:
        self.closed = True


def _public_responses() -> dict[str, dict[str, object]]:
    return {
        "/api/v5/public/instruments": {
            "code": "0",
            "data": [
                {
                    "instId": "BTC-USDT-SWAP",
                    "ctType": "linear",
                    "ctVal": "0.01",
                    "ctMult": "1",
                    "lotSz": "1",
                    "minSz": "1",
                    "tickSz": "0.1",
                }
            ],
        },
        OKX_TICKER_PATH: {
            "code": "0",
            "data": [{"instId": "BTC-USDT", "last": "50000", "bidPx": "49999", "askPx": "50001"}],
        },
    }


def test_read_kind_enum_matches_exact_okx_authenticated_get_surface() -> None:
    assert set(OkxGatewayReadKind) == {
        OkxGatewayReadKind.ACCOUNT_CONFIG,
        OkxGatewayReadKind.ACCOUNT_BALANCE,
        OkxGatewayReadKind.ACCOUNT_POSITIONS,
        OkxGatewayReadKind.TRADE_ORDER,
        OkxGatewayReadKind.ORDERS_PENDING,
        OkxGatewayReadKind.TRADE_FILLS,
    }
    assert OKX_GATEWAY_READ_PATHS == {
        OkxGatewayReadKind.ACCOUNT_CONFIG: OKX_ACCOUNT_CONFIG_PATH,
        OkxGatewayReadKind.ACCOUNT_BALANCE: OKX_BALANCE_PATH,
        OkxGatewayReadKind.ACCOUNT_POSITIONS: OKX_POSITIONS_PATH,
        OkxGatewayReadKind.TRADE_ORDER: OKX_ORDER_PATH,
        OkxGatewayReadKind.ORDERS_PENDING: OKX_PENDING_ORDERS_PATH,
        OkxGatewayReadKind.TRADE_FILLS: OKX_FILLS_PATH,
    }


def test_read_and_cancel_request_validation_rejects_invalid_inputs() -> None:
    with pytest.raises(TypeError, match="unsupported OKX gateway read kind"):
        OkxGatewayReadRequest(kind=cast(OkxGatewayReadKind, "orders_history"))
    with pytest.raises(TypeError, match="string key/value"):
        OkxGatewayReadRequest(
            kind=OkxGatewayReadKind.ACCOUNT_POSITIONS,
            params=cast(dict[str, str], {"instType": 123}),
        )
    with pytest.raises(ValueError, match="inst_id is required"):
        OkxGatewayCancelOrderRequest(operation_id="op-1", inst_id="", venue_order_id="1")
    with pytest.raises(ValueError, match="venue_order_id or client_order_id"):
        OkxGatewayCancelOrderRequest(operation_id="op-1", inst_id="BTC-USDT-SWAP")


def test_socket_gateway_roundtrips_submit_cancel_and_every_read_kind() -> None:
    _install_env({"RIVUS_ENV": "prod"})
    parent_sock, child_sock = socket.socketpair()
    received_ops: list[dict[str, object]] = []

    def _serve() -> None:
        try:
            while True:
                req = recv_okx_gateway_frame(parent_sock)
                if req is None:
                    return
                received_ops.append(req)
                op = req["op"]
                if op in ("submit", "cancel"):
                    reply: dict[str, object] = {
                        "id": req["id"],
                        "status": "accepted",
                        "venue_order_id": "v-777",
                        "http_status": 200,
                        "detail": "ok",
                    }
                else:
                    args = cast(dict[str, object], req["args"])
                    reply = {
                        "id": req["id"],
                        "payload": {"code": "0", "data": [], "echo_kind": args["kind"]},
                    }
                parent_sock.sendall(pack_okx_gateway_frame(reply))
        finally:
            parent_sock.close()

    server = threading.Thread(target=_serve, daemon=True)
    server.start()
    client = SocketOkxMutationGateway(child_sock, timeout_seconds=2.0)
    try:
        sub = client.submit_mutation(_sample_submit("ord-1"))
        assert sub.status is OkxGatewayMutationStatus.ACCEPTED
        assert sub.venue_order_id == "v-777"

        cxl = client.cancel_mutation(_sample_cancel("ord-1"))
        assert cxl.status is OkxGatewayMutationStatus.ACCEPTED
        assert cxl.venue_order_id == "v-777"

        for kind in OkxGatewayReadKind:
            res = client.read(OkxGatewayReadRequest(kind=kind, params={"k": kind.value}))
            assert res.payload["echo_kind"] == kind.value
    finally:
        client.close()
        server.join(timeout=2.0)

    assert [row["op"] for row in received_ops] == [
        "submit",
        "cancel",
        *["read"] * len(OkxGatewayReadKind),
    ]
    assert cast(dict[str, object], received_ops[0]["args"])["px"] == "50000"
    assert cast(dict[str, object], received_ops[1]["args"])["venue_order_id"] == "12345"


def test_socket_gateway_rejects_oversized_request_frame_without_sending() -> None:
    _install_env({"RIVUS_ENV": "prod"})
    parent_sock, child_sock = socket.socketpair()
    client = SocketOkxMutationGateway(child_sock, timeout_seconds=2.0)
    try:
        oversized = "x" * (OKX_GATEWAY_MAX_FRAME_BYTES + 1)
        with pytest.raises(ValueError, match="exceeds"):
            client.read(
                OkxGatewayReadRequest(
                    kind=OkxGatewayReadKind.ACCOUNT_CONFIG,
                    params={"pad": oversized},
                )
            )
    finally:
        client.close()
        parent_sock.close()


@pytest.mark.parametrize(
    "bad_frame",
    [
        _HEADER.pack(0),
        _HEADER.pack(OKX_GATEWAY_MAX_FRAME_BYTES + 1),
        _HEADER.pack(4) + b"ab",
        _HEADER.pack(3) + b"\xff\xfe\xfd",
        _HEADER.pack(2) + b"[]",
        pack_okx_gateway_frame({"id": 999, "payload": {"code": "0"}}),
        pack_okx_gateway_frame({"id": True, "payload": {"code": "0"}}),
        pack_okx_gateway_frame({"id": 1, "payload": ["not-a-dict"]}),
    ],
)
def test_socket_gateway_poisons_on_malformed_or_mismatched_read_frames(bad_frame: bytes) -> None:
    _install_env({"RIVUS_ENV": "prod"})
    parent_sock, child_sock = socket.socketpair()
    requests_seen = 0

    def _serve() -> None:
        nonlocal requests_seen
        try:
            req = recv_okx_gateway_frame(parent_sock)
            if req is not None:
                requests_seen += 1
                parent_sock.sendall(bad_frame)
        finally:
            parent_sock.close()

    server = threading.Thread(target=_serve, daemon=True)
    server.start()
    client = SocketOkxMutationGateway(child_sock, timeout_seconds=1.0)
    try:
        with pytest.raises(OkxGatewayTransportError):
            client.read(OkxGatewayReadRequest(kind=OkxGatewayReadKind.ACCOUNT_BALANCE))

        # Subsequent calls fail closed immediately without touching the socket.
        with pytest.raises(OkxGatewayTransportError, match="poisoned"):
            client.read(OkxGatewayReadRequest(kind=OkxGatewayReadKind.ACCOUNT_BALANCE))
        with pytest.raises(OkxGatewayTransportError, match="poisoned"):
            client.submit_mutation(_sample_submit("ord-after-poison"))
    finally:
        client.close()
        server.join(timeout=2.0)

    assert requests_seen == 1


@pytest.mark.parametrize("mutation_op", ["submit", "cancel"])
@pytest.mark.parametrize("drop_mode", ["eof", "partial_frame", "timeout"])
def test_mutation_transport_loss_raises_order_state_unknown_and_poisons_without_retry(
    mutation_op: str,
    drop_mode: str,
) -> None:
    _install_env({"RIVUS_ENV": "prod"})
    parent_sock, child_sock = socket.socketpair()
    release_server = threading.Event()
    seen: list[dict[str, object]] = []

    def _serve() -> None:
        try:
            req = recv_okx_gateway_frame(parent_sock)
            assert req is not None
            seen.append(req)
            if drop_mode == "partial_frame":
                parent_sock.sendall(_HEADER.pack(32) + b'{"id":')
            elif drop_mode == "timeout":
                release_server.wait(timeout=2.0)
        finally:
            parent_sock.close()

    server = threading.Thread(target=_serve, daemon=True)
    server.start()
    client = SocketOkxMutationGateway(child_sock, timeout_seconds=0.15)
    try:
        with pytest.raises(OrderStateUnknownError):
            if mutation_op == "submit":
                client.submit_mutation(_sample_submit("ord-drop"))
            else:
                client.cancel_mutation(_sample_cancel("ord-drop"))

        with pytest.raises(OkxGatewayTransportError, match="poisoned"):
            client.read(OkxGatewayReadRequest(kind=OkxGatewayReadKind.ACCOUNT_CONFIG))
    finally:
        release_server.set()
        client.close()
        server.join(timeout=2.0)

    assert len(seen) == 1
    assert seen[0]["op"] == mutation_op


def test_socket_gateway_enforces_single_monotonic_deadline_across_chunks() -> None:
    _install_env({"RIVUS_ENV": "prod"})
    parent_sock, child_sock = socket.socketpair()
    stop_event = threading.Event()

    def _trickle() -> None:
        try:
            req = recv_okx_gateway_frame(parent_sock)
            assert req is not None
            body = json.dumps({"id": req["id"], "payload": {"code": "0"}}).encode("utf-8")
            frame = _HEADER.pack(len(body)) + body
            for byte in frame:
                if stop_event.wait(timeout=0.06):
                    return
                parent_sock.sendall(bytes([byte]))
        except OSError:
            return
        finally:
            parent_sock.close()

    server = threading.Thread(target=_trickle, daemon=True)
    server.start()
    client = SocketOkxMutationGateway(child_sock, timeout_seconds=0.2)
    try:
        with pytest.raises(OkxGatewayTransportError):
            client.read(OkxGatewayReadRequest(kind=OkxGatewayReadKind.ACCOUNT_CONFIG))
    finally:
        stop_event.set()
        client.close()
        server.join(timeout=2.0)


def test_socket_gateway_authority_lost_and_error_reply() -> None:
    _install_env({"RIVUS_ENV": "prod"})
    parent_sock, child_sock = socket.socketpair()

    def _serve() -> None:
        try:
            req1 = recv_okx_gateway_frame(parent_sock)
            assert req1 is not None
            parent_sock.sendall(
                pack_okx_gateway_frame(
                    {
                        "id": req1["id"],
                        "status": "authority_lost",
                        "detail": "credential_rotated",
                        "quarantined": True,
                    }
                )
            )
            req2 = recv_okx_gateway_frame(parent_sock)
            assert req2 is not None
            parent_sock.sendall(
                pack_okx_gateway_frame(
                    {"id": req2["id"], "err": "upstream_error", "message": "okx 50013"}
                )
            )
        finally:
            parent_sock.close()

    server = threading.Thread(target=_serve, daemon=True)
    server.start()
    client = SocketOkxMutationGateway(child_sock, timeout_seconds=2.0)
    try:
        with pytest.raises(OkxGatewayAuthorityLostError, match="credential_rotated"):
            client.submit_mutation(_sample_submit("ord-rot"))
        with pytest.raises(OkxGatewayTransportError, match="okx 50013"):
            client.read(OkxGatewayReadRequest(kind=OkxGatewayReadKind.ACCOUNT_BALANCE))
    finally:
        client.close()
        server.join(timeout=2.0)


def test_adopted_gateway_rejects_missing_malformed_and_non_unix_stream_fds(
    tmp_path: Path,
) -> None:
    _install_env({"RIVUS_ENV": "prod", OKX_GATEWAY_REQUIRED_ENV: "1"})
    with pytest.raises(ManagedEnvSigningDeniedError, match="gateway_fd_missing"):
        adopted_okx_mutation_gateway()

    for bad_fd in ("   ", " 5", "5 ", "abc", "-1", "+5", "True", "1_0", "²"):
        _install_env({"RIVUS_ENV": "prod", OKX_SIGNING_GATEWAY_FD_ENV: bad_fd})
        with pytest.raises(ManagedEnvSigningDeniedError, match="malformed_gateway_fd"):
            adopted_okx_mutation_gateway()

    for stdio_fd in ("0", "1", "2"):
        _install_env({"RIVUS_ENV": "prod", OKX_SIGNING_GATEWAY_FD_ENV: stdio_fd})
        with pytest.raises(ManagedEnvSigningDeniedError, match="invalid_gateway_fd"):
            adopted_okx_mutation_gateway()

    regular_file = tmp_path / "not_a_socket"
    regular_file.write_text("x", encoding="utf-8")
    with regular_file.open("r", encoding="utf-8") as fh:
        _install_env({"RIVUS_ENV": "prod", OKX_SIGNING_GATEWAY_FD_ENV: str(fh.fileno())})
        with pytest.raises(ManagedEnvSigningDeniedError, match="gateway_fd_not_socket"):
            adopted_okx_mutation_gateway()

    tcp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        _install_env({"RIVUS_ENV": "prod", OKX_SIGNING_GATEWAY_FD_ENV: str(tcp_sock.fileno())})
        with pytest.raises(ManagedEnvSigningDeniedError, match="gateway_fd_not_unix_socket"):
            adopted_okx_mutation_gateway()
    finally:
        tcp_sock.close()

    dgram_sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        _install_env({"RIVUS_ENV": "prod", OKX_SIGNING_GATEWAY_FD_ENV: str(dgram_sock.fileno())})
        with pytest.raises(ManagedEnvSigningDeniedError, match="gateway_fd_not_stream_socket"):
            adopted_okx_mutation_gateway()
    finally:
        dgram_sock.close()


def test_adopted_gateway_clears_inheritable_blocks_double_adoption_and_releases_on_close() -> None:
    parent_sock, child_sock = socket.socketpair()
    dup_fd = os.dup(child_sock.fileno())
    child_sock.close()
    os.set_inheritable(dup_fd, True)
    _install_env(
        {
            "RIVUS_ENV": "prod",
            OKX_GATEWAY_REQUIRED_ENV: "1",
            OKX_SIGNING_GATEWAY_FD_ENV: str(dup_fd),
        }
    )
    adapter: OKXExchangeAdapter | None = None
    second_gateway: SocketOkxMutationGateway | None = None
    parent_sock_2: socket.socket | None = None
    try:
        adapter = OKXExchangeAdapter()
        assert isinstance(adapter._mutation_gateway, SocketOkxMutationGateway)
        assert os.get_inheritable(dup_fd) is False
        assert adapter._api_key == ""
        assert adapter._api_secret == ""
        assert adapter._passphrase == ""

        with pytest.raises(ManagedEnvSigningDeniedError, match="gateway_fd_already_adopted"):
            adopted_okx_mutation_gateway()

        parent_sock_2, child_sock_2 = socket.socketpair()
        try:
            adapter.close()
            adapter.close()
            assert adapter._mutation_gateway._closed is True
            assert adapter._mutation_gateway._sock is None
            os.dup2(child_sock_2.fileno(), dup_fd)
        finally:
            child_sock_2.close()
        second_gateway = adopted_okx_mutation_gateway()
        assert isinstance(second_gateway, SocketOkxMutationGateway)
    finally:
        if adapter is not None:
            adapter.close()
        if second_gateway is not None:
            second_gateway.close()
        parent_sock.close()
        if parent_sock_2 is not None:
            parent_sock_2.close()


@pytest.mark.parametrize(
    "fence_env",
    [OKX_MANAGED_ENV_FENCE_ENV, OKX_GATEWAY_REQUIRED_ENV],
)
def test_fence_blocks_all_direct_local_signing_paths(fence_env: str) -> None:
    _install_env({"RIVUS_ENV": "prod", fence_env: "1"})
    assert okx_direct_signing_blocked() is True

    if fence_env == OKX_GATEWAY_REQUIRED_ENV:
        with pytest.raises(ManagedEnvSigningDeniedError, match="gateway_fd_missing"):
            OKXExchangeAdapter(api_key="k", api_secret="s", passphrase="p")
        return

    session = _RecordingHttpSession(_public_responses())
    adapter = OKXExchangeAdapter(
        api_key="secret-key",
        api_secret="secret-val",
        passphrase="secret-pass",
        http_client=cast(requests.Session, session),
    )
    try:
        with pytest.raises(ManagedEnvSigningDeniedError):
            adapter._get(OKX_BALANCE_PATH)
        with pytest.raises(ManagedEnvSigningDeniedError):
            adapter._post("/api/v5/trade/cancel-order", json_body={"instId": "BTC-USDT"})
        with pytest.raises(ManagedEnvSigningDeniedError):
            adapter._post_direct(
                OKX_ORDER_PATH, json_body={"instId": "BTC-USDT"}, retry_ambiguous=False
            )
        with pytest.raises(ManagedEnvSigningDeniedError):
            adapter._request("POST", OKX_ORDER_PATH, json_body={}, retry_ambiguous=False)
        with pytest.raises(ManagedEnvSigningDeniedError):
            adapter._sign_request("2026-01-01T00:00:00.000Z", "GET", OKX_BALANCE_PATH, "")
        order = Order(
            "ord-1",
            "okx_perp:BTC-USDT-SWAP",
            SignalOrderType.LIMIT,
            "buy",
            Decimal("0.01"),
            limit_price=Decimal("50000"),
        )
        with pytest.raises(ManagedEnvSigningDeniedError):
            adapter.submit_order(order)
        with pytest.raises(ManagedEnvSigningDeniedError):
            adapter.cancel_venue_order("okx_perp:BTC-USDT-SWAP", "12345")

        # Public endpoints remain reachable without auth headers while fenced.
        price = adapter._spot_last_price("BTC-USDT")
        assert price == Decimal("50000")
        assert len(session.calls) == 1
        method, path, headers = session.calls[0]
        assert (method, path) == ("GET", OKX_TICKER_PATH)
        assert not any(k.startswith("OK-ACCESS-") for k in headers)
    finally:
        adapter.close()


def test_fence_enforced_from_os_environ_when_env_hook_reader_uninstalled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(env_hook, "_reader", None)
    monkeypatch.setenv(OKX_MANAGED_ENV_FENCE_ENV, "1")
    monkeypatch.delenv(OKX_GATEWAY_REQUIRED_ENV, raising=False)
    monkeypatch.delenv(OKX_SIGNING_GATEWAY_FD_ENV, raising=False)
    adapter = OKXExchangeAdapter(api_key="k", api_secret="s", passphrase="p")
    try:
        with pytest.raises(ManagedEnvSigningDeniedError):
            adapter._get(OKX_ACCOUNT_CONFIG_PATH)
    finally:
        adapter.close()


def test_adapter_routes_all_authenticated_ops_through_gateway_and_bypasses_for_public() -> None:
    _install_env({"RIVUS_ENV": "prod", OKX_MANAGED_ENV_FENCE_ENV: "1"})
    session = _RecordingHttpSession(_public_responses())
    gateway = _FakeOkxGateway()
    adapter = OKXExchangeAdapter(
        http_client=cast(requests.Session, session),
        mutation_gateway=gateway,
    )
    try:
        assert adapter._api_key == ""
        assert adapter._api_secret == ""
        assert adapter._passphrase == ""

        order = Order(
            "ord-1",
            "okx_perp:BTC-USDT-SWAP",
            SignalOrderType.LIMIT,
            "buy",
            Decimal("0.02"),
            limit_price=Decimal("50000"),
        )
        sub = adapter.submit_order(order)
        assert sub.success is True
        assert sub.exchange_order_id == "venue-9001"
        assert len(gateway.submits) == 1
        assert gateway.submits[0].sz == "2"

        # Every authenticated read kind goes through the gateway.
        assert adapter.get_positions() == {}
        assert adapter.read_account_snapshot().equity == Decimal("1000")
        assert adapter.get_pending_orders(["okx_perp:BTC-USDT-SWAP"]) == []
        status = adapter.get_order_status("ord-1")
        assert status is not None and status.exchange_order_id == "venue-9001"
        recovered = adapter.get_order_by_client_id("okx_perp:BTC-USDT-SWAP", "ord-1")
        assert recovered is not None and recovered.exchange_order_id == "venue-9001"
        assert adapter.get_fills("ord-1") == []

        seen_kinds = {req.kind for req in gateway.reads}
        assert seen_kinds == set(OkxGatewayReadKind)

        # Cancel by ordId and by clOrdId both go through the gateway.
        assert adapter.cancel_order("ord-1") is True
        assert gateway.cancels[-1].venue_order_id == "venue-9001"
        assert gateway.cancels[-1].client_order_id == ""
        assert adapter._cancel_on_venue("BTC-USDT-SWAP", {"clOrdId": "ord-unk"}, "ord-unk") is True
        assert gateway.cancels[-1].venue_order_id is None
        assert gateway.cancels[-1].client_order_id == "ord-unk"

        # Public instruments lookup bypassed gateway and carried no auth headers.
        assert all(path == "/api/v5/public/instruments" for _, path, _ in session.calls)
        assert all(
            not any(k.startswith("OK-ACCESS-") for k in headers) for _, _, headers in session.calls
        )

        # Direct local signing and disallowed read paths remain refused in gateway mode.
        with pytest.raises(ManagedEnvSigningDeniedError):
            adapter._post("/api/v5/trade/cancel-order", json_body={"instId": "BTC-USDT-SWAP"})
        with pytest.raises(ManagedEnvSigningDeniedError):
            adapter._build_auth_headers(
                OkxRequest(
                    "GET",
                    "https://www.okx.com/api/v5/account/balance",
                    OKX_BALANCE_PATH,
                    "",
                )
            )
        with pytest.raises(ManagedEnvSigningDeniedError, match="disallowed_read_path"):
            adapter._get("/api/v5/trade/orders-history")
    finally:
        adapter.close()
    assert gateway.closed is True


def test_adapter_maps_gateway_mutation_and_read_error_outcomes() -> None:
    _install_env({"RIVUS_ENV": "prod", OKX_MANAGED_ENV_FENCE_ENV: "1"})
    session = _RecordingHttpSession(_public_responses())
    gateway = _FakeOkxGateway()
    adapter = OKXExchangeAdapter(
        http_client=cast(requests.Session, session),
        mutation_gateway=gateway,
    )
    order = Order(
        "ord-1",
        "okx_perp:BTC-USDT-SWAP",
        SignalOrderType.LIMIT,
        "buy",
        Decimal("0.02"),
        limit_price=Decimal("50000"),
    )
    try:
        accepted = adapter.submit_order(order)
        assert accepted.success is True

        # Ambiguous / declined / authority-lost mutation outcomes map cleanly.
        gateway.next_submit = OkxGatewayMutationOutcome(
            status=OkxGatewayMutationStatus.DECLINED,
            venue_order_id=None,
            http_status=400,
            detail="insufficient_margin",
        )
        declined = adapter.submit_order(order)
        assert declined.success is False
        assert "insufficient_margin" in (declined.error_message or "")

        gateway.next_submit = OkxGatewayMutationOutcome(
            status=OkxGatewayMutationStatus.AMBIGUOUS,
            venue_order_id=None,
            http_status=504,
            detail="timeout",
            quarantined=True,
        )
        with pytest.raises(OrderStateUnknownError, match="timeout"):
            adapter.submit_order(order)

        gateway.next_submit = OkxGatewayMutationOutcome(
            status=OkxGatewayMutationStatus.AUTHORITY_LOST,
            venue_order_id=None,
            http_status=409,
            detail="rotated",
        )
        with pytest.raises(OkxGatewayAuthorityLostError, match="rotated"):
            adapter.submit_order(order)

        # Gateway read transport errors fail closed for recovery and fills.
        gateway.read_error = OkxGatewayTransportError("link dropped")
        with pytest.raises(OrderStateUnknownError):
            adapter.get_order_by_client_id("okx_perp:BTC-USDT-SWAP", "ord-1")
        with pytest.raises(OKXApiError):
            adapter.get_fills("ord-1")

        # Auth error code returned in gateway read payload raises OKXAuthenticationError.
        gateway.read_error = None
        gateway.read_replies[OkxGatewayReadKind.ACCOUNT_BALANCE] = {
            "code": "50111",
            "msg": "Invalid OK-ACCESS-KEY",
        }
        with pytest.raises(OKXAuthenticationError):
            adapter.get_positions()
    finally:
        adapter.close()
    assert gateway.closed is True


def test_unfenced_direct_key_behavior_remains_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(env_hook, "_reader", None)
    monkeypatch.delenv(OKX_MANAGED_ENV_FENCE_ENV, raising=False)
    monkeypatch.delenv(OKX_GATEWAY_REQUIRED_ENV, raising=False)
    monkeypatch.delenv(OKX_SIGNING_GATEWAY_FD_ENV, raising=False)
    responses = _public_responses()
    responses[OKX_BALANCE_PATH] = {"code": "0", "data": [{"totalEq": "500", "details": []}]}
    responses[OKX_POSITIONS_PATH] = {"code": "0", "data": []}
    session = _RecordingHttpSession(responses)
    adapter = OKXExchangeAdapter(
        api_key="test-key",
        api_secret="test-secret",
        passphrase="test-pass",
        http_client=cast(requests.Session, session),
    )
    try:
        assert adapter._mutation_gateway is None
        assert adapter.get_positions() == {}
        assert any(
            path == OKX_BALANCE_PATH and headers.get("OK-ACCESS-KEY") == "test-key"
            for _, path, headers in session.calls
        )
    finally:
        adapter.close()
