"""Tests for the Alpaca REST signing gateway port and managed-env direct-signing fence."""

from __future__ import annotations

import json
import logging
import os
import socket
import struct
import threading
from collections.abc import Iterator
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import pytest
import requests

from rivus.adapters.alpaca.account_read import read_account_number
from rivus.adapters.alpaca.adapter import AlpacaEquityBarFetchSource
from rivus.adapters.alpaca.constant import (
    ALPACA_ACCOUNT_PATH,
    ALPACA_ACTIVITIES_FILL_PATH,
    ALPACA_ORDER_BY_CLIENT_ID_PATH,
    ALPACA_ORDERS_PATH,
    ALPACA_POSITIONS_PATH,
)
from rivus.adapters.alpaca.trading.exchange import (
    AlpacaApiError,
    AlpacaExchangeAdapter,
    AlpacaOwnerAccount,
)
from rivus.adapters.alpaca.trading.gateway_port import (
    ALPACA_GATEWAY_MAX_FRAME_BYTES,
    ALPACA_GATEWAY_READ_PATHS,
    ALPACA_GATEWAY_READ_REQUIRED_PATH_PARAMS,
    ALPACA_GATEWAY_REQUIRED_ENV,
    ALPACA_MANAGED_ENV_FENCE_ENV,
    ALPACA_SIGNING_GATEWAY_FD_ENV,
    AlpacaGatewayAuthorityLostError,
    AlpacaGatewayCancelOrderRequest,
    AlpacaGatewayClosePositionRequest,
    AlpacaGatewayMutationOutcome,
    AlpacaGatewayMutationStatus,
    AlpacaGatewayReadKind,
    AlpacaGatewayReadPayload,
    AlpacaGatewayReadRequest,
    AlpacaGatewaySubmitOrderRequest,
    AlpacaGatewayTransportError,
    ManagedEnvSigningDeniedError,
    SocketAlpacaMutationGateway,
    adopted_alpaca_mutation_gateway,
    alpaca_direct_signing_blocked,
    pack_alpaca_gateway_frame,
    recv_alpaca_gateway_frame,
)
from rivus.adapters.alpaca.types import AlpacaEnv
from rivus.adapters.alpaca.universe import load_alpaca_us_equity_symbols
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.infra.process import deployed_env, env_hook
from rivus.core.infra.process.deployed_env import set_rivus_env_reader
from rivus.core.infra.process.env_hook import set_process_env_reader
from rivus.core.trading.exchange import Order
from rivus.core.trading.live.execution_engine import OrderStateUnknownError

_HEADER = struct.Struct(">I")
_SECRET_TOKEN = "alpaca_super_secret_oauth_token_123456"
_SECRET_KEY = "PKSECRETKEY1234567890"
_SECRET_VAL = "sk-secretvalue1234567890"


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


def _sample_account(
    *,
    env: AlpacaEnv = AlpacaEnv.PAPER,
    access_token: str = _SECRET_TOKEN,
    account_number: str = "PA12345678",
) -> AlpacaOwnerAccount:
    return AlpacaOwnerAccount(
        env=env,
        access_token=access_token,
        account_number=account_number,
        instrument_ids=("alpaca_equity:AAPL",),
        admissions=(),
    )


def _sample_order(
    order_id: str = "ord-1",
    *,
    side: str = "buy",
    order_type: SignalOrderType = SignalOrderType.LIMIT,
    limit_price: Decimal | None = Decimal("150.25"),
    reduce_only: bool = False,
) -> Order:
    return Order(
        order_id=order_id,
        instrument_id="alpaca_equity:AAPL",
        order_type=order_type,
        side=side,
        quantity=Decimal("2"),
        limit_price=limit_price,
        reduce_only=reduce_only,
    )


def _sample_submit(
    order_id: str = "ord-1", *, paper: bool = True
) -> AlpacaGatewaySubmitOrderRequest:
    return AlpacaGatewaySubmitOrderRequest(
        operation_id=f"op-sub-{order_id}",
        client_order_id=order_id,
        symbol="AAPL",
        qty="2",
        side="buy",
        order_type="limit",
        time_in_force="day",
        limit_price="150.25",
        paper=paper,
    )


def _sample_cancel(
    venue_order_id: str = "venue-1", *, paper: bool = True
) -> AlpacaGatewayCancelOrderRequest:
    return AlpacaGatewayCancelOrderRequest(
        operation_id=f"op-cxl-{venue_order_id}",
        venue_order_id=venue_order_id,
        paper=paper,
    )


def _sample_close(
    symbol: str = "AAPL", *, qty: str = "2", paper: bool = True
) -> AlpacaGatewayClosePositionRequest:
    return AlpacaGatewayClosePositionRequest(
        operation_id=f"op-cls-{symbol}",
        symbol=symbol,
        qty=qty,
        paper=paper,
    )


class _JsonResponse:
    def __init__(self, payload: object, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)
        self.headers: dict[str, str] = {}

    def json(self) -> object:
        return self._payload


class _RecordingHttpSession:
    def __init__(self, responses: dict[tuple[str, str], _JsonResponse]) -> None:
        self._responses = responses
        self.calls: list[tuple[str, str, dict[str, str]]] = []
        self.closed = False

    def request(self, method: str, url: str, **kwargs: object) -> _JsonResponse:
        raw_headers = kwargs.get("headers")
        headers = raw_headers if isinstance(raw_headers, dict) else {}
        path = urlsplit(url).path
        self.calls.append((method, path, dict(headers)))
        return self._responses[(method, path)]

    def close(self) -> None:
        self.closed = True


class _FakeAlpacaGateway:
    def __init__(self) -> None:
        self.submits: list[AlpacaGatewaySubmitOrderRequest] = []
        self.cancels: list[AlpacaGatewayCancelOrderRequest] = []
        self.closes: list[AlpacaGatewayClosePositionRequest] = []
        self.reads: list[AlpacaGatewayReadRequest] = []
        self.closed = False
        self.next_submit = AlpacaGatewayMutationOutcome(
            status=AlpacaGatewayMutationStatus.ACCEPTED,
            venue_order_id="venue-9001",
            http_status=200,
            detail="ok",
        )
        self.next_cancel = AlpacaGatewayMutationOutcome(
            status=AlpacaGatewayMutationStatus.ACCEPTED,
            venue_order_id="venue-9001",
            http_status=204,
            detail="ok",
        )
        self.next_close = AlpacaGatewayMutationOutcome(
            status=AlpacaGatewayMutationStatus.ACCEPTED,
            venue_order_id="venue-close-1",
            http_status=200,
            detail="ok",
        )
        self.read_replies: dict[AlpacaGatewayReadKind, AlpacaGatewayReadPayload] = {
            AlpacaGatewayReadKind.ACCOUNT: AlpacaGatewayReadPayload(
                payload={
                    "account_number": "PA12345678",
                    "shorting_enabled": False,
                    "equity": "10000",
                    "long_market_value": "300",
                    "short_market_value": "0",
                }
            ),
            AlpacaGatewayReadKind.POSITIONS: AlpacaGatewayReadPayload(
                payload=[
                    {
                        "symbol": "AAPL",
                        "qty": "2",
                        "side": "long",
                        "qty_available": "2",
                        "avg_entry_price": "150",
                        "current_price": "151",
                    }
                ]
            ),
            AlpacaGatewayReadKind.POSITION: AlpacaGatewayReadPayload(
                payload={
                    "symbol": "AAPL",
                    "qty": "2",
                    "side": "long",
                    "qty_available": "2",
                    "avg_entry_price": "150",
                    "current_price": "151",
                }
            ),
            AlpacaGatewayReadKind.ORDERS: AlpacaGatewayReadPayload(payload=[]),
            AlpacaGatewayReadKind.ORDER: AlpacaGatewayReadPayload(
                payload={
                    "id": "venue-9001",
                    "client_order_id": "ord-1",
                    "symbol": "AAPL",
                    "side": "buy",
                    "qty": "2",
                    "limit_price": "150.25",
                    "filled_qty": "2",
                    "filled_avg_price": "150.20",
                    "status": "filled",
                    "filled_at": "2026-01-02T15:00:00Z",
                }
            ),
            AlpacaGatewayReadKind.ORDER_BY_CLIENT_ID: AlpacaGatewayReadPayload(
                payload={
                    "id": "venue-9001",
                    "client_order_id": "ord-1",
                    "symbol": "AAPL",
                    "side": "buy",
                    "qty": "2",
                    "limit_price": "150.25",
                    "filled_qty": "0",
                    "status": "new",
                }
            ),
            AlpacaGatewayReadKind.ACTIVITIES_FILL: AlpacaGatewayReadPayload(
                payload=[
                    {
                        "id": "fill-1",
                        "order_id": "venue-9001",
                        "qty": "2",
                        "price": "150.20",
                        "transaction_time": "2026-01-02T15:00:00Z",
                    }
                ]
            ),
        }
        self.read_error: Exception | None = None

    def submit_mutation(
        self, request: AlpacaGatewaySubmitOrderRequest
    ) -> AlpacaGatewayMutationOutcome:
        self.submits.append(request)
        if self.next_submit.status is AlpacaGatewayMutationStatus.AUTHORITY_LOST:
            raise AlpacaGatewayAuthorityLostError(
                self.next_submit.detail, quarantined=self.next_submit.quarantined
            )
        return self.next_submit

    def cancel_mutation(
        self, request: AlpacaGatewayCancelOrderRequest
    ) -> AlpacaGatewayMutationOutcome:
        self.cancels.append(request)
        if self.next_cancel.status is AlpacaGatewayMutationStatus.AUTHORITY_LOST:
            raise AlpacaGatewayAuthorityLostError(
                self.next_cancel.detail, quarantined=self.next_cancel.quarantined
            )
        return self.next_cancel

    def close_position_mutation(
        self, request: AlpacaGatewayClosePositionRequest
    ) -> AlpacaGatewayMutationOutcome:
        self.closes.append(request)
        if self.next_close.status is AlpacaGatewayMutationStatus.AUTHORITY_LOST:
            raise AlpacaGatewayAuthorityLostError(
                self.next_close.detail, quarantined=self.next_close.quarantined
            )
        return self.next_close

    def read(self, request: AlpacaGatewayReadRequest) -> AlpacaGatewayReadPayload:
        self.reads.append(request)
        if self.read_error is not None:
            raise self.read_error
        return self.read_replies[request.kind]

    def close(self) -> None:
        self.closed = True


def test_read_kind_enum_matches_exact_alpaca_authenticated_get_surface() -> None:
    assert set(AlpacaGatewayReadKind) == {
        AlpacaGatewayReadKind.ACCOUNT,
        AlpacaGatewayReadKind.POSITIONS,
        AlpacaGatewayReadKind.POSITION,
        AlpacaGatewayReadKind.ORDERS,
        AlpacaGatewayReadKind.ORDER,
        AlpacaGatewayReadKind.ORDER_BY_CLIENT_ID,
        AlpacaGatewayReadKind.ACTIVITIES_FILL,
    }
    assert ALPACA_GATEWAY_READ_PATHS == {
        AlpacaGatewayReadKind.ACCOUNT: ALPACA_ACCOUNT_PATH,
        AlpacaGatewayReadKind.POSITIONS: ALPACA_POSITIONS_PATH,
        AlpacaGatewayReadKind.POSITION: f"{ALPACA_POSITIONS_PATH}/{{symbol}}",
        AlpacaGatewayReadKind.ORDERS: ALPACA_ORDERS_PATH,
        AlpacaGatewayReadKind.ORDER: f"{ALPACA_ORDERS_PATH}/{{order_id}}",
        AlpacaGatewayReadKind.ORDER_BY_CLIENT_ID: ALPACA_ORDER_BY_CLIENT_ID_PATH,
        AlpacaGatewayReadKind.ACTIVITIES_FILL: ALPACA_ACTIVITIES_FILL_PATH,
    }
    assert ALPACA_GATEWAY_READ_REQUIRED_PATH_PARAMS == {
        AlpacaGatewayReadKind.ACCOUNT: frozenset(),
        AlpacaGatewayReadKind.POSITIONS: frozenset(),
        AlpacaGatewayReadKind.POSITION: frozenset({"symbol"}),
        AlpacaGatewayReadKind.ORDERS: frozenset(),
        AlpacaGatewayReadKind.ORDER: frozenset({"order_id"}),
        AlpacaGatewayReadKind.ORDER_BY_CLIENT_ID: frozenset(),
        AlpacaGatewayReadKind.ACTIVITIES_FILL: frozenset(),
    }


def test_request_validation_rejects_invalid_kinds_params_and_path_traversal() -> None:
    with pytest.raises(TypeError, match="unsupported Alpaca gateway read kind"):
        AlpacaGatewayReadRequest(kind=cast(AlpacaGatewayReadKind, "account_configurations"))
    with pytest.raises(ValueError, match="requires path_params"):
        AlpacaGatewayReadRequest(kind=AlpacaGatewayReadKind.POSITION)
    with pytest.raises(ValueError, match="requires path_params"):
        AlpacaGatewayReadRequest(kind=AlpacaGatewayReadKind.ACCOUNT, path_params={"symbol": "AAPL"})
    for bad_seg in ("", " AAPL", "AAPL/orders", "AAPL\\x", "AAPL?x=1", "AAPL#frag", "..", "a..b"):
        with pytest.raises(ValueError):
            AlpacaGatewayReadRequest(
                kind=AlpacaGatewayReadKind.POSITION, path_params={"symbol": bad_seg}
            )
        with pytest.raises(ValueError):
            AlpacaGatewayCancelOrderRequest(operation_id="op-1", venue_order_id=bad_seg)
        with pytest.raises(ValueError):
            AlpacaGatewayClosePositionRequest(operation_id="op-1", symbol=bad_seg, qty="1")
    with pytest.raises(ValueError, match="qty is required"):
        AlpacaGatewayClosePositionRequest(operation_id="op-1", symbol="AAPL", qty="  ")
    with pytest.raises(TypeError, match="string key/value"):
        AlpacaGatewayReadRequest(
            kind=AlpacaGatewayReadKind.ORDERS,
            params=cast(dict[str, str], {"limit": 50}),
        )


def _serve_roundtrip_stub(
    parent_sock: socket.socket, received_ops: list[dict[str, object]]
) -> None:
    try:
        while True:
            req = recv_alpaca_gateway_frame(parent_sock)
            if req is None:
                return
            received_ops.append(req)
            op = req["op"]
            if op in ("submit", "cancel", "close_position"):
                reply: dict[str, object] = {
                    "id": req["id"],
                    "status": "accepted",
                    "venue_order_id": f"v-{op}",
                    "http_status": 204 if op == "cancel" else 200,
                    "detail": "ok",
                }
            else:
                args = cast(dict[str, object], req["args"])
                kind = str(args["kind"])
                if kind == "order":
                    reply = {"id": req["id"], "http_status": 404, "payload": None}
                elif kind in ("positions", "orders", "activities_fill"):
                    reply = {"id": req["id"], "http_status": 200, "payload": [{"echo_kind": kind}]}
                else:
                    reply = {"id": req["id"], "http_status": 200, "payload": {"echo_kind": kind}}
            parent_sock.sendall(pack_alpaca_gateway_frame(reply))
    finally:
        parent_sock.close()


def _expected_read_reply(kind: AlpacaGatewayReadKind) -> tuple[int, object]:
    if kind is AlpacaGatewayReadKind.ORDER:
        return 404, None
    if kind in (
        AlpacaGatewayReadKind.POSITIONS,
        AlpacaGatewayReadKind.ORDERS,
        AlpacaGatewayReadKind.ACTIVITIES_FILL,
    ):
        return 200, [{"echo_kind": kind.value}]
    return 200, {"echo_kind": kind.value}


def test_socket_gateway_roundtrips_mutations_and_every_read_kind_without_credentials() -> None:
    _install_env({"RIVUS_ENV": "prod"})
    parent_sock, child_sock = socket.socketpair()
    received_ops: list[dict[str, object]] = []
    server = threading.Thread(
        target=_serve_roundtrip_stub, args=(parent_sock, received_ops), daemon=True
    )
    server.start()
    client = SocketAlpacaMutationGateway(child_sock, timeout_seconds=2.0)
    try:
        assert client.submit_mutation(_sample_submit("ord-1", paper=True)).venue_order_id == (
            "v-submit"
        )
        assert client.cancel_mutation(_sample_cancel("venue-1", paper=False)).venue_order_id == (
            "v-cancel"
        )
        assert (
            client.close_position_mutation(
                _sample_close("AAPL", qty="2", paper=True)
            ).venue_order_id
            == "v-close_position"
        )
        for kind in AlpacaGatewayReadKind:
            path_params = (
                {"symbol": "AAPL"}
                if kind is AlpacaGatewayReadKind.POSITION
                else {"order_id": "venue-1"}
                if kind is AlpacaGatewayReadKind.ORDER
                else {}
            )
            res = client.read(
                AlpacaGatewayReadRequest(
                    kind=kind, path_params=path_params, params={"k": kind.value}, paper=True
                )
            )
            assert (res.http_status, res.payload) == _expected_read_reply(kind)
    finally:
        client.close()
        server.join(timeout=2.0)

    assert [row["op"] for row in received_ops] == [
        "submit",
        "cancel",
        "close_position",
        *["read"] * len(AlpacaGatewayReadKind),
    ]
    wire_text = json.dumps(received_ops).lower()
    for forbidden in ("authorization", "bearer", "apca-api-key-id", "apca-api-secret-key", "token"):
        assert forbidden not in wire_text
    assert cast(dict[str, object], received_ops[0]["args"])["paper"] is True
    assert cast(dict[str, object], received_ops[1]["args"])["paper"] is False
    assert cast(dict[str, object], received_ops[2]["args"])["symbol"] == "AAPL"


def test_socket_gateway_rejects_oversized_request_frame_without_sending() -> None:
    _install_env({"RIVUS_ENV": "prod"})
    parent_sock, child_sock = socket.socketpair()
    client = SocketAlpacaMutationGateway(child_sock, timeout_seconds=2.0)
    try:
        oversized = "x" * (ALPACA_GATEWAY_MAX_FRAME_BYTES + 1)
        with pytest.raises(ValueError, match="exceeds"):
            client.read(
                AlpacaGatewayReadRequest(
                    kind=AlpacaGatewayReadKind.ACCOUNT,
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
        _HEADER.pack(ALPACA_GATEWAY_MAX_FRAME_BYTES + 1),
        _HEADER.pack(4) + b"ab",
        _HEADER.pack(3) + b"\xff\xfe\xfd",
        _HEADER.pack(2) + b"[]",
        pack_alpaca_gateway_frame({"id": 999, "payload": {"ok": True}}),
        pack_alpaca_gateway_frame({"id": True, "payload": {"ok": True}}),
        pack_alpaca_gateway_frame({"id": 1, "http_status": "200", "payload": {}}),
        pack_alpaca_gateway_frame({"id": 1, "http_status": True, "payload": {}}),
        pack_alpaca_gateway_frame({"id": 1, "http_status": 200, "payload": "not-json-obj"}),
        pack_alpaca_gateway_frame({"id": 1, "http_status": 200, "payload": None}),
    ],
)
def test_socket_gateway_poisons_on_malformed_or_mismatched_read_frames(bad_frame: bytes) -> None:
    _install_env({"RIVUS_ENV": "prod"})
    parent_sock, child_sock = socket.socketpair()
    requests_seen = 0

    def _serve() -> None:
        nonlocal requests_seen
        try:
            req = recv_alpaca_gateway_frame(parent_sock)
            if req is not None:
                requests_seen += 1
                parent_sock.sendall(bad_frame)
        finally:
            parent_sock.close()

    server = threading.Thread(target=_serve, daemon=True)
    server.start()
    client = SocketAlpacaMutationGateway(child_sock, timeout_seconds=1.0)
    try:
        with pytest.raises(AlpacaGatewayTransportError):
            client.read(AlpacaGatewayReadRequest(kind=AlpacaGatewayReadKind.ACCOUNT))

        with pytest.raises(AlpacaGatewayTransportError, match="poisoned"):
            client.read(AlpacaGatewayReadRequest(kind=AlpacaGatewayReadKind.ACCOUNT))
        with pytest.raises(AlpacaGatewayTransportError, match="poisoned"):
            client.submit_mutation(_sample_submit("ord-after-poison"))
    finally:
        client.close()
        server.join(timeout=2.0)

    assert requests_seen == 1


@pytest.mark.parametrize("mutation_op", ["submit", "cancel", "close_position"])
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
            req = recv_alpaca_gateway_frame(parent_sock)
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
    client = SocketAlpacaMutationGateway(child_sock, timeout_seconds=0.15)
    try:
        with pytest.raises(OrderStateUnknownError):
            if mutation_op == "submit":
                client.submit_mutation(_sample_submit("ord-drop"))
            elif mutation_op == "cancel":
                client.cancel_mutation(_sample_cancel("venue-drop"))
            else:
                client.close_position_mutation(_sample_close("AAPL"))

        with pytest.raises(AlpacaGatewayTransportError, match="poisoned"):
            client.read(AlpacaGatewayReadRequest(kind=AlpacaGatewayReadKind.ACCOUNT))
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
            req = recv_alpaca_gateway_frame(parent_sock)
            assert req is not None
            body = json.dumps({"id": req["id"], "payload": {"ok": True}}).encode("utf-8")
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
    client = SocketAlpacaMutationGateway(child_sock, timeout_seconds=0.2)
    try:
        with pytest.raises(AlpacaGatewayTransportError):
            client.read(AlpacaGatewayReadRequest(kind=AlpacaGatewayReadKind.ACCOUNT))
    finally:
        stop_event.set()
        client.close()
        server.join(timeout=2.0)


def test_socket_gateway_scrubs_credentials_from_authority_lost_and_error_replies() -> None:
    _install_env({"RIVUS_ENV": "prod"})
    parent_sock, child_sock = socket.socketpair()

    def _serve() -> None:
        try:
            req1 = recv_alpaca_gateway_frame(parent_sock)
            assert req1 is not None
            parent_sock.sendall(
                pack_alpaca_gateway_frame(
                    {
                        "id": req1["id"],
                        "status": "authority_lost",
                        "detail": f"rotated Bearer {_SECRET_TOKEN}",
                        "quarantined": True,
                    }
                )
            )
            req2 = recv_alpaca_gateway_frame(parent_sock)
            assert req2 is not None
            parent_sock.sendall(
                pack_alpaca_gateway_frame(
                    {
                        "id": req2["id"],
                        "err": "upstream_error",
                        "message": (
                            f"APCA-API-KEY-ID={_SECRET_KEY} APCA-API-SECRET-KEY={_SECRET_VAL}"
                        ),
                    }
                )
            )
        finally:
            parent_sock.close()

    server = threading.Thread(target=_serve, daemon=True)
    server.start()
    client = SocketAlpacaMutationGateway(child_sock, timeout_seconds=2.0)
    try:
        with pytest.raises(AlpacaGatewayAuthorityLostError) as auth_exc:
            client.submit_mutation(_sample_submit("ord-rot"))
        assert _SECRET_TOKEN not in str(auth_exc.value)
        assert auth_exc.value.quarantined is True

        with pytest.raises(AlpacaGatewayTransportError) as read_exc:
            client.read(AlpacaGatewayReadRequest(kind=AlpacaGatewayReadKind.ACCOUNT))
        assert _SECRET_KEY not in str(read_exc.value)
        assert _SECRET_VAL not in str(read_exc.value)
    finally:
        client.close()
        server.join(timeout=2.0)


def test_adopted_gateway_rejects_missing_malformed_and_non_unix_stream_fds(
    tmp_path: Path,
) -> None:
    _install_env({"RIVUS_ENV": "prod", ALPACA_GATEWAY_REQUIRED_ENV: "1"})
    with pytest.raises(ManagedEnvSigningDeniedError, match="gateway_fd_missing"):
        adopted_alpaca_mutation_gateway()

    for bad_fd in ("   ", " 5", "5 ", "abc", "-1", "+5", "True", "1_0", "²"):
        _install_env({"RIVUS_ENV": "prod", ALPACA_SIGNING_GATEWAY_FD_ENV: bad_fd})
        with pytest.raises(ManagedEnvSigningDeniedError, match="malformed_gateway_fd"):
            adopted_alpaca_mutation_gateway()

    for stdio_fd in ("0", "1", "2"):
        _install_env({"RIVUS_ENV": "prod", ALPACA_SIGNING_GATEWAY_FD_ENV: stdio_fd})
        with pytest.raises(ManagedEnvSigningDeniedError, match="invalid_gateway_fd"):
            adopted_alpaca_mutation_gateway()

    regular_file = tmp_path / "not_a_socket"
    regular_file.write_text("x", encoding="utf-8")
    with regular_file.open("r", encoding="utf-8") as fh:
        _install_env({"RIVUS_ENV": "prod", ALPACA_SIGNING_GATEWAY_FD_ENV: str(fh.fileno())})
        with pytest.raises(ManagedEnvSigningDeniedError, match="gateway_fd_not_socket"):
            adopted_alpaca_mutation_gateway()

    read_fd, write_fd = os.pipe()
    try:
        _install_env({"RIVUS_ENV": "prod", ALPACA_SIGNING_GATEWAY_FD_ENV: str(read_fd)})
        with pytest.raises(ManagedEnvSigningDeniedError, match="gateway_fd_not_socket"):
            adopted_alpaca_mutation_gateway()
    finally:
        os.close(read_fd)
        os.close(write_fd)

    tcp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        _install_env({"RIVUS_ENV": "prod", ALPACA_SIGNING_GATEWAY_FD_ENV: str(tcp_sock.fileno())})
        with pytest.raises(ManagedEnvSigningDeniedError, match="gateway_fd_not_unix_socket"):
            adopted_alpaca_mutation_gateway()
    finally:
        tcp_sock.close()

    dgram_sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        _install_env({"RIVUS_ENV": "prod", ALPACA_SIGNING_GATEWAY_FD_ENV: str(dgram_sock.fileno())})
        with pytest.raises(ManagedEnvSigningDeniedError, match="gateway_fd_not_stream_socket"):
            adopted_alpaca_mutation_gateway()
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
            ALPACA_GATEWAY_REQUIRED_ENV: "1",
            ALPACA_SIGNING_GATEWAY_FD_ENV: str(dup_fd),
        }
    )
    adapter: AlpacaExchangeAdapter | None = None
    second_gateway: SocketAlpacaMutationGateway | None = None
    parent_sock_2: socket.socket | None = None
    try:
        adapter = AlpacaExchangeAdapter(account=_sample_account(access_token=""))
        assert isinstance(adapter._mutation_gateway, SocketAlpacaMutationGateway)
        assert os.get_inheritable(dup_fd) is False
        assert adapter._headers == {}

        barrier = threading.Barrier(2)
        outcomes: list[str] = []
        outcomes_lock = threading.Lock()

        def _try_adopt() -> None:
            barrier.wait(timeout=2.0)
            try:
                adopted_alpaca_mutation_gateway()
                result = "adopted"
            except ManagedEnvSigningDeniedError as exc:
                result = exc.reason
            with outcomes_lock:
                outcomes.append(result)

        threads = [threading.Thread(target=_try_adopt) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=2.0)
        assert outcomes == ["gateway_fd_already_adopted", "gateway_fd_already_adopted"]

        parent_sock_2, child_sock_2 = socket.socketpair()
        try:
            adapter.close()
            adapter.close()
            assert adapter._mutation_gateway._closed is True
            assert adapter._mutation_gateway._sock is None
            os.dup2(child_sock_2.fileno(), dup_fd)
        finally:
            child_sock_2.close()
        second_gateway = adopted_alpaca_mutation_gateway()
        assert isinstance(second_gateway, SocketAlpacaMutationGateway)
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
    [ALPACA_MANAGED_ENV_FENCE_ENV, ALPACA_GATEWAY_REQUIRED_ENV],
)
def test_fence_blocks_all_oauth_and_apca_direct_local_signing_paths(
    fence_env: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_env({"RIVUS_ENV": "prod", fence_env: "1"})
    monkeypatch.setenv("ALPACA_KEY", _SECRET_KEY)
    monkeypatch.setenv("ALPACA_SECRET", _SECRET_VAL)
    assert alpaca_direct_signing_blocked() is True

    with pytest.raises(ManagedEnvSigningDeniedError):
        read_account_number(AlpacaEnv.PAPER, _SECRET_TOKEN)
    bar_source = AlpacaEquityBarFetchSource(api_key=_SECRET_KEY, api_secret=_SECRET_VAL)
    with pytest.raises(ManagedEnvSigningDeniedError):
        bar_source.fetch_window(
            "alpaca_equity:AAPL",
            datetime(2026, 1, 2, tzinfo=timezone.utc),
            datetime(2026, 1, 3, tzinfo=timezone.utc),
            "1d",
        )
    with pytest.raises(ManagedEnvSigningDeniedError):
        load_alpaca_us_equity_symbols()

    if fence_env == ALPACA_GATEWAY_REQUIRED_ENV:
        with pytest.raises(ManagedEnvSigningDeniedError, match="gateway_fd_missing"):
            AlpacaExchangeAdapter(account=_sample_account())
        return

    session = _RecordingHttpSession({})
    adapter = AlpacaExchangeAdapter(
        account=_sample_account(),
        http_client=cast(requests.Session, session),
        data_base_url="https://data.alpaca.markets",
    )
    try:
        assert adapter._headers == {}
        with pytest.raises(ManagedEnvSigningDeniedError):
            adapter._read("GET", ALPACA_ACCOUNT_PATH, None, None)
        with pytest.raises(ManagedEnvSigningDeniedError):
            adapter._send(_sample_order("ord-1"))
        with pytest.raises(ManagedEnvSigningDeniedError):
            adapter._close(
                _sample_order(
                    "ord-cls",
                    side="sell",
                    order_type=SignalOrderType.MARKET,
                    limit_price=None,
                    reduce_only=True,
                )
            )
        with pytest.raises(ManagedEnvSigningDeniedError):
            adapter.cancel_venue_order("alpaca_equity:AAPL", "venue-1")
        assert adapter._read_latest_quote("AAPL") == (None, None, None)
        assert session.calls == []
    finally:
        adapter.close()


def test_fence_enforced_from_os_environ_when_env_hook_reader_uninstalled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(env_hook, "_reader", None)
    monkeypatch.setenv(ALPACA_MANAGED_ENV_FENCE_ENV, "1")
    monkeypatch.delenv(ALPACA_GATEWAY_REQUIRED_ENV, raising=False)
    monkeypatch.delenv(ALPACA_SIGNING_GATEWAY_FD_ENV, raising=False)
    adapter = AlpacaExchangeAdapter(account=_sample_account())
    try:
        with pytest.raises(ManagedEnvSigningDeniedError):
            adapter._read("GET", ALPACA_ACCOUNT_PATH, None, None)
    finally:
        adapter.close()


@pytest.mark.parametrize("env", [AlpacaEnv.PAPER, AlpacaEnv.LIVE])
def test_adapter_routes_all_authenticated_ops_through_gateway(env: AlpacaEnv) -> None:
    _install_env({"RIVUS_ENV": "prod", ALPACA_MANAGED_ENV_FENCE_ENV: "1"})
    session = _RecordingHttpSession({})
    gateway = _FakeAlpacaGateway()
    adapter = AlpacaExchangeAdapter(
        account=_sample_account(env=env, access_token=""),
        http_client=cast(requests.Session, session),
        data_base_url="https://data.alpaca.markets",
        mutation_gateway=gateway,
    )
    expected_paper = env is AlpacaEnv.PAPER
    try:
        assert adapter._headers == {}

        # Optional data-host quote lookup does not egress or send auth headers in gateway mode.
        assert adapter._read_latest_quote("AAPL") == (None, None, None)

        # Reduce-only market sell before account read goes through close_position_mutation.
        close_order = _sample_order(
            "ord-close",
            side="sell",
            order_type=SignalOrderType.MARKET,
            limit_price=None,
            reduce_only=True,
        )
        cls = adapter.submit_order(close_order)
        assert cls.success is True
        assert cls.exchange_order_id == "venue-close-1"
        assert len(gateway.closes) == 1
        assert gateway.closes[0].paper is expected_paper

        # Standard limit buy goes through submit_mutation.
        order = _sample_order("ord-1")
        sub = adapter.submit_order(order)
        assert sub.success is True
        assert sub.exchange_order_id == "venue-9001"
        assert len(gateway.submits) == 1
        assert gateway.submits[0].paper is expected_paper
        assert gateway.submits[0].limit_price == "150.25"

        # Every authenticated read kind goes through the gateway.
        assert adapter.read_account_snapshot().equity == Decimal("10000")
        assert adapter.get_positions()["alpaca_equity:AAPL"].quantity == Decimal("2")
        assert adapter._position("AAPL", None) is not None
        assert adapter.get_pending_orders(["alpaca_equity:AAPL"]) == []
        status = adapter.get_order_status("ord-1")
        assert status is not None and status.exchange_order_id == "venue-9001"
        recovered = adapter.get_order_by_client_id("alpaca_equity:AAPL", "ord-1")
        assert recovered is not None and recovered.exchange_order_id == "venue-9001"
        fills = adapter.get_fills("ord-1")
        assert len(fills) == 1 and fills[0].fill_id == "fill-1"

        seen_kinds = {req.kind for req in gateway.reads}
        assert seen_kinds == set(AlpacaGatewayReadKind)
        assert all(req.paper is expected_paper for req in gateway.reads)

        # Cancel goes through cancel_mutation.
        assert adapter.cancel_order("ord-1") is True
        assert gateway.cancels[-1].venue_order_id == "venue-9001"
        assert gateway.cancels[-1].paper is expected_paper

        # Direct session was never touched.
        assert session.calls == []

        # Direct local signing, non-GET _read, and disallowed paths remain refused.
        with pytest.raises(ManagedEnvSigningDeniedError):
            adapter._require_direct_signing_allowed("direct_test")
        with pytest.raises(ManagedEnvSigningDeniedError, match="disallowed_read_method"):
            adapter._read("DELETE", f"{ALPACA_ORDERS_PATH}/venue-9001", None, None)
        with pytest.raises(ManagedEnvSigningDeniedError, match="disallowed_read_path"):
            adapter._read("GET", "/v2/account/configurations", None, None)
    finally:
        adapter.close()
    assert gateway.closed is True


def test_adapter_maps_gateway_outcomes_and_scrubs_secrets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _install_env({"RIVUS_ENV": "prod", ALPACA_MANAGED_ENV_FENCE_ENV: "1"})
    gateway = _FakeAlpacaGateway()
    adapter = AlpacaExchangeAdapter(
        account=_sample_account(access_token=""),
        mutation_gateway=gateway,
    )
    order = _sample_order("ord-1")
    try:
        with caplog.at_level(logging.WARNING):
            gateway.next_submit = AlpacaGatewayMutationOutcome(
                status=AlpacaGatewayMutationStatus.DECLINED,
                venue_order_id=None,
                http_status=422,
                detail=f"insufficient buying power Bearer {_SECRET_TOKEN}",
            )
            declined = adapter.submit_order(order)
            assert declined.success is False
            assert declined.decline_reason is OrderDeclineReason.VENUE_REJECTED
            assert _SECRET_TOKEN not in (declined.error_message or "")

            gateway.next_submit = AlpacaGatewayMutationOutcome(
                status=AlpacaGatewayMutationStatus.ACCEPTED,
                venue_order_id=None,
                http_status=200,
                detail="missing id",
            )
            with pytest.raises(OrderStateUnknownError, match="without venue_order_id"):
                adapter.submit_order(order)

            gateway.next_submit = AlpacaGatewayMutationOutcome(
                status=AlpacaGatewayMutationStatus.AMBIGUOUS,
                venue_order_id=None,
                http_status=504,
                detail=f"timeout APCA-API-SECRET-KEY={_SECRET_VAL}",
                quarantined=True,
            )
            with pytest.raises(OrderStateUnknownError) as amb_exc:
                adapter.submit_order(order)
            assert _SECRET_VAL not in str(amb_exc.value)

            gateway.next_submit = AlpacaGatewayMutationOutcome(
                status=AlpacaGatewayMutationStatus.AUTHORITY_LOST,
                venue_order_id=None,
                http_status=409,
                detail=f"rotated Bearer {_SECRET_TOKEN}",
            )
            with pytest.raises(AlpacaGatewayAuthorityLostError) as lost_exc:
                adapter.submit_order(order)
            assert _SECRET_TOKEN not in str(lost_exc.value)

            # Accepted order then cancel declined / ambiguous.
            gateway.next_submit = AlpacaGatewayMutationOutcome(
                status=AlpacaGatewayMutationStatus.ACCEPTED,
                venue_order_id="venue-42",
                http_status=200,
                detail="ok",
            )
            assert adapter.submit_order(order).success is True
            gateway.next_cancel = AlpacaGatewayMutationOutcome(
                status=AlpacaGatewayMutationStatus.DECLINED,
                venue_order_id=None,
                http_status=422,
                detail=f"cannot cancel Bearer {_SECRET_TOKEN}",
            )
            assert adapter.cancel_order("ord-1") is False
            gateway.next_cancel = AlpacaGatewayMutationOutcome(
                status=AlpacaGatewayMutationStatus.AMBIGUOUS,
                venue_order_id=None,
                http_status=504,
                detail="timeout",
            )
            with pytest.raises(OrderStateUnknownError):
                adapter.cancel_order("ord-1")

            # Gateway 404 returns None; 401 raises AlpacaApiError; transport error fails loudly.
            gateway.read_replies[AlpacaGatewayReadKind.ORDER_BY_CLIENT_ID] = (
                AlpacaGatewayReadPayload(payload=None, http_status=404)
            )
            assert adapter.get_order_by_client_id("alpaca_equity:AAPL", "ord-missing") is None

            gateway.read_replies[AlpacaGatewayReadKind.ACCOUNT] = AlpacaGatewayReadPayload(
                payload={"message": "forbidden"}, http_status=401
            )
            with pytest.raises(AlpacaApiError) as api_exc:
                adapter.read_account_snapshot()
            assert api_exc.value.status_code == 401

            gateway.read_error = AlpacaGatewayTransportError("link dropped")
            with pytest.raises(AlpacaGatewayTransportError, match="link dropped"):
                adapter.get_order_by_client_id("alpaca_equity:AAPL", "ord-1")
            with pytest.raises(AlpacaGatewayTransportError, match="link dropped"):
                adapter.get_fills("ord-1")

        assert _SECRET_TOKEN not in caplog.text
        assert _SECRET_VAL not in caplog.text
    finally:
        adapter.close()
    assert gateway.closed is True


def test_unfenced_direct_bearer_behavior_remains_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(env_hook, "_reader", None)
    monkeypatch.delenv(ALPACA_MANAGED_ENV_FENCE_ENV, raising=False)
    monkeypatch.delenv(ALPACA_GATEWAY_REQUIRED_ENV, raising=False)
    monkeypatch.delenv(ALPACA_SIGNING_GATEWAY_FD_ENV, raising=False)

    with pytest.raises(ValueError, match="access token is required"):
        _sample_account(access_token="")

    session = _RecordingHttpSession(
        {
            ("GET", ALPACA_ACCOUNT_PATH): _JsonResponse(
                {
                    "account_number": "PA12345678",
                    "shorting_enabled": False,
                    "equity": "5000",
                    "long_market_value": "0",
                    "short_market_value": "0",
                }
            ),
            ("GET", ALPACA_POSITIONS_PATH): _JsonResponse([]),
        }
    )
    adapter = AlpacaExchangeAdapter(
        account=_sample_account(access_token=_SECRET_TOKEN),
        http_client=cast(requests.Session, session),
    )
    try:
        assert adapter._mutation_gateway is None
        snapshot = adapter.read_account_snapshot()
        assert snapshot.equity == Decimal("5000")
        assert adapter.get_positions() == {}
        assert all(
            headers.get("Authorization") == f"Bearer {_SECRET_TOKEN}"
            for _, _, headers in session.calls
        )
    finally:
        adapter.close()
