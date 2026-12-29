"""Tests for Polymarket managed-wallet mutation fencing, gateway seam, and atomic leases."""

from __future__ import annotations

import os
import socket
import struct
import threading
from collections.abc import Callable, Iterator
from decimal import Decimal
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from rivus.adapters.local.venue_order_ledger import VenueOrderLedgerUnreadableError
from rivus.adapters.polymarket.trading.client import (
    PolymarketClobClient,
    build_clob_client,
    build_read_only_clob_client,
)
from rivus.adapters.polymarket.trading.exchange_adapter import (
    PolymarketExchangeAdapter,
    VenueHolding,
)
from rivus.adapters.polymarket.trading.funder_lease import (
    AtomicLeaseGrant,
    AtomicLeaseTiming,
    AtomicPolymarketFunderLease,
    PolymarketFunderInUseError,
)
from rivus.adapters.polymarket.trading.gateway_port import (
    POLYMARKET_GATEWAY_REQUIRED_ENV,
    POLYMARKET_MANAGED_WALLET_FENCE_ENV,
    POLYMARKET_MUTATION_GATEWAY_FD_ENV,
    GatewayAuthorityLostError,
    GatewayCancelOrderRequest,
    GatewayMutationOutcome,
    GatewayMutationStatus,
    GatewayReadPayload,
    GatewaySubmitOrderRequest,
    GatewayTransportError,
    ManagedWalletMutationDeniedError,
    SocketPolymarketMutationGateway,
    adopted_polymarket_mutation_gateway,
    pack_gateway_frame,
    recv_gateway_frame,
)
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.infra.process import deployed_env, env_hook, spawn_hook
from rivus.core.infra.process.deployed_env import set_rivus_env_reader
from rivus.core.infra.process.env_hook import set_process_env_reader
from rivus.core.infra.process.spawn_hook import set_thread_spawner
from rivus.core.trading.exchange import Order
from rivus.core.trading.live.execution_engine import OrderStateUnknownError

_FUNDER = "0x1111111111111111111111111111111111111111"
_INST = "polymarket:test-market"


@pytest.fixture(autouse=True)
def _restore_process_hooks() -> Iterator[None]:
    prev_env_reader = env_hook._reader
    prev_rivus_env_reader = deployed_env._reader
    prev_spawner = spawn_hook._spawner
    try:
        yield
    finally:
        env_hook._reader = prev_env_reader
        deployed_env._reader = prev_rivus_env_reader
        spawn_hook._spawner = prev_spawner


class _Spec:
    yes_token_id = "tok_yes"
    no_token_id = "tok_no"
    tick_size = "0.01"
    neg_risk = False


def _install_env(env: dict[str, str]) -> None:
    set_process_env_reader(lambda key: env.get(key))
    set_rivus_env_reader(lambda: env.get("RIVUS_ENV", "").strip().lower())


class _FakeGateway:
    def __init__(self) -> None:
        self.submits: list[GatewaySubmitOrderRequest] = []
        self.cancels: list[GatewayCancelOrderRequest] = []
        self.next_submit = GatewayMutationOutcome(
            status=GatewayMutationStatus.ACCEPTED,
            venue_order_id="venue-ord-1",
            http_status=200,
            detail="ok",
        )
        self.next_cancel = GatewayMutationOutcome(
            status=GatewayMutationStatus.ACCEPTED,
            venue_order_id="venue-ord-1",
            http_status=200,
            detail="confirmed",
            raw_response={"canceled": ["venue-ord-1"]},
        )
        self.open_orders: list[dict[str, object]] = []

    def submit_mutation(self, request: GatewaySubmitOrderRequest) -> GatewayMutationOutcome:
        self.submits.append(request)
        if self.next_submit.status is GatewayMutationStatus.AUTHORITY_LOST:
            raise GatewayAuthorityLostError(
                self.next_submit.detail, quarantined=self.next_submit.quarantined
            )
        return self.next_submit

    def cancel_mutation(self, request: GatewayCancelOrderRequest) -> GatewayMutationOutcome:
        self.cancels.append(request)
        if self.next_cancel.status is GatewayMutationStatus.AUTHORITY_LOST:
            raise GatewayAuthorityLostError(
                self.next_cancel.detail, quarantined=self.next_cancel.quarantined
            )
        return self.next_cancel

    def read_open_orders(self) -> GatewayReadPayload:
        return GatewayReadPayload(payload=list(self.open_orders))

    def read_order(self, venue_order_id: str) -> GatewayReadPayload:
        return GatewayReadPayload(payload={"id": venue_order_id, "status": "CANCELED"})

    def read_trades_paginated(
        self,
        *,
        maker_address: str | None,
        market: str | None,
        asset_id: str | None,
        cursor: str,
    ) -> GatewayReadPayload:
        return GatewayReadPayload(payload={"trades": [], "next_cursor": "LTE="})

    def read_balance_allowance(
        self,
        *,
        asset_type: str,
        token_id: str | None,
    ) -> GatewayReadPayload:
        return GatewayReadPayload(payload={"balance": "1000000"})

    def close(self) -> None:
        return None


def _build_gateway_adapter(gateway: _FakeGateway) -> PolymarketExchangeAdapter:
    adapter = PolymarketExchangeAdapter(
        contract_specs=lambda: {_INST: cast(Any, _Spec())},
        fee_rates=MagicMock(),
        unpriced_instruments=lambda: frozenset(),
        mutation_gateway=gateway,
    )
    adapter._holdings[_INST] = VenueHolding(
        yes_shares=Decimal("0"),
        no_shares=Decimal("0"),
    )
    adapter._min_order_size_by_token.update({"tok_yes": Decimal("5"), "tok_no": Decimal("5")})
    return adapter


def _limit_order(order_id: str = "ord-1") -> Order:
    return Order(
        order_id,
        _INST,
        SignalOrderType.LIMIT,
        "buy",
        Decimal("10"),
        limit_price=Decimal("0.55"),
    )


def test_clob_client_blocks_post_and_delete_when_fenced_or_read_only() -> None:
    _install_env({"RIVUS_ENV": "prod"})
    ro_client = build_read_only_clob_client(PolymarketClobClient)
    try:
        with pytest.raises(ManagedWalletMutationDeniedError, match="read_only_client"):
            ro_client._post("https://clob.invalid/order", data="{}")
        with pytest.raises(ManagedWalletMutationDeniedError, match="read_only_client"):
            ro_client._delete("https://clob.invalid/order", data="{}")
    finally:
        ro_client.close()

    _install_env({"RIVUS_ENV": "prod", POLYMARKET_MANAGED_WALLET_FENCE_ENV: "1"})
    fenced_client = PolymarketClobClient(host="https://clob.invalid")
    try:
        with pytest.raises(ManagedWalletMutationDeniedError, match="managed_wallet_fence"):
            fenced_client._post("https://clob.invalid/order", data="{}")
        with pytest.raises(ManagedWalletMutationDeniedError, match="managed_wallet_fence"):
            fenced_client._delete("https://clob.invalid/order", data="{}")
    finally:
        fenced_client.close()

    with pytest.raises(ManagedWalletMutationDeniedError):
        build_clob_client(PolymarketClobClient)


def test_exchange_adapter_routes_submit_and_cancel_exclusively_via_gateway_with_no_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("POLY_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("POLY_FUNDER_ADDRESS", raising=False)
    _install_env({"RIVUS_ENV": "prod", POLYMARKET_MANAGED_WALLET_FENCE_ENV: "1"})

    gateway = _FakeGateway()
    adapter = _build_gateway_adapter(gateway)

    sub = adapter.submit_order(_limit_order("ord-accept"))
    assert sub.success is True
    assert sub.exchange_order_id == "venue-ord-1"
    assert len(gateway.submits) == 1
    assert gateway.submits[0].token_id == "tok_yes"
    assert gateway.submits[0].side == "BUY"

    assert adapter.cancel_order("ord-accept") is True
    assert len(gateway.cancels) == 1
    assert gateway.cancels[0].venue_order_id == "venue-ord-1"

    # Ambiguous submit raises OrderStateUnknownError (never declines, never blind-retries).
    gateway.next_submit = GatewayMutationOutcome(
        status=GatewayMutationStatus.AMBIGUOUS,
        venue_order_id=None,
        http_status=504,
        detail="venue_timeout",
        quarantined=True,
    )
    with pytest.raises(OrderStateUnknownError, match="venue_timeout"):
        adapter.submit_order(_limit_order("ord-ambig"))

    # Definite decline surfaces cleanly without raising.
    gateway.next_submit = GatewayMutationOutcome(
        status=GatewayMutationStatus.DECLINED,
        venue_order_id=None,
        http_status=400,
        detail="insufficient_balance",
    )
    declined = adapter.submit_order(_limit_order("ord-decline"))
    assert declined.success is False
    assert "insufficient_balance" in (declined.error_message or "")

    # Authority loss propagates loudly.
    gateway.next_submit = GatewayMutationOutcome(
        status=GatewayMutationStatus.AUTHORITY_LOST,
        venue_order_id=None,
        http_status=409,
        detail="credential_rotated",
        quarantined=False,
    )
    with pytest.raises(GatewayAuthorityLostError, match="credential_rotated"):
        adapter.submit_order(_limit_order("ord-rot"))


def test_adopted_gateway_fails_closed_when_required_but_fd_missing() -> None:
    _install_env({"RIVUS_ENV": "prod", POLYMARKET_GATEWAY_REQUIRED_ENV: "1"})
    with pytest.raises(ManagedWalletMutationDeniedError, match="gateway_fd_missing"):
        adopted_polymarket_mutation_gateway()

    _install_env({"RIVUS_ENV": "prod", POLYMARKET_MUTATION_GATEWAY_FD_ENV: "not-an-int"})
    with pytest.raises(ManagedWalletMutationDeniedError, match="malformed_gateway_fd"):
        adopted_polymarket_mutation_gateway()


def test_socket_gateway_roundtrip_and_eof_turns_submit_ambiguous() -> None:
    _install_env({"RIVUS_ENV": "prod"})
    parent_sock, child_sock = socket.socketpair()

    def _serve_once_then_drop() -> None:
        try:
            req1 = recv_gateway_frame(parent_sock)
            assert req1 is not None
            assert req1["op"] == "submit"
            parent_sock.sendall(
                pack_gateway_frame(
                    {
                        "id": req1["id"],
                        "status": "accepted",
                        "venue_order_id": "v-123",
                        "http_status": 200,
                        "detail": "ok",
                    }
                )
            )
            # Read second request and simulate parent/gateway crash before reply.
            req2 = recv_gateway_frame(parent_sock)
            assert req2 is not None
        finally:
            parent_sock.close()

    server = threading.Thread(target=_serve_once_then_drop, daemon=True)
    server.start()
    client = SocketPolymarketMutationGateway(child_sock, timeout_seconds=2.0)
    try:
        ok = client.submit_mutation(
            GatewaySubmitOrderRequest(
                operation_id="op-1",
                client_order_id="ord-1",
                token_id="tok_yes",
                side="BUY",
                price="0.50",
                size="10",
            )
        )
        assert ok.status is GatewayMutationStatus.ACCEPTED
        assert ok.venue_order_id == "v-123"

        crashed = client.submit_mutation(
            GatewaySubmitOrderRequest(
                operation_id="op-2",
                client_order_id="ord-2",
                token_id="tok_yes",
                side="BUY",
                price="0.50",
                size="10",
            )
        )
        assert crashed.status is GatewayMutationStatus.AMBIGUOUS
        assert crashed.quarantined is True
    finally:
        client.close()
        server.join(timeout=2.0)


def test_atomic_polymarket_funder_lease_renews_atomically_and_signals_loss() -> None:
    fake_thread = MagicMock()
    fake_thread.is_alive.return_value = False
    set_thread_spawner(lambda _target, _name: fake_thread)

    class _Backend:
        def __init__(self) -> None:
            self.renew_calls: list[tuple[str, int]] = []
            self.release_calls: list[tuple[str, int]] = []
            self.allow_renew = True

        def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
            return AtomicLeaseGrant(
                funder=funder, holder_id=holder_id, holder_generation=7, ttl_seconds=180.0
            )

        def renew_lease(
            self, funder: str, *, holder_id: str, holder_generation: int
        ) -> AtomicLeaseGrant | None:
            self.renew_calls.append((holder_id, holder_generation))
            if not self.allow_renew:
                return None
            return AtomicLeaseGrant(
                funder=funder,
                holder_id=holder_id,
                holder_generation=holder_generation,
                ttl_seconds=180.0,
            )

        def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
            self.release_calls.append((holder_id, holder_generation))
            return True

    backend = _Backend()
    lost_events: list[str] = []
    lease = AtomicPolymarketFunderLease(
        backend,
        _FUNDER,
        "holder-abc",
        on_lost=lambda: lost_events.append("lost"),
    )
    grant = lease.acquire()
    assert grant.holder_generation == 7
    assert lease.held is True

    lease._renew_once()
    assert backend.renew_calls == [("holder-abc", 7)]
    assert lease.held is True
    assert lost_events == []

    # Denied renewal immediately signals loss and prevents subsequent release of a peer's row.
    backend.allow_renew = False
    lease._renew_once()
    assert lease.held is False
    assert lost_events == ["lost"]
    with pytest.raises(PolymarketFunderInUseError):
        lease.assert_held()

    lease.release()
    assert backend.release_calls == []


def test_atomic_funder_lease_short_ttl_renews_before_margin() -> None:
    fake_thread = MagicMock()
    fake_thread.is_alive.return_value = False
    set_thread_spawner(lambda _target, _name: fake_thread)

    class _ShortGrantBackend:
        def __init__(self, ttl: float) -> None:
            self.ttl = ttl
            self.renew_calls: list[tuple[str, int]] = []

        def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
            return AtomicLeaseGrant(
                funder=funder, holder_id=holder_id, holder_generation=3, ttl_seconds=self.ttl
            )

        def renew_lease(
            self, funder: str, *, holder_id: str, holder_generation: int
        ) -> AtomicLeaseGrant | None:
            self.renew_calls.append((holder_id, holder_generation))
            return AtomicLeaseGrant(
                funder=funder,
                holder_id=holder_id,
                holder_generation=holder_generation,
                ttl_seconds=self.ttl,
            )

        def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
            return True

    # Short grant-bounded TTL (65s) with default 60s/15s timing must wake before margin (50s).
    clock = [100.0]
    backend = _ShortGrantBackend(ttl=65.0)
    lost_events: list[str] = []
    lease = AtomicPolymarketFunderLease(
        backend,
        _FUNDER,
        "holder-short",
        on_lost=lambda: lost_events.append("lost"),
    )
    lease._monotonic = lambda: clock[0]
    lease.acquire()

    wait_s = lease._next_wait_seconds()
    assert 0.0 < wait_s < 50.0
    clock[0] += wait_s
    lease.assert_held()
    lease._renew_once()
    assert backend.renew_calls == [("holder-short", 3)]
    assert lease.held is True
    assert lost_events == []

    # Entering the termination margin (now >= expires_at - 15s) fails assert_held before expiry.
    clock[0] = lease._expires_at_monotonic - 15.0
    with pytest.raises(PolymarketFunderInUseError):
        lease.assert_held()

    # A grant whose TTL does not exceed the termination margin is refused at acquire().
    too_short = AtomicPolymarketFunderLease(_ShortGrantBackend(ttl=15.0), _FUNDER, "holder-tiny")
    with pytest.raises(PolymarketFunderInUseError):
        too_short.acquire()


def test_gateway_cancel_fails_closed_on_missing_raw_response_non_accepted_and_non_deployed_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("POLY_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("POLY_FUNDER_ADDRESS", raising=False)
    _install_env({"RIVUS_ENV": "prod", POLYMARKET_MANAGED_WALLET_FENCE_ENV: "1"})

    class _ReturningNonAcceptedGateway(_FakeGateway):
        def cancel_mutation(self, request: GatewayCancelOrderRequest) -> GatewayMutationOutcome:
            self.cancels.append(request)
            return self.next_cancel

    gateway = _ReturningNonAcceptedGateway()
    adapter = _build_gateway_adapter(gateway)
    sub = adapter.submit_order(_limit_order("ord-cxl-guard"))
    assert sub.success is True

    # Accepted without structured venue dict must never fabricate {"canceled": [...]}.
    gateway.next_cancel = GatewayMutationOutcome(
        status=GatewayMutationStatus.ACCEPTED,
        venue_order_id="venue-ord-1",
        http_status=200,
        detail="confirmed",
        raw_response=None,
    )
    with pytest.raises(OrderStateUnknownError, match="without structured venue response"):
        adapter.cancel_order("ord-cxl-guard")

    # Non-ACCEPTED status (e.g. AUTHORITY_LOST returned directly) must fail closed, never cancel.
    gateway.next_cancel = GatewayMutationOutcome(
        status=GatewayMutationStatus.AUTHORITY_LOST,
        venue_order_id="venue-ord-1",
        http_status=409,
        detail="lease_lost",
    )
    with pytest.raises(OrderStateUnknownError, match="not accepted"):
        adapter.cancel_order("ord-cxl-guard")

    # SocketPolymarketMutationGateway.cancel_mutation must enforce require_deployed_env_for.
    _install_env({"RIVUS_ENV": "local"})
    parent_sock, child_sock = socket.socketpair()
    client = SocketPolymarketMutationGateway(child_sock, timeout_seconds=1.0)
    try:
        with pytest.raises(RuntimeError, match="RIVUS_ENV"):
            client.cancel_mutation(
                GatewayCancelOrderRequest(
                    operation_id="cxl-local-1",
                    client_order_id="ord-1",
                    venue_order_id="venue-ord-1",
                )
            )
    finally:
        client.close()
        parent_sock.close()


def test_grant_env_name_pattern_admits_gateway_fd_and_rejects_credential_names() -> None:
    from rivus.core.trading.parent_held_constant import (
        FORBIDDEN_CHILD_ENV_MARKERS,
        GRANT_ENV_NAME_PATTERN,
    )

    assert GRANT_ENV_NAME_PATTERN.fullmatch(POLYMARKET_MUTATION_GATEWAY_FD_ENV) is not None
    assert GRANT_ENV_NAME_PATTERN.fullmatch("POLY_FUNDER_ADDRESS") is not None
    assert not any(
        marker in POLYMARKET_MUTATION_GATEWAY_FD_ENV for marker in FORBIDDEN_CHILD_ENV_MARKERS
    )
    assert not any(marker in "POLY_FUNDER_ADDRESS" for marker in FORBIDDEN_CHILD_ENV_MARKERS)
    for forbidden in (
        "POLY_PRIVATE_KEY",
        "POLY_API_KEY",
        "RIVUS_POLYMARKET_SECRET",
        "RIVUS_POSTGRES_DSN",
        "RIVUS_BATCH_JOB_TOKEN_SECRET",
    ):
        assert GRANT_ENV_NAME_PATTERN.fullmatch(forbidden) is None


def test_socket_gateway_timeout_poisons_transport_and_prevents_framing_desync() -> None:
    _install_env({"RIVUS_ENV": "prod"})
    parent_sock, child_sock = socket.socketpair()
    request_received = threading.Event()
    client_timed_out = threading.Event()
    server_errors: list[BaseException] = []

    def _delayed_reply_server() -> None:
        try:
            req = recv_gateway_frame(parent_sock)
            assert req is not None
            request_received.set()
            assert client_timed_out.wait(timeout=2.0)
            try:
                parent_sock.sendall(pack_gateway_frame({"id": req["id"], "payload": []}))
            except OSError as exc:
                server_errors.append(exc)
        finally:
            parent_sock.close()

    server = threading.Thread(target=_delayed_reply_server, daemon=True)
    server.start()
    client = SocketPolymarketMutationGateway(child_sock, timeout_seconds=0.05)
    try:
        with pytest.raises(TimeoutError):
            client.read_open_orders()
        assert request_received.wait(timeout=2.0)
        assert client._sock is None
        client_timed_out.set()
        server.join(timeout=2.0)
        assert server_errors, "poisoned client socket should have closed the child end"

        with pytest.raises(GatewayTransportError, match="poisoned"):
            client.read_open_orders()

        ambiguous_cancel = client.cancel_mutation(
            GatewayCancelOrderRequest(
                operation_id="cxl-after-poison",
                client_order_id="ord-1",
                venue_order_id="venue-ord-1",
            )
        )
        assert ambiguous_cancel.status is GatewayMutationStatus.AMBIGUOUS
        assert ambiguous_cancel.quarantined is True
        assert ambiguous_cancel.venue_order_id == "venue-ord-1"
    finally:
        client_timed_out.set()
        client.close()
        server.join(timeout=2.0)


def test_socket_gateway_partial_frame_poisons_socket_for_subsequent_calls() -> None:
    _install_env({"RIVUS_ENV": "prod"})
    parent_sock, child_sock = socket.socketpair()

    def _truncated_frame_server() -> None:
        try:
            req = recv_gateway_frame(parent_sock)
            assert req is not None
            parent_sock.sendall(struct.pack(">I", 64) + b'{"id":1')
        finally:
            parent_sock.close()

    server = threading.Thread(target=_truncated_frame_server, daemon=True)
    server.start()
    client = SocketPolymarketMutationGateway(child_sock, timeout_seconds=2.0)
    try:
        with pytest.raises(GatewayTransportError, match="mid-frame"):
            client.read_open_orders()
        assert client._sock is None
        with pytest.raises(GatewayTransportError, match="poisoned"):
            client.read_open_orders()
    finally:
        client.close()
        server.join(timeout=2.0)


@pytest.mark.parametrize("failure_mode", ["exception", "denied"])
def test_atomic_funder_lease_release_race_with_inflight_renew_does_not_fire_on_lost(
    failure_mode: str,
) -> None:
    def _spawn(target: Callable[[], None], name: str) -> threading.Thread:
        thread = threading.Thread(target=target, name=name, daemon=True)
        thread.start()
        return thread

    set_thread_spawner(_spawn)
    renew_entered = threading.Event()
    allow_renew_finish = threading.Event()

    class _RacingBackend:
        def __init__(self) -> None:
            self.release_calls: list[tuple[str, int]] = []

        def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
            return AtomicLeaseGrant(
                funder=funder, holder_id=holder_id, holder_generation=11, ttl_seconds=10.0
            )

        def renew_lease(
            self, funder: str, *, holder_id: str, holder_generation: int
        ) -> AtomicLeaseGrant | None:
            renew_entered.set()
            assert allow_renew_finish.wait(timeout=2.0)
            if failure_mode == "exception":
                raise TimeoutError("shutdown aborted renew")
            return None

        def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
            self.release_calls.append((holder_id, holder_generation))
            return True

    backend = _RacingBackend()
    lost_events: list[str] = []
    lease = AtomicPolymarketFunderLease(
        backend,
        _FUNDER,
        "holder-race",
        timing=AtomicLeaseTiming(renew_interval_seconds=0.001, termination_margin_seconds=1.0),
        on_lost=lambda: lost_events.append("lost"),
    )
    try:
        lease.acquire()
        assert renew_entered.wait(timeout=2.0)

        release_thread = threading.Thread(target=lease.release, daemon=True)
        release_thread.start()
        assert lease._stop.wait(timeout=2.0)

        allow_renew_finish.set()
        release_thread.join(timeout=2.0)
        assert not release_thread.is_alive()
        assert lost_events == []
        assert lease.held is False
        assert backend.release_calls == [("holder-race", 11)]
    finally:
        allow_renew_finish.set()
        lease.release()


@pytest.mark.parametrize(
    "transport_error",
    [
        GatewayTransportError("gateway link dropped"),
        OSError("broken pipe"),
        TimeoutError("gateway read timed out"),
    ],
)
def test_assert_no_resting_orders_maps_gateway_transport_errors_to_unreadable(
    transport_error: Exception,
) -> None:
    _install_env({"RIVUS_ENV": "prod", POLYMARKET_MANAGED_WALLET_FENCE_ENV: "1"})

    class _FailingReadGateway(_FakeGateway):
        def read_open_orders(self) -> GatewayReadPayload:
            raise transport_error

    adapter = _build_gateway_adapter(_FailingReadGateway())
    try:
        with pytest.raises(VenueOrderLedgerUnreadableError):
            adapter.assert_no_resting_orders()
    finally:
        adapter.close()


def test_exchange_adapter_close_releases_adopted_fd_and_guards_double_adoption() -> None:
    parent_sock, child_sock = socket.socketpair()
    dup_fd = os.dup(child_sock.fileno())
    child_sock.close()
    _install_env(
        {
            "RIVUS_ENV": "prod",
            POLYMARKET_GATEWAY_REQUIRED_ENV: "1",
            POLYMARKET_MUTATION_GATEWAY_FD_ENV: str(dup_fd),
        }
    )

    adapter: PolymarketExchangeAdapter | None = None
    second_gateway: SocketPolymarketMutationGateway | None = None
    parent_sock_2: socket.socket | None = None
    try:
        adapter = PolymarketExchangeAdapter(
            contract_specs=lambda: {_INST: cast(Any, _Spec())},
            fee_rates=MagicMock(),
            unpriced_instruments=lambda: frozenset(),
        )
        assert isinstance(adapter._mutation_gateway, SocketPolymarketMutationGateway)

        with pytest.raises(ManagedWalletMutationDeniedError, match="gateway_fd_already_adopted"):
            adopted_polymarket_mutation_gateway()

        parent_sock_2, child_sock_2 = socket.socketpair()
        try:
            adapter.close()
            adapter.close()
            assert adapter._mutation_gateway._closed is True
            assert adapter._mutation_gateway._sock is None
            assert adapter._client._post_client.is_closed is True

            os.dup2(child_sock_2.fileno(), dup_fd)
        finally:
            child_sock_2.close()
        second_gateway = adopted_polymarket_mutation_gateway()
        assert isinstance(second_gateway, SocketPolymarketMutationGateway)
    finally:
        if adapter is not None:
            adapter.close()
        if second_gateway is not None:
            second_gateway.close()
        parent_sock.close()
        if parent_sock_2 is not None:
            parent_sock_2.close()
