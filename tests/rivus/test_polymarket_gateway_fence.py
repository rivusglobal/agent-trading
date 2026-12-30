"""Tests for Polymarket managed-wallet mutation fencing, gateway seam, and atomic leases."""

from __future__ import annotations

import os
import socket
import struct
import threading
import time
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
    TransientLeaseRenewError,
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


@pytest.mark.parametrize(
    "transient_exc",
    [
        TransientLeaseRenewError("upstream unavailable", status_code=503),
        TransientLeaseRenewError("network timeout"),
        RuntimeError("lease_renew_http_502"),
        RuntimeError("lease_renew_http_503"),
        RuntimeError("lease_renew_http_504"),
        RuntimeError("lease_renew_http_429"),
        RuntimeError("lease_renew_http_error:ReadTimeout"),
        TimeoutError("ReadTimeout port 403"),
        ConnectionResetError("connection reset after 401ms"),
        socket.gaierror(-2, "temporary failure in name resolution"),
    ],
)
def test_atomic_funder_lease_retries_transient_errors_and_recovers_without_killing(
    transient_exc: Exception,
) -> None:
    fake_thread = MagicMock()
    fake_thread.is_alive.return_value = False
    set_thread_spawner(lambda _target, _name: fake_thread)

    class _FlakyBackend:
        def __init__(self) -> None:
            self.attempts = 0

        def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
            return AtomicLeaseGrant(
                funder=funder, holder_id=holder_id, holder_generation=5, ttl_seconds=180.0
            )

        def renew_lease(
            self, funder: str, *, holder_id: str, holder_generation: int
        ) -> AtomicLeaseGrant | None:
            self.attempts += 1
            if self.attempts <= 2:
                raise transient_exc
            return AtomicLeaseGrant(
                funder=funder,
                holder_id=holder_id,
                holder_generation=holder_generation,
                ttl_seconds=180.0,
            )

        def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
            return True

    clock = [1000.0]
    lost_events: list[str] = []
    backend = _FlakyBackend()
    lease = AtomicPolymarketFunderLease(
        backend,
        _FUNDER,
        "holder-transient",
        on_lost=lambda: lost_events.append("lost"),
    )
    lease._monotonic = lambda: clock[0]
    lease.acquire()
    initial_expires_at = lease._expires_at_monotonic

    # First transient failure at +60s (120s TTL left > 15s margin): keep held, do not extend TTL.
    clock[0] = 1060.0
    lease._renew_once()
    assert lease.held is True
    assert lost_events == []
    assert lease._expires_at_monotonic == initial_expires_at
    first_backoff = lease._next_wait_seconds()
    assert first_backoff == pytest.approx(1.0)

    # Second transient failure doubles backoff (2.0s) and still does not extend TTL.
    clock[0] += first_backoff
    lease._renew_once()
    assert lease.held is True
    assert lost_events == []
    assert lease._expires_at_monotonic == initial_expires_at
    second_backoff = lease._next_wait_seconds()
    assert second_backoff == pytest.approx(2.0)

    # Third attempt recovers, extends TTL from server grant, and resets normal cadence.
    clock[0] += second_backoff
    lease._renew_once()
    assert backend.attempts == 3
    assert lease.held is True
    assert lease.loss_reason is None
    assert lost_events == []
    assert lease._expires_at_monotonic == pytest.approx(clock[0] + 180.0)
    assert lease._next_wait_seconds() == pytest.approx(60.0)


def test_atomic_funder_lease_persistent_transient_errors_terminate_at_margin() -> None:
    fake_thread = MagicMock()
    fake_thread.is_alive.return_value = False
    set_thread_spawner(lambda _target, _name: fake_thread)

    class _Always503Backend:
        def __init__(self) -> None:
            self.attempts = 0

        def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
            return AtomicLeaseGrant(
                funder=funder, holder_id=holder_id, holder_generation=9, ttl_seconds=180.0
            )

        def renew_lease(
            self, funder: str, *, holder_id: str, holder_generation: int
        ) -> AtomicLeaseGrant | None:
            self.attempts += 1
            raise RuntimeError("lease_renew_http_503")

        def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
            return True

    clock = [0.0]
    lost_events: list[str] = []
    backend = _Always503Backend()
    lease = AtomicPolymarketFunderLease(
        backend,
        _FUNDER,
        "holder-outage",
        on_lost=lambda: lost_events.append("lost"),
    )
    lease._monotonic = lambda: clock[0]
    lease.acquire()
    initial_expires_at = lease._expires_at_monotonic
    margin_deadline = initial_expires_at - 15.0

    # Drive the renewal schedule through a sustained outage until the 15s termination margin.
    clock[0] = 60.0
    while lease.held:
        lease._renew_once()
        if not lease.held:
            break
        assert clock[0] < margin_deadline
        assert lease._expires_at_monotonic == initial_expires_at
        wait_s = lease._next_wait_seconds()
        assert 0.0 < wait_s <= 10.0
        clock[0] += wait_s

    assert clock[0] == pytest.approx(margin_deadline)
    assert backend.attempts > 1
    assert lost_events == ["lost"]
    assert lease.loss_reason == "renew_expiry_margin_reached:RuntimeError"
    with pytest.raises(
        PolymarketFunderInUseError, match="renew_expiry_margin_reached:RuntimeError"
    ):
        lease.assert_held()


def test_atomic_funder_lease_inflight_timeout_crossing_margin_terminates_immediately() -> None:
    fake_thread = MagicMock()
    fake_thread.is_alive.return_value = False
    set_thread_spawner(lambda _target, _name: fake_thread)

    clock = [0.0]

    class _SlowTimeoutBackend:
        def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
            return AtomicLeaseGrant(
                funder=funder, holder_id=holder_id, holder_generation=4, ttl_seconds=180.0
            )

        def renew_lease(
            self, funder: str, *, holder_id: str, holder_generation: int
        ) -> AtomicLeaseGrant | None:
            clock[0] += 5.0
            raise TimeoutError("read timed out")

        def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
            return True

    lost_events: list[str] = []
    lease = AtomicPolymarketFunderLease(
        _SlowTimeoutBackend(),
        _FUNDER,
        "holder-slow-timeout",
        on_lost=lambda: lost_events.append("lost"),
    )
    lease._monotonic = lambda: clock[0]
    lease.acquire()

    # Started 3s before margin, 5s timeout crosses the 15s margin -> terminate immediately.
    clock[0] = 162.0
    lease._renew_once()
    assert lease.held is False
    assert lost_events == ["lost"]
    assert lease.loss_reason == "renew_expiry_margin_reached:TimeoutError"


@pytest.mark.parametrize(
    ("auth_failure", "expected_reason"),
    [
        (None, "renew_denied"),
        (RuntimeError("lease_renew_http_401"), "renew_error:RuntimeError"),
        (RuntimeError("lease_renew_http_403"), "renew_error:RuntimeError"),
        (RuntimeError("lease_renew_http_404"), "renew_error:RuntimeError"),
        (RuntimeError("lease_renew_http_409"), "renew_error:RuntimeError"),
        (PermissionError("grant revoked"), "renew_error:PermissionError"),
        (ValueError("malformed renew grant"), "renew_error:ValueError"),
    ],
)
def test_atomic_funder_lease_hard_auth_denial_terminates_immediately_without_retry(
    auth_failure: Exception | None,
    expected_reason: str,
) -> None:
    fake_thread = MagicMock()
    fake_thread.is_alive.return_value = False
    set_thread_spawner(lambda _target, _name: fake_thread)

    class _DeniedBackend:
        def __init__(self) -> None:
            self.attempts = 0

        def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
            return AtomicLeaseGrant(
                funder=funder, holder_id=holder_id, holder_generation=6, ttl_seconds=180.0
            )

        def renew_lease(
            self, funder: str, *, holder_id: str, holder_generation: int
        ) -> AtomicLeaseGrant | None:
            self.attempts += 1
            if auth_failure is not None:
                raise auth_failure
            return None

        def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
            return True

    clock = [0.0]
    lost_events: list[str] = []
    backend = _DeniedBackend()
    lease = AtomicPolymarketFunderLease(
        backend,
        _FUNDER,
        "holder-auth-denied",
        on_lost=lambda: lost_events.append("lost"),
    )
    lease._monotonic = lambda: clock[0]
    lease.acquire()

    # Even with 120s of TTL left, hard 401/403 denial terminates immediately on first attempt.
    clock[0] = 60.0
    lease._renew_once()
    assert backend.attempts == 1
    assert lease.held is False
    assert lost_events == ["lost"]
    assert lease.loss_reason == expected_reason
    with pytest.raises(PolymarketFunderInUseError, match=expected_reason):
        lease.assert_held()


def test_atomic_funder_lease_background_loop_retries_transient_503_and_recovers() -> None:
    def _spawn(target: Callable[[], None], name: str) -> threading.Thread:
        thread = threading.Thread(target=target, name=name, daemon=True)
        thread.start()
        return thread

    set_thread_spawner(_spawn)
    recovered = threading.Event()

    class _LoopFlakyBackend:
        def __init__(self) -> None:
            self.attempts = 0

        def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
            return AtomicLeaseGrant(
                funder=funder, holder_id=holder_id, holder_generation=2, ttl_seconds=1.0
            )

        def renew_lease(
            self, funder: str, *, holder_id: str, holder_generation: int
        ) -> AtomicLeaseGrant | None:
            self.attempts += 1
            if self.attempts <= 2:
                raise RuntimeError("lease_renew_http_503")
            recovered.set()
            return AtomicLeaseGrant(
                funder=funder,
                holder_id=holder_id,
                holder_generation=holder_generation,
                ttl_seconds=1.0,
            )

        def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
            return True

    lost_events: list[str] = []
    backend = _LoopFlakyBackend()
    lease = AtomicPolymarketFunderLease(
        backend,
        _FUNDER,
        "holder-loop",
        timing=AtomicLeaseTiming(
            renew_interval_seconds=0.05,
            termination_margin_seconds=0.15,
            retry_backoff_base_seconds=0.01,
            retry_backoff_max_seconds=0.03,
        ),
        on_lost=lambda: lost_events.append("lost"),
    )
    try:
        lease.acquire()
        assert recovered.wait(timeout=2.0)
        assert backend.attempts >= 3
        assert lease.held is True
        assert lost_events == []
    finally:
        lease.release()


def test_atomic_funder_lease_background_loop_terminates_cleanly_at_margin_on_outage() -> None:
    def _spawn(target: Callable[[], None], name: str) -> threading.Thread:
        thread = threading.Thread(target=target, name=name, daemon=True)
        thread.start()
        return thread

    set_thread_spawner(_spawn)
    lost_event = threading.Event()

    class _OutageBackend:
        def __init__(self) -> None:
            self.attempts = 0

        def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
            return AtomicLeaseGrant(
                funder=funder, holder_id=holder_id, holder_generation=12, ttl_seconds=0.35
            )

        def renew_lease(
            self, funder: str, *, holder_id: str, holder_generation: int
        ) -> AtomicLeaseGrant | None:
            self.attempts += 1
            raise TimeoutError("upstream rpc timeout")

        def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
            return True

    backend = _OutageBackend()
    lease = AtomicPolymarketFunderLease(
        backend,
        _FUNDER,
        "holder-loop-outage",
        timing=AtomicLeaseTiming(
            renew_interval_seconds=0.05,
            termination_margin_seconds=0.15,
            retry_backoff_base_seconds=0.01,
            retry_backoff_max_seconds=0.03,
        ),
        on_lost=lost_event.set,
    )
    try:
        lease.acquire()
        assert lost_event.wait(timeout=2.0)
        assert backend.attempts >= 2
        assert lease.held is False
        assert lease.loss_reason == "renew_expiry_margin_reached:TimeoutError"
    finally:
        lease.release()


def test_atomic_funder_lease_strict_fail_closed_allowlist_and_exception_chains() -> None:
    fake_thread = MagicMock()
    fake_thread.is_alive.return_value = False
    set_thread_spawner(lambda _target, _name: fake_thread)

    class _ProxyDeniedSubclassError(RuntimeError):
        pass

    class _StructuredStatusError(RuntimeError):
        def __init__(self, message: str, status_code: object) -> None:
            super().__init__(message)
            self.status_code = status_code

    class _ResponseObj:
        def __init__(self, status_code: object) -> None:
            self.status_code = status_code

    class _ResponseStatusError(Exception):
        def __init__(self, status_code: object) -> None:
            super().__init__(f"status {status_code}")
            self.response = _ResponseObj(status_code)

    chained_cause_denied = TransientLeaseRenewError("503", status_code=503)
    chained_cause_denied.__cause__ = PermissionError("grant revoked")

    chained_context_denied = RuntimeError("lease_renew_http_503")
    chained_context_denied.__context__ = ValueError("malformed payload")
    chained_context_denied.__suppress_context__ = False

    non_retryable_cases: list[Exception] = [
        RuntimeError("unknown failure"),
        RuntimeError("unauthorized"),
        RuntimeError("409 Conflict"),
        RuntimeError("404 Not Found"),
        RuntimeError("400 Bad Request"),
        RuntimeError("422 Unprocessable Entity"),
        RuntimeError("http 503 then status=401"),
        RuntimeError("lease_renew_http_error:InvalidURL"),
        _ProxyDeniedSubclassError("malformed_lease_response"),
        NotImplementedError("not implemented"),
        RecursionError("max recursion depth"),
        FileNotFoundError("missing file"),
        IsADirectoryError("is a directory"),
        OSError("generic os error"),
        TransientLeaseRenewError("denied", status_code=403),
        _StructuredStatusError("lease_renew_http_503", status_code=403),
        _StructuredStatusError("lease_renew_http_503", status_code=True),
        _ResponseStatusError(401),
        _ResponseStatusError(True),
        chained_cause_denied,
        chained_context_denied,
        TypeError("unexpected type"),
        KeyError("missing_key"),
    ]

    with pytest.raises(TypeError):
        TransientLeaseRenewError("bad bool", status_code=cast(Any, True))

    for exc in non_retryable_cases:
        attempts = [0]

        class _SingleFailBackend:
            def __init__(self, err: Exception, counter: list[int]) -> None:
                self._err = err
                self._counter = counter

            def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
                return AtomicLeaseGrant(
                    funder=funder, holder_id=holder_id, holder_generation=3, ttl_seconds=180.0
                )

            def renew_lease(
                self, funder: str, *, holder_id: str, holder_generation: int
            ) -> AtomicLeaseGrant | None:
                self._counter[0] += 1
                raise self._err

            def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
                return True

        clock = [0.0]
        lost_events: list[str] = []
        lease = AtomicPolymarketFunderLease(
            _SingleFailBackend(exc, attempts),
            _FUNDER,
            "holder-strict",
            on_lost=lambda events=lost_events: events.append("lost"),
        )
        lease._monotonic = lambda c=clock: c[0]
        lease.acquire()
        clock[0] = 60.0
        lease._renew_once()
        assert attempts[0] == 1, f"expected zero retry for {exc!r}"
        assert lease.held is False, f"expected fail-closed for {exc!r}"
        assert lost_events == ["lost"], f"expected on_lost for {exc!r}"

    # Verify structured transient response status and transient __cause__ chain still retry.
    transient_chain = TransientLeaseRenewError("timeout")
    transient_chain.__cause__ = TimeoutError("socket read timed out")
    suppressed_ctx = RuntimeError("lease_renew_http_error:ReadTimeout")
    suppressed_ctx.__context__ = Exception("opaque transport")
    suppressed_ctx.__suppress_context__ = True

    for retryable_exc in (_ResponseStatusError(503), transient_chain, suppressed_ctx):

        class _RecoverOnceBackend:
            def __init__(self, err: Exception) -> None:
                self._err = err
                self.attempts = 0

            def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
                return AtomicLeaseGrant(
                    funder=funder, holder_id=holder_id, holder_generation=4, ttl_seconds=180.0
                )

            def renew_lease(
                self, funder: str, *, holder_id: str, holder_generation: int
            ) -> AtomicLeaseGrant | None:
                self.attempts += 1
                if self.attempts == 1:
                    raise self._err
                return AtomicLeaseGrant(
                    funder=funder,
                    holder_id=holder_id,
                    holder_generation=holder_generation,
                    ttl_seconds=180.0,
                )

            def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
                return True

        clock = [0.0]
        lost_events = []
        backend = _RecoverOnceBackend(retryable_exc)
        lease = AtomicPolymarketFunderLease(
            backend,
            _FUNDER,
            "holder-retryable",
            on_lost=lambda events=lost_events: events.append("lost"),
        )
        lease._monotonic = lambda c=clock: c[0]
        lease.acquire()
        clock[0] = 60.0
        lease._renew_once()
        assert lease.held is True
        assert lost_events == []
        clock[0] += lease._next_wait_seconds()
        lease._renew_once()
        assert backend.attempts == 2
        assert lease.held is True
        assert lost_events == []


def test_atomic_funder_lease_watchdog_fires_before_expiry_when_renew_hangs() -> None:
    def _spawn(target: Callable[[], None], name: str) -> threading.Thread:
        thread = threading.Thread(target=target, name=name, daemon=True)
        thread.start()
        return thread

    set_thread_spawner(_spawn)
    renew_started = threading.Event()
    unblock_renew = threading.Event()
    lost_event = threading.Event()
    lost_at: list[float] = []
    lost_calls: list[str] = []

    class _HangingRenewBackend:
        def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
            return AtomicLeaseGrant(
                funder=funder, holder_id=holder_id, holder_generation=15, ttl_seconds=0.40
            )

        def renew_lease(
            self, funder: str, *, holder_id: str, holder_generation: int
        ) -> AtomicLeaseGrant | None:
            renew_started.set()
            unblock_renew.wait(timeout=3.0)
            return AtomicLeaseGrant(
                funder=funder,
                holder_id=holder_id,
                holder_generation=holder_generation,
                ttl_seconds=0.40,
            )

        def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
            return True

    def _on_lost() -> None:
        lost_at.append(time.monotonic())
        lost_calls.append("lost")
        lost_event.set()

    lease = AtomicPolymarketFunderLease(
        _HangingRenewBackend(),
        _FUNDER,
        "holder-hang",
        timing=AtomicLeaseTiming(
            renew_interval_seconds=0.05,
            termination_margin_seconds=0.15,
            retry_backoff_base_seconds=0.01,
            retry_backoff_max_seconds=0.03,
        ),
        on_lost=_on_lost,
    )
    try:
        started = time.monotonic()
        lease.acquire()
        assert renew_started.wait(timeout=1.0)
        # Watchdog must fire on_lost strictly before the 0.40s lease expiry even while renew hangs.
        assert lost_event.wait(timeout=1.0)
        elapsed_to_loss = lost_at[0] - started
        assert elapsed_to_loss < 0.38
        assert lease.held is False
        assert lease.loss_reason == "expiry_margin_reached"
        # Late return from the hanging renew_lease must never resurrect or double-fire on_lost.
        unblock_renew.set()
        lease.release()
        assert lease.held is False
        assert lost_calls == ["lost"]
    finally:
        unblock_renew.set()
        lease.release()


def test_atomic_funder_lease_unexpected_thread_exception_fails_closed() -> None:
    def _spawn(target: Callable[[], None], name: str) -> threading.Thread:
        thread = threading.Thread(target=target, name=name, daemon=True)
        thread.start()
        return thread

    set_thread_spawner(_spawn)
    lost_event = threading.Event()
    lost_calls: list[str] = []

    class _BuggyRenewBackend:
        def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
            return AtomicLeaseGrant(
                funder=funder, holder_id=holder_id, holder_generation=8, ttl_seconds=5.0
            )

        def renew_lease(
            self, funder: str, *, holder_id: str, holder_generation: int
        ) -> AtomicLeaseGrant | None:
            raise TypeError("unexpected NoneType unpack")

        def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
            return True

    def _on_lost() -> None:
        lost_calls.append("lost")
        lost_event.set()

    lease = AtomicPolymarketFunderLease(
        _BuggyRenewBackend(),
        _FUNDER,
        "holder-bug",
        timing=AtomicLeaseTiming(
            renew_interval_seconds=0.01,
            termination_margin_seconds=0.5,
            retry_backoff_base_seconds=0.01,
            retry_backoff_max_seconds=0.02,
        ),
        on_lost=_on_lost,
    )
    try:
        lease.acquire()
        assert lost_event.wait(timeout=2.0)
        assert lease.held is False
        assert lease.loss_reason == "renew_error:TypeError"
        assert lost_calls == ["lost"]
    finally:
        lease.release()

    # An unexpected error outside renew_lease (e.g. in _monotonic inside _renew_loop)
    # must also fail closed instead of letting the background thread die silently.
    loop_lost = threading.Event()
    loop_calls: list[str] = []

    class _OkBackend:
        def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
            return AtomicLeaseGrant(
                funder=funder, holder_id=holder_id, holder_generation=9, ttl_seconds=5.0
            )

        def renew_lease(
            self, funder: str, *, holder_id: str, holder_generation: int
        ) -> AtomicLeaseGrant | None:
            return AtomicLeaseGrant(
                funder=funder,
                holder_id=holder_id,
                holder_generation=holder_generation,
                ttl_seconds=5.0,
            )

        def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
            return True

    def _on_loop_lost() -> None:
        loop_calls.append("lost")
        loop_lost.set()

    calls_seen = [0]

    def _exploding_monotonic() -> float:
        calls_seen[0] += 1
        if calls_seen[0] >= 4:
            raise KeyError("clock_broken")
        return 100.0

    lease_loop_bug = AtomicPolymarketFunderLease(
        _OkBackend(),
        _FUNDER,
        "holder-loop-bug",
        timing=AtomicLeaseTiming(
            renew_interval_seconds=0.01,
            termination_margin_seconds=0.5,
            retry_backoff_base_seconds=0.01,
            retry_backoff_max_seconds=0.02,
        ),
        on_lost=_on_loop_lost,
    )
    lease_loop_bug._monotonic = _exploding_monotonic
    try:
        lease_loop_bug.acquire()
        assert loop_lost.wait(timeout=2.0)
        assert lease_loop_bug.held is False
        assert lease_loop_bug.loss_reason in {
            "renew_loop_error:KeyError",
            "watchdog_error:KeyError",
        }
        assert loop_calls == ["lost"]
    finally:
        lease_loop_bug.release()


def test_atomic_funder_lease_rejects_nonfinite_timing_bool_generation_and_mismatched_grants() -> (
    None
):
    fake_thread = MagicMock()
    fake_thread.is_alive.return_value = False
    set_thread_spawner(lambda _target, _name: fake_thread)

    for bad_val in (float("nan"), float("inf"), float("-inf"), cast(Any, True)):
        with pytest.raises(ValueError):
            AtomicLeaseTiming(renew_interval_seconds=bad_val)
        with pytest.raises(ValueError):
            AtomicLeaseTiming(termination_margin_seconds=bad_val)
        with pytest.raises(ValueError):
            AtomicLeaseTiming(retry_backoff_base_seconds=bad_val)
        with pytest.raises(ValueError):
            AtomicLeaseTiming(retry_backoff_max_seconds=bad_val)

    other_funder = "0x2222222222222222222222222222222222222222"
    bad_grants = [
        AtomicLeaseGrant(
            funder=_FUNDER, holder_id="holder-v", holder_generation=1, ttl_seconds=float("nan")
        ),
        AtomicLeaseGrant(
            funder=_FUNDER, holder_id="holder-v", holder_generation=1, ttl_seconds=float("inf")
        ),
        AtomicLeaseGrant(
            funder=_FUNDER, holder_id="holder-v", holder_generation=1, ttl_seconds=float("-inf")
        ),
        AtomicLeaseGrant(
            funder=_FUNDER,
            holder_id="holder-v",
            holder_generation=cast(Any, True),
            ttl_seconds=180.0,
        ),
        AtomicLeaseGrant(
            funder=other_funder, holder_id="holder-v", holder_generation=1, ttl_seconds=180.0
        ),
        AtomicLeaseGrant(
            funder=_FUNDER, holder_id="wrong-holder", holder_generation=1, ttl_seconds=180.0
        ),
    ]

    for bad_grant in bad_grants:

        class _BadClaimBackend:
            def __init__(self, grant: AtomicLeaseGrant) -> None:
                self._grant = grant

            def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
                return self._grant

            def renew_lease(
                self, funder: str, *, holder_id: str, holder_generation: int
            ) -> AtomicLeaseGrant | None:
                return self._grant

            def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
                return True

        lease_claim = AtomicPolymarketFunderLease(_BadClaimBackend(bad_grant), _FUNDER, "holder-v")
        with pytest.raises(PolymarketFunderInUseError):
            lease_claim.acquire()

        class _BadRenewBackend:
            def __init__(self, grant: AtomicLeaseGrant) -> None:
                self._grant = grant

            def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
                return AtomicLeaseGrant(
                    funder=funder, holder_id=holder_id, holder_generation=1, ttl_seconds=180.0
                )

            def renew_lease(
                self, funder: str, *, holder_id: str, holder_generation: int
            ) -> AtomicLeaseGrant | None:
                return self._grant

            def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
                return True

        lost_events: list[str] = []
        lease_renew = AtomicPolymarketFunderLease(
            _BadRenewBackend(bad_grant),
            _FUNDER,
            "holder-v",
            on_lost=lambda events=lost_events: events.append("lost"),
        )
        lease_renew.acquire()
        lease_renew._renew_once()
        assert lease_renew.held is False
        assert lease_renew.loss_reason == "renew_denied"
        assert lost_events == ["lost"]


def test_atomic_funder_lease_stale_generation_error_never_kills_active_generation() -> None:
    fake_thread = MagicMock()
    fake_thread.is_alive.return_value = False
    set_thread_spawner(lambda _target, _name: fake_thread)

    class _ReacquireBackend:
        def __init__(self) -> None:
            self.gen = 0

        def claim_lease(self, funder: str, *, holder_id: str) -> AtomicLeaseGrant:
            self.gen += 1
            return AtomicLeaseGrant(
                funder=funder, holder_id=holder_id, holder_generation=self.gen, ttl_seconds=180.0
            )

        def renew_lease(
            self, funder: str, *, holder_id: str, holder_generation: int
        ) -> AtomicLeaseGrant | None:
            return AtomicLeaseGrant(
                funder=funder,
                holder_id=holder_id,
                holder_generation=holder_generation,
                ttl_seconds=180.0,
            )

        def release_lease(self, funder: str, *, holder_id: str, holder_generation: int) -> bool:
            return True

    lost_events: list[str] = []
    lease = AtomicPolymarketFunderLease(
        _ReacquireBackend(),
        _FUNDER,
        "holder-reacquire",
        on_lost=lambda: lost_events.append("lost"),
    )
    grant1 = lease.acquire()
    assert grant1.holder_generation == 1
    lease.release()
    grant2 = lease.acquire()
    assert grant2.holder_generation == 2
    assert lease.held is True

    # Stale gen-1 errors, _mark_lost, and _renew_once calls must never kill gen-2.
    from rivus.adapters.polymarket.trading.funder_lease import _RenewErrorClassification

    lease._handle_renew_error(
        _RenewErrorClassification(error_type="PermissionError", transient=False),
        generation=1,
    )
    lease._mark_lost("renew_denied", generation=1)
    lease._renew_once(expected_generation=1)

    assert lease.held is True
    assert lease.holder_generation == 2
    assert lease.loss_reason is None
    assert lost_events == []
    lease.assert_held()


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
