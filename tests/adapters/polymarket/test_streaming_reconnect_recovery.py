"""Reconnect callback error classification, bounded retry, and cancellation semantics."""

from __future__ import annotations

import asyncio
import logging
import socket
import ssl
import threading
import time
from datetime import datetime, timezone
from decimal import Decimal

import pytest
import requests
import websocket

from rivus.adapters.polymarket.market_data.errors import PolymarketDataApiRejectedError
from rivus.adapters.polymarket.market_data.streaming import (
    PolymarketContinuityGapError,
    PolymarketStreamingClient,
)
from rivus.core.market_data.fetch.errors import (
    TransientVenueError,
    VenueHTTPError,
    VenueRateLimitError,
)
from rivus.core.market_data.fields.ingestion.errors import HttpStatusError
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.types import PredictionContractSubtype
from rivus.core.prediction_markets.data.errors import DataApiRetriesExhaustedError


def _spec() -> PredictionContractSpec:
    start = datetime(2026, 12, 14, 6, 0, tzinfo=timezone.utc)
    expiry = datetime(2026, 12, 14, 6, 15, tzinfo=timezone.utc)
    return PredictionContractSpec(
        instrument_id="polymarket:example-0615",
        venue="polymarket",
        condition_id="cond-yes-1",
        yes_token_id="yes-1",
        no_token_id="no-1",
        underlying="BTC",
        strike_usd=None,
        expiry=expiry,
        contract_subtype=PredictionContractSubtype.DIRECTION,
        duration_minutes=15,
        market_start=start,
        question="Will BTC close higher?",
        slug="polymarket:example-0615",
        tick_size=Decimal("0.01"),
    )


def _client(*, reconnect_delay: float = 0.0) -> PolymarketStreamingClient:
    client = PolymarketStreamingClient([_spec()], reconnect_delay=reconnect_delay)
    client._connected = True
    client._ever_active = True
    client._connection_sequence = 1
    client._recovery_gate.clear()
    return client


def _requests_http_error(status_code: int | None) -> requests.exceptions.HTTPError:
    if status_code is None:
        return requests.exceptions.HTTPError("http error without response")
    resp = requests.Response()
    resp.status_code = status_code
    return requests.exceptions.HTTPError(f"HTTP {status_code}", response=resp)


def _make_fake_module_exc(module_name: str, class_name: str, message: str) -> Exception:
    exc_cls = type(class_name, (Exception,), {"__module__": module_name})
    return exc_cls(message)


class _BoolStatusError(ConnectionError):
    status_code = True


class _ConflictingStatusError(ConnectionError):
    status_code = 503
    http_status = 401


def _with_cause(exc: Exception, cause: BaseException) -> Exception:
    exc.__cause__ = cause
    return exc


def _with_context(exc: Exception, context: BaseException, *, suppressed: bool = False) -> Exception:
    exc.__context__ = context
    exc.__suppress_context__ = suppressed
    return exc


def _cyclic_chain(leaf: Exception | None = None) -> Exception:
    first = ConnectionError("hop 1")
    second = ConnectionError("hop 2")
    third = ConnectionError("hop 3") if leaf is None else leaf
    first.__cause__ = second
    second.__cause__ = third
    third.__cause__ = first
    return first


@pytest.mark.parametrize(
    "exc",
    [
        ConnectionError("connection reset"),
        TimeoutError("read timed out"),
        socket.gaierror("temporary failure in name resolution"),
        ssl.SSLError("EOF occurred in violation of protocol"),
        websocket.WebSocketConnectionClosedException("socket closed"),
        websocket.WebSocketTimeoutException("ping timed out"),
        requests.exceptions.ConnectionError("connection refused"),
        requests.exceptions.ReadTimeout("read timeout"),
        requests.exceptions.ChunkedEncodingError("incomplete read"),
        _requests_http_error(408),
        _requests_http_error(429),
        _requests_http_error(500),
        _requests_http_error(502),
        _requests_http_error(503),
        _requests_http_error(504),
        TransientVenueError("upstream unavailable", http_status=503),
        VenueRateLimitError("rate limited", http_status=429),
        HttpStatusError("service unavailable", http_status=503),
        HttpStatusError("too many requests", http_status=429),
        DataApiRetriesExhaustedError("all attempts failed transiently"),
        _make_fake_module_exc("httpx", "ReadTimeout", "timed out"),
        _make_fake_module_exc("httpcore", "ConnectError", "connect failed"),
        _make_fake_module_exc("urllib3.exceptions", "ReadTimeoutError", "read timeout"),
    ],
)
def test_transient_reconnect_callback_error_is_non_fatal(
    exc: Exception,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _client(reconnect_delay=5.0)
    client.configure_gap_recovery(
        on_gap=lambda: None,
        on_transport_restored=lambda _ts: (_ for _ in ()).throw(exc),
    )

    with caplog.at_level(logging.WARNING):
        ok = client._run_reconnect_callback(attempt=2, max_attempts=5, retry_delay_s=10.0)

    assert ok is False
    assert client._fatal_error is None
    assert client._connected is True
    assert not client._recovery_gate.is_set()
    warnings = [
        rec
        for rec in caplog.records
        if rec.message == "polymarket_reconnect_callback_transient_failure"
    ]
    assert len(warnings) == 1
    assert warnings[0].__dict__["attempt"] == 2
    assert warnings[0].__dict__["max_attempts"] == 5
    assert warnings[0].__dict__["retry_delay_s"] == 10.0
    assert warnings[0].__dict__["error_type"] == type(exc).__name__


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("invalid configuration"),
        TypeError("unexpected argument"),
        KeyError("missing_field"),
        AttributeError("missing_attr"),
        RuntimeError("unexpected state"),
        PermissionError("permission denied"),
        FileNotFoundError("missing file"),
        ssl.SSLCertVerificationError("certificate verify failed"),
        requests.exceptions.SSLError("tls handshake failed"),
        _with_cause(
            requests.exceptions.SSLError("cert verify failed"),
            ssl.SSLCertVerificationError("self-signed certificate"),
        ),
        _with_cause(
            ConnectionError("wrapped auth error"),
            VenueHTTPError("unauthorized", http_status=401),
        ),
        _with_cause(ConnectionError("wrapped value error"), ValueError("bad payload")),
        _with_context(
            ConnectionError("context cert error"),
            ssl.SSLCertVerificationError("bad cert"),
        ),
        _cyclic_chain(ValueError("fatal in cycle")),
        PolymarketDataApiRejectedError("/prices", 400),
        PolymarketDataApiRejectedError("/prices", 401),
        PolymarketDataApiRejectedError("/prices", 403),
        PolymarketDataApiRejectedError("/prices", 404),
        VenueHTTPError("unauthorized", http_status=401),
        VenueHTTPError("forbidden", http_status=403),
        VenueHTTPError("not found", http_status=404),
        HttpStatusError("unauthorized", http_status=401),
        HttpStatusError("forbidden", http_status=403),
        HttpStatusError("not found", http_status=404),
        _requests_http_error(401),
        _requests_http_error(403),
        _requests_http_error(404),
        _requests_http_error(None),
        requests.exceptions.InvalidURL("bad url"),
        _BoolStatusError("bool status must fail closed"),
        _ConflictingStatusError("conflicting transient and auth status"),
        TransientVenueError("unexpected auth status", http_status=401),
    ],
)
def test_non_transient_reconnect_callback_error_sets_fatal(exc: Exception) -> None:
    client = _client()
    client.configure_gap_recovery(
        on_gap=lambda: None,
        on_transport_restored=lambda _ts: (_ for _ in ()).throw(exc),
    )

    ok = client._run_reconnect_callback()

    assert ok is False
    assert isinstance(client._fatal_error, PolymarketContinuityGapError)
    assert client._connected is False
    assert client._recovery_gate.is_set()


def test_reconnect_callback_cancelled_error_propagates_without_fatal() -> None:
    client = _client()
    client.configure_gap_recovery(
        on_gap=lambda: None,
        on_transport_restored=lambda _ts: (_ for _ in ()).throw(asyncio.CancelledError()),
    )

    with pytest.raises(asyncio.CancelledError):
        client._run_reconnect_callback()

    assert client._fatal_error is None
    assert client._connected is True
    assert not client._recovery_gate.is_set()


def test_reconnect_callback_warning_redacts_secrets(caplog: pytest.LogCaptureFixture) -> None:
    client = _client(reconnect_delay=5.0)
    secret_bearer = "sk_test_SuperSecretValue987654"
    secret_key = "myTopSecretApiKey123456"
    secret_token = "tok_live_SecretTokenValue000"
    client.configure_gap_recovery(
        on_gap=lambda: None,
        on_transport_restored=lambda _ts: (_ for _ in ()).throw(
            ConnectionError(
                f"upstream failed Authorization: Bearer {secret_bearer} "
                f"api_key={secret_key} token={secret_token}"
            )
        ),
    )

    with caplog.at_level(logging.WARNING):
        ok = client._run_reconnect_callback(attempt=1, max_attempts=3, retry_delay_s=5.0)

    assert ok is False
    assert client._fatal_error is None
    warnings = [
        rec
        for rec in caplog.records
        if rec.message == "polymarket_reconnect_callback_transient_failure"
    ]
    assert len(warnings) == 1
    logged_error = str(warnings[0].__dict__["error"])
    assert secret_bearer not in logged_error
    assert secret_key not in logged_error
    assert secret_token not in logged_error


def test_recover_after_reconnect_retries_with_backoff_then_succeeds(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _client(reconnect_delay=0.02)
    client._reconnect_delay_cap = 0.03
    client._max_reconnects = 5
    attempts: list[float] = []
    gate_states_before_call: list[bool] = []

    def _on_restored(cutoff: datetime) -> None:
        attempts.append(time.monotonic())
        gate_states_before_call.append(client._recovery_gate.is_set())
        if len(attempts) < 3:
            raise ConnectionError(f"history temporarily unreachable #{len(attempts)}")
        client.complete_gap_recovery(cutoff)

    client.configure_gap_recovery(on_gap=lambda: None, on_transport_restored=_on_restored)

    with caplog.at_level(logging.WARNING):
        client._recover_after_reconnect(connection_epoch=1)

    assert len(attempts) == 3
    assert gate_states_before_call == [False, False, False]
    assert client._recovery_gate.is_set()
    assert client._fatal_error is None
    assert attempts[1] - attempts[0] >= 0.015
    assert attempts[2] - attempts[1] >= 0.025
    warnings = [
        rec
        for rec in caplog.records
        if rec.message == "polymarket_reconnect_callback_transient_failure"
    ]
    assert [(rec.__dict__["attempt"], rec.__dict__["retry_delay_s"]) for rec in warnings] == [
        (1, 0.02),
        (2, 0.03),
    ]


def test_recover_after_reconnect_exhaustion_sets_fatal_and_unblocks_gate() -> None:
    client = _client(reconnect_delay=0.0)
    client._max_reconnects = 3
    calls = 0

    def _always_transient(_cutoff: datetime) -> None:
        nonlocal calls
        calls += 1
        raise TimeoutError("venue history timeout")

    client.configure_gap_recovery(on_gap=lambda: None, on_transport_restored=_always_transient)

    client._recover_after_reconnect(connection_epoch=1)

    assert calls == 3
    assert isinstance(client._fatal_error, PolymarketContinuityGapError)
    assert "exhausted" in str(client._fatal_error).lower()
    assert client._recovery_gate.is_set()


def test_recover_after_reconnect_does_not_retry_fatal_error() -> None:
    client = _client(reconnect_delay=0.0)
    client._max_reconnects = 4
    calls = 0

    def _fatal(_cutoff: datetime) -> None:
        nonlocal calls
        calls += 1
        raise VenueHTTPError("forbidden", http_status=403)

    client.configure_gap_recovery(on_gap=lambda: None, on_transport_restored=_fatal)

    client._recover_after_reconnect(connection_epoch=1)

    assert calls == 1
    assert isinstance(client._fatal_error, PolymarketContinuityGapError)


def test_recover_after_reconnect_stops_on_disconnect_during_backoff() -> None:
    client = _client(reconnect_delay=5.0)
    client._max_reconnects = 5
    first_failed = threading.Event()
    calls = 0

    def _fail_once(_cutoff: datetime) -> None:
        nonlocal calls
        calls += 1
        first_failed.set()
        raise ConnectionError("temporary outage")

    client.configure_gap_recovery(on_gap=lambda: None, on_transport_restored=_fail_once)
    worker = threading.Thread(target=client._recover_after_reconnect, args=(1,))
    worker.start()
    assert first_failed.wait(timeout=1.0)
    client.disconnect()
    worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert calls == 1
    assert client._fatal_error is None


def test_recover_after_reconnect_stops_when_connection_epoch_advances() -> None:
    client = _client(reconnect_delay=5.0)
    client._max_reconnects = 5
    first_failed = threading.Event()
    calls = 0

    def _fail_once(_cutoff: datetime) -> None:
        nonlocal calls
        calls += 1
        first_failed.set()
        raise ConnectionError("temporary outage")

    client.configure_gap_recovery(on_gap=lambda: None, on_transport_restored=_fail_once)
    worker = threading.Thread(target=client._recover_after_reconnect, args=(1,))
    worker.start()
    assert first_failed.wait(timeout=1.0)
    with client._inbound_condition:
        client._connection_sequence = 2
        client._inbound_condition.notify_all()
    worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert calls == 1
    assert client._fatal_error is None


def test_recover_after_reconnect_propagates_cancelled_error() -> None:
    client = _client(reconnect_delay=0.0)
    client._max_reconnects = 3
    calls = 0

    def _cancel(_cutoff: datetime) -> None:
        nonlocal calls
        calls += 1
        raise asyncio.CancelledError()

    client.configure_gap_recovery(on_gap=lambda: None, on_transport_restored=_cancel)

    with pytest.raises(asyncio.CancelledError):
        client._recover_after_reconnect(connection_epoch=1)

    assert calls == 1
    assert client._fatal_error is None
    assert not client._recovery_gate.is_set()


def test_transient_cyclic_exception_chain_terminates_without_recursion_error() -> None:
    client = _client(reconnect_delay=5.0)
    cyclic = _cyclic_chain()
    client.configure_gap_recovery(
        on_gap=lambda: None,
        on_transport_restored=lambda _ts: (_ for _ in ()).throw(cyclic),
    )

    ok = client._run_reconnect_callback(attempt=1, max_attempts=3, retry_delay_s=5.0)

    assert ok is False
    assert client._fatal_error is None
    assert client._connected is True


def test_suppressed_fatal_context_does_not_block_transient_classification() -> None:
    client = _client(reconnect_delay=5.0)
    exc = _with_context(ConnectionError("network blip"), ValueError("ignored"), suppressed=True)
    client.configure_gap_recovery(
        on_gap=lambda: None,
        on_transport_restored=lambda _ts: (_ for _ in ()).throw(exc),
    )

    ok = client._run_reconnect_callback(attempt=1, max_attempts=3, retry_delay_s=5.0)

    assert ok is False
    assert client._fatal_error is None
    assert client._connected is True


def test_stale_epoch_non_transient_callback_error_does_not_kill_new_epoch() -> None:
    client = _client(reconnect_delay=0.0)
    client._max_reconnects = 3
    calls = 0

    def _fail_after_epoch_advances(_cutoff: datetime) -> None:
        nonlocal calls
        calls += 1
        with client._inbound_condition:
            client._connection_sequence = 2
            client._inbound_condition.notify_all()
        raise ValueError("stale epoch error")

    client.configure_gap_recovery(
        on_gap=lambda: None,
        on_transport_restored=_fail_after_epoch_advances,
    )

    client._recover_after_reconnect(connection_epoch=1)

    assert calls == 1
    assert client._fatal_error is None
    assert client._connected is True


def test_requests_ssl_error_fails_fatally_without_retry() -> None:
    client = _client(reconnect_delay=0.0)
    client._max_reconnects = 4
    calls = 0

    def _ssl_fail(_cutoff: datetime) -> None:
        nonlocal calls
        calls += 1
        raise requests.exceptions.SSLError("certificate verify failed")

    client.configure_gap_recovery(on_gap=lambda: None, on_transport_restored=_ssl_fail)

    client._recover_after_reconnect(connection_epoch=1)

    assert calls == 1
    assert isinstance(client._fatal_error, PolymarketContinuityGapError)
