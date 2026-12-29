"""Unit tests for bounded transient retry in ``rate_limit_retry_get`` and OKX public clients."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import cast

import pytest
import requests

from rivus.adapters.local.rate_limit_retry_get import (
    JsonGetRequest,
    RateLimitRetryEndpoint,
    RateLimitRetryTransport,
    exponential_rate_limit_policy,
    get_retrying_rate_limit,
)
from rivus.adapters.okx.constant import (
    OKX_CODE_INDEX_NOT_FOUND,
    OKX_CODE_INVALID_INSTRUMENT,
    OKX_CODE_RATE_LIMIT,
    OKX_TRANSIENT_BODY_ERROR_CODES,
)
from rivus.adapters.okx.derivatives_client import (
    HttpOkxDerivativesClient,
    OkxInstrumentNotFoundError,
    OkxRateLimitError,
)
from rivus.adapters.okx.index_price_client import (
    HttpOkxIndexPriceClient,
    OkxIndexClientConfig,
)
from rivus.core.market_data.fields.ingestion.errors import HttpStatusError

UTC = timezone.utc


class _VendorRateLimitError(RuntimeError):
    def __init__(self, attempts: int) -> None:
        self.attempts = attempts
        super().__init__(f"rate limited after {attempts} attempts")


def _response(
    payload: object,
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp._content = json.dumps(payload).encode("utf-8")
    if headers:
        resp.headers.update(headers)
    return resp


class _ScriptedSession:
    def __init__(self, outcomes: Sequence[requests.Response | Exception]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[tuple[str, dict[str, str], float]] = []

    def get(self, url: str, *, params: Mapping[str, str], timeout: float) -> requests.Response:
        self.calls.append((url, dict(params), timeout))
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _endpoint() -> RateLimitRetryEndpoint:
    return RateLimitRetryEndpoint(
        vendor="TestVendor",
        rate_limit_error=_VendorRateLimitError,
        logger=logging.getLogger(__name__),
        backoff_log_event="test_vendor_backing_off",
        body_error=None,
    )


@pytest.mark.parametrize(
    "transient_exc",
    [
        requests.ConnectionError("connection reset by peer"),
        requests.Timeout("read timed out"),
        requests.exceptions.ChunkedEncodingError("connection broken: incomplete read"),
    ],
)
def test_rate_limit_retry_get_recovers_from_transient_request_exceptions(
    transient_exc: requests.RequestException,
) -> None:
    sleeps: list[float] = []
    session = _ScriptedSession([transient_exc, transient_exc, _response({"ok": True})])

    resp = get_retrying_rate_limit(
        _endpoint(),
        JsonGetRequest(url="https://vendor.test/data", params={"k": "v"}, subject="data"),
        RateLimitRetryTransport(
            session=cast(requests.Session, session),
            policy=exponential_rate_limit_policy(max_attempts=4, backoff_base_seconds=0.5),
            sleep=sleeps.append,
            pacing=None,
        ),
    )

    assert resp.json() == {"ok": True}
    assert len(session.calls) == 3
    assert sleeps == [0.5, 1.0]


@pytest.mark.parametrize("status_code", [500, 502, 503, 504])
def test_rate_limit_retry_get_recovers_from_http_5xx(status_code: int) -> None:
    sleeps: list[float] = []
    session = _ScriptedSession(
        [
            _response({"error": "upstream"}, status_code=status_code),
            _response({"error": "upstream"}, status_code=status_code),
            _response({"ok": status_code}),
        ]
    )

    resp = get_retrying_rate_limit(
        _endpoint(),
        JsonGetRequest(url="https://vendor.test/data", params={}, subject="data"),
        RateLimitRetryTransport(
            session=cast(requests.Session, session),
            policy=exponential_rate_limit_policy(max_attempts=4, backoff_base_seconds=0.25),
            sleep=sleeps.append,
            pacing=None,
        ),
    )

    assert resp.json() == {"ok": status_code}
    assert len(session.calls) == 3
    assert sleeps == [0.25, 0.5]


def test_exponential_policy_caps_transient_backoff_for_large_rate_limit_base() -> None:
    policy = exponential_rate_limit_policy(max_attempts=5, backoff_base_seconds=15.0)
    assert policy.rate_limit_backoff_seconds == (15.0, 30.0, 60.0, 120.0)
    assert policy.transient_backoff_seconds == (1.0, 2.0, 4.0, 8.0)


def test_rate_limit_retry_get_exhausts_bounded_attempts_preserving_error_contracts() -> None:
    sleeps_conn: list[float] = []
    conn_session = _ScriptedSession([requests.Timeout("timed out")] * 3)
    with pytest.raises(ConnectionError, match="timed out"):
        get_retrying_rate_limit(
            _endpoint(),
            JsonGetRequest(url="https://vendor.test/data", params={}, subject="data"),
            RateLimitRetryTransport(
                session=cast(requests.Session, conn_session),
                policy=exponential_rate_limit_policy(max_attempts=3, backoff_base_seconds=0.5),
                sleep=sleeps_conn.append,
                pacing=None,
            ),
        )
    assert len(conn_session.calls) == 3
    assert sleeps_conn == [0.5, 1.0]

    sleeps_503: list[float] = []
    http_503_session = _ScriptedSession([_response({"error": "down"}, status_code=503)] * 3)
    with pytest.raises(HttpStatusError, match="HTTP 503") as exc_503:
        get_retrying_rate_limit(
            _endpoint(),
            JsonGetRequest(url="https://vendor.test/data", params={}, subject="data"),
            RateLimitRetryTransport(
                session=cast(requests.Session, http_503_session),
                policy=exponential_rate_limit_policy(max_attempts=3, backoff_base_seconds=0.5),
                sleep=sleeps_503.append,
                pacing=None,
            ),
        )
    assert exc_503.value.http_status == 503
    assert len(http_503_session.calls) == 3
    assert sleeps_503 == [0.5, 1.0]

    sleeps_mixed: list[float] = []
    mixed_session = _ScriptedSession(
        [
            _response({"error": "gw"}, status_code=502),
            requests.ConnectionError("reset"),
            _response({"error": "slow down"}, status_code=429),
        ]
    )
    with pytest.raises(_VendorRateLimitError) as exc_429:
        get_retrying_rate_limit(
            _endpoint(),
            JsonGetRequest(url="https://vendor.test/data", params={}, subject="data"),
            RateLimitRetryTransport(
                session=cast(requests.Session, mixed_session),
                policy=exponential_rate_limit_policy(max_attempts=3, backoff_base_seconds=0.5),
                sleep=sleeps_mixed.append,
                pacing=None,
            ),
        )
    assert exc_429.value.attempts == 3
    assert len(mixed_session.calls) == 3
    assert sleeps_mixed == [0.5, 1.0]


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
def test_rate_limit_retry_get_fails_closed_without_retry_on_non_429_4xx(status_code: int) -> None:
    sleeps: list[float] = []
    session = _ScriptedSession([_response({"error": "rejected"}, status_code=status_code)])

    with pytest.raises(HttpStatusError) as exc_info:
        get_retrying_rate_limit(
            _endpoint(),
            JsonGetRequest(url="https://vendor.test/data", params={}, subject="data"),
            RateLimitRetryTransport(
                session=cast(requests.Session, session),
                policy=exponential_rate_limit_policy(max_attempts=4, backoff_base_seconds=0.5),
                sleep=sleeps.append,
                pacing=None,
            ),
        )
    assert exc_info.value.http_status == status_code
    assert len(session.calls) == 1
    assert sleeps == []


def test_rate_limit_retry_get_fails_closed_on_non_transient_request_exception() -> None:
    sleeps: list[float] = []
    session = _ScriptedSession([requests.exceptions.InvalidURL("bad url")])

    with pytest.raises(ConnectionError, match="bad url"):
        get_retrying_rate_limit(
            _endpoint(),
            JsonGetRequest(url="https://vendor.test/data", params={}, subject="data"),
            RateLimitRetryTransport(
                session=cast(requests.Session, session),
                policy=exponential_rate_limit_policy(max_attempts=4, backoff_base_seconds=0.5),
                sleep=sleeps.append,
                pacing=None,
            ),
        )
    assert len(session.calls) == 1
    assert sleeps == []


@pytest.mark.parametrize("code", sorted(OKX_TRANSIENT_BODY_ERROR_CODES))
def test_okx_index_price_recovers_from_transient_body_codes(code: str) -> None:
    bar_open = datetime(2026, 3, 15, 10, 0, tzinfo=UTC)
    now = datetime(2026, 12, 14, 18, 0, tzinfo=UTC)
    bar_ms = str(int(bar_open.timestamp() * 1000))
    sleeps: list[float] = []
    session = _ScriptedSession(
        [
            _response({"code": code, "data": [], "msg": f"transient {code}"}),
            _response(
                {"code": "0", "data": [[bar_ms, "100", "101", "99", "100.5", "1"]], "msg": ""}
            ),
            _response({"code": "0", "data": [], "msg": ""}),
        ]
    )
    client = HttpOkxIndexPriceClient(
        session=cast(requests.Session, session),
        now=now,
        sleep=sleeps.append,
        config=OkxIndexClientConfig(
            max_attempts=3,
            backoff_base_seconds=0.25,
            max_requests_per_window=10_000,
            pacing_window_seconds=0.01,
        ),
    )

    candles = client.fetch_index_candles("NVDA-USDT", bar_open, bar_open)

    assert len(candles) == 1
    assert candles[0].close == Decimal("100.5")
    assert sleeps == [0.25]


@pytest.mark.parametrize("code", sorted(OKX_TRANSIENT_BODY_ERROR_CODES))
def test_okx_derivatives_recovers_from_transient_body_codes(code: str) -> None:
    now = datetime(2026, 12, 14, 18, 0, tzinfo=UTC)
    bar_open = datetime(2026, 12, 14, 16, 0, tzinfo=UTC)
    bar_ms = str(int(bar_open.timestamp() * 1000))
    sleeps: list[float] = []
    session = _ScriptedSession(
        [
            _response({"code": code, "data": [], "msg": f"transient {code}"}),
            _response({"code": "0", "data": [[bar_ms, "10", "10", "54321.25"]], "msg": ""}),
            _response({"code": "0", "data": [], "msg": ""}),
        ]
    )
    client = HttpOkxDerivativesClient(
        session=cast(requests.Session, session),
        now=now,
        max_attempts=3,
        backoff_base_seconds=0.25,
        sleep=sleeps.append,
    )

    records = client.fetch_open_interest_history("BTC-USDT-SWAP", bar_open, now)

    assert len(records) == 1
    assert records[0].open_interest_usd == Decimal("54321.25")
    assert sleeps == [0.25]


def test_okx_clients_exhaust_transient_body_codes_and_fail_closed_on_terminal_codes() -> None:
    now = datetime(2026, 12, 14, 18, 0, tzinfo=UTC)
    bar_open = datetime(2026, 3, 15, 10, 0, tzinfo=UTC)

    # Exhausting transient 50004 stops at max_attempts and raises ConnectionError.
    sleeps_exhaust: list[float] = []
    exhaust_session = _ScriptedSession(
        [_response({"code": "50004", "data": [], "msg": "Endpoint request timeout"})] * 3
    )
    deriv_client = HttpOkxDerivativesClient(
        session=cast(requests.Session, exhaust_session),
        now=now,
        max_attempts=3,
        backoff_base_seconds=0.25,
        sleep=sleeps_exhaust.append,
    )
    with pytest.raises(ConnectionError, match="50004"):
        deriv_client.fetch_open_interest_history("BTC-USDT-SWAP", now - timedelta(hours=2), now)
    assert len(exhaust_session.calls) == 3
    assert sleeps_exhaust == [0.25, 0.5]

    # In-band 50011 rate limit exhausts as OkxRateLimitError on derivatives too.
    sleeps_rl: list[float] = []
    rl_session = _ScriptedSession(
        [_response({"code": OKX_CODE_RATE_LIMIT, "data": [], "msg": "Too Many Requests"})] * 2
    )
    rl_client = HttpOkxDerivativesClient(
        session=cast(requests.Session, rl_session),
        now=now,
        max_attempts=2,
        backoff_base_seconds=0.5,
        sleep=sleeps_rl.append,
    )
    with pytest.raises(OkxRateLimitError) as exc_rl:
        rl_client.fetch_open_interest_history("BTC-USDT-SWAP", now - timedelta(hours=2), now)
    assert exc_rl.value.attempts == 2
    assert sleeps_rl == [0.5]

    # Terminal 51001 / 51014 and non-transient body errors never retry on either OKX client.
    for terminal_code in (OKX_CODE_INVALID_INSTRUMENT, OKX_CODE_INDEX_NOT_FOUND):
        sleeps_term: list[float] = []
        term_session = _ScriptedSession(
            [_response({"code": terminal_code, "data": [], "msg": "not found"})]
        )
        index_client = HttpOkxIndexPriceClient(
            session=cast(requests.Session, term_session),
            now=now,
            sleep=sleeps_term.append,
            config=OkxIndexClientConfig(
                max_attempts=4,
                backoff_base_seconds=0.5,
                max_requests_per_window=10_000,
                pacing_window_seconds=0.01,
            ),
        )
        with pytest.raises(OkxInstrumentNotFoundError) as exc_term:
            index_client.fetch_index_candles("GONE-USDT", bar_open, bar_open)
        assert exc_term.value.code == terminal_code
        assert len(term_session.calls) == 1
        assert sleeps_term == []

    sleeps_perm: list[float] = []
    perm_session = _ScriptedSession(
        [_response({"code": "51000", "data": [], "msg": "Parameter error"})]
    )
    perm_client = HttpOkxDerivativesClient(
        session=cast(requests.Session, perm_session),
        now=now,
        max_attempts=4,
        backoff_base_seconds=0.5,
        sleep=sleeps_perm.append,
    )
    with pytest.raises(ConnectionError, match="51000"):
        perm_client.fetch_open_interest_history("BTC-USDT-SWAP", now - timedelta(hours=2), now)
    assert len(perm_session.calls) == 1
    assert sleeps_perm == []
