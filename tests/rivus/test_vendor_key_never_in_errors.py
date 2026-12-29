"""A vendor key never reaches the exception a failed request raises, nor a urllib3 log line.

The fake session fails the way ``requests`` does: the full URL in the fault and in the error
chained under it.
"""

from __future__ import annotations

import logging
import traceback
from collections.abc import Callable
from datetime import datetime, timezone

import pytest
import requests
from urllib3 import connection

from rivus.adapters.fmp.transcript_client import FmpTranscriptClient
from rivus.adapters.intrinio.sentiment_client import IntrinioSentimentClient
from rivus.adapters.local.http import VendorHttpResponse, get_bar_response, require_http_success
from rivus.adapters.local.rate_limit_retry_get import (
    JsonGetRequest,
    RateLimitRetryEndpoint,
    RateLimitRetryTransport,
    exponential_rate_limit_policy,
    get_retrying_rate_limit,
)
from rivus.adapters.massive.bars import MASSIVE_EQUITY_PROVIDER_NAME, MassiveEquityBarFetchSource
from rivus.adapters.openfigi.client import OpenFigiCusipClient
from rivus.adapters.twelve_data.bars import (
    TWELVE_DATA_EQUITY_PROVIDER_NAME,
    TwelveDataEquityBarFetchSource,
)
from rivus.core.market_data.bars.sources.period_fetch_source import CachePeriod, PeriodGrain

KEY = "fakeVendorKey0123456789"
URL = "https://vendor.invalid/v3/reference"


class _UnreachableSession:
    def get(self, url: str, *, params: dict[str, str], **_kwargs: object) -> None:
        sent = requests.Request("GET", url, params=params).prepare()
        text = f"Max retries exceeded with url: {sent.path_url} (Caused by NewConnectionError)"
        try:
            raise OSError(text)
        except OSError as cause:
            raise requests.ConnectionError(text, request=sent) from cause


def _polygon() -> None:
    get_retrying_rate_limit(
        RateLimitRetryEndpoint(
            vendor="Polygon",
            rate_limit_error=RuntimeError,
            logger=logging.getLogger(__name__),
            backoff_log_event="backoff",
            body_error=None,
        ),
        JsonGetRequest(url=URL, params={"apiKey": KEY}, subject=URL),
        RateLimitRetryTransport(
            session=_UnreachableSession(),
            policy=exponential_rate_limit_policy(1, 0.0),
            sleep=lambda _seconds: None,
            pacing=None,
        ),
    )


def _bars() -> None:
    get_bar_response(_UnreachableSession(), "twelve_data", URL, params={"apikey": KEY})


def _fmp() -> None:
    client = FmpTranscriptClient(api_key=KEY, session=_UnreachableSession())
    client.fetch_period("AAPL", CachePeriod(PeriodGrain.QUARTER, 2025, 1))


@pytest.mark.parametrize("call", [_polygon, _bars, _fmp])
def test_transport_fault_carries_no_key(call: Callable[[], None]) -> None:
    with pytest.raises((ConnectionError, requests.ConnectionError)) as caught:
        call()
    assert KEY not in "".join(traceback.format_exception(caught.value))
    assert "Max retries exceeded" in str(caught.value)


def test_transport_fault_keeps_the_request_path() -> None:
    with pytest.raises(requests.ConnectionError) as caught:
        _bars()
    assert caught.value.request is not None
    assert caught.value.request.url == URL


class _ReplySession:
    def __init__(self, status_code: int, text: str) -> None:
        self._reply = VendorHttpResponse(status_code=status_code, text=text)
        self.sent_headers: dict[str, str] = {}

    def get(
        self, _url: str, *, headers: dict[str, str] | None = None, **_kwargs: object
    ) -> VendorHttpResponse:
        self.sent_headers = dict(headers or {})
        return self._reply

    post = get


START = datetime(2025, 1, 6, tzinfo=timezone.utc)
END = datetime(2025, 1, 7, tzinfo=timezone.utc)
JANUARY = CachePeriod(PeriodGrain.MONTH, 2025, 1)
PROSE_ECHO = f"API key {KEY} is invalid"


def _intrinio_http_error() -> None:
    session = _ReplySession(401, PROSE_ECHO)
    IntrinioSentimentClient(api_key=KEY, session=session).fetch_period("AAPL", JANUARY)


def _twelve_data_status_error() -> None:
    session = _ReplySession(200, f'{{"status": "error", "message": "{PROSE_ECHO}"}}')
    TwelveDataEquityBarFetchSource(KEY, session=session).fetch_window(
        f"{TWELVE_DATA_EQUITY_PROVIDER_NAME}:AAPL", START, END, "1d"
    )


@pytest.mark.parametrize("call", [_intrinio_http_error, _twelve_data_status_error])
def test_vendor_echoing_the_key_in_prose_is_masked(call: Callable[[], None]) -> None:
    with pytest.raises(ConnectionError) as caught:
        call()
    assert KEY not in str(caught.value)
    assert "is invalid" in str(caught.value)


def _intrinio(key: str, session: _ReplySession) -> None:
    IntrinioSentimentClient(api_key=key, session=session).fetch_period("AAPL", JANUARY)


def _openfigi(key: str, session: _ReplySession) -> None:
    OpenFigiCusipClient(api_key=key, session=session).map_cusips(["999993900"])


def _massive(key: str, session: _ReplySession) -> None:
    MassiveEquityBarFetchSource(key, session=session).fetch_window(
        f"{MASSIVE_EQUITY_PROVIDER_NAME}:AAPL", START, END, "1d"
    )


@pytest.mark.parametrize("call", [_intrinio, _openfigi, _massive])
def test_key_with_a_trailing_newline_is_sent_stripped(
    call: Callable[[str, _ReplySession], None],
) -> None:
    session = _ReplySession(400, "bad request")
    with pytest.raises(ConnectionError):
        call(f"{KEY}\n", session)
    # ``http.client`` refuses a header holding a newline and prints it, key included.
    sent = "|".join(session.sent_headers.values())
    assert KEY in sent
    assert "\n" not in sent


def test_urllib3_log_line_of_a_client_url_is_masked(caplog: pytest.LogCaptureFixture) -> None:
    TwelveDataEquityBarFetchSource(KEY)
    connection.log.warning("Failed to parse headers (url=%s)", f"{URL}?apikey={KEY}")
    assert "Failed to parse headers" in caplog.text
    assert KEY not in caplog.text


def test_error_body_echoing_the_request_carries_no_key() -> None:
    reply = VendorHttpResponse(status_code=401, text=f"bad request ?symbol=A&apikey={KEY}")
    with pytest.raises(ConnectionError) as caught:
        require_http_success("twelve_data", reply)
    assert KEY not in str(caught.value)
    assert "HTTP 401" in str(caught.value)


@pytest.mark.parametrize("client", [FmpTranscriptClient, IntrinioSentimentClient])
def test_client_repr_hides_the_key(
    client: type[FmpTranscriptClient] | type[IntrinioSentimentClient],
) -> None:
    assert KEY not in repr(client(api_key=KEY))
