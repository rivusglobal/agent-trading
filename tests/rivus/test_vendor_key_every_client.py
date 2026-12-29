"""Every client registers its key with the masker, and the less travelled error paths mask it."""

from __future__ import annotations

import logging
from collections.abc import Callable

import pytest
import requests

from rivus.adapters.alpaca.adapter import AlpacaEquityBarFetchSource
from rivus.adapters.databento.adapter import DatabentoEquityBarFetchSource
from rivus.adapters.databento.depth_download import DatabentoHistoricalDepthClient
from rivus.adapters.databento.tick_download import DatabentoHistoricalTradeClient
from rivus.adapters.finnhub.adapter import FinnhubAdapter
from rivus.adapters.fmp.transcript_client import FmpTranscriptClient
from rivus.adapters.fred.adapter import FredAdapter
from rivus.adapters.local.rate_limit_retry_get import (
    JsonGetRequest,
    RateLimitRetryEndpoint,
    RateLimitRetryTransport,
    exponential_rate_limit_policy,
    get_retrying_rate_limit,
)
from rivus.adapters.polygon.financials_client import HttpPolygonFinancialsClient
from rivus.adapters.polygon.reference_client import HttpPolygonReferenceClient
from rivus.adapters.tiingo.adapter import TiingoIexBarFetchSource
from rivus.adapters.tiingo.client import HttpTiingoClient
from rivus.adapters.twelve_data.bars import TwelveDataEquityBarFetchSource
from rivus.core.infra.log.redaction import mask_secret_values
from rivus.core.market_data.bars.sources.period_fetch_source import CachePeriod, PeriodGrain

_CONSTRUCTORS: dict[str, Callable[[str], object]] = {
    "alpaca_key": lambda k: AlpacaEquityBarFetchSource(k, "other-secret-value"),
    "alpaca_secret": lambda k: AlpacaEquityBarFetchSource("other-key-value", k),
    "databento_bars": lambda k: DatabentoEquityBarFetchSource(k, dataset="DBEQ.BASIC"),
    "databento_depth": DatabentoHistoricalDepthClient,
    "databento_trades": DatabentoHistoricalTradeClient,
    "fmp": lambda k: FmpTranscriptClient(api_key=k),
    "polygon_financials": HttpPolygonFinancialsClient,
    "polygon_reference": HttpPolygonReferenceClient,
    "tiingo_bars": TiingoIexBarFetchSource,
    "tiingo": HttpTiingoClient,
    "twelve_data": TwelveDataEquityBarFetchSource,
}


@pytest.mark.parametrize("name", sorted(_CONSTRUCTORS))
def test_building_a_client_masks_its_key(name: str) -> None:
    key = f"echoedKeyOf-{name}-0123456789"

    _CONSTRUCTORS[name](f"{key}\n")

    assert key not in mask_secret_values(f"the vendor said: {key} is invalid")


class _Reply:
    def __init__(self, status_code: int, body: object) -> None:
        self.status_code = status_code
        self.text = str(body)
        self.headers: dict[str, str] = {}
        self._body = body

    def json(self) -> object:
        return self._body


class _Session:
    def __init__(self, *replies: _Reply) -> None:
        self._replies = list(replies)

    def get(self, _url: str, **_kwargs: object) -> _Reply:
        return self._replies.pop(0)


KEY = "fakeVendorKey9876543210abc"
NEXT = "https://vendor.invalid/v3/page?cursor=opaque-cursor"


class _Unreachable(_Session):
    def get(self, _url: str, **_kwargs: object) -> _Reply:
        raise requests.ConnectionError("unreachable")


@pytest.mark.parametrize(
    "session", [_Session(_Reply(401, f"key {KEY} is invalid")), _Unreachable()]
)
def test_a_retried_get_error_shows_neither_the_query_nor_the_echoed_key(session: _Session) -> None:
    FmpTranscriptClient(api_key=KEY)
    endpoint = RateLimitRetryEndpoint(
        vendor="Polygon",
        rate_limit_error=RuntimeError,
        logger=logging.getLogger(__name__),
        backoff_log_event="backoff",
        body_error=None,
    )

    with pytest.raises(ConnectionError) as caught:
        get_retrying_rate_limit(
            endpoint,
            JsonGetRequest(url=NEXT, params={}, subject=NEXT),
            RateLimitRetryTransport(
                session=session,
                policy=exponential_rate_limit_policy(1, 0.0),
                sleep=lambda _seconds: None,
                pacing=None,
            ),
        )

    assert KEY not in str(caught.value)
    assert "opaque-cursor" not in str(caught.value)


@pytest.mark.parametrize(
    "reply", [_Reply(401, f"key {KEY} is invalid"), _Reply(200, {"error": f"bad {KEY}"})]
)
def test_fmp_errors_mask_an_echoed_key(reply: _Reply) -> None:
    client = FmpTranscriptClient(api_key=KEY, session=_Session(reply))

    with pytest.raises(Exception) as caught:
        client.fetch_period("AAPL", CachePeriod(PeriodGrain.QUARTER, 2025, 1))

    assert KEY not in str(caught.value)
    assert "AAPL" in str(caught.value)


def test_a_malformed_polygon_next_url_is_reported_without_query_or_key() -> None:
    session = _Session(
        _Reply(200, {"results": [], "next_url": NEXT}),
        _Reply(200, {"results": [], "next_url": {"echo": KEY}}),
    )
    client = HttpPolygonFinancialsClient(KEY, session=session)

    with pytest.raises(Exception) as caught:
        client._fetch_all_pages("https://vendor.invalid/v3", {})

    assert "next_url" in str(caught.value)
    assert KEY not in str(caught.value)
    assert "opaque-cursor" not in str(caught.value)


@pytest.mark.parametrize("name", ["urllib3.connectionpool", "urllib3.poolmanager"])
def test_every_urllib3_url_logger_masks(name: str, caplog: pytest.LogCaptureFixture) -> None:
    FmpTranscriptClient(api_key=KEY)

    logging.getLogger(name).warning("retrying %s", f"https://vendor.invalid/?apikey={KEY}")

    assert "retrying" in caplog.text
    assert KEY not in caplog.text


def _sdk_fails(key: str, error: type[Exception]) -> Callable[..., None]:
    def _call(*_args: object, **_kwargs: object) -> None:
        raise error(f"url: /x?token={key} refused for {key}")

    return _call


@pytest.mark.parametrize("error", [requests.ConnectionError, requests.HTTPError])
def test_a_finnhub_failure_is_logged_without_the_key(
    error: type[Exception], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    key = f"finnhubKey1357924680-{error.__name__}"
    monkeypatch.setattr("rivus.adapters.finnhub.adapter.requests.get", _sdk_fails(key, error))
    monkeypatch.setenv("FINNHUB_API_KEY", key)

    assert FinnhubAdapter().get_news("AAPL") == []

    assert "finnhub failed" in caplog.text
    assert key not in caplog.text


@pytest.mark.parametrize("error", [requests.ConnectionError, requests.HTTPError])
def test_a_fred_failure_is_logged_without_the_key(
    error: type[Exception], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    key = f"fredKey2468013579-{error.__name__}"
    monkeypatch.setattr("rivus.adapters.fred.adapter.requests.get", _sdk_fails(key, error))
    monkeypatch.setenv("FRED_API_KEY", key)
    caplog.set_level(logging.DEBUG)

    assert FredAdapter().get_macro() == {}

    assert "FRED" in caplog.text
    assert key not in caplog.text
