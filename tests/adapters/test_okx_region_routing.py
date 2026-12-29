"""OKX region routing, endpoint lookup, egress allowlist, and fail-closed refusals."""

from __future__ import annotations

from unittest.mock import MagicMock
from urllib.parse import urlsplit

import pytest
import requests

from rivus.adapters.local.process.engine_egress_urls import venue_urls
from rivus.adapters.okx.client import OKXClient
from rivus.adapters.okx.constant import (
    OKX_REGION_ENDPOINTS,
    okx_endpoints_for_region,
)
from rivus.adapters.okx.descriptor import OKX_VENUE_ID
from rivus.adapters.okx.market_data.credential_probe import probe_okx_credentials
from rivus.adapters.okx.market_data.exchange import (
    DEFAULT_OKX_CONNECTION,
    OKXExchangeAdapter,
)
from rivus.adapters.okx.types import OkxConnection
from rivus.adapters.okx.venue import OkxVenue
from rivus.core.contracts.errors import RunnerError
from rivus.core.infra.hooks.exchange_credential_probe_hook import ExchangeProbeVerdict
from rivus.core.trading.brokers.types import BROKER_REGION_ENV_VAR, BrokerAccountRegion


def _json_response(body: dict[str, object]) -> MagicMock:
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = body
    response.text = str(body)
    response.headers = {}
    return response


@pytest.mark.parametrize(
    ("region", "expected_rest", "expected_ws_host", "expected_oauth_web"),
    [
        (BrokerAccountRegion.GLOBAL, "https://www.okx.com", "ws.okx.com", "https://www.okx.com"),
        (BrokerAccountRegion.EEA, "https://eea.okx.com", "wseea.okx.com", "https://my.okx.com"),
        (BrokerAccountRegion.US, "https://us.okx.com", "wsus.okx.com", "https://app.okx.com"),
    ],
)
def test_okx_region_endpoints_match_verified_hosts_on_port_443(
    region: BrokerAccountRegion,
    expected_rest: str,
    expected_ws_host: str,
    expected_oauth_web: str,
) -> None:
    endpoints = okx_endpoints_for_region(region)
    assert endpoints.rest_base_url == expected_rest
    assert endpoints.oauth_web_base_url == expected_oauth_web
    parsed_ws = urlsplit(endpoints.websocket_url)
    assert (parsed_ws.scheme, parsed_ws.hostname, parsed_ws.port or 443, parsed_ws.path) == (
        "wss",
        expected_ws_host,
        443,
        "/ws/v5/public",
    )


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_okx_region_from_stored_defaults_legacy_absent_to_global(raw: str | None) -> None:
    assert BrokerAccountRegion.parse(raw) is BrokerAccountRegion.GLOBAL
    assert BrokerAccountRegion.from_stored(raw) is BrokerAccountRegion.GLOBAL


@pytest.mark.parametrize("raw", ["eu", "australia", "sg", "invalid"])
def test_okx_region_from_stored_refuses_unknown_values(raw: str) -> None:
    assert BrokerAccountRegion.parse(raw) is None
    with pytest.raises(ValueError, match="United States/Australia"):
        BrokerAccountRegion.from_stored(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("global", BrokerAccountRegion.GLOBAL),
        (" GLOBAL ", BrokerAccountRegion.GLOBAL),
        ("eea", BrokerAccountRegion.EEA),
        ("EEA", BrokerAccountRegion.EEA),
        ("us", BrokerAccountRegion.US),
        (" Us ", BrokerAccountRegion.US),
    ],
)
def test_okx_region_parses_known_values_case_insensitively(
    raw: str, expected: BrokerAccountRegion
) -> None:
    assert BrokerAccountRegion.from_stored(raw) is expected


def test_engine_egress_allowlist_includes_all_okx_region_rest_and_ws_hosts() -> None:
    hosts = {urlsplit(url).hostname for url in venue_urls(OKX_VENUE_ID)}
    assert hosts == {
        "www.okx.com",
        "ws.okx.com",
        "eea.okx.com",
        "wseea.okx.com",
        "us.okx.com",
        "wsus.okx.com",
    }
    assert set(OKX_REGION_ENDPOINTS) == {
        BrokerAccountRegion.GLOBAL,
        BrokerAccountRegion.EEA,
        BrokerAccountRegion.US,
    }


@pytest.mark.parametrize(
    ("region", "expected_rest", "expected_ws"),
    [
        (BrokerAccountRegion.GLOBAL, "https://www.okx.com", "wss://ws.okx.com/ws/v5/public"),
        (BrokerAccountRegion.EEA, "https://eea.okx.com", "wss://wseea.okx.com/ws/v5/public"),
        (BrokerAccountRegion.US, "https://us.okx.com", "wss://wsus.okx.com/ws/v5/public"),
    ],
)
def test_okx_venue_execution_and_live_feed_use_stored_region_exclusively(
    region: BrokerAccountRegion,
    expected_rest: str,
    expected_ws: str,
) -> None:
    session = MagicMock()

    def _ok_get(url: str, **_kwargs: object) -> MagicMock:
        rows: list[dict[str, object]] = [{"details": []}] if "/account/balance" in url else []
        return _json_response({"code": "0", "data": rows})

    session.get.side_effect = _ok_get
    creds = {
        "OKX_API_KEY": "k-123",
        "OKX_SECRET_KEY": "s-123",
        "OKX_PASSPHRASE": "p-123",
        BROKER_REGION_ENV_VAR: region.value,
    }

    adapter = OkxVenue().execution(creds, http_client=session)
    assert isinstance(adapter, OKXExchangeAdapter)
    assert adapter.base_url == expected_rest

    adapter.get_positions()
    called_urls = [call.args[0] for call in session.get.call_args_list]
    assert called_urls
    assert all(url.startswith(expected_rest + "/") for url in called_urls)

    feed = OkxVenue().live_feed(None, credentials=creds)
    assert isinstance(feed, OKXClient)
    assert feed._websocket_url == expected_ws
    assert feed._rest_base_url == expected_rest


def test_okx_venue_execution_and_live_feed_default_legacy_missing_region_to_global() -> None:
    creds = {
        "OKX_API_KEY": "k-123",
        "OKX_SECRET_KEY": "s-123",
        "OKX_PASSPHRASE": "p-123",
    }
    adapter = OkxVenue().execution(creds, http_client=None)
    assert isinstance(adapter, OKXExchangeAdapter)
    assert adapter.base_url == "https://www.okx.com"

    feed = OkxVenue().live_feed(None, credentials=creds)
    assert isinstance(feed, OKXClient)
    assert feed._websocket_url == "wss://ws.okx.com/ws/v5/public"
    assert feed._rest_base_url == "https://www.okx.com"


@pytest.mark.parametrize("bad_region", ["eu", "invalid"])
def test_okx_venue_execution_and_live_feed_refuse_unknown_region(bad_region: str) -> None:
    creds = {
        "OKX_API_KEY": "k-123",
        "OKX_SECRET_KEY": "s-123",
        "OKX_PASSPHRASE": "p-123",
        BROKER_REGION_ENV_VAR: bad_region,
    }

    with pytest.raises(RunnerError, match="OKX region"):
        OkxVenue().execution(creds, http_client=None)

    with pytest.raises(RunnerError, match="OKX region"):
        OkxVenue().live_feed(None, credentials=creds)


def test_okx_venue_public_live_feed_without_credentials_keeps_global_defaults() -> None:
    feed = OkxVenue().live_feed(None)
    assert isinstance(feed, OKXClient)
    assert feed._websocket_url == "wss://ws.okx.com/ws/v5/public"
    assert feed._rest_base_url == "https://www.okx.com"


@pytest.mark.parametrize(
    ("region", "expected_rest"),
    [
        (BrokerAccountRegion.GLOBAL, "https://www.okx.com"),
        (BrokerAccountRegion.EEA, "https://eea.okx.com"),
        (BrokerAccountRegion.US, "https://us.okx.com"),
    ],
)
def test_probe_okx_credentials_hits_only_the_chosen_region_and_never_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    region: BrokerAccountRegion,
    expected_rest: str,
) -> None:
    seen_urls: list[str] = []
    session = MagicMock()

    def _reject_get(url: str, **_kwargs: object) -> MagicMock:
        seen_urls.append(url)
        return _json_response({"code": "50111", "msg": "Invalid OK-ACCESS-KEY", "data": []})

    session.get.side_effect = _reject_get
    real_adapter = OKXExchangeAdapter

    def _adapter_with_fake_session(
        api_key: str,
        api_secret: str,
        passphrase: str,
        connection: OkxConnection = DEFAULT_OKX_CONNECTION,
        http_client: requests.Session | None = None,
    ) -> OKXExchangeAdapter:
        del http_client
        return real_adapter(
            api_key=api_key,
            api_secret=api_secret,
            passphrase=passphrase,
            connection=connection,
            http_client=session,
        )

    monkeypatch.setattr(
        "rivus.adapters.okx.market_data.credential_probe.OKXExchangeAdapter",
        _adapter_with_fake_session,
    )

    result = probe_okx_credentials("k-1", "s-1", "p-1", region)
    assert result.verdict is ExchangeProbeVerdict.REJECTED
    # Single regional call: never retries against other OKX regional domains.
    assert len(seen_urls) == 1
    assert seen_urls[0].startswith(expected_rest + "/")
