"""OKX 50110 IP-whitelist classification and Coinbase OAuth Bearer adapter contracts."""

from __future__ import annotations

from unittest.mock import MagicMock

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from rivus.adapters.coinbase.exchange import CoinbaseExchangeAdapter, CoinbaseSigningError
from rivus.adapters.coinbase.venue import CoinbaseVenue
from rivus.adapters.okx.constant import (
    OKX_AUTH_ERROR_CODES,
    OKX_CODE_IP_NOT_IN_WHITELIST,
    is_okx_ip_whitelist_error,
)
from rivus.adapters.okx.market_data.credential_probe import probe_okx_credentials
from rivus.adapters.okx.market_data.exchange import OKXAuthenticationError, OKXExchangeAdapter
from rivus.adapters.trading.connections.connection_test_result import scrub_venue_text
from rivus.adapters.trading.connections.probes import probe_coinbase_oauth
from rivus.core.contracts.errors import RunnerError
from rivus.core.infra.hooks.exchange_credential_probe_hook import ExchangeProbeVerdict
from rivus.core.trading.brokers.errors import BrokerReauthRequiredError
from rivus.core.trading.brokers.types import BrokerAccountRegion, ConnectionTestStatus


def _json_response(status_code: int, body: dict[str, object]) -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = body
    response.text = str(body)
    response.headers = {}
    return response


def test_okx_50110_raises_authentication_error_and_probe_rejects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert OKX_CODE_IP_NOT_IN_WHITELIST == "50110"
    assert OKX_CODE_IP_NOT_IN_WHITELIST in OKX_AUTH_ERROR_CODES

    session = MagicMock()
    session.get.return_value = _json_response(
        200,
        {
            "code": "50110",
            "msg": "Your IP 203.0.113.45 is not included in your API key's IP whitelist.",
            "data": [],
        },
    )
    adapter = OKXExchangeAdapter(
        api_key="okx-test-key",
        api_secret="okx-test-secret",
        passphrase="okx-test-passphrase",
        http_client=session,
    )
    with pytest.raises(OKXAuthenticationError) as exc_info:
        adapter.get_positions()
    assert exc_info.value.code == "50110"
    assert is_okx_ip_whitelist_error(str(exc_info.value))
    assert not is_okx_ip_whitelist_error("Authentication failed (OKX error 50111): Invalid key")

    monkeypatch.setattr(
        "rivus.adapters.okx.market_data.credential_probe.OKXExchangeAdapter",
        lambda **_kwargs: adapter,
    )
    verdict = probe_okx_credentials(
        "okx-test-key", "okx-test-secret", "okx-test-passphrase", BrokerAccountRegion.GLOBAL
    )
    assert verdict.verdict is ExchangeProbeVerdict.REJECTED
    assert is_okx_ip_whitelist_error(verdict.detail)


def test_scrub_venue_text_matches_okx_ip_whitelist_message_without_secret_echo() -> None:
    raw = (
        "Authentication failed (OKX error 50110): "
        "Your IP 203.0.113.45 is not included in your API key's IP whitelist. secret-leak-999"
    )
    scrubbed = scrub_venue_text(raw)
    assert scrubbed == "not included in your API key's IP whitelist"
    assert "secret-leak-999" not in scrubbed


def test_coinbase_adapter_oauth_bearer_mode_and_mutual_exclusion() -> None:
    with pytest.raises(ValueError, match="not both"):
        CoinbaseExchangeAdapter(
            api_key="k",
            api_secret="s",
            token_provider=lambda: "tok-123",
        )
    with pytest.raises(ValueError, match="required"):
        CoinbaseExchangeAdapter()

    session = MagicMock()
    session.get.return_value = _json_response(200, {"accounts": [], "has_next": False})
    adapter = CoinbaseExchangeAdapter(token_provider=lambda: "oauth-tok-xyz", http_client=session)
    positions = adapter.get_positions()
    assert positions == {}

    call_headers = session.get.call_args.kwargs["headers"]
    assert call_headers["Authorization"] == "Bearer oauth-tok-xyz"
    assert "CB-ACCESS-KEY" not in call_headers


def test_coinbase_adapter_oauth_provider_error_scrubs_secret_detail() -> None:
    def _failing_provider() -> str:
        raise BrokerReauthRequiredError("secret-token-should-not-leak")

    session = MagicMock()
    adapter = CoinbaseExchangeAdapter(token_provider=_failing_provider, http_client=session)
    with pytest.raises(CoinbaseSigningError) as exc_info:
        adapter.get_positions()
    assert "BrokerReauthRequiredError" in str(exc_info.value)
    assert "secret-token-should-not-leak" not in str(exc_info.value)


def test_coinbase_venue_execution_refuses_static_oauth_snapshot_and_keeps_api_key() -> None:
    session = MagicMock()
    with pytest.raises(RunnerError, match="expire after 1 hour"):
        CoinbaseVenue().execution(
            {"COINBASE_OAUTH_ACCESS_TOKEN": "cb-oauth-token-1"},
            http_client=session,
        )

    session.get.return_value = _json_response(200, {"accounts": [], "has_next": False})
    secret = (
        ec.generate_private_key(ec.SECP256R1())
        .private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
        .decode()
    )
    adapter = CoinbaseVenue().execution(
        {"COINBASE_API_KEY": "cb-key", "COINBASE_API_SECRET": secret},
        http_client=session,
    )
    assert adapter.get_positions() == {}
    bearer = session.get.call_args.kwargs["headers"]["Authorization"].removeprefix("Bearer ")
    assert jwt.get_unverified_header(bearer)["kid"] == "cb-key"


def test_probe_coinbase_oauth_reports_ok_and_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    ok_session = MagicMock()
    ok_session.get.return_value = _json_response(200, {"accounts": [], "has_next": False})
    monkeypatch.setattr(
        "rivus.adapters.trading.connections.probes.CoinbaseExchangeAdapter",
        lambda token_provider: CoinbaseExchangeAdapter(
            token_provider=token_provider, http_client=ok_session
        ),
    )
    ok_result = probe_coinbase_oauth("valid-oauth-token")
    assert ok_result.status is ConnectionTestStatus.OK

    bad_session = MagicMock()
    bad_session.get.return_value = _json_response(401, {"error": "Unauthorized"})
    monkeypatch.setattr(
        "rivus.adapters.trading.connections.probes.CoinbaseExchangeAdapter",
        lambda token_provider: CoinbaseExchangeAdapter(
            token_provider=token_provider, http_client=bad_session
        ),
    )
    bad_result = probe_coinbase_oauth("revoked-oauth-token")
    assert bad_result.status is ConnectionTestStatus.FAILED
