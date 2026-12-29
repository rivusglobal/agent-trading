"""A Coinbase key made today signs each call with its own short-lived ES256 JWT."""

from __future__ import annotations

from collections.abc import Callable
from unittest.mock import MagicMock

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519

from rivus.adapters.coinbase.exchange import CoinbaseExchangeAdapter, CoinbaseSigningError
from rivus.adapters.trading.connections.probes import probe_coinbase
from rivus.core.trading.brokers.types import ConnectionTestStatus

_KEY_NAME = "organizations/org-1/apiKeys/key-1"


def _pem(key: ec.EllipticCurvePrivateKey | ed25519.Ed25519PrivateKey) -> str:
    fmt = (
        serialization.PrivateFormat.TraditionalOpenSSL
        if isinstance(key, ec.EllipticCurvePrivateKey)
        else serialization.PrivateFormat.PKCS8
    )
    return key.private_bytes(serialization.Encoding.PEM, fmt, serialization.NoEncryption()).decode()


def _venue() -> MagicMock:
    response = MagicMock(status_code=200, ok=True)
    response.json.return_value = {"accounts": [], "has_next": False}
    session = MagicMock()
    session.get.return_value = response
    return session


@pytest.mark.parametrize(
    "pasted",
    [
        lambda pem: pem,
        lambda pem: pem.replace("\n", "\\n"),
        lambda pem: pem.replace("\n", ""),
        lambda pem: pem.replace("\n", " "),
    ],
    ids=["line-breaks", "written-out", "lost", "spaces"],
)
def test_each_call_carries_a_jwt_the_public_key_verifies(pasted: Callable[[str], str]) -> None:
    key = ec.generate_private_key(ec.SECP256R1())
    session = _venue()
    adapter = CoinbaseExchangeAdapter(
        api_key=_KEY_NAME, api_secret=pasted(_pem(key)), http_client=session
    )

    adapter.get_positions()

    headers = session.get.call_args.kwargs["headers"]
    token = headers["Authorization"].removeprefix("Bearer ")
    claims = jwt.decode(token, key.public_key(), algorithms=["ES256"])
    assert claims["uri"] == "GET api.coinbase.com/api/v3/brokerage/accounts"
    assert claims["sub"] == jwt.get_unverified_header(token)["kid"] == _KEY_NAME
    assert claims["exp"] - claims["nbf"] == 120


@pytest.mark.parametrize(
    "secret",
    [
        "bm90LWEta2V5LWp1c3QtYS1sZWdhY3ktaG1hYy1zZWNyZXQ=",
        _pem(ed25519.Ed25519PrivateKey.generate()),
        _pem(ec.generate_private_key(ec.SECP384R1())),
        _pem(ec.generate_private_key(ec.SECP256R1()))[:120],
    ],
    ids=["legacy-secret", "ed25519", "wrong-curve", "cut-short"],
)
def test_a_secret_that_cannot_sign_is_refused_before_anything_is_sent(secret: str) -> None:
    session = _venue()
    adapter = CoinbaseExchangeAdapter(api_key=_KEY_NAME, api_secret=secret, http_client=session)

    with pytest.raises(CoinbaseSigningError) as refused:
        adapter.get_positions()
    checked = probe_coinbase(_KEY_NAME, secret)

    session.get.assert_not_called()
    assert checked.status is ConnectionTestStatus.FAILED
    assert checked.detail.startswith("This is not a Coinbase private key.")
    body = secret.splitlines()[1] if "BEGIN" in secret else secret
    assert body not in f"{refused.value} {checked.detail}"
