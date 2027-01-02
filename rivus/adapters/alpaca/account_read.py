"""The one Alpaca account an OAuth token trades, read from the broker (never an order)."""

from __future__ import annotations

import requests

from rivus.adapters.alpaca.constant import (
    ALPACA_ACCOUNT_PATH,
    ALPACA_CONNECT_TIMEOUT_SECONDS,
    ALPACA_PROVIDER,
    ALPACA_READ_TIMEOUT_SECONDS,
)
from rivus.adapters.alpaca.trading.gateway_port import require_unmanaged_alpaca_direct_signing
from rivus.adapters.alpaca.types import AlpacaEnv
from rivus.core.trading.brokers.errors import BrokerAuthError, BrokerConnectionError

_HTTP_OK = 200
_AUTH_REJECTED_STATUSES = frozenset({401, 403})


def read_account_number(env: AlpacaEnv, access_token: str) -> str:
    """The ``account_number`` of ``GET /v2/account`` on ``env``'s host.

    Raises:
        BrokerAuthError: Alpaca rejected the token (401/403).
        BrokerConnectionError: Alpaca could not be reached or gave any other answer.
    """
    require_unmanaged_alpaca_direct_signing("read_account_number")
    try:
        response = requests.get(
            env.trading_url + ALPACA_ACCOUNT_PATH,
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=(ALPACA_CONNECT_TIMEOUT_SECONDS, ALPACA_READ_TIMEOUT_SECONDS),
        )
    except requests.exceptions.RequestException as exc:
        raise BrokerConnectionError(
            f"Alpaca {env.value} account read failed ({type(exc).__name__})",
            provider=ALPACA_PROVIDER,
        ) from exc
    if response.status_code in _AUTH_REJECTED_STATUSES:
        raise BrokerAuthError(
            f"Alpaca {env.value} rejected the token (HTTP {response.status_code})",
            provider=ALPACA_PROVIDER,
        )
    if response.status_code != _HTTP_OK:
        raise BrokerConnectionError(
            f"Alpaca {env.value} account read answered HTTP {response.status_code}",
            provider=ALPACA_PROVIDER,
        )
    account_number = response.json()["account_number"]
    if not isinstance(account_number, str) or not account_number:
        raise BrokerConnectionError(
            f"Alpaca {env.value} account read named no account number", provider=ALPACA_PROVIDER
        )
    return account_number
