"""The CLOB API credentials of a wallet, derived from its private key as live orders do."""

from __future__ import annotations

import hmac
from collections.abc import Iterable

import requests
from eth_account.signers.local import LocalAccount
from polymarket.models.clob import ApiKeyCreds

from rivus.adapters.polymarket.game_markets.nba_helpers import _CLOB_API
from rivus.adapters.polymarket.trading import signing
from rivus.adapters.polymarket.trading.constant import (
    CLOB_DERIVE_API_KEY_PATH,
    VENUE_CLOB_CONNECT_TIMEOUT_SECONDS,
    VENUE_CLOB_READ_TIMEOUT_SECONDS,
)
from rivus.adapters.trading.connections.connection_test_result import venue_error_line
from rivus.core.trading.live.venue_connection import VenueConnection, through

_HTTP_OK = 200
_FIELDS = ("apiKey", "secret", "passphrase")


class DerivedCredentialsRefusedError(Exception):
    """Polymarket answered the derive call without credentials; ``status_code`` and the scrubbed
    ``venue_error`` line say what it answered."""

    def __init__(self, status_code: int, venue_error: str) -> None:
        super().__init__(venue_error)
        self.status_code = status_code
        self.venue_error = venue_error


def derive_api_creds(signer: LocalAccount, connection: VenueConnection | None) -> ApiKeyCreds:
    """One level-1 signed GET. Transport failures raise
    ``requests.exceptions.RequestException``; any other answer than 200 with the three fields
    raises ``DerivedCredentialsRefusedError``."""
    headers = signing.l1_headers(signer)
    with requests.Session() as session:
        response = through(connection, session).get(
            f"{_CLOB_API}{CLOB_DERIVE_API_KEY_PATH}",
            headers=headers,
            timeout=(VENUE_CLOB_CONNECT_TIMEOUT_SECONDS, VENUE_CLOB_READ_TIMEOUT_SECONDS),
            allow_redirects=False,
        )
    try:
        body = response.json()
    except ValueError:
        body = None
    if (
        response.status_code == _HTTP_OK
        and isinstance(body, dict)
        and all(isinstance(body.get(key), str) and body[key] for key in _FIELDS)
    ):
        return signing.api_creds(body["apiKey"], body["secret"], body["passphrase"])
    raise DerivedCredentialsRefusedError(
        response.status_code, venue_error_line(response.status_code, body)
    )


def stored_matches(derived: ApiKeyCreds, stored: Iterable[str | None]) -> bool:
    """Whether the stored key, secret and passphrase equal the derived ones; neither is shown."""
    values = tuple(stored)
    wanted = (derived.key, derived.secret, derived.passphrase)
    return all(
        value is not None and hmac.compare_digest(value.encode(), want.encode())
        for value, want in zip(values, wanted, strict=True)
    )
