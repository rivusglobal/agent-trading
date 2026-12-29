"""Per-venue connection probes that build real venue clients
(Coinbase, Polymarket, Polymarket US).
Each takes the stored credential values, makes one authenticated READ and returns a fixed-sentence
verdict; choosing the user and credential is the caller's job.
"""

from __future__ import annotations

import logging
import time

import requests
from eth_account.signers.local import LocalAccount
from polymarket.errors import SigningError
from polymarket.models.clob import ApiKeyCreds

from rivus.adapters.coinbase.exchange import (
    CoinbaseApiError,
    CoinbaseAuthenticationError,
    CoinbaseExchangeAdapter,
    CoinbaseRateLimitError,
)
from rivus.adapters.coinbase.jwt_auth import CoinbaseKeyError, coinbase_private_key_pem
from rivus.adapters.polymarket.game_markets.nba_helpers import _CLOB_API
from rivus.adapters.polymarket.trading import signing
from rivus.adapters.polymarket.trading.constant import (
    CLOB_API_KEYS_PATH,
    VENUE_CLOB_CONNECT_TIMEOUT_SECONDS,
    VENUE_CLOB_READ_TIMEOUT_SECONDS,
)
from rivus.adapters.polymarket.trading.derived_credentials import (
    DerivedCredentialsRefusedError,
    derive_api_creds,
    stored_matches,
)
from rivus.adapters.polymarket_us.errors import PolymarketUsRateLimitError
from rivus.adapters.polymarket_us.trading.constant import VENUE_US_PATH_BALANCES
from rivus.adapters.polymarket_us.trading.read_client import PolymarketUsReadClient
from rivus.adapters.polymarket_us.trading.request_signer import sign_request
from rivus.adapters.trading.connections.connection_test_result import (
    ConnectionTestResult,
    VenueConnectionProbes,
    unreachable,
    venue_error_line,
)
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.trading.brokers.types import ConnectionTestStatus
from rivus.core.trading.live.venue_connection import VenueConnection, through

logger = logging.getLogger("rivus.broker_connection_test")

_AUTH_REJECTED_STATUSES = frozenset({401, 403})
_SERVER_ERROR_MIN = 500
_CLIENT_ERROR_MIN = 400
_OK = 200
_UNAUTHORIZED = 401
_NS_PER_MS = 1_000_000


def _probe_coinbase_adapter(
    adapter: CoinbaseExchangeAdapter,
    *,
    accepted_message: str,
    rejected_message: str,
) -> ConnectionTestResult:
    try:
        adapter.get_positions()
    except CoinbaseAuthenticationError:
        return ConnectionTestResult(ConnectionTestStatus.FAILED, rejected_message)
    except (requests.exceptions.RequestException, CoinbaseRateLimitError):
        return unreachable("Coinbase")
    except CoinbaseApiError as exc:
        # A 5xx (or no status) is Coinbase failing, not Coinbase rejecting the credential.
        if exc.status_code is None or exc.status_code >= _SERVER_ERROR_MIN:
            return unreachable("Coinbase")
        return ConnectionTestResult(
            ConnectionTestStatus.FAILED,
            "Coinbase answered with an error. "
            "Check the connection has permission to view accounts.",
        )
    return ConnectionTestResult(ConnectionTestStatus.OK, accepted_message)


def probe_coinbase(api_key: str, api_secret: str) -> ConnectionTestResult:
    if not api_key.isascii():
        # A pasted zero-width space would raise out of the send, with the whole key in the error.
        return ConnectionTestResult(
            ConnectionTestStatus.FAILED,
            "The saved Coinbase API key has a hidden or non-English character. "
            "Copy it again and save it.",
        )
    try:
        coinbase_private_key_pem(api_secret)
    except CoinbaseKeyError as exc:
        return ConnectionTestResult(ConnectionTestStatus.FAILED, str(exc))
    adapter = CoinbaseExchangeAdapter(api_key=api_key, api_secret=api_secret)
    return _probe_coinbase_adapter(
        adapter,
        accepted_message="Coinbase accepted your API key.",
        rejected_message="Coinbase rejected this API key. Check the key name and private key.",
    )


def probe_coinbase_oauth(access_token: str) -> ConnectionTestResult:
    if not access_token.isascii() or not access_token.strip():
        return ConnectionTestResult(
            ConnectionTestStatus.FAILED,
            "The saved Coinbase OAuth token is invalid. Reconnect Coinbase.",
        )
    adapter = CoinbaseExchangeAdapter(token_provider=lambda: access_token)
    return _probe_coinbase_adapter(
        adapter,
        accepted_message="Coinbase accepted your OAuth connection.",
        rejected_message="Coinbase rejected this OAuth connection. Reconnect Coinbase.",
    )


def probe_polymarket_us(key_id: str, secret: str) -> ConnectionTestResult:
    try:
        # A secret that is not base64 or not a 32/64-byte Ed25519 key can never sign a request.
        sign_request(key_id, secret, 0, "GET", VENUE_US_PATH_BALANCES)
    except ValueError:
        return ConnectionTestResult(
            ConnectionTestStatus.FAILED,
            "The saved Polymarket US secret is not a valid key. Save it again.",
        )
    with requests.Session() as session:
        client = PolymarketUsReadClient(
            session, lambda: time.time_ns() // _NS_PER_MS, key_id, secret
        )
        try:
            client.get_balances()
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code in _AUTH_REJECTED_STATUSES:
                return ConnectionTestResult(
                    ConnectionTestStatus.FAILED,
                    "Polymarket US rejected this API key. Check the key id and secret.",
                )
            return unreachable("Polymarket US")
        except (
            requests.exceptions.RequestException,
            PolymarketUsRateLimitError,
            KeyError,
            TypeError,
            ValueError,
        ):
            # Transport failure, rate limit, or a 2xx body this client cannot parse: no verdict.
            return unreachable("Polymarket US")
    return ConnectionTestResult(ConnectionTestStatus.OK, "Polymarket US accepted your API key.")


def probe_polymarket(
    api_key: str | None,
    api_secret: str | None,
    api_passphrase: str | None,
    private_key: str,
    connection: VenueConnection | None,
) -> ConnectionTestResult:
    """The international CLOB read, sent over the same connection as live orders.

    The API credentials are derived from the private key (as live orders do); the stored ones,
    when all three exist, are only the fallback if Polymarket will not derive.
    """
    try:
        signer = signing.signer_of(private_key)
    except ValueError:
        return ConnectionTestResult(
            ConnectionTestStatus.FAILED,
            "The private key is invalid. Save it again.",
        )
    stored = (api_key, api_secret, api_passphrase)
    try:
        creds = derive_api_creds(signer, connection)
    except requests.exceptions.RequestException as exc:
        # The type only: an error message can carry connection credentials.
        logger.warning("polymarket connection test: no answer (%s)", stored_class_name(exc))
        return unreachable("Polymarket", _no_answer(connection))
    except DerivedCredentialsRefusedError as exc:
        logger.warning("polymarket connection test: derive refused: %s", exc.venue_error)
        if api_key is None or api_secret is None or api_passphrase is None:
            return _derive_refused(exc)
        if not (api_key.isascii() and api_passphrase.isascii()):
            # A pasted zero-width space would raise out of the send, with the whole value in it.
            return ConnectionTestResult(
                ConnectionTestStatus.FAILED,
                "The API key or passphrase has a hidden character. Copy it again.",
            )
        creds = signing.api_creds(api_key, api_secret, api_passphrase)
    else:
        logger.info(
            "polymarket connection test: derived credentials",
            extra={"stored_matches_derived": stored_matches(creds, stored)},
        )
    return _check_api_keys(signer, creds, connection)


def _no_answer(connection: VenueConnection | None) -> str:
    return "no answer" if connection is None else f"no answer from {connection.label}"


def _derive_refused(exc: DerivedCredentialsRefusedError) -> ConnectionTestResult:
    if _CLIENT_ERROR_MIN <= exc.status_code < _SERVER_ERROR_MIN:
        return ConnectionTestResult(
            ConnectionTestStatus.FAILED, "Polymarket refused this private key.", exc.venue_error
        )
    return unreachable("Polymarket", venue_error=exc.venue_error)


def _check_api_keys(
    signer: LocalAccount, creds: ApiKeyCreds, connection: VenueConnection | None
) -> ConnectionTestResult:
    try:
        headers = signing.l2_headers(signer, creds, "GET", CLOB_API_KEYS_PATH)
    except SigningError:
        # Signing base64-decodes the secret (non-ASCII text raises ValueError), so a mistyped
        # one fails before any request is sent.
        return ConnectionTestResult(
            ConnectionTestStatus.FAILED,
            "The API secret is invalid. Copy it in full and save it.",
        )
    try:
        with requests.Session() as session:
            response = through(connection, session).get(
                f"{_CLOB_API}{CLOB_API_KEYS_PATH}",
                headers=headers,
                timeout=(VENUE_CLOB_CONNECT_TIMEOUT_SECONDS, VENUE_CLOB_READ_TIMEOUT_SECONDS),
                allow_redirects=False,
            )
    except requests.exceptions.RequestException as exc:
        logger.warning("polymarket connection test: no answer (%s)", stored_class_name(exc))
        return unreachable("Polymarket", _no_answer(connection))
    if response.status_code == _OK:
        return ConnectionTestResult(
            ConnectionTestStatus.OK,
            "Key accepted. Only a first order proves the funder address.",
        )
    try:
        body = response.json()
    except ValueError:
        body = None
    venue_error = venue_error_line(response.status_code, body)
    logger.warning("polymarket connection test: %s", venue_error)
    if response.status_code == _UNAUTHORIZED:
        return ConnectionTestResult(
            ConnectionTestStatus.FAILED, "Polymarket rejected this API key.", venue_error
        )
    # A redirect, 429, 5xx or any other answer: no verdict on the key.
    return unreachable("Polymarket", venue_error=venue_error)


VENUE_CONNECTION_PROBES = VenueConnectionProbes(
    coinbase=probe_coinbase,
    coinbase_oauth=probe_coinbase_oauth,
    polymarket_us=probe_polymarket_us,
    polymarket=probe_polymarket,
)
