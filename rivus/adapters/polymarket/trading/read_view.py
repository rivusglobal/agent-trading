"""Read-only view of one user's Polymarket funder wallet (the only Polymarket reader MCP may use).

Reads the funder's positions (public data API, keyed by the funder address) and, through the
authenticated CLOB read lane, its collateral balance and open orders.
It holds no order, cancel or signing-for-orders method: the stored credentials only sign the
level-2 headers of the GET requests below, and neither they nor the funder address ever reach a
result (the account id carries the last four characters only).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Final

import requests
from eth_account.signers.local import LocalAccount
from polymarket.errors import SigningError
from polymarket.models.clob import ApiKeyCreds

from rivus.adapters.local.brokers.models import (
    AccountBalance,
    BrokerAccount,
    BrokerOrder,
    Holding,
    PortfolioData,
)
from rivus.adapters.polymarket.trading import signing
from rivus.adapters.polymarket.trading.constant import (
    CLOB_BALANCE_ALLOWANCE_PATH,
    CLOB_OPEN_ORDERS_PATH,
    VENUE_CLOB_CONNECT_TIMEOUT_SECONDS,
    VENUE_CLOB_READ_TIMEOUT_SECONDS,
    VENUE_COLLATERAL_UNITS_PER_PUSD,
)
from rivus.adapters.polymarket.trading.derived_credentials import (
    DerivedCredentialsRefusedError,
    derive_api_creds,
)
from rivus.adapters.polymarket.trading.positions import (
    PolymarketPositionsUnavailableError,
    fetch_funder_positions,
    new_positions_reads,
)
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.trading.brokers.errors import (
    BrokerAccountNotFoundError,
    BrokerAuthError,
    BrokerConnectionError,
    BrokerDataError,
    BrokerRateLimitError,
)
from rivus.core.trading.brokers.types import FunderSignatureType
from rivus.core.trading.live.venue_connection import VenueConnection, through

logger = logging.getLogger(__name__)

_PROVIDER: Final[str] = "polymarket"
_CLOB_HOST: Final[str] = "https://clob.polymarket.com"
_END_CURSOR: Final[str] = "LTE="
_INITIAL_CURSOR: Final[str] = "MA=="
_MAX_ORDER_PAGES: Final[int] = 50
_POSITIONS_READ_TIMEOUT_SECONDS: Final[float] = 15.0
_ZERO_SIZE: Final[Decimal] = Decimal(0)
_HTTP_UNAUTHORIZED: Final[int] = 401
_HTTP_RATE_LIMITED: Final[int] = 429
_HTTP_OK: Final[int] = 200
_FUNDER_RE: Final[re.Pattern[str]] = re.compile(r"0x[0-9a-fA-F]{40}")
_IDENT_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_\-]{1,100}")
_TOKEN_ID_RE: Final[re.Pattern[str]] = re.compile(r"[0-9]{1,100}")
_Row = dict[str, Any]  # venue wire boundary


@dataclass(frozen=True)
class PolymarketReadCredentials:
    """The stored Polymarket credential of one user; the secrets never appear in a repr.

    The API key, secret and passphrase are derived from the private key; stored ones (an older
    connection) are only the fallback when Polymarket will not derive."""

    api_key: str | None = field(repr=False)
    secret: str | None = field(repr=False)
    passphrase: str | None = field(repr=False)
    private_key: str = field(repr=False)
    funder_address: str = field(repr=False)
    signature_type: FunderSignatureType


class PolymarketReadView:
    """Account, portfolio and open orders of one Polymarket funder wallet."""

    def __init__(
        self, credentials: PolymarketReadCredentials, connection: VenueConnection | None
    ) -> None:
        if not _FUNDER_RE.fullmatch(credentials.funder_address):
            raise BrokerDataError("The saved funder address is malformed.", provider=_PROVIDER)
        self._credentials = credentials
        self._connection = connection
        self._api_creds: ApiKeyCreds | None = None
        self._account = BrokerAccount(
            account_id=f"funder-{credentials.funder_address[-4:].lower()}",
            account_name="Polymarket funder wallet",
            brokerage_name="Polymarket",
            account_type=credentials.signature_type.name.lower(),
        )

    def accounts(self) -> tuple[BrokerAccount, ...]:
        return (self._account,)

    def portfolio(self, account_id: str) -> PortfolioData:
        self._require_account(account_id)
        holdings = self._holdings()
        cash = self._collateral()
        invested = sum((h.market_value for h in holdings), _ZERO_SIZE)
        return PortfolioData(
            account=self._account,
            balance=AccountBalance(total_value=cash + invested, cash=cash),
            holdings=holdings,
            fetched_at=datetime.now(timezone.utc),
        )

    def orders(self, account_id: str) -> tuple[BrokerOrder, ...]:
        """Every resting order of the funder; a page the venue does not end is refused."""
        self._require_account(account_id)
        orders: list[BrokerOrder] = []
        cursor = _INITIAL_CURSOR
        for _ in range(_MAX_ORDER_PAGES):
            body = self._clob_get(CLOB_OPEN_ORDERS_PATH, {"next_cursor": cursor})
            rows, cursor = self._order_page(body)
            orders.extend(_order(row) for row in rows)
            if cursor == _END_CURSOR:
                return tuple(orders)
        raise BrokerDataError(
            "Polymarket open orders did not end within the page limit.", provider=_PROVIDER
        )

    def _require_account(self, account_id: str) -> None:
        if account_id != self._account.account_id:
            raise BrokerAccountNotFoundError("Unknown account.", provider=_PROVIDER)

    def _holdings(self) -> list[Holding]:
        try:
            records = fetch_funder_positions(
                self._credentials.funder_address,
                _ZERO_SIZE,
                timeout_seconds=_POSITIONS_READ_TIMEOUT_SECONDS,
                reads=new_positions_reads(),
            )
        except PolymarketPositionsUnavailableError:
            raise BrokerConnectionError(
                "Polymarket positions could not be read.", provider=_PROVIDER
            ) from None
        try:
            return [_holding(record) for record in records]
        except (InvalidOperation, KeyError, TypeError, ValueError):
            raise BrokerDataError(
                "Polymarket returned a malformed position.", provider=_PROVIDER
            ) from None

    def _collateral(self) -> Decimal:
        body = self._clob_get(
            CLOB_BALANCE_ALLOWANCE_PATH,
            {"asset_type": "COLLATERAL", "signature_type": int(self._credentials.signature_type)},
        )
        try:
            raw = Decimal(str(body["balance"]))
        except (InvalidOperation, KeyError, TypeError):
            raise BrokerDataError(
                "Polymarket returned a malformed balance.", provider=_PROVIDER
            ) from None
        if not raw.is_finite():
            raise BrokerDataError("Polymarket balance is not finite.", provider=_PROVIDER)
        return raw / VENUE_COLLATERAL_UNITS_PER_PUSD

    @staticmethod
    def _order_page(body: _Row) -> tuple[list[_Row], str]:
        if not isinstance(body.get("data"), list) or not isinstance(body.get("next_cursor"), str):
            raise BrokerDataError("Polymarket open orders page is malformed.", provider=_PROVIDER)
        return body["data"], body["next_cursor"]

    def _api_credentials(self, signer: LocalAccount) -> ApiKeyCreds:
        """Derived from the wallet key once per view; the stored triple only if that is refused."""
        if self._api_creds is None:
            stored = self._credentials
            try:
                self._api_creds = derive_api_creds(signer, self._connection)
            except requests.exceptions.RequestException as exc:
                logger.warning(
                    "polymarket_derive_no_answer", extra={"error": stored_class_name(exc)}
                )
                raise BrokerConnectionError(
                    "Polymarket could not be reached.", provider=_PROVIDER
                ) from None
            except DerivedCredentialsRefusedError as exc:
                logger.warning("polymarket_derive_refused", extra={"venue_error": exc.venue_error})
                if stored.api_key is None or stored.secret is None or stored.passphrase is None:
                    raise BrokerAuthError(
                        "Polymarket refused the wallet key.", provider=_PROVIDER
                    ) from None
                self._api_creds = signing.api_creds(
                    stored.api_key, stored.secret, stored.passphrase
                )
        return self._api_creds

    def _clob_get(self, path: str, params: dict[str, str | int]) -> _Row:
        """One signed GET. The level-2 headers sign the path only."""
        credentials = self._credentials
        try:
            signer = signing.signer_of(credentials.private_key)
            headers = signing.l2_headers(signer, self._api_credentials(signer), "GET", path)
        except (ValueError, SigningError, UnicodeError):
            raise BrokerAuthError(
                "The saved Polymarket credential cannot sign.", provider=_PROVIDER
            ) from None
        try:
            with requests.Session() as session:
                response = through(self._connection, session).get(
                    f"{_CLOB_HOST}{path}",
                    headers=headers,
                    params=params,
                    timeout=(VENUE_CLOB_CONNECT_TIMEOUT_SECONDS, VENUE_CLOB_READ_TIMEOUT_SECONDS),
                    allow_redirects=False,
                )
        except requests.exceptions.RequestException as exc:
            # The class only: an error message can carry connection credentials.
            logger.warning("polymarket_read_no_answer", extra={"error": stored_class_name(exc)})
            raise BrokerConnectionError(
                "Polymarket could not be reached.", provider=_PROVIDER
            ) from None
        if response.status_code == _HTTP_UNAUTHORIZED:
            logger.warning("polymarket_read_status", extra={"status": response.status_code})
            raise BrokerAuthError("Polymarket rejected the credential.", provider=_PROVIDER)
        if response.status_code == _HTTP_RATE_LIMITED:
            raise BrokerRateLimitError("Polymarket rate limit hit.", provider=_PROVIDER)
        if response.status_code != _HTTP_OK:
            logger.warning("polymarket_read_status", extra={"status": response.status_code})
            raise BrokerConnectionError("Polymarket did not answer 200.", provider=_PROVIDER)
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise BrokerDataError("Polymarket returned a non-object body.", provider=_PROVIDER)
        return body


def _holding_name(record: _Row, token_id: str) -> str:
    raw_title = record.get("title")
    title = " ".join(raw_title.split()) if isinstance(raw_title, str) else ""
    raw_outcome = record.get("outcome")
    outcome = " ".join(raw_outcome.split()) if isinstance(raw_outcome, str) else ""
    if title and outcome:
        return f"{title} ({outcome})"
    if title:
        return title
    return token_id


def _holding(record: _Row) -> Holding:
    token_id = record["asset"]
    if not (isinstance(token_id, str) and _TOKEN_ID_RE.fullmatch(token_id)):
        raise ValueError("position token id is malformed")
    size = Decimal(str(record["size"]))
    average = Decimal(str(record["avgPrice"]))
    value = Decimal(str(record["currentValue"]))
    if not (size.is_finite() and average.is_finite() and value.is_finite()) or size <= _ZERO_SIZE:
        raise ValueError("position numbers are not finite and positive")
    return Holding(
        symbol=token_id,
        name=_holding_name(record, token_id),
        quantity=size,
        current_price=value / size,
        average_cost=average,
        market_value=value,
        unrealized_pnl=value - size * average,
        unrealized_pnl_pct=None,
        asset_class="prediction_contract",
    )


def _order(row: _Row) -> BrokerOrder:
    try:
        identifiers = [str(row[key]) for key in ("id", "side", "status", "order_type")]
        if not all(_IDENT_RE.fullmatch(value) for value in identifiers):
            raise ValueError("order identifier is malformed")
        order_id, side, status, order_type = identifiers
        token_id = row["asset_id"]
        if not (isinstance(token_id, str) and _TOKEN_ID_RE.fullmatch(token_id)):
            raise ValueError("order token id is malformed")
        quantity = Decimal(str(row["original_size"]))
        price = Decimal(str(row["price"]))
        created = datetime.fromtimestamp(int(row["created_at"]), tz=timezone.utc)
    except (InvalidOperation, KeyError, TypeError, ValueError, OverflowError):
        raise BrokerDataError(
            "Polymarket returned a malformed order.", provider=_PROVIDER
        ) from None
    if not (quantity.is_finite() and price.is_finite()):
        raise BrokerDataError("Polymarket order numbers are not finite.", provider=_PROVIDER)
    return BrokerOrder(
        order_id=order_id,
        symbol=token_id,
        side=side,
        order_type=order_type,
        quantity=quantity,
        limit_price=price,
        state=status,
        created_at=created,
        updated_at=None,
    )
