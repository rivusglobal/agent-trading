"""Read-only view of a user's Robinhood account (the only Robinhood reader MCP code may use).

Owns a ``RobinhoodMCPAdapter`` privately and exposes reads only: it has no order preview,
placement or cancellation method, so a caller holding one cannot reach them through it. It is
built from a bearer-token provider
(``rivus.entry.wiring.broker_connections.robinhood_user_read_view`` supplies the user's single
refresh path), so a caller reads only the account of the user it names.
"""

from __future__ import annotations

import logging
import re
from decimal import Decimal, InvalidOperation
from typing import Awaitable, Callable, Optional, Sequence, TypeVar

import httpx

from rivus.adapters.local.brokers.models import BrokerAccount, BrokerOrder, PortfolioData
from rivus.adapters.robinhood.trading.constant import VENUE_MAX_QUOTE_SYMBOLS
from rivus.adapters.robinhood.trading.mcp_adapter import RobinhoodMCPAdapter
from rivus.core.trading.brokers.errors import (
    BrokerAccountNotFoundError,
    BrokerConnectionError,
    BrokerDataError,
    BrokerTooManySymbolsError,
)

logger = logging.getLogger(__name__)

_T = TypeVar("_T")
_PROVIDER = "robinhood_mcp"
# Shapes of the values that reach a tool result. They are enforced here, not in the adapter,
# because the live trading path shares the adapter and must keep its permissive parsing.
_SYMBOL_RE = re.compile(r"[A-Z0-9.\-]{1,12}")
_ACCOUNT_ID_RE = re.compile(r"[A-Za-z0-9_\-]{1,32}")
_ACCOUNT_TYPE_RE = re.compile(r"[A-Za-z0-9_]{1,32}")


class RobinhoodReadView:
    """Accounts, portfolio, orders and quotes for one Robinhood user, behind ``token_provider``."""

    MAX_QUOTE_SYMBOLS = VENUE_MAX_QUOTE_SYMBOLS

    def __init__(self, token_provider: Callable[[], str]) -> None:
        self._token_provider = token_provider

    def _run(self, op: Callable[[RobinhoodMCPAdapter], Awaitable[_T]]) -> _T:
        """Run ``op`` on a fresh adapter that lives for this one operation only.

        A transport failure raises ``BrokerConnectionError`` and a malformed payload
        ``BrokerDataError``, never a crash.
        """

        async def _go() -> _T:
            async with RobinhoodMCPAdapter(
                token=self._token_provider(), token_provider=self._token_provider
            ) as adapter:
                return await op(adapter)

        try:
            return RobinhoodMCPAdapter.run_sync(_go())
        except httpx.HTTPError as exc:
            logger.exception(
                "robinhood_transport_failed", extra={"error": type(exc).__name__}, exc_info=None
            )
            raise BrokerConnectionError(
                "Robinhood could not be reached.", provider=_PROVIDER
            ) from None
        except (AttributeError, InvalidOperation, KeyError, TypeError, ValueError) as exc:
            logger.exception(
                "robinhood_payload_malformed", extra={"error": type(exc).__name__}, exc_info=None
            )
            raise BrokerDataError(
                "Robinhood returned a malformed payload.", provider=_PROVIDER
            ) from None

    def accounts(self) -> tuple[BrokerAccount, ...]:
        async def _op(adapter: RobinhoodMCPAdapter) -> tuple[BrokerAccount, ...]:
            return await self._accounts(adapter)

        return self._run(_op)

    def portfolio(self, account_id: str) -> PortfolioData:
        async def _op(adapter: RobinhoodMCPAdapter) -> PortfolioData:
            await self._require_account(adapter, account_id)
            return self._checked_portfolio(await adapter.fetch_portfolio(account_id), account_id)

        return self._run(_op)

    def orders(self, account_id: str) -> tuple[BrokerOrder, ...]:
        async def _op(adapter: RobinhoodMCPAdapter) -> tuple[BrokerOrder, ...]:
            await self._require_account(adapter, account_id)
            return tuple(await adapter.list_equity_orders(account_id))

        return self._run(_op)

    def quotes(self, symbols: Sequence[str]) -> dict[str, Decimal]:
        """Ask price per requested symbol; one the broker did not quote is absent.

        @raises BrokerTooManySymbolsError: more than ``VENUE_MAX_QUOTE_SYMBOLS``.
        @raises BrokerDataError: a quoted symbol is malformed or a price is not finite.
        """
        if len(symbols) > VENUE_MAX_QUOTE_SYMBOLS:
            raise BrokerTooManySymbolsError(
                f"At most {VENUE_MAX_QUOTE_SYMBOLS} symbols per quote request.",
                provider=_PROVIDER,
            )
        requested = frozenset(symbols)

        async def _op(adapter: RobinhoodMCPAdapter) -> dict[str, Decimal]:
            quoted = await adapter.get_equity_quotes(list(symbols))
            for symbol, price in quoted.items():
                self._require(_SYMBOL_RE.fullmatch(symbol), "Quote has a malformed symbol.")
                self._require(price.is_finite(), "Quote price is not finite.")
            return {symbol: price for symbol, price in quoted.items() if symbol in requested}

        return self._run(_op)

    @staticmethod
    def _require(condition: object, message: str) -> None:
        if not condition:
            raise BrokerDataError(message, provider=_PROVIDER)

    @classmethod
    def _checked_account(cls, account: BrokerAccount) -> BrokerAccount:
        cls._require(_ACCOUNT_ID_RE.fullmatch(account.account_id), "Account id is malformed.")
        cls._require(_ACCOUNT_TYPE_RE.fullmatch(account.account_type), "Account type is malformed.")
        return account

    @classmethod
    async def _accounts(cls, adapter: RobinhoodMCPAdapter) -> tuple[BrokerAccount, ...]:
        return tuple(cls._checked_account(a) for a in await adapter.fetch_accounts())

    @classmethod
    def _checked_portfolio(cls, data: PortfolioData, requested_id: str) -> PortfolioData:
        cls._checked_account(data.account)
        cls._require(data.account.account_id == requested_id, "Portfolio is for another account.")
        money: list[Optional[Decimal]] = [
            data.balance.total_value,
            data.balance.cash,
            data.balance.buying_power,
        ]
        for holding in data.holdings:
            cls._require(_SYMBOL_RE.fullmatch(holding.symbol), "Position has a malformed symbol.")
            money += [
                holding.quantity,
                holding.current_price,
                holding.average_cost,
                holding.market_value,
                holding.unrealized_pnl,
            ]
        cls._require(
            all(m is None or m.is_finite() for m in money), "Broker sent a non-finite number."
        )
        return data

    @classmethod
    async def _require_account(cls, adapter: RobinhoodMCPAdapter, account_id: str) -> None:
        known = {account.account_id for account in await cls._accounts(adapter)}
        if account_id not in known:
            raise BrokerAccountNotFoundError("Unknown account.", provider=_PROVIDER)
