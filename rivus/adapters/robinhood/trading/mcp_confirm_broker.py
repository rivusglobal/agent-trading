"""``RobinhoodConfirmBroker`` over the official Robinhood MCP adapter, for one user's credential.

Each call builds and closes its own adapter inside one event loop; a client is never shared across
loops.
The token comes from the one owner of Robinhood token refresh.
"""

from collections.abc import Awaitable, Callable
from decimal import Decimal
from typing import TypeVar

from rivus.adapters.robinhood.market_data_exchange import ORDER_TYPE_LIMIT
from rivus.adapters.robinhood.trading.constant import (
    ROBINHOOD_PREVIEW_TIME_IN_FORCE_KEY,
    ROBINHOOD_TIME_IN_FORCE_WIRE,
)
from rivus.adapters.robinhood.trading.listed_order import RobinhoodListedOrder
from rivus.adapters.robinhood.trading.mcp_adapter import RobinhoodMCPAdapter, answer_object
from rivus.adapters.robinhood.trading.order_status import (
    TERMINAL_STATUSES,
    normalize_order_response,
)
from rivus.adapters.robinhood.trading.types import RobinhoodOrderRequest
from rivus.core.contracts.types import ProposalTimeInForce
from rivus.core.infra.storage.json_value import JsonValue

_T = TypeVar("_T")


class RobinhoodMcpConfirmBroker:
    def __init__(self, token_provider: Callable[[], str]) -> None:
        self._token = token_provider

    async def _call(self, operation: Callable[[RobinhoodMCPAdapter], Awaitable[_T]]) -> _T:
        adapter = RobinhoodMCPAdapter(token=self._token(), token_provider=self._token)
        try:
            return await operation(adapter)
        finally:
            await adapter.close()

    def account_ids(self) -> tuple[str, ...]:
        accounts = RobinhoodMCPAdapter.run_sync(self._call(lambda a: a.fetch_accounts()))
        return tuple(account.account_id for account in accounts)

    def listed_orders(self, account_id: str) -> tuple[RobinhoodListedOrder, ...]:
        rows = RobinhoodMCPAdapter.run_sync(self._call(lambda a: a.get_equity_orders(account_id)))
        return tuple(RobinhoodListedOrder.from_row(answer_object(row, "order")) for row in rows)

    def holdings(self, account_id: str) -> dict[str, Decimal]:
        """Non-zero equity share quantities keyed by upper-case ticker symbol."""
        portfolio = RobinhoodMCPAdapter.run_sync(
            self._call(lambda a: a.fetch_portfolio(account_id))
        )
        return {
            holding.symbol.upper(): holding.quantity
            for holding in portfolio.holdings
            if holding.quantity != 0
        }

    def ask_price(self, symbol: str) -> Decimal | None:
        """Robinhood's ask for ``symbol``, or None when it quotes none (``get_equity_quotes``)."""
        quotes = RobinhoodMCPAdapter.run_sync(self._call(lambda a: a.get_equity_quotes([symbol])))
        ask = quotes[symbol] if symbol in quotes else None
        # NaN, the infinities, zero and negatives are no price to measure a limit against
        return ask if ask is not None and ask.is_finite() and ask > 0 else None

    def preview(
        self,
        symbol: str,
        side: str,
        quantity: int,
        limit_price: Decimal,
        *,
        account_id: str | None = None,
    ) -> JsonValue:
        """Robinhood's ``review_equity_order`` answer for a limit order, as the broker sent it.
        Calls ``review_equity_order`` only; nothing is placed."""
        request = RobinhoodOrderRequest(
            symbol=symbol,
            side=side,
            quantity=quantity,
            order_type=ORDER_TYPE_LIMIT,
            limit_price=limit_price,
            account_id=account_id,
        )
        return RobinhoodMCPAdapter.run_sync(self._call(lambda a: a.review_equity_order(request)))

    def previewed_time_in_force(
        self,
        symbol: str,
        side: str,
        quantity: int,
        limit_price: Decimal,
        *,
        account_id: str | None = None,
    ) -> ProposalTimeInForce | None:
        preview = answer_object(
            self.preview(symbol, side, quantity, limit_price, account_id=account_id), "preview"
        )
        stated = str(preview.get(ROBINHOOD_PREVIEW_TIME_IN_FORCE_KEY, "")).strip().lower()
        name = ROBINHOOD_TIME_IN_FORCE_WIRE.get(stated)
        return None if name is None else ProposalTimeInForce(name)

    def place(
        self,
        symbol: str,
        side: str,
        quantity: int,
        limit_price: Decimal,
        *,
        account_id: str | None = None,
    ) -> str | None:
        request = RobinhoodOrderRequest(
            symbol=symbol,
            side=side,
            quantity=quantity,
            order_type=ORDER_TYPE_LIMIT,
            limit_price=limit_price,
            account_id=account_id,
        )
        answer = RobinhoodMCPAdapter.run_sync(self._call(lambda a: a.place_equity_order(request)))
        return normalize_order_response(answer_object(answer, "placement answer")).vendor_order_id

    def cancel_order(self, vendor_order_id: str, *, account_id: str | None = None) -> bool:
        """Cancel one order strictly by its broker order id and confirm via read-back."""
        target_id = vendor_order_id.strip()
        if not target_id:
            raise ValueError("cancel_order requires a non-empty vendor_order_id")

        async def _cancel_and_read(adapter: RobinhoodMCPAdapter) -> bool:
            if account_id is not None:
                account_ids = [account_id]
            else:
                accounts = await adapter.fetch_accounts()
                account_ids = [acc.account_id for acc in accounts]
            if not account_ids:
                return False
            await adapter.cancel_equity_order(target_id)
            for acct_id in account_ids:
                rows = await adapter.get_equity_orders(acct_id)
                if not isinstance(rows, list):
                    continue
                for entry in rows:
                    row = answer_object(entry, "order")
                    row_id = str(row.get("id") or row.get("order_id") or "").strip()
                    if row_id == target_id:
                        return normalize_order_response(row).status in TERMINAL_STATUSES
            return False

        return RobinhoodMCPAdapter.run_sync(self._call(_cancel_and_read))
