"""Robinhood official MCP adapter.

Communicates with the Robinhood Agent MCP server at
``https://agent.robinhood.com/mcp/trading`` using Bearer token auth.
Each tool call is a JSON-RPC POST with ``method=tools/call``.
"""

import asyncio
import concurrent.futures
import re
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from http import HTTPStatus
from types import TracebackType
from typing import Any, Callable, Coroutine, Dict, List, Optional, TypeVar

import httpx

from rivus.adapters.local.brokers.models import (
    AccountBalance,
    BrokerAccount,
    BrokerOrder,
    Holding,
    PortfolioData,
)
from rivus.adapters.robinhood.trading.constant import VENUE_QUOTE_MAX_EXPONENT, VENUE_TEXT_MAX_CHARS
from rivus.adapters.robinhood.trading.types import RobinhoodOrderRequest
from rivus.core.infra.process.deployed_env import require_deployed_env_for
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.trading.brokers.errors import (
    BrokerAuthError,
    BrokerConnectionError,
    BrokerDataError,
    BrokerRateLimitError,
)

MCP_ENDPOINT = "https://agent.robinhood.com/mcp/trading"

# Order-response statuses that mean the order was NOT accepted for execution.
# place_equity_order can return HTTP 200 with one of these embedded in the body
# (e.g. a same-day trading restriction or a tradability rejection) — treat that
# the same as a hard failure rather than returning it as if it succeeded.
_REJECTED_ORDER_STATUSES = frozenset({"rejected", "failed"})
_T = TypeVar("_T")

# Broker-supplied identifiers (symbol, order id, side, type, state) must look like
# identifiers; anything else is free text and is refused rather than passed on.
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9_.\-]{1,64}")


class RobinhoodOrderRefusedError(BrokerConnectionError):
    """The server answered that it did not take the order: provably not placed, unlike a
    transport failure, which leaves the outcome unknown."""


class RobinhoodAnswerShapeError(AttributeError):
    """A Robinhood MCP answer that is not the JSON object its reader needs.

    Subclasses ``AttributeError`` so every existing handler up to the engine keeps its branch.
    """


def answer_object(answer: JsonValue, what: str) -> dict[str, JsonValue]:
    """``answer`` as a JSON object, or ``RobinhoodAnswerShapeError`` naming ``what`` it was."""
    if not isinstance(answer, dict):
        raise RobinhoodAnswerShapeError(
            f"Robinhood MCP {what} is not an object: {type(answer).__name__}"
        )
    return answer


def _field_text(value: JsonValue) -> str:
    """A string account field. Anything else is ``""``: no account id, type or name.

    Never raises, so a live engine does not depend on a field it does not read, and never
    ``str()``: that would turn a number into an id or a type the readers accept. The id's
    readers refuse ``""`` (engine boot, confirm send, read view).
    """
    if isinstance(value, str):
        return value
    return ""


class RobinhoodMCPAdapter:
    """Robinhood official MCP broker adapter."""

    def __init__(self, token: str, token_provider: Optional[Callable[[], str]] = None) -> None:
        """
        @param token: Bearer token for the Robinhood Agent MCP server.
                      Must be non-empty; raises BrokerAuthError otherwise.
        @param token_provider: Optional callable returning a fresh token. When
                      provided, ``_tool_envelope`` calls it before every request
                      instead of reusing ``token`` — the provider owns all
                      refresh/expiry logic (see
                      ``rivus.application.accounts.users.credentials.get_robinhood_access_token``).
                      Absent, this adapter never refreshes.
        """
        stripped = (token or "").strip()
        if not stripped:
            raise BrokerAuthError(
                "ROBINHOOD_AGENT_TOKEN is missing or empty. "
                "Obtain a token via Robinhood OAuth before using this adapter.",
                provider="robinhood_mcp",
            )
        self._token = stripped
        self._token_provider = token_provider
        self._http = httpx.AsyncClient(timeout=30.0)

    @property
    def provider_name(self) -> str:
        return "robinhood_mcp"

    async def _call_tool(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
    ) -> JsonValue:
        """The ``data`` field of the MCP result object (the envelope's ``result``, or the whole
        envelope when it has none), or that whole result object if ``data`` is absent.

        @raises RobinhoodAnswerShapeError: if the envelope's ``result`` is not an object."""
        envelope = await self._tool_envelope(tool_name, arguments)
        result = answer_object(envelope.get("result", envelope), f"{tool_name} result")
        return result.get("data", result)

    async def _tool_envelope(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
    ) -> dict[str, JsonValue]:
        """POST a single MCP tools/call to the Robinhood Agent server.

        Returns the JSON-RPC body.
        @raises RobinhoodAnswerShapeError: if the body is not an object.

        @param tool_name: Name of the MCP tool (e.g. ``get_accounts``).
        @param arguments: Optional key/value arguments for the tool.
        @raises BrokerConnectionError: on any HTTP 4xx/5xx response.
        @raises BrokerAuthError: if the token provider cannot produce a token.
        A ``token_provider`` is called before every request and owns refresh and expiry.
        """
        if self._token_provider is not None:
            self._token = self._token_provider()

        payload: Dict[str, Any] = {
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments or {},
            },
        }
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }

        try:
            resp = await self._http.post(MCP_ENDPOINT, json=payload, headers=headers)
        except httpx.ConnectError as exc:
            raise BrokerConnectionError(
                f"Failed to connect to Robinhood MCP server: {exc}",
                provider="robinhood_mcp",
            ) from exc
        except httpx.TimeoutException as exc:
            raise BrokerConnectionError(
                f"Request to Robinhood MCP server timed out: {exc}",
                provider="robinhood_mcp",
            ) from exc

        if resp.status_code in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN):
            raise BrokerAuthError(
                f"Robinhood MCP authentication failed (HTTP {resp.status_code}). "
                "Token may be expired — re-run OAuth onboarding.",
                provider="robinhood_mcp",
            )
        if resp.status_code == HTTPStatus.TOO_MANY_REQUESTS:
            raise BrokerRateLimitError(
                "Robinhood MCP rate limit exceeded.", provider="robinhood_mcp"
            )
        if resp.status_code >= HTTPStatus.BAD_REQUEST:
            # Truncate body to avoid leaking sensitive data into logs/trackers.
            safe_body = resp.text[:VENUE_TEXT_MAX_CHARS] if resp.text else ""
            raise BrokerConnectionError(
                f"Robinhood MCP server returned HTTP {resp.status_code}: {safe_body}",
                provider="robinhood_mcp",
            )

        try:
            body: JsonValue = resp.json()
        except Exception as exc:
            raise BrokerConnectionError(
                f"Robinhood MCP returned non-JSON response (HTTP {resp.status_code}): {exc}",
                provider="robinhood_mcp",
            ) from exc
        return answer_object(body, f"{tool_name} answer")

    def get_accounts(self) -> List[BrokerAccount]:
        """Return connected Robinhood accounts (sync wrapper over async).

        Routes through a thread pool when called from inside a running event
        loop (e.g. FastAPI route handler) to avoid the asyncio.run() restriction.
        """
        return self._run_async(self.fetch_accounts())

    def get_portfolio(self, account_id: str) -> PortfolioData:
        """Return portfolio data for the given account (sync wrapper over async)."""
        return self._run_async(self.fetch_portfolio(account_id))

    @staticmethod
    def _run_async(coro: Coroutine[Any, Any, _T]) -> _T:
        """Run an async coroutine from either a sync or async context."""
        try:
            asyncio.get_running_loop()
            # Already inside an event loop — run in a dedicated thread to avoid
            # the "asyncio.run() cannot be called from a running event loop" error.
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, coro).result()
        except RuntimeError:
            return asyncio.run(coro)

    @staticmethod
    def run_sync(coro: Coroutine[Any, Any, _T]) -> _T:
        """Run an async coroutine from either a sync or async context.

        An exception raised inside a running event loop propagates unchanged (``_run_async``
        differs).
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()

    async def fetch_accounts(self) -> List[BrokerAccount]:
        raw = await self._call_tool("get_accounts")
        if not isinstance(raw, list):
            raw = [raw]
        accounts: List[BrokerAccount] = []
        for entry in raw:
            item = answer_object(entry, "account")
            accounts.append(
                BrokerAccount(
                    account_id=_field_text(item.get("account_number", item.get("id", ""))),
                    account_name=_field_text(
                        item.get("account_name", item.get("name", "Robinhood"))
                    ),
                    brokerage_name="Robinhood",
                    account_type=_field_text(
                        item.get("account_type", item.get("type", "individual"))
                    ),
                    is_active=True,
                )
            )
        return accounts

    async def fetch_portfolio(self, account_id: str) -> PortfolioData:
        portfolio_raw, positions_envelope = await asyncio.gather(
            self._call_tool("get_portfolio", {"account_id": account_id}),
            self._tool_envelope("get_equity_positions", {"account_id": account_id}),
        )

        portfolio = answer_object(portfolio_raw, "portfolio")
        total_value = self._to_decimal(portfolio.get("equity", "0"))
        cash = self._to_decimal(portfolio.get("cash", "0"))
        buying_power = self._to_decimal(portfolio.get("buying_power", "0"))

        account = BrokerAccount(
            account_id=_field_text(portfolio.get("account_number", account_id)),
            account_name=_field_text(portfolio.get("account_name", "Robinhood")),
            brokerage_name="Robinhood",
            account_type=_field_text(portfolio.get("account_type", "individual")),
            is_active=True,
        )

        # An empty holdings list flattens the engine's book at startup, so an error is refused
        # wherever it sits (a JSON-RPC ``error`` beside a ``result``, an ``error`` inside the
        # result, any ``isError`` but false), with or without ``data``, and so is a ``data`` that
        # is not a list, or no ``data`` at all (a paged wrapper). An ``error`` of null is a
        # healthy answer's empty slot, not an error.
        positions_result = answer_object(
            positions_envelope.get("result", positions_envelope), "get_equity_positions result"
        )
        if (
            positions_envelope.get("error") is not None
            or positions_result.get("error") is not None
            or ("isError" in positions_result and positions_result["isError"] is not False)
        ):
            raise BrokerDataError(
                "Robinhood MCP get_equity_positions answered an error.",
                provider="robinhood_mcp",
            )
        positions_raw = positions_result.get("data", positions_result)
        if not isinstance(positions_raw, list):
            raise BrokerDataError(
                "Robinhood MCP get_equity_positions answer is not a list of positions: "
                f"{type(positions_raw).__name__}",
                provider="robinhood_mcp",
            )

        holdings: List[Holding] = []
        for pos in positions_raw:
            holding = self._parse_equity_position(answer_object(pos, "equity position"))
            if holding is not None:
                holdings.append(holding)

        return PortfolioData(
            account=account,
            balance=AccountBalance(
                total_value=total_value,
                cash=cash,
                buying_power=buying_power,
            ),
            holdings=holdings,
            fetched_at=datetime.now(timezone.utc),
        )

    def _parse_equity_position(self, pos: Dict[str, Any]) -> Optional[Holding]:
        """Map a single equity position dict to a Holding with asset_class='stock'.

        @raises BrokerDataError: when ``quantity`` is missing, not a finite number or negative, or
            a held position names no symbol: each would read as "not held" and flatten the book.
        """
        if "quantity" not in pos:
            raise BrokerDataError(
                "Equity position is missing required field quantity.", provider="robinhood_mcp"
            )
        try:
            quantity = Decimal(str(pos["quantity"]))
        except InvalidOperation as exc:
            raise BrokerDataError(
                "Equity position quantity is not numeric.", provider="robinhood_mcp"
            ) from exc
        if not quantity.is_finite():
            raise BrokerDataError(
                "Equity position quantity is not finite.", provider="robinhood_mcp"
            )
        if quantity < 0:
            raise BrokerDataError("Equity position quantity is negative.", provider="robinhood_mcp")
        if quantity == 0:
            return None

        symbol = pos.get("symbol", "")
        if not symbol:
            raise BrokerDataError(
                "Held equity position is missing required field symbol.",
                provider="robinhood_mcp",
            )

        name = pos.get("name", symbol)
        avg_cost = self._to_decimal_optional(pos.get("average_buy_price"))
        current_price = self._to_decimal(pos.get("current_price", "0"))
        market_value = quantity * current_price

        unrealized_pnl: Optional[Decimal] = None
        unrealized_pnl_pct: Optional[float] = None
        if avg_cost is not None and avg_cost > Decimal("0"):
            cost_basis = quantity * avg_cost
            unrealized_pnl = market_value - cost_basis
            if cost_basis > Decimal("0"):
                unrealized_pnl_pct = float(unrealized_pnl / cost_basis * 100)

        return Holding(
            symbol=symbol,
            name=name,
            quantity=quantity,
            current_price=current_price,
            average_cost=avg_cost,
            market_value=market_value,
            unrealized_pnl=unrealized_pnl,
            unrealized_pnl_pct=unrealized_pnl_pct,
            asset_class="stock",
        )

    async def get_equity_quotes(self, symbols: List[str]) -> Dict[str, Decimal]:
        """Fetch latest ask prices for up to 20 equity symbols.

        At most 20 symbols.
        """
        raw = await self._call_tool("get_equity_quotes", {"symbols": symbols})
        if not isinstance(raw, list):
            raw = [raw]
        quotes: Dict[str, Decimal] = {}
        for item in raw:
            if not isinstance(item, dict):
                raise BrokerDataError("Quote is not an object.", provider="robinhood_mcp")
            if "symbol" not in item:
                continue
            if not isinstance(item["symbol"], str):
                raise BrokerDataError("Quote symbol is not a string.", provider="robinhood_mcp")
            price = item.get("ask_price", item.get("price"))
            if price is None:
                raise BrokerDataError(
                    "Quote carries no ask_price or price.",
                    provider="robinhood_mcp",
                )
            try:
                value = Decimal(str(price))
            except InvalidOperation as exc:
                raise BrokerDataError(
                    "Quote has a non-numeric price.", provider="robinhood_mcp"
                ) from exc
            if abs(value.adjusted()) > VENUE_QUOTE_MAX_EXPONENT:
                raise BrokerDataError("Quote price is out of range.", provider="robinhood_mcp")
            quotes[item["symbol"]] = value
        return quotes

    async def get_equity_orders(self, account_id: str) -> List[JsonValue]:
        """Fetch open/recent equity orders for an account.

        Rows are returned raw, as sent: a reader checks each is an object.
        """
        raw = await self._call_tool("get_equity_orders", {"account_id": account_id})
        if not isinstance(raw, list):
            raw = [raw]
        return raw

    async def list_equity_orders(self, account_id: str) -> List[BrokerOrder]:
        """Open/recent equity orders as allowlisted ``BrokerOrder`` records.

        @raises BrokerDataError: when an order lacks a required field or carries a
            non-identifier value in an identifier field.
        """
        rows = await self.get_equity_orders(account_id)
        return [self._parse_order(answer_object(row, "order")) for row in rows]

    @classmethod
    def _parse_order(cls, row: Dict[str, Any]) -> BrokerOrder:
        def identifier(*keys: str) -> str:
            for key in keys:
                value = row.get(key)
                if value is not None:
                    text = str(value)
                    if not _IDENTIFIER_RE.fullmatch(text):
                        raise BrokerDataError(
                            f"Order field {key} is not an identifier.", provider="robinhood_mcp"
                        )
                    return text
            raise BrokerDataError(
                f"Order is missing required field {keys[0]}.", provider="robinhood_mcp"
            )

        def decimal(*keys: str) -> Optional[Decimal]:
            for key in keys:
                value = row.get(key)
                if value is not None:
                    try:
                        parsed = Decimal(str(value))
                    except InvalidOperation as exc:
                        raise BrokerDataError(
                            f"Order field {key} is not numeric.", provider="robinhood_mcp"
                        ) from exc
                    if not parsed.is_finite():
                        raise BrokerDataError(
                            f"Order field {key} is not finite.", provider="robinhood_mcp"
                        )
                    return parsed
            return None

        def timestamp(key: str) -> Optional[datetime]:
            value = row.get(key)
            if value is None:
                return None
            try:
                return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            except ValueError as exc:
                raise BrokerDataError(
                    f"Order field {key} is not a timestamp.", provider="robinhood_mcp"
                ) from exc

        quantity = decimal("quantity", "asset_quantity")
        if quantity is None:
            raise BrokerDataError(
                "Order is missing required field quantity.", provider="robinhood_mcp"
            )
        return BrokerOrder(
            order_id=identifier("id", "order_id"),
            symbol=identifier("symbol"),
            side=identifier("side"),
            order_type=identifier("type"),
            quantity=quantity,
            limit_price=decimal("price", "limit_price"),
            state=identifier("state", "status"),
            created_at=timestamp("created_at"),
            updated_at=timestamp("updated_at"),
        )

    async def check_tradability(self, symbol: str) -> bool:
        """Return True if the given symbol is currently tradable."""
        raw = await self._call_tool("get_equity_tradability", {"symbol": symbol})
        return bool(answer_object(raw, "tradability").get("tradable", False))

    async def review_equity_order(self, order: RobinhoodOrderRequest) -> JsonValue:
        """Preview an equity order without submitting it; ``limit_price`` is required for
        ``"limit"``. Returns the MCP server's preview as sent (fees, estimated price, etc.).
        When ``order.account_id`` is provided, it is sent so multi-account connections preview
        against the bound account rather than an implicit default.
        """
        return await self._call_tool("review_equity_order", order.to_wire_arguments())

    async def place_equity_order(self, order: RobinhoodOrderRequest) -> JsonValue:
        """Submit an equity order to Robinhood; ``limit_price`` is required for ``"limit"``.

        Returns the MCP server's answer as sent: the order object when well formed; each caller
        decides what an answer that is not an object means. @raises BrokerConnectionError: if the
        server reports the order as rejected/failed.

        When ``order.account_id`` is provided, it is included in the tool arguments (matching
        ``get_portfolio``, ``get_equity_positions`` and ``get_equity_orders``) so multi-account
        connections bind orders to the bot's declared account. Live-trading verification against
        a real multi-account Robinhood MCP server is required before opening live trading.

        No idempotency/client-order-id token is sent: the official ``place_equity_order`` tool
        schema documents none, so one is not fabricated. A retry after a network timeout can
        double-submit; callers needing retry safety must dedupe via ``review_equity_order`` +
        ``get_equity_orders``.
        """
        require_deployed_env_for("RobinhoodMCPAdapter.place_equity_order")
        raw = await self._call_tool("place_equity_order", order.to_wire_arguments())
        # Server can return HTTP 200 with a rejected order embedded in the body;
        # check explicitly so callers never treat a rejected order as placed.
        if isinstance(raw, dict):
            # An answer that names an order says one exists: its outcome is unclear, not refused.
            refusal = (
                BrokerConnectionError
                if raw.get("id") or raw.get("order_id")
                else RobinhoodOrderRefusedError
            )
            if raw.get("success") is False:
                raise refusal(
                    f"Robinhood MCP rejected order for {order.symbol}: "
                    f"{str(raw.get('error', 'unknown'))[:VENUE_TEXT_MAX_CHARS]}",
                    provider="robinhood_mcp",
                )
            status = raw.get("state", raw.get("status"))
            if isinstance(status, str) and status.lower() in _REJECTED_ORDER_STATUSES:
                reason = str(raw.get("error", raw.get("reject_reason", "no reason given")))
                raise refusal(
                    f"Robinhood MCP order for {order.symbol} was not accepted "
                    f"(status={status}): {reason[:VENUE_TEXT_MAX_CHARS]}",
                    provider="robinhood_mcp",
                )
        return raw

    async def cancel_equity_order(self, order_id: str) -> bool:
        """Cancel a pending equity order.

        @param order_id: The order identifier returned by place_equity_order.
        @returns: True when the server confirms cancellation.
        @raises BrokerConnectionError: if the server reports cancellation failure.
        """
        raw = await self._call_tool("cancel_equity_order", {"order_id": order_id})
        # Server must explicitly report success; treat missing/false as failure
        # so callers never assume the position is flat when it isn't.
        if isinstance(raw, dict) and raw.get("success") is False:
            raise BrokerConnectionError(
                f"Robinhood MCP failed to cancel order {order_id}: {raw.get('error', 'unknown')}",
                provider="robinhood_mcp",
            )
        return True

    async def search_equities(self, query: str) -> List[JsonValue]:
        """Search for equities by name or ticker."""
        raw = await self._call_tool("search", {"query": query})
        if not isinstance(raw, list):
            raw = [raw]
        return raw

    @staticmethod
    def _to_decimal(value: object) -> Decimal:
        if value is None:
            return Decimal("0")
        try:
            return Decimal(str(value))
        except (InvalidOperation, ValueError):
            return Decimal("0")

    @staticmethod
    def _to_decimal_optional(value: str | int | float | Decimal | None) -> Optional[Decimal]:
        if value is None:
            return None
        try:
            return Decimal(str(value))
        except (InvalidOperation, ValueError):
            return None

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._http.aclose()

    async def __aenter__(self) -> "RobinhoodMCPAdapter":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.close()
