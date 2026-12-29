"""Signed READ-only Polymarket US REST client, api.polymarket.us.

The read lane of the venue client: the public book ``GET /v1/markets/{slug}/book`` and market
``GET /v1/market/slug/{slug}`` (gateway host, unsigned), ``GET /v1/orders/open``,
``GET /v1/order/{id}``, ``GET /v1/portfolio/positions``, ``GET /v1/account/balances``. It has no
POST method, so it cannot place or cancel an order; reads need no permit. The execution client
(``PolymarketUsRestClient``, the one door for orders) extends this class. A caller that only
reads (the broker connection test) imports this module, never the execution client, which
``tests/architecture/test_polymarket_us_execution_stays_unwired.py`` keeps unwired.

UNVERIFIED: the docs do not say whether the query string is part of the signed path. The path is
signed WITHOUT it and the query is sent as ``params``; if the venue signs the query, GETs with
params will answer 401 (a loud ``HTTPError``), never silently succeed.
HTTP 429 is retried with exponential backoff, at most ``POLYMARKET_US_MAX_ATTEMPTS`` requests, then
``PolymarketUsRateLimitError``; every attempt is signed with a fresh timestamp.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

import requests

from rivus.adapters.polymarket_us.errors import PolymarketUsRateLimitError
from rivus.adapters.polymarket_us.orders.order import PolymarketUsOrder
from rivus.adapters.polymarket_us.trading.constant import (
    POLYMARKET_US_API_BASE_URL,
    POLYMARKET_US_GATEWAY_BASE_URL,
    POLYMARKET_US_MAX_ATTEMPTS,
    POLYMARKET_US_RATE_LIMIT_BASE_BACKOFF_SECONDS,
    POLYMARKET_US_REQUEST_TIMEOUT_SECONDS,
    VENUE_US_HTTP_BAD_REQUEST,
    VENUE_US_HTTP_REDIRECT,
    VENUE_US_HTTP_TOO_MANY_REQUESTS,
    VENUE_US_MAX_POSITION_PAGES,
    VENUE_US_ORDER_ID_PATTERN,
    VENUE_US_PATH_BALANCES,
    VENUE_US_PATH_OPEN_ORDERS,
    VENUE_US_PATH_POSITIONS,
    VENUE_US_POSITIONS_PAGE_LIMIT,
)
from rivus.adapters.polymarket_us.trading.errors import PolymarketUsPaginationError
from rivus.adapters.polymarket_us.trading.request_signer import sign_request
from rivus.adapters.polymarket_us.trading.types import (
    PolymarketUsBalance,
    PolymarketUsMarketRules,
)
from rivus.adapters.polymarket_us.trading.wire import (
    amount,
    aware_time,
    checked_slug,
    json_object,
    optional_amount,
    signed_string_decimal,
)


@dataclass(frozen=True)
class PolymarketUsBook:
    """The price of every level of one market's book, as YES prices in USD (a resting NO buy at
    ``q`` is listed as a YES offer at ``1 - q``)."""

    bids: tuple[Decimal, ...]
    offers: tuple[Decimal, ...]

    @property
    def best_bid(self) -> Decimal | None:
        return max(self.bids, default=None)

    @property
    def best_offer(self) -> Decimal | None:
        return min(self.offers, default=None)


def _level_prices(book: Mapping[str, object], side: str) -> list[Decimal]:
    levels = book[side]
    if not isinstance(levels, list):
        raise TypeError(f"{side} must be a JSON array, got {type(levels).__name__}")
    return [amount(json_object(level, side)["px"]) for level in levels]


@dataclass(frozen=True)
class PolymarketUsPosition:
    """``net_position`` is in contracts: positive holds YES, negative holds NO."""

    slug: str
    net_position: Decimal
    cost: Decimal | None
    update_time: datetime

    @classmethod
    def from_json(cls, slug: str, raw: Mapping[str, object]) -> PolymarketUsPosition:
        return cls(
            slug=slug,
            net_position=signed_string_decimal(raw["netPositionDecimal"], "netPositionDecimal"),
            cost=optional_amount(raw, "cost"),
            update_time=aware_time(raw["updateTime"], "updateTime"),
        )


logger = logging.getLogger(__name__)

_ORDER_ID_RE = re.compile(VENUE_US_ORDER_ID_PATTERN)


def checked_order_id(order_id: str) -> str:
    if not _ORDER_ID_RE.fullmatch(order_id):
        raise ValueError(f"invalid Polymarket US order id {order_id!r}")
    return order_id


class PolymarketUsReadClient:
    """Authenticated read-only client; the secret is held privately and never rendered."""

    def __init__(
        self,
        session: requests.Session,
        clock_ms: Callable[[], int],
        key_id: str,
        secret_b64: str,
        base_url: str = POLYMARKET_US_API_BASE_URL,
    ) -> None:
        self._session = session
        self._clock_ms = clock_ms
        self._key_id = key_id
        self._secret_b64 = secret_b64
        self._base_url = base_url
        self._sleep: Callable[[float], None] = time.sleep

    def __repr__(self) -> str:
        return f"{type(self).__name__}(base_url={self._base_url!r})"

    def get_book(self, slug: str) -> PolymarketUsBook:
        path = f"/v1/markets/{checked_slug(slug)}/book"
        body = self._send(f"{POLYMARKET_US_GATEWAY_BASE_URL}{path}", path, None, dict)
        book = json_object(body["marketData"], "marketData")
        bids, offers = _level_prices(book, "bids"), _level_prices(book, "offers")
        return PolymarketUsBook(bids=tuple(bids), offers=tuple(offers))

    def get_market_rules(self, slug: str) -> PolymarketUsMarketRules:
        path = f"/v1/market/slug/{checked_slug(slug)}"
        body = self._send(f"{POLYMARKET_US_GATEWAY_BASE_URL}{path}", path, None, dict)
        return PolymarketUsMarketRules.from_json(json_object(body["market"], "market"))

    def get_open_orders(self, slugs: tuple[str, ...] = ()) -> tuple[PolymarketUsOrder, ...]:
        params = {"slugs": [checked_slug(s) for s in slugs]} if slugs else None
        body = self._get(VENUE_US_PATH_OPEN_ORDERS, params)
        return tuple(PolymarketUsOrder.from_json(o) for o in body["orders"])

    def get_order(self, order_id: str) -> PolymarketUsOrder:
        body = self._get(f"/v1/order/{checked_order_id(order_id)}", None)
        return PolymarketUsOrder.from_json(body["order"])

    def get_positions(self, market: str | None = None) -> tuple[PolymarketUsPosition, ...]:
        positions: list[PolymarketUsPosition] = []
        cursor: str | None = None
        for _ in range(VENUE_US_MAX_POSITION_PAGES):
            params: dict[str, Any] = {"limit": VENUE_US_POSITIONS_PAGE_LIMIT}
            if market is not None:
                params["market"] = checked_slug(market)
            if cursor is not None:
                params["cursor"] = cursor
            body = self._get(VENUE_US_PATH_POSITIONS, params)
            positions.extend(
                PolymarketUsPosition.from_json(slug, raw) for slug, raw in body["positions"].items()
            )
            eof = body["eof"]
            if not isinstance(eof, bool):
                raise TypeError(f"positions eof must be a JSON boolean, got {eof!r}")
            if eof:
                return tuple(positions)
            cursor = body["nextCursor"]
            if not isinstance(cursor, str) or not cursor:
                raise PolymarketUsPaginationError("positions page is not eof but has no nextCursor")
        raise PolymarketUsPaginationError(
            f"positions not exhausted after {VENUE_US_MAX_POSITION_PAGES} pages"
        )

    def get_balances(self) -> tuple[PolymarketUsBalance, ...]:
        body = self._get(VENUE_US_PATH_BALANCES, None)
        return tuple(PolymarketUsBalance.from_json(b) for b in body["balances"])

    def _headers(self, method: str, path: str) -> dict[str, str]:
        return sign_request(self._key_id, self._secret_b64, self._clock_ms(), method, path)

    def _get(self, path: str, params: Mapping[str, Any] | None) -> dict[str, Any]:
        return self._send(
            f"{self._base_url}{path}", path, params, lambda: self._headers("GET", path)
        )

    def _send(
        self,
        url: str,
        path: str,
        params: Mapping[str, Any] | None,
        headers: Callable[[], dict[str, str]],
    ) -> dict[str, Any]:
        for attempt in range(POLYMARKET_US_MAX_ATTEMPTS):
            response = self._session.get(
                url,
                params=params,
                headers=headers(),
                timeout=POLYMARKET_US_REQUEST_TIMEOUT_SECONDS,
                allow_redirects=False,
            )
            if response.status_code != VENUE_US_HTTP_TOO_MANY_REQUESTS:
                if VENUE_US_HTTP_REDIRECT <= response.status_code < VENUE_US_HTTP_BAD_REQUEST:
                    raise requests.HTTPError(
                        f"{path} answered unexpected redirect HTTP {response.status_code}",
                        response=response,
                    )
                response.raise_for_status()
                body: dict[str, Any] = response.json()
                return body
            delay = POLYMARKET_US_RATE_LIMIT_BASE_BACKOFF_SECONDS * 2**attempt
            logger.warning(
                "polymarket_us_rate_limited",
                extra={"path": path, "attempt": attempt + 1, "backoff_seconds": delay},
            )
            if attempt + 1 < POLYMARKET_US_MAX_ATTEMPTS:
                self._sleep(delay)
        raise PolymarketUsRateLimitError(
            f"{path} rate limited on all {POLYMARKET_US_MAX_ATTEMPTS} attempts"
        )
