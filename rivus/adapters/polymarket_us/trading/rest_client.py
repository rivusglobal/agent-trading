"""Signed, authenticated Polymarket US REST execution client, api.polymarket.us.

POST (create, cancel): one shot with a timeout, never retried. A create carries its request's
``Idempotency-Key``; only a stop sent again after a crash repeats one. A POST is definitely
not-landed only for a parsed 400/401 (``PolymarketUsOrderRejectedError``) and definitely landed only
for a 2xx with an order id; everything else (429, 5xx, other statuses, transport errors, unparseable
or id-less 2xx) is ``PolymarketUsAmbiguousPostError``. ``create_order`` needs a
``PolymarketUsLiveOrderPermit``; reads and cancel do not.
Endpoint shapes are from the docs; nothing was run against a real account.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from requests import Response

from rivus.adapters.polymarket_us.orders.errors import PolymarketUsOrderRejectedError
from rivus.adapters.polymarket_us.orders.request import PolymarketUsOrderRequest
from rivus.adapters.polymarket_us.orders.types import PolymarketUsOrderAck
from rivus.adapters.polymarket_us.trading.constant import (
    VENUE_US_HTTP_BAD_REQUEST,
    VENUE_US_HTTP_REDIRECT,
    VENUE_US_HTTP_UNAUTHORIZED,
    VENUE_US_IDEMPOTENCY_HEADER,
    VENUE_US_PATH_CREATE_ORDER,
    VENUE_US_POST_TIMEOUT_SECONDS,
    VENUE_US_REJECT_MESSAGE_MAX_CHARS,
)
from rivus.adapters.polymarket_us.trading.errors import (
    PolymarketUsAmbiguousPostError,
    PolymarketUsLiveOrdersDisabledError,
)
from rivus.adapters.polymarket_us.trading.live_order_permit import PolymarketUsLiveOrderPermit
from rivus.adapters.polymarket_us.trading.read_client import (
    PolymarketUsReadClient,
    checked_order_id,
)
from rivus.adapters.polymarket_us.trading.wire import checked_slug
from rivus.core.infra.failures.closed import attempt
from rivus.core.infra.process.deployed_env import require_deployed_env_for

logger = logging.getLogger(__name__)


class PolymarketUsRestClient(PolymarketUsReadClient):
    """Authenticated execution client: the reads plus the one order door (``create_order``)."""

    def create_order(
        self, order: PolymarketUsOrderRequest, *, permit: PolymarketUsLiveOrderPermit
    ) -> PolymarketUsOrderAck:
        require_deployed_env_for("PolymarketUsRestClient.create_order")
        if type(permit) is not PolymarketUsLiveOrderPermit:  # no subclass, no MagicMock(spec=)
            raise PolymarketUsLiveOrdersDisabledError(
                "Polymarket US create_order requires a PolymarketUsLiveOrderPermit"
            )
        data = self._post(
            VENUE_US_PATH_CREATE_ORDER,
            order.to_body(),
            {VENUE_US_IDEMPOTENCY_HEADER: order.idempotency_key},
        )
        if not isinstance(data, dict) or "id" not in data:
            raise PolymarketUsAmbiguousPostError("2xx response without an order id")
        order_id = data["id"]
        if not isinstance(order_id, str) or not order_id:
            raise PolymarketUsAmbiguousPostError("2xx response without an order id")
        logger.info(
            "polymarket_us_order_created",
            extra={"order_id": order_id, "market_slug": order.market_slug},
        )
        return PolymarketUsOrderAck(order_id=order_id)

    def cancel_order(self, order_id: str, market_slug: str) -> None:
        self._post(
            f"/v1/order/{checked_order_id(order_id)}/cancel",
            {"marketSlug": checked_slug(market_slug)},
            {},
        )

    def _post(self, path: str, body: Mapping[str, Any], extra: Mapping[str, str]) -> object:
        headers = {**self._headers("POST", path), **extra}
        # Any failure of the send is ambiguous: it may have reached the venue.
        sent = attempt(
            "polymarket_us_rest_client.post",
            lambda: self._session.post(
                f"{self._base_url}{path}",
                json=body,
                headers=headers,
                timeout=VENUE_US_POST_TIMEOUT_SECONDS,
                allow_redirects=False,
            ),
        )
        if sent.failure is not None:
            raise PolymarketUsAmbiguousPostError(sent.failure.error_type)
        response = sent.unwrap()
        status = response.status_code
        if status in (VENUE_US_HTTP_BAD_REQUEST, VENUE_US_HTTP_UNAUTHORIZED):
            raise PolymarketUsOrderRejectedError(status, self._reject_message(response))
        if status >= VENUE_US_HTTP_REDIRECT:
            raise PolymarketUsAmbiguousPostError(f"HTTP {status}")
        if not response.content:
            return None
        try:
            return response.json()
        except ValueError:
            raise PolymarketUsAmbiguousPostError("unparseable 2xx body") from None

    @staticmethod
    def _reject_message(response: Response) -> str:
        try:
            message = response.json()["message"]
        except (ValueError, KeyError, TypeError):
            raise PolymarketUsAmbiguousPostError(
                f"HTTP {response.status_code} with unparseable body"
            ) from None
        if not isinstance(message, str):
            raise PolymarketUsAmbiguousPostError(
                f"HTTP {response.status_code} with non-string message"
            )
        return message[:VENUE_US_REJECT_MESSAGE_MAX_CHARS]
