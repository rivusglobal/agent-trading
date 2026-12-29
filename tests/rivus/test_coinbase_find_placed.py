"""``CoinbaseExchangeAdapter`` place-order: the answer it reads and the listing it settles by.

``find_placed`` returns only the rows that carry our client id on the order's own product, each
flagged ``venue_failed`` exactly when Coinbase records it ``FAILED``. A row of another product,
or of another client id, is never ours: adopting it would track someone else's order.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

import pytest
import requests

from rivus.adapters.coinbase.exchange import (
    COINBASE_LIST_ORDERS_PATH,
    CoinbaseExchangeAdapter,
    _place_answer,
)
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.trading.exchange import Order
from rivus.core.trading.live.execution_engine import OrderStateUnknownError
from rivus.core.trading.live.place_settlement import ListedPlacement

CLIENT_ID = "client-1"
SENT_AT = datetime(2026, 12, 8, tzinfo=timezone.utc)
ORDER = Order(
    order_id=CLIENT_ID,
    instrument_id="coinbase_spot:BTC-USD",
    order_type=SignalOrderType.MARKET,
    side="buy",
    quantity=Decimal("0.5"),
)


def _row(order_id: str, *, client_id: str, product_id: str, status: str) -> dict[str, Any]:
    return {
        "order_id": order_id,
        "client_order_id": client_id,
        "product_id": product_id,
        "status": status,
    }


class _Venue(requests.Session):
    """A Coinbase that answers the order-list read with ``rows`` and the place POST with ``reply``
    (a response, or an exception to raise); every GET is kept in ``gets``."""

    def __init__(
        self, rows: list[dict[str, Any]], reply: requests.Response | Exception | None = None
    ) -> None:
        super().__init__()
        self._rows = rows
        self._reply = reply
        self.gets: list[tuple[str, dict[str, str]]] = []

    def get(
        self, url: str, *, params: dict[str, str] | None = None, **_kwargs: object
    ) -> requests.Response:
        self.gets.append((url, params or {}))
        if "/products/" in url:
            return _reply(200, {"base_increment": "0.00000001", "price_increment": "0.01"})
        if url.endswith(COINBASE_LIST_ORDERS_PATH):
            return _reply(200, {"orders": self._rows, "has_next": False, "cursor": ""})
        return _reply(200, {"fills": [], "cursor": ""})

    def post(self, url: str, **_kwargs: object) -> requests.Response:
        if isinstance(self._reply, Exception):
            raise self._reply
        assert self._reply is not None
        return self._reply

    def listing_reads(self) -> int:
        return sum(url.endswith(COINBASE_LIST_ORDERS_PATH) for url, _ in self.gets)


def _find(rows: list[dict[str, Any]]) -> list[ListedPlacement]:
    adapter = CoinbaseExchangeAdapter(token_provider=lambda: "t", http_client=_Venue(rows))
    return list(adapter.find_placed(ORDER, sent_at=SENT_AT, deadline=math.inf))


def test_only_rows_with_our_client_id_on_the_orders_product_are_listed() -> None:
    listed = _find(
        [
            _row("cb-other-product", client_id=CLIENT_ID, product_id="ETH-USD", status="OPEN"),
            _row("cb-other-client", client_id="client-2", product_id="BTC-USD", status="OPEN"),
            _row("cb-ours", client_id=CLIENT_ID, product_id="BTC-USD", status="OPEN"),
        ]
    )

    assert listed == [ListedPlacement("cb-ours", venue_failed=False)]


def test_a_row_is_venue_failed_exactly_when_coinbase_records_it_failed() -> None:
    for status, failed in {
        "FAILED": True,
        "OPEN": False,
        "FILLED": False,
        "CANCELLED": False,
    }.items():
        row = _row(f"cb-{status}", client_id=CLIENT_ID, product_id="BTC-USD", status=status)
        assert _find([row]) == [ListedPlacement(f"cb-{status}", venue_failed=failed)]


def test_the_listing_asks_for_the_orders_product_and_ends_by_the_deadline() -> None:
    venue = _Venue([])
    adapter = CoinbaseExchangeAdapter(token_provider=lambda: "t", http_client=venue)

    adapter.find_placed(ORDER, sent_at=SENT_AT, deadline=math.inf)
    assert venue.gets[-1][1]["product_ids"] == ["BTC-USD"]

    venue.gets.clear()
    with pytest.raises(requests.exceptions.Timeout):
        adapter.find_placed(ORDER, sent_at=SENT_AT, deadline=time.monotonic() - 1)
    assert venue.gets == []


def _reply(status: int, body: dict[str, Any]) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body).encode()
    return response


def test_a_place_answer_carries_the_http_status_the_venue_sent() -> None:
    accepted = _place_answer(
        _reply(201, {"success": True, "success_response": {"order_id": "cb-1"}})
    )
    refused = _place_answer(
        _reply(202, {"success": False, "error_response": {"error": "E", "message": "m"}})
    )
    unproven = _place_answer(_reply(203, {"success": True}))

    assert (accepted.venue_order_id, accepted.http_status) == ("cb-1", 201)
    assert (refused.refusal, refused.http_status) == ("E: m", 202)
    assert (unproven.venue_order_id, unproven.refusal, unproven.http_status) == (None, None, 203)


def _submit(
    reply: requests.Response | Exception, rows: list[dict[str, Any]] | None = None
) -> tuple[Any, _Venue, CoinbaseExchangeAdapter]:
    venue = _Venue(rows or [], reply)
    adapter = CoinbaseExchangeAdapter(token_provider=lambda: "t", http_client=venue)
    return adapter.submit_order(ORDER), venue, adapter


@pytest.fixture(autouse=True)
def _no_settle_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)


def test_an_accepted_order_is_tracked_under_its_venue_id() -> None:
    submission, venue, adapter = _submit(
        _reply(200, {"success": True, "success_response": {"order_id": "cb-1"}})
    )

    assert (submission.success, submission.exchange_order_id) == (True, "cb-1")
    assert venue.listing_reads() == 0
    adapter.get_fills(CLIENT_ID)
    assert venue.gets[-1][1] == {"order_ids": "cb-1"}


def test_a_definite_client_error_declines_without_a_listing_read() -> None:
    submission, venue, adapter = _submit(_reply(400, {"error": "INVALID_SIZE", "message": "bad"}))

    assert submission.success is False
    assert submission.decline_reason is OrderDeclineReason.VENUE_REJECTED
    assert venue.listing_reads() == 0
    assert adapter.get_fills(CLIENT_ID) == []
    assert not any(url.endswith("fills") for url, _ in venue.gets)


def test_a_server_error_adopts_the_order_the_listing_shows_and_tracks_it() -> None:
    row = _row("cb-late", client_id=CLIENT_ID, product_id="BTC-USD", status="OPEN")
    submission, venue, adapter = _submit(_reply(500, {}), [row])

    assert (submission.success, submission.exchange_order_id) == (True, "cb-late")
    adapter.get_fills(CLIENT_ID)
    assert venue.gets[-1][1] == {"order_ids": "cb-late"}


def test_a_server_error_with_the_order_failed_on_the_venue_declines() -> None:
    row = _row("cb-bad", client_id=CLIENT_ID, product_id="BTC-USD", status="FAILED")
    submission, _, adapter = _submit(_reply(500, {}), [row])

    assert submission.success is False
    assert submission.decline_reason is OrderDeclineReason.VENUE_REJECTED
    assert adapter.get_fills(CLIENT_ID) == []


def test_a_server_error_with_no_order_listed_holds_it_after_two_reads() -> None:
    venue = _Venue([], _reply(500, {}))
    adapter = CoinbaseExchangeAdapter(token_provider=lambda: "t", http_client=venue)

    with pytest.raises(OrderStateUnknownError):
        adapter.submit_order(ORDER)
    assert venue.listing_reads() == 2


def test_two_venue_orders_under_our_client_id_hold_it_rather_than_adopt_one() -> None:
    rows = [
        _row("cb-a", client_id=CLIENT_ID, product_id="BTC-USD", status="OPEN"),
        _row("cb-b", client_id=CLIENT_ID, product_id="BTC-USD", status="FAILED"),
    ]
    venue = _Venue(rows, _reply(500, {}))
    adapter = CoinbaseExchangeAdapter(token_provider=lambda: "t", http_client=venue)

    with pytest.raises(OrderStateUnknownError):
        adapter.submit_order(ORDER)
    assert adapter.get_fills(CLIENT_ID) == []


def test_a_read_timeout_is_held_not_declined() -> None:
    with pytest.raises(OrderStateUnknownError):
        _submit(requests.exceptions.ReadTimeout())


def test_a_connect_timeout_declines_as_unreachable_without_a_listing_read() -> None:
    submission, venue, _ = _submit(requests.exceptions.ConnectTimeout())

    assert submission.decline_reason is OrderDeclineReason.VENUE_UNREACHABLE
    assert venue.listing_reads() == 0


def test_an_explicit_refusal_declines_only_once_the_listing_shows_no_order() -> None:
    refusal = {"success": False, "error_response": {"error": "E", "message": "m"}}
    submission, venue, _ = _submit(_reply(200, refusal))

    assert submission.decline_reason is OrderDeclineReason.VENUE_REJECTED
    assert submission.error_message == "E: m"
    assert venue.listing_reads() == 2


def test_a_refusal_naming_an_order_or_without_a_code_is_not_a_refusal() -> None:
    body = {
        "success": False,
        "error_response": {"error": "E", "message": "m"},
        "order_id": "cb-9",
    }

    assert _place_answer(_reply(200, body)).refusal is None
    assert _place_answer(_reply(200, {**body, "order_id": ""})).refusal == "E: m"
    assert (
        _place_answer(
            _reply(200, {**body, "order_id": "", "error_response": {"error": "", "message": "m"}})
        ).refusal
        is None
    )


def test_a_blank_or_error_carrying_order_id_is_not_an_accepted_order() -> None:
    blank = _reply(200, {"success": True, "success_response": {"order_id": "  "}})
    with_error = _reply(
        200,
        {
            "success": True,
            "success_response": {"order_id": "cb-1"},
            "error_response": {"error": "E", "message": "m"},
        },
    )

    assert _place_answer(blank).venue_order_id is None
    assert _place_answer(with_error).venue_order_id is None
    assert _place_answer(_reply(200, {"success": False, "error_response": {}})).refusal is None


def test_an_unreadable_body_proves_nothing_and_keeps_the_text_as_cause() -> None:
    response = requests.Response()
    response.status_code = 200
    response._content = b"<html>gateway</html>"

    answer = _place_answer(response)

    assert (answer.venue_order_id, answer.refusal, answer.http_status) == (None, None, 200)
    assert "gateway" in answer.cause


def _two_orders() -> list[dict[str, Any]]:
    return [_row(f"cb-{n}", client_id=CLIENT_ID, product_id="BTC-USD", status="OPEN") for n in "ab"]


def test_a_held_place_names_what_the_venue_answered() -> None:
    server_error = _Venue(_two_orders(), _reply(500, {"detail": "venue-down"}))
    refusal = {"success": False, "error_response": {"error": "E", "message": "venue-said-no"}}
    refused = _Venue(_two_orders(), _reply(200, refusal))
    timed_out = _Venue(_two_orders(), requests.exceptions.ReadTimeout())
    for venue, said in (
        (server_error, "venue-down"),
        (refused, "venue-said-no"),
        (timed_out, "ReadTimeout"),
    ):
        adapter = CoinbaseExchangeAdapter(token_provider=lambda: "t", http_client=venue)
        with pytest.raises(OrderStateUnknownError, match=said):
            adapter.submit_order(ORDER)


def test_an_accepted_answer_keeps_the_http_status_as_cause() -> None:
    answer = _place_answer(_reply(201, {"success": True, "success_response": {"order_id": "c"}}))

    assert "201" in answer.cause


def test_the_listing_reads_the_product_of_the_order_it_settles() -> None:
    eth = Order(
        order_id=CLIENT_ID,
        instrument_id="coinbase_spot:ETH-USD",
        order_type=SignalOrderType.MARKET,
        side="buy",
        quantity=Decimal("1"),
    )
    venue = _Venue([_row("cb-eth", client_id=CLIENT_ID, product_id="ETH-USD", status="OPEN")])
    adapter = CoinbaseExchangeAdapter(token_provider=lambda: "t", http_client=venue)

    listed = adapter.find_placed(eth, sent_at=SENT_AT, deadline=math.inf)

    assert venue.gets[-1][1]["product_ids"] == ["ETH-USD"]
    assert list(listed) == [ListedPlacement("cb-eth", venue_failed=False)]


def test_the_settle_listing_is_told_when_the_place_was_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[datetime] = []

    def record(
        self: CoinbaseExchangeAdapter, order: Order, *, sent_at: datetime, deadline: float
    ) -> list[ListedPlacement]:
        sent.append(sent_at)
        return []

    monkeypatch.setattr(CoinbaseExchangeAdapter, "find_placed", record)
    before = datetime.now(timezone.utc)
    with pytest.raises(OrderStateUnknownError):
        _submit(_reply(500, {}))

    assert before <= sent[0] <= datetime.now(timezone.utc)
