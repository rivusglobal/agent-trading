"""What becomes of a Polymarket CLOB place-order: accepted, declined or held.

``settle_place`` decides; these tests drive the real adapter with a mocked CLOB client that
answers the post with real-shaped venue bodies and errors. Nothing reaches a venue.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest

from rivus.adapters.polymarket.trading.errors import PolymarketClobApiError
from rivus.adapters.polymarket.trading.exchange_adapter import (
    PolymarketExchangeAdapter,
    VenueHolding,
)
from rivus.adapters.polymarket.trading.gateway_port import GatewayMutationStatus
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.infra.failures.errors import CapturedCauseError
from rivus.core.trading.exchange import Order, OrderStatus
from rivus.core.trading.live.execution_engine import OrderStateUnknownError
from rivus.core.trading.live.state_records import InFlightOrder

YES = "yes-token-0000000000000000000000"
NO = "no-token-00000000000000000000000"
INST = "polymarket:settle"
ADAPTER_MODULE = "rivus.adapters.polymarket.trading.exchange_adapter"
VENUE_ID = "0x5f1e8b2c4d6a7e9f0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f3a"
VENUE_TEXT = "not enough balance / allowance"
LIMIT_BUY = Order(
    "o1", INST, SignalOrderType.LIMIT, "buy", Decimal("10.555"), limit_price=Decimal("0.4")
)


class _Spec:
    yes_token_id = YES
    no_token_id = NO
    tick_size = None
    neg_risk = None


def _api_error(status: int | None, message: str = VENUE_TEXT) -> Exception:
    return PolymarketClobApiError(status, message)


def _answers(body: object) -> Callable[[MagicMock], None]:
    return lambda client: setattr(client.post_order, "return_value", body)


def _raises(error: Exception) -> Callable[[MagicMock], None]:
    return lambda client: setattr(client.post_order, "side_effect", error)


def _adapter(
    monkeypatch: pytest.MonkeyPatch, post: Callable[[MagicMock], None]
) -> PolymarketExchangeAdapter:
    monkeypatch.setattr(f"{ADAPTER_MODULE}.require_deployed_env_for", lambda what: None)
    with patch(f"{ADAPTER_MODULE}.build_clob_client", return_value=MagicMock()):
        adapter = PolymarketExchangeAdapter(
            contract_specs=lambda: {INST: cast(Any, _Spec())},
            fee_rates=cast(Any, MagicMock()),
            unpriced_instruments=lambda: frozenset(),
        )
    adapter._holdings[INST] = VenueHolding(Decimal("0"), Decimal("0"))
    monkeypatch.setattr(adapter, "_pre_populate", lambda token, tick, neg_risk: None)
    adapter._min_order_size_by_token.update({YES: Decimal("5"), NO: Decimal("5")})
    client = cast(MagicMock, adapter._client)
    client.create_order.return_value = "signed"
    client.seeded_market.return_value = ("0.01", False)
    post(client)
    return adapter


UNREAD_ANSWERS = {
    "transport failure": _raises(_api_error(None, "ConnectTimeout")),
    "HTTP 500": _raises(_api_error(500)),
    "HTTP 502": _raises(_api_error(502)),
    "HTTP 408": _raises(_api_error(408)),
    "HTTP 409": _raises(_api_error(409)),
    "HTTP 425": _raises(_api_error(425)),
    "HTTP 429": _raises(_api_error(429)),
    "HTTP 499": _raises(_api_error(499)),
    "unexpected raise": _raises(RuntimeError("stream reset")),
    "200 body naming no order": _answers({"success": True, "status": "live"}),
    "200 body refusing with a blank id": _answers(
        {"success": False, "errorMsg": VENUE_TEXT, "orderID": ""}
    ),
    "200 body with a non-text id": _answers({"orderID": True}),
    "200 body with a whitespace id": _answers({"orderID": "  "}),
    "200 body with the integer id 0": _answers({"orderID": 0}),
    "200 body with an empty orderID and the integer id 0": _answers({"orderID": "", "id": 0}),
    "200 body with the integer orderID 0 and id 0": _answers({"orderID": 0, "id": 0}),
    "200 body naming the order under another key": _answers({"order_id": VENUE_ID}),
    "200 non-JSON body": _answers("<html>edge</html>"),
}
FAILED_POSTS = {
    "transport failure": "PolyApiException",
    "HTTP 500": "PolyApiException",
    "HTTP 429": "PolyApiException",
    "unexpected raise": "RuntimeError",
}


@pytest.mark.parametrize(
    ("key", "named", "tracked"),
    [
        ("orderID", VENUE_ID, VENUE_ID),
        ("id", VENUE_ID, VENUE_ID),
        ("orderID", 12345, "12345"),
        ("orderID", -5, "-5"),
        ("orderID", "0", "0"),
    ],
)
def test_an_order_the_post_names_is_accepted_and_tracked(
    monkeypatch: pytest.MonkeyPatch, key: str, named: object, tracked: str
) -> None:
    body = {"success": True, "errorMsg": "", key: named, "status": "live"}
    adapter = _adapter(monkeypatch, _answers(body))
    submission = adapter.submit_order(LIMIT_BUY)
    assert (submission.success, submission.exchange_order_id) == (True, tracked)
    assert adapter._orders["o1"].venue_order_id == tracked


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_a_definite_4xx_is_declined(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    adapter = _adapter(monkeypatch, _raises(_api_error(status)))
    submission = adapter.submit_order(LIMIT_BUY)
    assert (submission.success, submission.decline_reason, submission.error_message) == (
        False,
        OrderDeclineReason.VENUE_REJECTED,
        f"HTTP {status}: {VENUE_TEXT}",
    )
    assert "o1" not in adapter._orders


@pytest.mark.parametrize("post", UNREAD_ANSWERS.values(), ids=UNREAD_ANSWERS.keys())
def test_an_answer_that_names_no_order_is_held_never_declined(
    monkeypatch: pytest.MonkeyPatch, post: Callable[[MagicMock], None]
) -> None:
    adapter = _adapter(monkeypatch, post)
    with pytest.raises(OrderStateUnknownError) as held:
        adapter.submit_order(LIMIT_BUY)
    assert VENUE_TEXT not in str(held.value)
    assert cast(MagicMock, adapter._client).post_order.call_count == 1
    assert "o1" not in adapter._orders


@pytest.mark.parametrize("answer", FAILED_POSTS)
def test_a_held_post_failure_chains_only_its_type_and_frame(
    monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    adapter = _adapter(monkeypatch, UNREAD_ANSWERS[answer])
    with pytest.raises(OrderStateUnknownError) as held:
        adapter.submit_order(LIMIT_BUY)
    cause = held.value.__cause__
    assert isinstance(cause, CapturedCauseError)
    assert str(cause).startswith(f"{FAILED_POSTS[answer]} at ")
    assert held.value.__context__ is None


def test_a_refusing_body_is_held_even_when_a_listing_finds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A Polymarket body never proves nothing was placed, so a future lookup that lists nothing
    # must still hold it, never decline it.
    adapter = _adapter(
        monkeypatch, _answers({"success": False, "errorMsg": VENUE_TEXT, "orderID": ""})
    )
    monkeypatch.setattr(
        f"{ADAPTER_MODULE}._NoPlacementLookup.find_placed",
        lambda self, order, *, sent_at, deadline: (),
    )
    with pytest.raises(OrderStateUnknownError):
        adapter.submit_order(LIMIT_BUY)
    assert "o1" not in adapter._orders


@pytest.mark.parametrize(
    ("answer", "named"),
    [
        ("HTTP 500", "status=500"),
        ("unexpected raise", "RuntimeError"),
        ("200 body naming no order", "dict"),
        ("200 non-JSON body", "str"),
    ],
)
def test_a_held_order_names_what_the_post_answered(
    monkeypatch: pytest.MonkeyPatch, answer: str, named: str
) -> None:
    adapter = _adapter(monkeypatch, UNREAD_ANSWERS[answer])
    with pytest.raises(OrderStateUnknownError) as held:
        adapter.submit_order(LIMIT_BUY)
    assert named in str(held.value)


@pytest.mark.parametrize(
    ("status", "matched", "rest_gone"),
    [("MATCHED", "4", True), ("MATCHED", "10.55", True), ("LIVE", "4", False)],
)
def test_a_matched_order_has_nothing_left_that_works_also_when_its_fills_are_short(
    monkeypatch: pytest.MonkeyPatch, status: str, matched: str, rest_gone: bool
) -> None:
    adapter = _adapter(monkeypatch, _answers({"success": True, "orderID": VENUE_ID}))
    assert adapter.submit_order(LIMIT_BUY).success
    client = cast(MagicMock, adapter._client)
    client.get_order.return_value = {"status": status, "size_matched": matched}
    monkeypatch.setattr(adapter, "_average_fill_price", lambda tracked, filled: None)

    update = adapter.get_order_status("o1")

    assert update is not None
    assert (update.rest_gone, update.filled_quantity) == (rest_gone, Decimal(matched))


def _record(**fields: object) -> InFlightOrder:
    record = InFlightOrder(
        "o1",
        INST,
        "buy",
        Decimal("10.55"),
        False,
        sent_at=datetime.now(timezone.utc),
        limit_price=Decimal("0.4"),
        position_before=Decimal("0"),
        exchange_order_id=VENUE_ID,
    )
    return replace(record, **fields)


def _restarted(
    monkeypatch: pytest.MonkeyPatch, *, held: str = "0", open_orders: object = ()
) -> tuple[PolymarketExchangeAdapter, MagicMock]:
    """A new process whose venue does not know the order's number."""
    adapter = _adapter(monkeypatch, _answers({}))
    client = cast(MagicMock, adapter._client)
    client.get_order.side_effect = _api_error(404)
    client.get_open_orders.return_value = list(cast(Any, open_orders))
    holding = [] if held == "0" else [{"asset": YES, "size": held, "avgPrice": "0.4"}]
    monkeypatch.setattr(
        f"{ADAPTER_MODULE}.polymarket_positions.fetch_open_positions", lambda *a, **k: holding
    )
    return adapter, client


def _open_order(token_id: str) -> dict[str, str]:
    return {
        "id": "0xother",
        "asset_id": token_id,
        "side": "BUY",
        "price": "0.4",
        "original_size": "7",
    }


def test_the_order_number_is_reported_before_the_post(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _adapter(monkeypatch, _raises(RuntimeError("connection lost")))
    cast(MagicMock, adapter._client).order_number.return_value = VENUE_ID
    reported: list[tuple[str, str]] = []
    adapter.report_order_numbers(lambda ours, number: reported.append((ours, number)))

    with pytest.raises(OrderStateUnknownError):
        adapter.submit_order(LIMIT_BUY)

    assert reported == [("o1", VENUE_ID)]


def test_a_working_order_is_found_by_its_number_and_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, client = _restarted(monkeypatch)
    row = {
        "status": "LIVE",
        "size_matched": "0",
        "side": "BUY",
        "price": "0.4",
        "original_size": "10.55",
        "asset_id": YES,
    }
    client.get_order.side_effect = lambda number: dict(row)

    def cancel(payload: object) -> dict[str, object]:
        row["status"] = "CANCELED"
        return {"canceled": [VENUE_ID], "not_canceled": {}}

    client.cancel_order.side_effect = cancel

    found = adapter.recover_sent_order(_record())

    assert found is not None
    assert (found.status, found.filled_quantity) == (OrderStatus.CANCELLED, Decimal("0"))
    assert client.cancel_order.call_count == 1


def test_an_unknown_number_frees_an_entry_only_when_nothing_else_explains_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, client = _restarted(monkeypatch)
    with pytest.raises(OrderStateUnknownError):
        adapter.recover_sent_order(_record())
    assert adapter.get_order_by_client_id(INST, "o1") is None

    client.get_open_orders.return_value = [_open_order("elsewhere")]
    assert adapter.get_order_by_client_id(INST, "o1") is None
    client.get_open_orders.return_value = [_open_order(YES)]
    with pytest.raises(OrderStateUnknownError):
        adapter.get_order_by_client_id(INST, "o1")


@pytest.mark.parametrize(("held", "filled"), [("10.55", True), ("4", False)])
def test_the_holdings_explain_an_entry_only_by_its_exact_size(
    monkeypatch: pytest.MonkeyPatch, held: str, filled: bool
) -> None:
    adapter, _ = _restarted(monkeypatch, held=held)
    record = _record(exchange_order_id=None)
    if filled:
        found = adapter.recover_sent_order(record)
        assert found is not None and found.status is OrderStatus.FILLED
        (fill,) = adapter.get_fills("o1")
        assert (fill.quantity, fill.price) == (Decimal("10.55"), Decimal("0.4"))
    else:
        with pytest.raises(OrderStateUnknownError):
            adapter.recover_sent_order(record)
        with pytest.raises(OrderStateUnknownError):
            adapter.get_order_by_client_id(INST, "o1")


@pytest.mark.parametrize("held", ["100", "50"], ids=["holdings-lag", "holdings-moved"])
def test_an_exit_without_a_number_is_held_until_the_holdings_explain_it(
    monkeypatch: pytest.MonkeyPatch, held: str
) -> None:
    adapter, _ = _restarted(monkeypatch, held=held)
    record = _record(
        side="sell",
        reduce_only=True,
        quantity=Decimal("50"),
        position_before=Decimal("100"),
        exchange_order_id=None,
    )
    if held == "50":
        found = adapter.recover_sent_order(record)
        assert found is not None and found.status is OrderStatus.FILLED
    else:
        with pytest.raises(OrderStateUnknownError):
            adapter.recover_sent_order(record)
        adapter._holdings[INST] = VenueHolding(Decimal("100"), Decimal("0"))  # the start's read
        assert adapter.get_order_by_client_id(INST, "o1") is None, "aged reads may free it"


def test_an_open_order_in_the_bots_other_market_does_not_hold_this_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, client = _restarted(monkeypatch)
    other = _Spec()
    other.yes_token_id, other.no_token_id = "yes-of-the-other", "no-of-the-other"
    specs = {INST: cast(Any, _Spec()), "polymarket:other": cast(Any, other)}
    monkeypatch.setattr(adapter, "_contract_specs", lambda: specs)
    with pytest.raises(OrderStateUnknownError):
        adapter.recover_sent_order(_record())

    client.get_open_orders.return_value = [_open_order("yes-of-the-other")]
    assert adapter.get_order_by_client_id(INST, "o1") is None


@pytest.mark.parametrize("held", ["100", "50"], ids=["never-arrived", "filled"])
def test_an_order_the_gateway_never_answered_is_settled_within_the_run(
    monkeypatch: pytest.MonkeyPatch, held: str
) -> None:
    adapter, _ = _restarted(monkeypatch, held=held)
    adapter._holdings[INST] = VenueHolding(Decimal("100"), Decimal("0"))
    gateway = MagicMock()
    gateway.submit_mutation.return_value.status = GatewayMutationStatus.AMBIGUOUS
    gateway.read_open_orders.return_value.payload = []
    monkeypatch.setattr(adapter, "_mutation_gateway", gateway)
    sell = replace(LIMIT_BUY, side="sell", quantity=Decimal("50"), reduce_only=True)
    with pytest.raises(OrderStateUnknownError):
        adapter.submit_order(sell)

    found = adapter.get_order_by_client_id(INST, "o1")
    again = adapter.get_order_by_client_id(INST, "o1")

    filled = None if held == "100" else OrderStatus.FILLED
    assert [None if order is None else order.status for order in (found, again)] == [filled] * 2


def test_an_entry_the_gateway_never_answered_is_never_given_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _ = _restarted(monkeypatch)
    adapter._holdings[INST] = VenueHolding(Decimal("0"), Decimal("0"))
    with pytest.raises(OrderStateUnknownError):
        adapter.recover_sent_order(_record(exchange_order_id=None))

    with pytest.raises(OrderStateUnknownError):
        adapter.get_order_by_client_id(INST, "o1")


@pytest.mark.parametrize("seen", ["just-read", "not-read-yet"])
def test_the_fill_of_another_order_does_not_prove_this_one(
    monkeypatch: pytest.MonkeyPatch, seen: str
) -> None:
    """Both sell 50. The holdings moved by 50 because of the take-profit."""
    adapter, client = _restarted(monkeypatch, held="100")
    sell = {"side": "sell", "reduce_only": True, "quantity": Decimal("50")}
    adapter._holdings[INST] = VenueHolding(Decimal("100"), Decimal("0"))
    with pytest.raises(OrderStateUnknownError):
        adapter.recover_sent_order(
            _record(**sell, exchange_order_id=None, position_before=Decimal("100"))
        )
    if seen == "just-read":
        adapter._activity_at[INST] = time.monotonic()
    else:
        row = {"side": "SELL", "price": "0.4", "original_size": "50", "asset_id": YES}
        filled = row | {"status": "MATCHED", "size_matched": "50"}
        profit = _record(**sell, client_order_id="profit", exchange_order_id="0xprofit")
        adapter._sent_here.add("profit")
        adapter._orders["profit"] = adapter._recorded_state(profit, row)
        client.get_order.side_effect = lambda number: filled
        monkeypatch.setattr(adapter, "_fill_fee", lambda *args: Decimal("0"))
    monkeypatch.setattr(
        f"{ADAPTER_MODULE}.polymarket_positions.fetch_open_positions",
        lambda *a, **k: [{"asset": YES, "size": "50", "avgPrice": "0.4"}],
    )

    with pytest.raises(OrderStateUnknownError):
        adapter.get_order_by_client_id(INST, "o1")
    assert "o1" not in adapter._shown_by_holdings


@pytest.mark.parametrize("numbered", [True, False], ids=["number", "no-number"])
def test_one_move_of_the_holdings_proves_one_recovered_order(
    monkeypatch: pytest.MonkeyPatch, numbered: bool
) -> None:
    adapter, client = _restarted(monkeypatch, held="50")
    sell = {"side": "sell", "reduce_only": True, "quantity": Decimal("50")}
    exits = {**sell, "exchange_order_id": None, "position_before": Decimal("100")}
    if numbered:
        filled = {"status": "MATCHED", "size_matched": "50", "side": "SELL", "price": "0.4"}
        row = filled | {"original_size": "50", "asset_id": YES}
        client.get_order.side_effect = lambda number: row
    number = "0xprofit" if numbered else None
    profit = _record(**exits | {"client_order_id": "profit", "exchange_order_id": number})
    found = adapter.recover_sent_order(profit)
    assert found is not None and found.filled_quantity == Decimal("50")

    with pytest.raises(OrderStateUnknownError):
        adapter.recover_sent_order(_record(**exits))
    assert "o1" not in adapter._shown_by_holdings


def test_an_exit_the_venue_does_not_know_is_given_up(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, _ = _restarted(monkeypatch)
    assert adapter.recover_sent_order(_record(side="sell", reduce_only=True)) is None


@pytest.mark.parametrize(
    ("position_before", "start_yes", "polls", "expected_yes"),
    [
        (None, "100", ["50"], ["150"]),
        (Decimal("0"), "40", ["40", "100"], ["40", "100"]),
        (Decimal("0"), "40", ["100"], ["100"]),
        (Decimal("0"), "100", ["100"], ["100"]),
    ],
    ids=[
        "missing-baseline-records-post-startup-fill",
        "partial-at-start-then-post-startup-fill",
        "partial-at-start-polled-once-after-full-fill",
        "full-at-start-not-double-counted",
    ],
)
def test_recovered_order_fills_keep_holdings_accurate_across_startup(
    monkeypatch: pytest.MonkeyPatch,
    position_before: Decimal | None,
    start_yes: str,
    polls: list[str],
    expected_yes: list[str],
) -> None:
    adapter, client = _restarted(monkeypatch, held=start_yes)
    adapter._holdings[INST] = VenueHolding(Decimal(start_yes), Decimal("0"))
    row = {"side": "BUY", "price": "0.4", "original_size": "100", "asset_id": YES}
    record = _record(
        side="buy",
        quantity=Decimal("100"),
        exchange_order_id=VENUE_ID,
        position_before=position_before,
    )
    adapter._orders["o1"] = adapter._recorded_state(record, row)
    monkeypatch.setattr(adapter, "_fill_fee", lambda *args: Decimal("0"))
    monkeypatch.setattr(adapter, "_resolve_trades", lambda *args: None)

    seen_yes: list[str] = []
    for matched in polls:
        state = row | {"status": "MATCHED", "size_matched": matched}
        client.get_order.side_effect = lambda _number, payload=state: payload
        adapter.get_fills("o1")
        seen_yes.append(str(adapter._holdings[INST].yes_shares))

    assert seen_yes == expected_yes
