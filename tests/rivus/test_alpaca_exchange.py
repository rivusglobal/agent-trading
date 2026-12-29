"""Alpaca order adapter: one POST per order, whole shares, long only, stable aggregate fills
booked once, also across a restart."""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, TypeAlias, cast
from urllib.parse import urlsplit

import pytest
import requests
from hypothesis import given
from hypothesis import strategies as st

from rivus.adapters.alpaca.constant import (
    ALPACA_ACCOUNT_PATH,
    ALPACA_CLIENT_ORDER_ID_MAX_LENGTH,
    ALPACA_OPEN_ORDERS_PAGE_LIMIT,
    ALPACA_ORDER_BY_CLIENT_ID_PATH,
    ALPACA_ORDERS_PATH,
    ALPACA_PENNY_TICK,
    ALPACA_POSITIONS_PATH,
    ALPACA_SUB_DOLLAR_TICK,
)
from rivus.adapters.alpaca.descriptor import (
    ALPACA_EQUITY,
    ALPACA_LIVE_DESCRIPTOR,
    ALPACA_LIVE_VENUE_ID,
    ALPACA_PAPER_DESCRIPTOR,
    ALPACA_PAPER_VENUE_ID,
    alpaca_venue_id,
)
from rivus.adapters.alpaca.live_wiring import ALPACA_LIVE_ADAPTER_POLICY
from rivus.adapters.alpaca.trading.exchange import (
    AlpacaAccountMismatchError,
    AlpacaApiError,
    AlpacaExchangeAdapter,
    AlpacaOwnerAccount,
    AlpacaShortingEnabledError,
    _ClientIdListing,
    alpaca_limit_price,
    alpaca_status,
)
from rivus.adapters.alpaca.types import AlpacaEnv
from rivus.adapters.alpaca.venue import AlpacaVenue
from rivus.adapters.local.brokers.trading_authorization import (
    TradingAuthorizationStore,
    TradingCaps,
)
from rivus.adapters.local.process.engine_egress_urls import venue_urls
from rivus.core.contracts.errors import RunnerError
from rivus.core.contracts.portfolio import Trade
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import (
    CeilingEnforcement,
    OrderDeclineReason,
    ProposalTimeInForce,
)
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import VenueDescriptor
from rivus.core.contracts.venue.types import CredentialOwner, VenueAssetClass
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.brokers.errors import TradingNotAuthorizedError
from rivus.core.trading.engine.account.equity_ceiling_gate import AccountEquityCeilingGate
from rivus.core.trading.engine.account_comparison import (
    AccountComparisonStatus,
    AccountComparisonTracker,
    FirstStartHoldingError,
    InstrumentAccountState,
)
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter, LiveAdapterPacing
from rivus.core.trading.engine.orders.admission import AllAdmissionGates, OrderAdmissionRequest
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.orders.types import MarketFillRequest
from rivus.core.trading.engine.portfolio.tracker import PortfolioTracker
from rivus.core.trading.engine.risk.pre_trade_limits import (
    PLATFORM_LIVE_ALLOWED_COLLATERAL,
    PreTradeLimits,
)
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.engine.venue.own_orders import own_order_tag
from rivus.core.trading.exchange import Order, OrderStatus
from rivus.core.trading.live.constant import PLACE_SETTLE_READS
from rivus.core.trading.live.execution_engine import ExecutionEngine, OrderStateUnknownError
from rivus.core.trading.live.state_records import InFlightOrder
from tests.support.trading_record_rows import TradingRecordRows

INSTRUMENT = "alpaca_equity:AAPL"
ACCOUNT_NUMBER = "PA3XYZ"
POSITION_PATH = "/v2/positions/AAPL"
Reply: TypeAlias = requests.Response | Exception


def _response(status: int, body: object = None) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = b"" if body is None else json.dumps(body).encode()
    return response


FINAL_STAMP = "2026-12-07T15:00:01.123456Z"
FINAL_FIELD = {
    "filled": "filled_at",
    "canceled": "canceled_at",
    "expired": "expired_at",
    "rejected": "failed_at",
}


def _order_row(
    *,
    status: str = "new",
    qty: str = "2",
    filled_qty: str = "0",
    side: str = "buy",
    stamped: bool = True,
) -> dict[str, object]:
    stamps: dict[str, str | None] = dict.fromkeys(FINAL_FIELD.values())
    if stamped and status in FINAL_FIELD:
        stamps[FINAL_FIELD[status]] = FINAL_STAMP
    return {
        **stamps,
        "id": "venue-1",
        "client_order_id": "client-1",
        "symbol": "AAPL",
        "side": side,
        "qty": qty,
        "limit_price": "100",
        "filled_qty": filled_qty,
        "filled_avg_price": "101.5" if filled_qty != "0" else None,
        "updated_at": "2026-12-07T15:00:09Z",
        "status": status,
    }


class FakeAlpaca(requests.Session):
    """Answers each (method, path) from its own queue and records every request."""

    def __init__(self, replies: Mapping[tuple[str, str], list[Reply]]) -> None:
        super().__init__()
        self.replies = {key: list(queue) for key, queue in replies.items()}
        self.calls: list[tuple[str, str, dict[str, str] | None]] = []
        self.kwargs: list[dict[str, object]] = []
        self.paths: list[tuple[str, str]] = []

    def request(self, method, url, *args, **kwargs):
        parts = urlsplit(url)
        self.calls.append((method, f"{parts.scheme}://{parts.netloc}", kwargs.get("json")))
        self.kwargs.append(kwargs)
        self.paths.append((method, parts.path))
        reply = self.replies[(method, parts.path)].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def count(self, method: str) -> int:
        return sum(1 for call in self.calls if call[0] == method)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _adapter(
    fake: FakeAlpaca,
    env: AlpacaEnv = AlpacaEnv.PAPER,
    clock: FakeClock | None = None,
    instruments: tuple[str, ...] = (INSTRUMENT,),
) -> AlpacaExchangeAdapter:
    return AlpacaExchangeAdapter(
        account=AlpacaOwnerAccount(
            env=env,
            access_token="fake-token",
            account_number=ACCOUNT_NUMBER,
            instrument_ids=instruments,
            admissions=(),
        ),
        http_client=fake,
        clock=clock or FakeClock(),
    )


def _order(
    *,
    side: str = "buy",
    quantity: str = "2",
    limit: str | None = "100",
    reduce_only: bool = False,
) -> Order:
    return Order(
        order_id="client-1",
        instrument_id=INSTRUMENT,
        order_type=SignalOrderType.LIMIT if limit else SignalOrderType.MARKET,
        side=side,
        quantity=Decimal(quantity),
        limit_price=Decimal(limit) if limit else None,
        reduce_only=reduce_only,
    )


@pytest.mark.parametrize(
    "answer",
    [
        requests.exceptions.ReadTimeout("no answer"),
        _response(500, {"message": "internal"}),
        _response(429, {"message": "too many requests"}),
        _response(200, {"status": "accepted"}),
        _response(200, {"id": "venue-9", "client_order_id": "someone-else"}),
        _response(200, {"id": " ", "client_order_id": "client-1"}),
    ],
)
def test_unclear_place_answer_is_posted_once_and_held(answer: Reply) -> None:
    fake = FakeAlpaca(
        {
            ("POST", ALPACA_ORDERS_PATH): [answer],
            ("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [_response(404), _response(404)],
        }
    )
    with pytest.raises(OrderStateUnknownError):
        _adapter(fake).submit_order(_order())
    assert fake.count("POST") == 1


def test_unclear_place_answer_adopts_the_order_listed_under_our_client_id() -> None:
    fake = FakeAlpaca(
        {
            ("POST", ALPACA_ORDERS_PATH): [_response(503)],
            ("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [_response(404), _response(200, _order_row())],
        }
    )
    submission = _adapter(fake).submit_order(_order())
    assert (submission.success, submission.exchange_order_id) == (True, "venue-1")
    assert fake.count("POST") == 1


def test_a_listed_order_of_another_size_is_held_not_adopted() -> None:
    fake = FakeAlpaca(
        {
            ("POST", ALPACA_ORDERS_PATH): [_response(502)],
            ("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [_response(200, _order_row(qty="7"))],
        }
    )
    with pytest.raises(OrderStateUnknownError):
        _adapter(fake).submit_order(_order())


def test_a_definite_refusal_declines_only_once_the_lookup_lists_nothing() -> None:
    refusal = {"code": 40310000, "message": "insufficient buying power"}
    fake = FakeAlpaca(
        {
            ("POST", ALPACA_ORDERS_PATH): [_response(403, refusal)],
            ("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [_response(404), _response(404)],
        }
    )
    submission = _adapter(fake).submit_order(_order())
    assert submission.decline_reason is OrderDeclineReason.VENUE_REJECTED
    assert (fake.count("POST"), fake.count("GET")) == (1, 2)


@pytest.mark.parametrize("status", [400, 403, 422])
def test_a_refusal_answering_a_duplicate_client_id_adopts_the_listed_order(status: int) -> None:
    duplicate = {"code": 40010001, "message": "client_order_id must be unique"}
    fake = FakeAlpaca(
        {
            ("POST", ALPACA_ORDERS_PATH): [_response(status, duplicate)],
            ("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [_response(200, _order_row())],
        }
    )
    submission = _adapter(fake).submit_order(_order())
    assert (submission.success, submission.exchange_order_id) == (True, "venue-1")
    assert fake.count("POST") == 1


def test_order_goes_out_in_whole_shares_on_the_price_grid_with_tif_day() -> None:
    accepted = _response(200, {"id": "venue-1", "client_order_id": "client-1"})
    fake = FakeAlpaca({("POST", ALPACA_ORDERS_PATH): [accepted]})
    submission = _adapter(fake).submit_order(_order(quantity="2.7", limit="123.456"))
    assert submission.exchange_order_id == "venue-1"
    assert fake.calls[0][2] == {
        "symbol": "AAPL",
        "qty": "2",
        "side": "buy",
        "time_in_force": "day",
        "client_order_id": "client-1",
        "type": "limit",
        "limit_price": "123.45",
    }


@given(
    price=st.decimals(min_value=Decimal("0.0001"), max_value=Decimal("100000"), places=6),
    side=st.sampled_from(["buy", "sell"]),
)
def test_limit_price_lands_on_the_grid_and_never_trades_worse(price: Decimal, side: str) -> None:
    tick = ALPACA_PENNY_TICK if price >= 1 else ALPACA_SUB_DOLLAR_TICK
    placed = alpaca_limit_price(price, side)
    assert placed % tick == 0
    assert abs(placed - price) < tick
    assert placed <= price if side == "buy" else placed >= price


def test_less_than_one_share_is_declined_unsent() -> None:
    fake = FakeAlpaca({})
    submission = _adapter(fake).submit_order(_order(quantity="0.9"))
    assert submission.decline_reason is OrderDeclineReason.QUANTITY_ROUNDS_TO_ZERO
    assert fake.calls == []


def test_a_sell_never_opens_a_short_and_reduce_only_caps_at_the_holding() -> None:
    held = _response(200, {"symbol": "AAPL", "qty": "3", "qty_available": "3", "side": "long"})
    accepted = _response(200, {"id": "venue-1", "client_order_id": "client-1"})
    fake = FakeAlpaca(
        {("GET", POSITION_PATH): [held, held], ("POST", ALPACA_ORDERS_PATH): [accepted]}
    )
    adapter = _adapter(fake)
    refused = adapter.submit_order(_order(side="sell", quantity="5"))
    assert refused.decline_reason is OrderDeclineReason.LOCAL_VALIDATION_FAILED
    assert fake.count("POST") == 0
    adapter.submit_order(_order(side="sell", quantity="5", reduce_only=True))
    sent = fake.calls[-1][2]
    assert sent is not None and sent["qty"] == "3"


def test_the_aggregate_fill_is_booked_once_final_under_a_stable_id() -> None:
    accepted = _response(200, {"id": "venue-1", "client_order_id": "client-1"})
    partial = _response(200, _order_row(status="partially_filled", filled_qty="1"))
    filled = _response(200, _order_row(status="filled", filled_qty="2"))
    fake = FakeAlpaca(
        {
            ("POST", ALPACA_ORDERS_PATH): [accepted],
            ("GET", f"{ALPACA_ORDERS_PATH}/venue-1"): [partial, filled, filled],
        }
    )
    adapter = _adapter(fake)
    adapter.submit_order(_order())
    assert adapter.get_fills("client-1") == []
    first, second = adapter.get_fills("client-1"), adapter.get_fills("client-1")
    assert first == second
    (fill,) = first
    assert (fill.fill_id, fill.quantity, fill.price, fill.fees) == (
        "venue-1:2",
        Decimal("2"),
        Decimal("101.5"),
        Decimal("0"),
    )
    assert fill.instrument_id == INSTRUMENT


@pytest.mark.parametrize(
    ("env", "host", "other_env"),
    [
        (AlpacaEnv.PAPER, "https://paper-api.alpaca.markets", AlpacaEnv.LIVE),
        (AlpacaEnv.LIVE, "https://api.alpaca.markets", AlpacaEnv.PAPER),
    ],
)
def test_each_env_talks_only_to_its_own_host(
    env: AlpacaEnv, host: str, other_env: AlpacaEnv
) -> None:
    accepted = _response(200, {"id": "venue-1", "client_order_id": "client-1"})
    fake = FakeAlpaca({("POST", ALPACA_ORDERS_PATH): [accepted]})
    _adapter(fake, env).submit_order(_order())
    assert [call[1] for call in fake.calls] == [host]
    assert venue_urls(VenueId(alpaca_venue_id(env))) == (host,)
    assert venue_urls(VenueId(alpaca_venue_id(other_env))) != (host,)


def _venue(env: AlpacaEnv, records: TradingRecordRows, tokens_read: list[str]) -> AlpacaVenue:
    def token_for_user(user_id: str) -> str:
        tokens_read.append(user_id)
        return "fake-token"

    return AlpacaVenue(
        env=env,
        token_for_user=token_for_user,
        authorization_store=TradingAuthorizationStore(lambda _user: records),
    )


def _admit(adapter: AlpacaExchangeAdapter, quantity: str) -> OrderDeclineReason | None:
    return adapter.order_admission.admit(
        OrderAdmissionRequest(
            instrument_id=INSTRUMENT,
            signed_quantity=Decimal(quantity),
            limit_price=Decimal("100"),
            mark_price=Decimal("100"),
            reduce_only=False,
            venue_position=Decimal("0"),
        )
    )


def test_paper_needs_no_live_enablement_and_live_refuses_before_reading_the_token() -> None:
    records, tokens_read = TradingRecordRows(), list[str]()
    paper = _venue(AlpacaEnv.PAPER, records, tokens_read).owner_account_execution(
        user_id="u1", instrument_ids=[INSTRUMENT], declared_account_id=ACCOUNT_NUMBER
    )
    assert _admit(paper, "1000") is None
    assert tokens_read == ["u1"]
    live = _venue(AlpacaEnv.LIVE, records, tokens_read)
    with pytest.raises(TradingNotAuthorizedError):
        live.owner_account_execution(
            user_id="u1", instrument_ids=[INSTRUMENT], declared_account_id=ACCOUNT_NUMBER
        )
    assert tokens_read == ["u1"]


def test_live_orders_are_gated_by_the_owners_own_caps() -> None:
    records, tokens_read = TradingRecordRows(), list[str]()
    store = TradingAuthorizationStore(lambda _user: records)
    store.record(
        "u1",
        ALPACA_LIVE_VENUE_ID,
        consent_version="v1",
        authorized_at="2026-12-13T00:00:00+00:00",
        caps=TradingCaps(max_order_notional=Decimal("500"), max_position_notional=Decimal("1000")),
    )
    live = _venue(AlpacaEnv.LIVE, records, tokens_read).owner_account_execution(
        user_id="u1", instrument_ids=[INSTRUMENT], declared_account_id=ACCOUNT_NUMBER
    )
    assert _admit(live, "5") is None
    assert _admit(live, "6") is OrderDeclineReason.ORDER_CAP_EXCEEDED


def test_a_revoked_live_owner_restarts_into_an_engine_that_only_exits() -> None:
    records, tokens_read = TradingRecordRows(), list[str]()
    store = TradingAuthorizationStore(lambda _user: records)
    store.record(
        "u1",
        ALPACA_LIVE_VENUE_ID,
        consent_version="v1",
        authorized_at="2026-12-13T00:00:00+00:00",
        caps=TradingCaps(max_order_notional=Decimal("500"), max_position_notional=Decimal("1000")),
    )
    store.revoke("u1", ALPACA_LIVE_VENUE_ID, revoked_at="2026-12-14T00:00:00+00:00")

    live = _venue(AlpacaEnv.LIVE, records, tokens_read).owner_account_execution(
        user_id="u1", instrument_ids=[INSTRUMENT], declared_account_id=ACCOUNT_NUMBER
    )

    assert _admit(live, "1") is OrderDeclineReason.TRADING_NOT_AUTHORIZED
    exit_request = OrderAdmissionRequest(
        instrument_id=INSTRUMENT,
        signed_quantity=Decimal("-5"),
        limit_price=None,
        mark_price=Decimal("100"),
        reduce_only=False,
        venue_position=Decimal("5"),
    )
    assert live.order_admission.admit(exit_request) is None


def test_an_undeclared_account_is_refused_before_the_token_is_read() -> None:
    records, tokens_read = TradingRecordRows(), list[str]()
    with pytest.raises(RunnerError):
        _venue(AlpacaEnv.PAPER, records, tokens_read).owner_account_execution(
            user_id="u1", instrument_ids=[INSTRUMENT], declared_account_id=None
        )
    assert tokens_read == []


def test_account_snapshot_is_equity_and_gross_long_plus_short() -> None:
    account = {
        "equity": "1000.5",
        "long_market_value": "600",
        "short_market_value": "-150",
        "shorting_enabled": False,
    }
    fake = FakeAlpaca({("GET", "/v2/account"): [_response(200, account)]})
    snapshot = _adapter(fake).read_account_snapshot()
    assert (snapshot.equity, snapshot.gross_exposure) == (Decimal("1000.5"), Decimal("750"))


def test_shorting_turned_on_mid_run_refuses_new_risk_through_the_equity_gate() -> None:
    account = {
        "equity": "100000",
        "long_market_value": "0",
        "short_market_value": "0",
        "shorting_enabled": True,
    }
    fake = FakeAlpaca({("GET", "/v2/account"): [_response(200, account), _response(200, account)]})
    adapter = _adapter(fake)
    with pytest.raises(AlpacaShortingEnabledError):
        adapter.read_account_snapshot()
    limits = PreTradeLimits(
        max_gross_leverage=Decimal("1"),
        instrument_cost_cap_pct=None,
        cash_floor=Decimal("0"),
        collateral=PLATFORM_LIVE_ALLOWED_COLLATERAL,
    )
    gate = AccountEquityCeilingGate(VenueId(ALPACA_LIVE_VENUE_ID), limits, adapter)

    entry = OrderAdmissionRequest(
        INSTRUMENT, Decimal("1"), None, Decimal("100"), False, Decimal("0")
    )
    exit_ = OrderAdmissionRequest(
        INSTRUMENT, Decimal("-1"), None, Decimal("100"), False, Decimal("5")
    )
    assert gate.admit(entry) is OrderDeclineReason.ACCOUNT_EQUITY_UNAVAILABLE
    assert gate.admit(exit_) is None


DOCUMENTED_STATUSES = (
    "new",
    "partially_filled",
    "filled",
    "done_for_day",
    "canceled",
    "expired",
    "replaced",
    "pending_cancel",
    "pending_replace",
    "accepted",
    "pending_new",
    "accepted_for_bidding",
    "pending_review",
    "stopped",
    "rejected",
    "suspended",
    "calculated",
    "held",
)
FINAL = {OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.EXPIRED, OrderStatus.REJECTED}


@pytest.mark.parametrize("status", [s for s in DOCUMENTED_STATUSES if s != "replaced"])
def test_only_the_four_documented_end_states_are_final(status: str) -> None:
    assert (alpaca_status(status) in FINAL) == (status in FINAL_FIELD)


def test_replaced_and_an_undocumented_status_raise() -> None:
    for status in ("replaced", "unheard_of"):
        with pytest.raises(AlpacaApiError):
            alpaca_status(status)


def _filled_adapter(row: dict[str, object]) -> AlpacaExchangeAdapter:
    accepted = _response(200, {"id": "venue-1", "client_order_id": "client-1"})
    fake = FakeAlpaca(
        {
            ("POST", ALPACA_ORDERS_PATH): [accepted],
            ("GET", f"{ALPACA_ORDERS_PATH}/venue-1"): [_response(200, row)],
        }
    )
    adapter = _adapter(fake)
    adapter.submit_order(_order())
    return adapter


def test_a_part_filled_cancel_books_its_fill_at_the_cancel_time() -> None:
    adapter = _filled_adapter(_order_row(status="canceled", filled_qty="1"))
    (fill,) = adapter.get_fills("client-1")
    assert (fill.quantity, fill.timestamp) == (
        Decimal("1"),
        datetime(2026, 12, 7, 15, 0, 1, 123456, tzinfo=timezone.utc),
    )


def test_a_final_order_without_its_end_time_raises_instead_of_borrowing_another() -> None:
    adapter = _filled_adapter(_order_row(status="filled", filled_qty="2", stamped=False))
    with pytest.raises(AlpacaApiError):
        adapter.get_fills("client-1")


ACCEPTED = {"id": "venue-1", "client_order_id": "client-1"}
ACCOUNT = {
    "equity": "10",
    "long_market_value": "0",
    "short_market_value": "0",
    "shorting_enabled": False,
}
ACCOUNT_PATH = ("GET", "/v2/account")
NO_SHORTING = {**ACCOUNT, "account_number": ACCOUNT_NUMBER}
POSITIONS_PATH = ("GET", "/v2/positions")


def _position(symbol: str, qty: str, side: str) -> dict[str, str]:
    return {
        "symbol": symbol,
        "qty": qty,
        "side": side,
        "avg_entry_price": "100",
        "current_price": "102",
    }


def test_positions_are_signed_and_only_for_bound_nonflat_tickers() -> None:
    held = [
        _position("AAPL", "3", "long"),
        _position("TSLA", "4", "short"),
        _position("NVDA", "0", "long"),
        _position("MSFT", "2", "long"),
    ]
    fake = FakeAlpaca(
        {("GET", ALPACA_ORDERS_PATH): [_response(200, [])], POSITIONS_PATH: [_response(200, held)]}
    )
    adapter = _adapter(fake)
    adapter.get_pending_orders([INSTRUMENT, "alpaca_equity:TSLA", "alpaca_equity:NVDA"])
    positions = adapter.get_positions()
    assert {key: held.quantity for key, held in positions.items()} == {
        INSTRUMENT: Decimal("3"),
        "alpaca_equity:TSLA": Decimal("-4"),
    }


def test_pending_orders_keep_only_asked_tickers() -> None:
    def row(symbol: str, limit: str | None) -> dict[str, str | None]:
        return {
            "symbol": symbol,
            "id": f"o-{symbol}",
            "client_order_id": "c",
            "side": "buy",
            "qty": "2",
            "limit_price": limit,
        }

    rows = [row("AAPL", "100"), {**row("AAPL", None), "id": "o-2"}, row("MSFT", "5")]
    fake = FakeAlpaca({("GET", ALPACA_ORDERS_PATH): [_response(200, rows)]})
    adapter = _adapter(fake)
    assert [
        (order.instrument_id, order.price) for order in adapter.get_pending_orders([INSTRUMENT])
    ] == [
        (INSTRUMENT, "100"),
        (INSTRUMENT, ""),
    ]


@pytest.mark.parametrize(("page_ids", "reads"), [([0, 0], 2), (list(range(10)), 10)])
def test_an_open_order_list_without_a_provable_end_raises(page_ids: list[int], reads: int) -> None:
    """A full page that brings no new order, or ten full pages."""

    def page(number: int) -> requests.Response:
        row = {"symbol": "MSFT", "client_order_id": "c", "submitted_at": "2025-01-06T18:00:03.1Z"}
        rows = [{**row, "id": f"{number}-{n}"} for n in range(ALPACA_OPEN_ORDERS_PAGE_LIMIT)]
        return _response(200, rows)

    fake = FakeAlpaca({("GET", ALPACA_ORDERS_PATH): list(map(page, page_ids))})
    text = "Your Alpaca account has too many open orders to check. Cancel some, then start again."
    with pytest.raises(AlpacaApiError, match=re.escape(text)):
        _adapter(fake).get_pending_orders([INSTRUMENT])
    assert fake.count("GET") == reads


def test_a_refusal_reads_the_same_for_every_order() -> None:
    def refused(order: str, **more: str) -> str | None:
        body = {"code": 40310000, "message": "insufficient qty", "related_orders": [order], **more}
        fake = FakeAlpaca(
            {
                ("POST", ALPACA_ORDERS_PATH): [_response(403, body)],
                ("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [_response(404)] * 5,
            }
        )
        return _adapter(fake).submit_order(_order()).error_message

    assert refused("a") == refused("b") == "HTTP 403: code 40310000: insufficient qty"
    cause = "opposite side market/stop order exists"
    assert refused("a", reject_reason=cause) == refused("b", reject_reason=cause)
    assert refused("a", reject_reason=cause) == f"{refused('a')} ({cause})"


def test_cancel_is_true_only_on_the_venues_204_and_needs_a_tracked_order() -> None:
    fake = FakeAlpaca(
        {
            ("POST", ALPACA_ORDERS_PATH): [_response(200, ACCEPTED)],
            ("DELETE", f"{ALPACA_ORDERS_PATH}/venue-1"): [_response(204), _response(200)],
            ("DELETE", f"{ALPACA_ORDERS_PATH}/venue-2"): [_response(204)],
        }
    )
    adapter = _adapter(fake)
    assert adapter.cancel_order("client-1") is False
    adapter.submit_order(_order())
    assert adapter.cancel_order("client-1") is True
    assert adapter.cancel_order("client-1") is False
    assert adapter.cancel_venue_order(INSTRUMENT, "venue-2") is True
    assert fake.count("DELETE") == 3


def test_a_connect_failure_that_sent_nothing_is_declined_unreachable() -> None:
    fake = FakeAlpaca({("POST", ALPACA_ORDERS_PATH): [requests.exceptions.ConnectTimeout("slow")]})
    submission = _adapter(fake).submit_order(_order())
    assert submission.decline_reason is OrderDeclineReason.VENUE_UNREACHABLE
    assert fake.calls[0][0] == "POST" and len(fake.calls) == 1


def test_two_instruments_on_one_ticker_are_declined() -> None:
    fake = FakeAlpaca({("POST", ALPACA_ORDERS_PATH): [_response(200, ACCEPTED)]})
    adapter = _adapter(fake)
    assert adapter.submit_order(_order()).success
    other = Order(
        "client-2",
        "polygon_equity:AAPL",
        SignalOrderType.MARKET,
        "buy",
        Decimal("1"),
        reduce_only=False,
    )
    declined = adapter.submit_order(other)
    assert declined.decline_reason is OrderDeclineReason.LOCAL_VALIDATION_FAILED
    assert fake.count("POST") == 1


def test_an_order_recovered_by_client_id_is_tracked_and_part_filled_when_open_with_fills() -> None:
    fake = FakeAlpaca(
        {
            ("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [
                _response(404),
                _response(200, _order_row(filled_qty="1")),
                _response(200, {**_order_row(), "symbol": "MSFT"}),
            ],
            ("GET", f"{ALPACA_ORDERS_PATH}/venue-1"): [_response(200, _order_row(filled_qty="1"))],
        }
    )
    adapter = _adapter(fake)
    assert adapter.get_order_by_client_id(INSTRUMENT, "client-1") is None
    recovered = adapter.get_order_by_client_id(INSTRUMENT, "client-1")
    assert recovered is not None
    assert (recovered.exchange_order_id, recovered.quantity, recovered.filled_quantity) == (
        "venue-1",
        Decimal("2"),
        Decimal("1"),
    )
    assert recovered.status is OrderStatus.PARTIALLY_FILLED
    update = adapter.get_order_status("client-1")
    assert update is not None and update.average_fill_price == Decimal("101.5")
    with pytest.raises(AlpacaApiError):
        adapter.get_order_by_client_id(INSTRUMENT, "client-1")


def test_an_order_listed_as_rejected_is_declined() -> None:
    fake = FakeAlpaca(
        {
            ("POST", ALPACA_ORDERS_PATH): [_response(503)],
            ("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [
                _response(200, _order_row(status="rejected"))
            ],
        }
    )
    submission = _adapter(fake).submit_order(_order())
    assert submission.decline_reason is OrderDeclineReason.VENUE_REJECTED
    assert fake.count("POST") == 1


def test_a_reduce_only_buy_is_declined_and_a_market_order_carries_no_price() -> None:
    fake = FakeAlpaca({("POST", ALPACA_ORDERS_PATH): [_response(200, ACCEPTED)]})
    adapter = _adapter(fake)
    declined = adapter.submit_order(_order(reduce_only=True))
    assert declined.decline_reason is OrderDeclineReason.LOCAL_VALIDATION_FAILED
    assert fake.calls == []
    adapter.submit_order(_order(limit=None))
    sent = fake.calls[0][2]
    assert sent is not None and sent["type"] == "market" and "limit_price" not in sent


def test_a_cancelled_order_with_no_fill_books_nothing() -> None:
    adapter = _filled_adapter(_order_row(status="canceled", filled_qty="0"))
    assert adapter.get_fills("client-1") == []


def test_an_overlong_client_order_id_is_declined_unsent() -> None:
    fake = FakeAlpaca({})
    long_id = Order("x" * 129, INSTRUMENT, SignalOrderType.MARKET, "buy", Decimal("1"))
    declined = _adapter(fake).submit_order(long_id)
    assert declined.decline_reason is OrderDeclineReason.LOCAL_VALIDATION_FAILED
    assert fake.calls == []


def test_reads_retry_a_429_5xx_or_timeout_honouring_retry_after_then_give_up() -> None:
    throttled = _response(429)
    throttled.headers["Retry-After"] = "7"
    clock = FakeClock()
    fake = FakeAlpaca({ACCOUNT_PATH: [throttled, _response(503), _response(200, ACCOUNT)]})
    assert _adapter(fake, clock=clock).read_account_snapshot().equity == Decimal("10")
    assert clock.now == 7 + 2
    slow = FakeAlpaca(
        {ACCOUNT_PATH: [requests.exceptions.ReadTimeout("slow"), _response(200, ACCOUNT)]}
    )
    assert _adapter(slow).read_account_snapshot().equity == Decimal("10")
    exhausted = FakeAlpaca({ACCOUNT_PATH: [_response(503)] * 3})
    with pytest.raises(AlpacaApiError):
        _adapter(exhausted).read_account_snapshot()
    timed_out = FakeAlpaca({ACCOUNT_PATH: [requests.exceptions.ReadTimeout("slow")] * 3})
    with pytest.raises(requests.exceptions.ReadTimeout):
        _adapter(timed_out).read_account_snapshot()
    refused = FakeAlpaca({ACCOUNT_PATH: [_response(401)]})
    with pytest.raises(AlpacaApiError) as caught:
        _adapter(refused).read_account_snapshot()
    assert caught.value.status_code == 401


def test_the_lookup_is_not_made_after_the_settle_deadline() -> None:
    adapter = _adapter(FakeAlpaca({}))
    listing = _ClientIdListing(adapter, {"symbol": "AAPL", "side": "buy", "qty": "2"})
    with pytest.raises(TimeoutError):
        listing.find_placed(_order(), sent_at=datetime.now(timezone.utc), deadline=-1.0)


def test_units_are_whole_shares_and_limit_orders_rest_for_the_day() -> None:
    adapter = _adapter(FakeAlpaca({}))
    assert adapter.unplaceable_below(INSTRUMENT) == Decimal("1")
    assert adapter.limit_time_in_force(INSTRUMENT) is ProposalTimeInForce.DAY


def test_startup_cancels_stale_orders_then_seeds_held_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENGINE_ID", "engine-1")
    stale = {
        "symbol": "AAPL",
        "id": "o1",
        "client_order_id": f"{own_order_tag()}old",
        "side": "buy",
        "qty": "2",
        "limit_price": "99",
    }
    fake = FakeAlpaca(
        {
            ACCOUNT_PATH: [_response(200, NO_SHORTING)],
            ("GET", ALPACA_ORDERS_PATH): [_response(200, [stale]), _response(200, [])],
            ("DELETE", f"{ALPACA_ORDERS_PATH}/o1"): [_response(204)],
            POSITIONS_PATH: [_response(200, [_position("AAPL", "3", "long")])],
        }
    )
    # Cancelling own stale order marks prior activity, then compares without overwriting.
    engine = _startup_engine({}, [])
    _adapter(fake).reconcile_at_startup(engine)
    assert fake.count("DELETE") == 1
    assert engine.had_prior_record is True
    assert engine.account_comparison(INSTRUMENT).status is AccountComparisonStatus.POSSIBLE_SPLIT
    assert engine._tracker.get_position_quantity(INSTRUMENT) == Decimal("0")

    fake_clean = FakeAlpaca(
        {
            ACCOUNT_PATH: [_response(200, NO_SHORTING)],
            ("GET", ALPACA_ORDERS_PATH): [_response(200, []), _response(200, [])],
            POSITIONS_PATH: [_response(200, [_position("AAPL", "3", "long")])],
        }
    )
    with pytest.raises(FirstStartHoldingError):
        _adapter(fake_clean).reconcile_at_startup(_startup_engine({}, []))


@pytest.mark.parametrize("status", ["filled", "canceled", "expired", "rejected"])
def test_a_part_filled_final_order_books_its_fill_at_its_own_stamp(status: str) -> None:
    (fill,) = _filled_adapter(_order_row(status=status, filled_qty="1")).get_fills("client-1")
    assert fill.timestamp == datetime(2026, 12, 7, 15, 0, 1, 123456, tzinfo=timezone.utc)


@pytest.mark.parametrize("override", [{"symbol": "MSFT"}, {"side": "sell"}, {"qty": "7"}])
def test_a_listed_order_differing_in_symbol_side_or_size_alone_is_held(
    override: dict[str, str],
) -> None:
    fake = FakeAlpaca(
        {
            ("POST", ALPACA_ORDERS_PATH): [_response(502)],
            ("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [_response(200, {**_order_row(), **override})],
        }
    )
    with pytest.raises(OrderStateUnknownError):
        _adapter(fake).submit_order(_order())


def _sell(
    held: dict[str, str] | None, order: Order
) -> tuple[FakeAlpaca, OrderDeclineReason | None]:
    position = _response(404) if held is None else _response(200, held)
    fake = FakeAlpaca(
        {
            ("GET", POSITION_PATH): [position],
            ("POST", ALPACA_ORDERS_PATH): [_response(200, ACCEPTED)],
        }
    )
    return fake, _adapter(fake).submit_order(order).decline_reason


@pytest.mark.parametrize(
    ("held", "quantity", "sent_quantity"),
    [("3", "3", "3"), ("3", "4", None), (None, "1", None), ("3", "2", "2")],
)
def test_a_sell_goes_out_only_up_to_the_whole_holding(
    held: str | None, quantity: str, sent_quantity: str | None
) -> None:
    holding = (
        None
        if held is None
        else {"symbol": "AAPL", "qty": held, "qty_available": held, "side": "long"}
    )
    fake, reason = _sell(holding, _order(side="sell", quantity=quantity))
    if sent_quantity is None:
        assert reason is OrderDeclineReason.LOCAL_VALIDATION_FAILED
        assert fake.count("POST") == 0
    else:
        assert reason is None
        sent = fake.calls[-1][2]
        assert sent is not None and sent["qty"] == sent_quantity


@pytest.mark.parametrize("held", [None, {"symbol": "AAPL", "qty": "2", "side": "short"}])
def test_a_reduce_only_sell_with_nothing_long_to_reduce_is_declined_unsent(
    held: dict[str, str] | None,
) -> None:
    fake, reason = _sell(held, _order(side="sell", quantity="5", reduce_only=True))
    assert reason is OrderDeclineReason.QUANTITY_ROUNDS_TO_ZERO
    assert fake.count("POST") == 0


@pytest.mark.parametrize(("reduce_only", "sent_quantity"), [(False, None), (True, "1")])
def test_a_sell_counts_only_shares_not_committed_to_open_orders(
    reduce_only: bool, sent_quantity: str | None
) -> None:
    held = {"symbol": "AAPL", "qty": "3", "qty_available": "1", "side": "long"}
    fake, reason = _sell(held, _order(side="sell", quantity="3", reduce_only=reduce_only))
    if sent_quantity is None:
        assert reason is OrderDeclineReason.LOCAL_VALIDATION_FAILED
        assert fake.count("POST") == 0
    else:
        sent = fake.calls[-1][2]
        assert sent is not None and sent["qty"] == sent_quantity


def test_a_sell_limit_is_rounded_up_and_a_buy_limit_down() -> None:
    held = {"symbol": "AAPL", "qty": "3", "qty_available": "3", "side": "long"}
    fake, _ = _sell(held, _order(side="sell", quantity="1", limit="123.456"))
    sent = fake.calls[-1][2]
    assert sent is not None and sent["limit_price"] == "123.46"


def test_sub_dollar_prices_sit_on_a_ten_thousandth_grid() -> None:
    assert alpaca_limit_price(Decimal("0.12345"), "buy") == Decimal("0.1234")
    assert alpaca_limit_price(Decimal("0.12345"), "sell") == Decimal("0.1235")


@pytest.mark.parametrize(("length", "sent"), [(128, True), (129, False)])
def test_the_client_order_id_limit_is_128_characters(length: int, sent: bool) -> None:
    fake = FakeAlpaca(
        {("POST", ALPACA_ORDERS_PATH): [_response(200, {"id": "v", "client_order_id": "x" * 128})]}
    )
    order = Order("x" * length, INSTRUMENT, SignalOrderType.MARKET, "buy", Decimal("1"))
    assert _adapter(fake).submit_order(order).success is sent
    assert fake.count("POST") == int(sent)


def test_the_lookup_after_an_unclear_place_waits_no_longer_than_the_settle_deadline() -> None:
    clock = FakeClock()
    fake = FakeAlpaca({("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [_response(404)]})
    listing = _ClientIdListing(_adapter(fake, clock=clock), {})
    assert listing.find_placed(_order(), sent_at=datetime.now(timezone.utc), deadline=2.5) == ()
    assert fake.kwargs[0]["timeout"] == (2.5, 2.5)


def test_fills_of_an_order_this_adapter_never_placed_raise_rather_than_read_empty() -> None:
    with pytest.raises(OrderStateUnknownError):
        _adapter(FakeAlpaca({})).get_fills("client-1")


def test_the_wire_contract_literals_are_the_documented_ones() -> None:
    assert (ALPACA_ORDERS_PATH, ALPACA_POSITIONS_PATH, ALPACA_ACCOUNT_PATH) == (
        "/v2/orders",
        "/v2/positions",
        "/v2/account",
    )
    assert ALPACA_ORDER_BY_CLIENT_ID_PATH == "/v2/orders:by_client_order_id"
    assert ALPACA_CLIENT_ORDER_ID_MAX_LENGTH == 128
    assert ALPACA_OPEN_ORDERS_PAGE_LIMIT == 500
    assert (ALPACA_PAPER_VENUE_ID, ALPACA_LIVE_VENUE_ID) == ("alpaca_paper", "alpaca")


def test_place_waits_30_seconds_and_open_orders_are_asked_one_500_page() -> None:
    fake = FakeAlpaca(
        {
            ("POST", ALPACA_ORDERS_PATH): [_response(200, ACCEPTED)],
            ("GET", ALPACA_ORDERS_PATH): [_response(200, [])],
        }
    )
    adapter = _adapter(fake)
    adapter.submit_order(_order())
    adapter.get_pending_orders([INSTRUMENT])
    assert fake.kwargs[0]["timeout"] == (5.0, 30.0)
    params = fake.kwargs[1]["params"]
    assert isinstance(params, dict) and params["limit"] == "500"


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("new", OrderStatus.OPEN),
        ("accepted", OrderStatus.OPEN),
        ("pending_new", OrderStatus.PENDING),
        ("partially_filled", OrderStatus.PARTIALLY_FILLED),
    ],
)
def test_the_live_statuses_map_to_their_own_state(status: str, expected: OrderStatus) -> None:
    assert alpaca_status(status) is expected


@pytest.mark.parametrize("status", [s for s in DOCUMENTED_STATUSES if s != "replaced"])
def test_only_a_final_order_books_its_fill(status: str) -> None:
    adapter = _filled_adapter(_order_row(status=status, filled_qty="1"))
    booked = [fill.quantity for fill in adapter.get_fills("client-1")]
    assert booked == ([Decimal("1")] if status in FINAL_FIELD else [])


def _startup_engine(
    book: Mapping[str, Decimal],
    trades: list[Trade],
    *,
    had_prior_record: bool | None = None,
) -> TradingEngine:
    tracker = PortfolioTracker(Decimal("1000"))
    for instrument_id, quantity in book.items():
        tracker.seed_position(instrument_id, quantity, Decimal("100"), Decimal("100"))

    def record(trade: Trade) -> None:
        tracker.apply_trade(trade)
        trades.append(trade)

    comparisons = AccountComparisonTracker()

    def record_sample(
        state: InstrumentAccountState,
        now: datetime | None = None,
        *,
        force_confirm: bool = False,
    ) -> object:
        at = datetime.now(timezone.utc) if now is None else now
        return comparisons.record_sample(state, at, force_confirm=force_confirm)

    return cast(
        TradingEngine,
        SimpleNamespace(
            _tracker=tracker,
            _record_trade=record,
            _trades=[],
            adopted_order_ids=frozenset(),
            known_customer_orders=None,
            customer_orders=(),
            recovered_working=SimpleNamespace(instruments=frozenset()),
            had_prior_record=bool(book or trades) if had_prior_record is None else had_prior_record,
            is_settled_unclaimed=lambda _i, _q, _s: False,
            record_account_comparison_sample=record_sample,
            account_comparison=comparisons.comparison,
        ),
    )


def test_startup_cancels_before_reading_positions_and_flattens_what_the_venue_lacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENGINE_ID", "engine-1")
    msft = "alpaca_equity:MSFT"
    stale = {
        "symbol": "AAPL",
        "id": "o1",
        "client_order_id": f"{own_order_tag()}old",
        "side": "buy",
        "qty": "2",
        "limit_price": "99",
    }
    fake = FakeAlpaca(
        {
            ACCOUNT_PATH: [_response(200, NO_SHORTING)],
            ("GET", ALPACA_ORDERS_PATH): [_response(200, [stale]), _response(200, [])],
            ("DELETE", f"{ALPACA_ORDERS_PATH}/o1"): [_response(204)],
            POSITIONS_PATH: [_response(200, [_position("AAPL", "3", "long")])],
        }
    )
    trades: list[Trade] = []
    engine = _startup_engine({msft: Decimal("2")}, trades)
    _adapter(fake, instruments=(INSTRUMENT, msft)).reconcile_at_startup(engine)
    assert fake.paths == [
        ACCOUNT_PATH,
        ("GET", ALPACA_ORDERS_PATH),
        ("DELETE", f"{ALPACA_ORDERS_PATH}/o1"),
        ("GET", ALPACA_ORDERS_PATH),
        POSITIONS_PATH,
    ]
    assert engine._tracker.get_position_quantity(msft) == Decimal("2")
    assert engine.account_comparison(INSTRUMENT).status is AccountComparisonStatus.POSSIBLE_SPLIT
    assert engine.account_comparison(msft).status is AccountComparisonStatus.POSSIBLE_SPLIT
    assert trades == []


def test_startup_flattens_an_instrument_the_strategy_no_longer_names() -> None:
    fake = FakeAlpaca(
        {
            ACCOUNT_PATH: [_response(200, NO_SHORTING)],
            ("GET", ALPACA_ORDERS_PATH): [_response(200, [])],
            POSITIONS_PATH: [_response(200, [])],
        }
    )
    engine = _startup_engine({"alpaca_equity:MSFT": Decimal("2")}, [])
    _adapter(fake).reconcile_at_startup(engine)
    assert engine._tracker.get_position_quantity("alpaca_equity:MSFT") == Decimal("2")
    assert (
        engine.account_comparison("alpaca_equity:MSFT").status
        is AccountComparisonStatus.POSSIBLE_SPLIT
    )


def test_startup_refuses_another_account_before_touching_any_order() -> None:
    fake = FakeAlpaca(
        {ACCOUNT_PATH: [_response(200, {**NO_SHORTING, "account_number": "PA-OTHER"})]}
    )
    with pytest.raises(AlpacaAccountMismatchError):
        _adapter(fake).reconcile_at_startup(_startup_engine({}, []))
    assert fake.paths == [ACCOUNT_PATH]


def test_an_account_that_may_short_boots_and_seeds_its_positions() -> None:
    fake = FakeAlpaca(
        {
            ACCOUNT_PATH: [_response(200, {**NO_SHORTING, "shorting_enabled": True})],
            ("GET", ALPACA_ORDERS_PATH): [_response(200, [])],
            POSITIONS_PATH: [_response(200, [_position("AAPL", "3", "long")])],
        }
    )
    engine = _startup_engine({INSTRUMENT: Decimal("3")}, [])
    adapter = _adapter(fake)
    adapter.reconcile_at_startup(engine)
    assert adapter._may_short is True
    assert engine.account_comparison(INSTRUMENT).status is AccountComparisonStatus.MATCHED


def test_startup_refuses_two_instruments_on_one_ticker_before_it_reads_a_position() -> None:
    fake = FakeAlpaca(
        {
            ACCOUNT_PATH: [_response(200, NO_SHORTING)],
            ("GET", ALPACA_ORDERS_PATH): [_response(200, [])],
        }
    )
    with pytest.raises(ValueError, match="AAPL"):
        _adapter(fake, instruments=(INSTRUMENT, "polygon_equity:AAPL")).reconcile_at_startup(
            _startup_engine({}, [])
        )


def test_a_read_retries_up_to_three_attempts_and_a_settle_lookup_makes_one() -> None:
    unbudgeted = FakeAlpaca({ACCOUNT_PATH: [_response(503)] * 4})
    with pytest.raises(AlpacaApiError):
        _adapter(unbudgeted).read_account_snapshot()
    assert unbudgeted.count("GET") == 3
    budgeted = FakeAlpaca({("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [_response(503)] * 3})
    listing = _ClientIdListing(_adapter(budgeted), {})
    with pytest.raises(AlpacaApiError):
        listing.find_placed(_order(), sent_at=datetime.now(timezone.utc), deadline=5.0)
    assert budgeted.count("GET") == 1


def test_a_redirect_is_not_read_as_an_answer() -> None:
    fake = FakeAlpaca({ACCOUNT_PATH: [_response(302, ACCOUNT)]})
    with pytest.raises(AlpacaApiError) as caught:
        _adapter(fake).read_account_snapshot()
    assert caught.value.status_code == 302


@pytest.mark.parametrize(
    ("descriptor", "own", "other"),
    [
        (ALPACA_PAPER_DESCRIPTOR, "alpaca_paper", "alpaca"),
        (ALPACA_LIVE_DESCRIPTOR, "alpaca", "alpaca_paper"),
    ],
)
def test_each_descriptor_is_a_user_credentialed_equity_route_claiming_only_its_label(
    descriptor: VenueDescriptor, own: str, other: str
) -> None:
    route = descriptor.live_route
    assert route is not None
    assert (route.exchange, route.execution_venue, route.asset_classes) == (
        own,
        ALPACA_EQUITY,
        frozenset({VenueAssetClass.EQUITY}),
    )
    assert route.ceiling_enforcement is CeilingEnforcement.IN_PROCESS
    assert descriptor.credential_owner is CredentialOwner.USER
    resolve = descriptor.execution_resolver
    assert resolve is not None
    claimed = [
        resolve(exchange=label, instruments=(INSTRUMENT,), declares_prediction_universe=False)
        for label in (own, other, "robinhood", "")
    ]
    assert claimed == [ALPACA_EQUITY, None, None, None]
    assert descriptor.config_launch_refusal is None


RESTART_FILLED = _order_row(status="filled", qty="2", filled_qty="2")


HELD_THREE = {"symbol": "AAPL", "qty": "3", "qty_available": "3", "side": "long"}


def _exit(
    shorting: bool | None,
    replies: Mapping[tuple[str, str], list[Reply]],
    *,
    quantity: str = "2",
    limit: str | None = None,
) -> tuple[FakeAlpaca, AlpacaExchangeAdapter, Order]:
    """An exit on an account that reported ``shorting``; ``None`` when it was never read."""
    account = {**NO_SHORTING, "shorting_enabled": shorting}
    fake = FakeAlpaca({("GET", ALPACA_ACCOUNT_PATH): [_response(200, account)], **replies})
    adapter = _adapter(fake)
    if shorting is not None:
        gate = pytest.raises(AlpacaShortingEnabledError) if shorting else contextlib.nullcontext()
        with gate:
            adapter.read_account_snapshot()
    return fake, adapter, _order(side="sell", quantity=quantity, limit=limit, reduce_only=True)


TAKEN = _response(200, {"id": "venue-1", "client_order_id": "client-1"})


@pytest.mark.parametrize("limit", [None, "95"])
@pytest.mark.parametrize("unread", [requests.exceptions.ReadTimeout("no answer"), _response(503)])
def test_an_exit_goes_out_when_its_position_read_fails_and_the_account_cannot_short(
    unread: Reply, limit: str | None
) -> None:
    clock = FakeClock()
    fake, adapter, order = _exit(
        False,
        {("GET", POSITION_PATH): [unread], ("POST", ALPACA_ORDERS_PATH): [TAKEN]},
        limit=limit,
    )
    adapter._clock = clock

    assert adapter.submit_order(order).success

    sent = fake.calls[-1][2]
    assert sent is not None and (sent["qty"], sent["side"]) == ("2", "sell")
    timeout = cast(
        tuple[float, float], fake.kwargs[fake.paths.index(("GET", POSITION_PATH))]["timeout"]
    )
    assert sum(timeout) + clock.now <= 0.5


@pytest.mark.parametrize("shorting", [True, None])
def test_an_exit_closes_the_position_when_the_account_may_short(shorting: bool | None) -> None:
    """No position is read first, and the order is followed under the id that Alpaca gave it."""
    made = {"id": "venue-7", "client_order_id": "made by Alpaca"}
    filled = {**_order_row(status="filled", side="sell", filled_qty="2"), "id": "venue-7"}
    fake, adapter, order = _exit(
        shorting,
        {
            ("DELETE", POSITION_PATH): [_response(200, made)],
            ("GET", "/v2/orders/venue-7"): [_response(200, filled)] * 2,
        },
        quantity="2.7",
    )

    assert adapter.submit_order(order).exchange_order_id == "venue-7"

    assert fake.paths[-1] == ("DELETE", POSITION_PATH)
    assert fake.kwargs[-1]["params"] == {"qty": "2"}
    assert fake.count("POST") == 0
    status = adapter.get_order_status("client-1")
    assert status is not None and status.status is OrderStatus.FILLED
    assert [fill.quantity for fill in adapter.get_fills("client-1")] == [2]


def test_a_stop_limit_sells_only_uncommitted_shares_when_the_account_may_short() -> None:
    """The close call is a market order, so a stop-limit stays a sell cut to what is free."""
    held = {**HELD_THREE, "qty_available": "1"}
    fake, adapter, order = _exit(
        True,
        {
            ("GET", POSITION_PATH): [_response(200, held), _response(400)],
            ("POST", ALPACA_ORDERS_PATH): [TAKEN],
        },
        limit="95",
    )

    assert adapter.submit_order(order).success
    sent = fake.calls[-1][2]
    assert sent is not None and sent["qty"] == "1"
    assert not adapter.submit_order(order).success, "an unread position sends no sell"
    assert fake.count("POST") == 1


@pytest.mark.parametrize("status", [403, 404, 422])
def test_a_refused_close_is_declined(status: int) -> None:
    fake, adapter, order = _exit(
        True,
        {
            ("DELETE", POSITION_PATH): [_response(status)],
            ("GET", ALPACA_ORDERS_PATH): [_response(200, [])],
        },
    )
    assert adapter.submit_order(order).decline_reason is OrderDeclineReason.VENUE_REJECTED


def _close_row(**changed: object) -> dict[str, object]:
    row = _order_row(status="filled", side="sell", filled_qty="2")
    made = datetime.now(timezone.utc).isoformat()
    return {**row, "id": "venue-7", "type": "market", "created_at": made, **changed}


LOST = requests.exceptions.ReadTimeout("no answer")


def _hours(hours: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()


@pytest.mark.parametrize("answer", [LOST, _response(500), _response(200, {"id": " "})])
def test_a_close_without_an_answer_is_found_by_what_it_made(answer: Reply) -> None:
    others = [
        _close_row(id="older", created_at=_hours(-1)),
        _close_row(id="later", created_at=_hours(1)),
        _close_row(id="size", qty="3"),
        _close_row(id="side", side="buy"),
        _close_row(id="type", type="limit"),
        _close_row(id="symbol", symbol="MSFT"),
    ]
    fake, adapter, order = _exit(
        True,
        {
            ("DELETE", POSITION_PATH): [answer],
            ("GET", ALPACA_ORDERS_PATH): [_response(200, [*others, _close_row()])],
        },
    )

    assert adapter.submit_order(order).exchange_order_id == "venue-7"
    assert fake.count("DELETE") == 1
    assert not adapter.cancel_order("client-1"), "only what it looks like says that it is ours"
    assert fake.count("DELETE") == 1


@pytest.mark.parametrize(
    ("listed", "position", "position_before", "found"),
    [
        (0, _response(404), Decimal("3"), "unknown"),
        (0, _response(200, HELD_THREE), Decimal("3"), "absent"),
        (
            0,
            _response(200, {**HELD_THREE, "qty": "60", "qty_available": "60"}),
            Decimal("100"),
            "unknown",
        ),
        (0, _response(200, HELD_THREE), None, "unknown"),
        (0, LOST, Decimal("3"), "unknown"),
        (2, _response(200, HELD_THREE), Decimal("3"), "unknown"),
        (1, _response(404), Decimal("3"), "found"),
    ],
)
def test_a_lost_close_is_called_absent_only_by_the_orders_and_the_position_together(
    listed: int, position: Reply, position_before: Decimal | None, found: str
) -> None:
    """Without an order in the list, only an unchanged position against the baseline proves
    nothing closed; a flat or reduced position, or a missing baseline, stays unknown."""
    empty = _response(200, [])
    fake, adapter, order = _exit(
        True,
        {
            ("DELETE", POSITION_PATH): [LOST],
            ("GET", ALPACA_ORDERS_PATH): [empty] * PLACE_SETTLE_READS,
            ("GET", POSITION_PATH): [position] * 3,
        },
    )
    order = replace(order, position_before=position_before)
    with pytest.raises(OrderStateUnknownError):
        adapter.submit_order(order)
    rows = [_close_row(id=f"venue-{index}") for index in range(listed)]
    fake.replies["GET", ALPACA_ORDERS_PATH] = [_response(200, rows)]

    if found == "unknown":
        with pytest.raises((AlpacaApiError, requests.exceptions.RequestException)):
            adapter.get_order_by_client_id(INSTRUMENT, "client-1")
    else:
        order_found = adapter.get_order_by_client_id(INSTRUMENT, "client-1")
        assert (order_found is not None) == (found == "found")
        assert not adapter.cancel_order("client-1")
    assert fake.count("DELETE") == 1


def test_a_close_lost_beside_an_order_for_dollars_is_still_found() -> None:
    """Such an order has no share count."""
    rows = [_close_row(id="for dollars", qty=None), _close_row()]
    _, adapter, order = _exit(
        True,
        {
            ("DELETE", POSITION_PATH): [LOST],
            ("GET", ALPACA_ORDERS_PATH): [_response(200, rows)],
        },
    )

    assert adapter.submit_order(order).exchange_order_id == "venue-7"


def test_a_lost_close_is_never_taken_for_an_earlier_close_of_ours() -> None:
    """Both look the same in the list, and only the id of the first one is known."""
    first = {"id": "venue-1", "client_order_id": "made by Alpaca"}
    rows = [_close_row(id="venue-1"), _close_row()]
    _, adapter, order = _exit(
        True,
        {
            ("DELETE", POSITION_PATH): [_response(200, first), LOST],
            ("GET", ALPACA_ORDERS_PATH): [_response(200, rows)],
        },
    )
    assert adapter.submit_order(order).exchange_order_id == "venue-1"

    again = adapter.submit_order(replace(order, order_id="client-2"))

    assert again.exchange_order_id == "venue-7"


def _open_sell(name: str, qty: str) -> dict[str, str | None]:
    return {
        "id": f"venue id of {name}",
        "client_order_id": name,
        "symbol": "AAPL",
        "side": "sell",
        "type": "limit",
        "qty": qty,
        "limit_price": "120",
    }


@pytest.mark.parametrize("shorting", [False, True])
@pytest.mark.parametrize(
    ("free", "customers", "sold", "named"),
    [
        ("1", [("small", "1"), ("large", "3")], "1", "venue id of large"),
        ("1", [], "1", None),
        ("0", [("small", "1"), ("large", "3")], None, "venue id of large"),
        ("0", [], None, None),
    ],
)
def test_an_exit_sells_the_free_shares_and_names_the_largest_sell_that_is_not_ours(
    free: str, customers: list[tuple[str, str]], sold: str | None, named: str | None, shorting: bool
) -> None:
    """An account that cannot short sells the free shares at once; its next try has none left and
    names the order."""
    held = {**HELD_THREE, "qty": "9", "qty_available": free}
    working = [_open_sell("ours", "4"), *(_open_sell(*customer) for customer in customers)]
    made = {"id": "venue-7", "client_order_id": "exit"}
    fake, adapter, order = _exit(
        shorting,
        {
            ("DELETE", POSITION_PATH): [_response(403)] + [_response(200, made)] * bool(sold),
            ("POST", ALPACA_ORDERS_PATH): [_response(200, _open_sell("ours", "4"))]
            + [_response(200, made)] * bool(sold),
            ("GET", ALPACA_ORDERS_PATH): [_response(200, working)] * 2,
            ("GET", POSITION_PATH): [_response(200, {**held, "qty_available": "9"})]
            + [_response(200, held)] * 3,
        },
        quantity="5",
    )
    take_profit = _order(side="sell", quantity="4", limit="120", reduce_only=True)
    assert adapter.submit_order(replace(take_profit, order_id="ours")).success

    sent = adapter.submit_order(replace(order, order_id="exit"))

    if shorting or sold is None:
        assert (None if sent.blocked_by is None else sent.blocked_by.order_id) == named
    assert sent.success == bool(sold)
    if sold is None:
        assert sent.decline_reason is OrderDeclineReason.UNITS_ON_HOLD
    elif shorting:
        assert fake.kwargs[-1]["params"] == {"qty": sold}
    else:
        body = fake.calls[-1][2]
        assert body is not None and body["qty"] == sold


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("reduce_only", [True, False])
def test_an_exit_the_account_may_not_send_is_refused_although_the_lookup_fails_too(
    status: int, reduce_only: bool
) -> None:
    """An entry stays unclear until the lookup answers: the execution engine holds any error."""
    fake = FakeAlpaca(
        {
            ("GET", ALPACA_ACCOUNT_PATH): [_response(200, NO_SHORTING)],
            ("GET", POSITION_PATH): [_response(200, HELD_THREE)] * 3,
            ("POST", ALPACA_ORDERS_PATH): [_response(status)],
            ("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [_response(status)] * 99,
            ("GET", ALPACA_ORDERS_PATH): [_response(status)],
        }
    )
    adapter = _adapter(fake)
    adapter.read_account_snapshot()
    order = _order(side="sell", reduce_only=reduce_only)

    if reduce_only:
        assert adapter.submit_order(order).decline_reason is OrderDeclineReason.VENUE_REJECTED
    else:
        with pytest.raises(AlpacaApiError):
            adapter.submit_order(order)


@pytest.mark.parametrize("changed", [{"type": "new kind"}, {"type": None}, {"qty": "many"}])
def test_an_open_order_that_cannot_be_read_leaves_the_refusal_as_it_is(
    changed: dict[str, str | None],
) -> None:
    fake, adapter, order = _exit(
        True,
        {
            ("DELETE", POSITION_PATH): [_response(403)],
            ("GET", ALPACA_ORDERS_PATH): [_response(200, [{**_buy("99"), **changed}])],
        },
    )

    sent = adapter.submit_order(order)

    assert (sent.decline_reason, sent.blocked_by) == (OrderDeclineReason.VENUE_REJECTED, None)


def test_a_customers_open_order_that_holds_every_share_is_named() -> None:
    held = {**HELD_THREE, "qty_available": "0"}
    fake, adapter, order = _exit(False, {("GET", POSITION_PATH): [_response(200, held)]})
    assert adapter.submit_order(order).decline_reason is OrderDeclineReason.UNITS_ON_HOLD
    assert fake.count("POST") == 0


class _RefusesSelfTrades(FakeAlpaca):
    """Refuses a sell beside an open buy as Alpaca documents: every market sell, every sell beside a
    market or stop buy, and a limit that crosses a limit buy."""

    def __init__(self, buys: list[dict[str, str | None]], market: str | None) -> None:
        held = {**HELD_THREE, "current_price": market}
        super().__init__(
            {
                ("GET", POSITION_PATH): [_response(200, held)] * 99,
                ("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [_response(404)] * 99,
                ("GET", ALPACA_ACCOUNT_PATH): [_response(200, NO_SHORTING)],
            }
        )
        self.buys = list(buys)
        self.loses_buys = False
        self.market = Decimal(market or "0")
        self.sold: list[tuple[str, Decimal]] = []
        self.waits: set[str] = set()
        self.cancelled: list[str] = []

    def _refuses(self, sell: Mapping[str, str]) -> bool:
        return any(
            buy["type"] != "limit"
            or sell["type"] == "market"
            or Decimal(sell["limit_price"]) <= Decimal(buy["limit_price"] or "0")
            for buy in self.buys
        )

    def request(self, method, url, *args, **kwargs):
        path = urlsplit(url).path
        name = path.rpartition("/")[2]
        if (method, path) == ("GET", ALPACA_ORDERS_PATH):
            return _response(200, self.buys)
        if (method, path) in {("POST", ALPACA_ORDERS_PATH), ("DELETE", POSITION_PATH)}:
            sell = kwargs.get("json") or {"type": "market"}
            if sell.get("side") == "buy":
                self.buys.append({**sell, "id": f"venue id of {sell['client_order_id']}"})
                if self.loses_buys:
                    raise requests.exceptions.ReadTimeout("no answer")
                return _response(200, self.buys[-1])
            if self._refuses(sell):
                return _response(403, {"message": "potential wash trade detected"})
            sent = f"sell-{len(self.sold)}"
            self.sold.append((sell["qty"], Decimal(sell["limit_price"])))
            if self.sold[-1][1] > self.market:
                self.waits.add(sent)
            return _response(200, {"id": sent, "client_order_id": sell["client_order_id"]})
        if name.startswith("sell-") and method == "DELETE":
            self.cancelled.append(name)
            return _response(204)
        if name.startswith("sell-"):
            waits = name in self.waits
            ended = "canceled" if name in self.cancelled else "new"
            row = _order_row(
                status=ended if waits else "filled",
                side="sell",
                qty="3",
                filled_qty="0" if waits else "3",
            )
            return _response(200, {**row, "id": name})
        return super().request(method, url, *args, **kwargs)


def _buy(price: str | None, kind: str = "limit") -> dict[str, str | None]:
    return {
        "id": f"their {kind} at {price}",
        "client_order_id": f"their {kind} at {price}",
        "symbol": "AAPL",
        "side": "buy",
        "type": kind,
        "qty": "7",
        "limit_price": price,
    }


@pytest.mark.parametrize("shorting", [False, True])
@pytest.mark.parametrize(
    ("buys", "market", "limit", "sold_at_and_named"),
    [
        ([_buy("99")], "100", None, ("99.01", "their limit at 99")),
        ([_buy("99"), _buy("99.5")], "100", None, ("99.51", "their limit at 99.5")),
        ([_buy("0.99")], "1", None, ("0.9901", "their limit at 0.99")),
        ([_buy("50")], "100", None, ("98", "their limit at 50")),
        ([_buy("99")], "100", "95", ("99.01", "their limit at 99")),
        ([_buy("50")], "100", "49", ("98", "their limit at 50")),
        ([_buy("99")], None, None, (None, "their limit at 99")),
        ([_buy(None, "market")], "100", None, (None, "their market at None")),
        ([_buy("99"), _buy("101", "stop_limit")], "100", None, (None, "their stop_limit at 101")),
    ],
)
def test_an_exit_goes_just_above_the_customers_open_buys_and_never_far_below_the_market(
    buys: list[dict[str, str | None]],
    market: str | None,
    limit: str | None,
    sold_at_and_named: tuple[str | None, str],
    shorting: bool,
) -> None:
    sold_at, named = sold_at_and_named
    fake = _RefusesSelfTrades(buys, market)
    adapter = _adapter(fake)
    if not shorting:
        adapter.read_account_snapshot()

    sent = adapter.submit_order(_order(side="sell", quantity="5", limit=limit, reduce_only=True))

    assert sent.blocked_by is not None and sent.blocked_by.order_id == named
    if sold_at is None:
        assert sent.decline_reason is OrderDeclineReason.OPPOSITE_ORDER_OPEN
        assert fake.sold == []
    else:
        assert sent.success
        assert fake.sold == [("3", Decimal(sold_at))]
    assert fake.cancelled == []


@pytest.mark.parametrize("reduce_only", [True, False])
def test_only_a_refused_exit_goes_around_a_customers_buy(reduce_only: bool) -> None:
    """An exit that Alpaca takes keeps its price, and a sell that is no exit is just refused."""
    fake = _RefusesSelfTrades([_buy("99")], "100")
    adapter = _adapter(fake)
    adapter.read_account_snapshot()
    limit = "99.5" if reduce_only else "95"

    sent = adapter.submit_order(
        _order(side="sell", quantity="3", limit=limit, reduce_only=reduce_only)
    )

    assert sent.success == reduce_only
    assert fake.sold == ([("3", Decimal("99.5"))] if reduce_only else [])


@pytest.mark.parametrize(
    ("sent_by_us", "market", "customers", "sold_at_and_named"),
    [
        ("answered", "100", [], ("99.01", None)),
        ("lost", "100", [], ("99.01", None)),
        ("before a restart", "100", [], ("99.01", None)),
        ("answered", None, [], (None, None)),
        ("answered", "100", [_buy("98.5")], ("99.01", "their limit at 98.5")),
        ("answered", "100", [_buy(None, "market")], (None, "their market at None")),
    ],
)
@pytest.mark.parametrize("limit", [None, "95"])
def test_our_own_open_buy_is_never_named_as_the_customers(
    sent_by_us: str,
    market: str | None,
    customers: list[dict[str, str | None]],
    sold_at_and_named: tuple[str | None, str | None],
    limit: str | None,
) -> None:
    """The exit still goes around it: its cancel may have failed."""
    sold_at, named = sold_at_and_named
    fake = _RefusesSelfTrades(customers, market)
    adapter = _adapter(fake)
    adapter.read_account_snapshot()
    ours = replace(_order(limit="99"), order_id="ours")
    if sent_by_us == "before a restart":
        fake.buys.append({**_buy("99"), "id": "venue id of ours", "client_order_id": "ours"})
        fake.replies["GET", ALPACA_ORDER_BY_CLIENT_ID_PATH] = [
            _response(200, {**_order_row(), "id": "venue id of ours", "client_order_id": "ours"}),
            *[_response(404)] * 99,
        ]
        assert adapter.get_order_by_client_id(INSTRUMENT, "ours") is not None
    else:
        fake.loses_buys = sent_by_us == "lost"
        with contextlib.suppress(OrderStateUnknownError):
            adapter.submit_order(ours)

    sent = adapter.submit_order(_order(side="sell", quantity="5", limit=limit, reduce_only=True))

    assert (None if sent.blocked_by is None else sent.blocked_by.order_id) == named
    assert fake.sold == ([] if sold_at is None else [("3", Decimal(sold_at))])
    if sold_at is None:
        assert (sent.decline_reason is OrderDeclineReason.OPPOSITE_ORDER_OPEN) == bool(named)


def test_a_customers_buy_below_a_stop_limit_is_not_named_for_our_own() -> None:
    fake = _RefusesSelfTrades([_buy("90")], "100")
    adapter = _adapter(fake)
    adapter.read_account_snapshot()
    adapter.submit_order(replace(_order(limit="99"), order_id="ours"))

    sent = adapter.submit_order(_order(side="sell", quantity="5", limit="95", reduce_only=True))

    assert sent.success and sent.blocked_by is None


class _StateStore:
    """The persisted in-flight record of an order sent before the restart."""

    def __init__(self) -> None:
        self.cleared: list[str] = []

    def clear_inflight_order(self, client_order_id: str) -> None:
        self.cleared.append(client_order_id)

    def name_inflight_order(self, client_order_id: str, exchange_order_id: str) -> None:
        raise AssertionError("nothing is sent here")

    def recover_customer_orders(self) -> frozenset[str]:
        return frozenset()

    def recover_inflight_orders(self) -> dict[str, InFlightOrder]:
        return {
            "engine-1": InFlightOrder(
                client_order_id="client-1",
                instrument_id=INSTRUMENT,
                side="buy",
                quantity=Decimal("2"),
                reduce_only=False,
            )
        }


@pytest.mark.parametrize(("book", "booked"), [(Decimal("2"), []), (Decimal("0"), [Decimal("2")])])
def test_a_fill_from_before_the_restart_is_booked_only_when_the_book_lacks_it(
    book: Decimal, booked: list[Decimal]
) -> None:
    fake = FakeAlpaca(
        {
            ("GET", "/v2/orders:by_client_order_id"): [_response(200, RESTART_FILLED)],
            ("GET", "/v2/orders/venue-1"): [_response(200, RESTART_FILLED)] * 2,
            ("GET", "/v2/positions"): [_response(200, [_position("AAPL", "2", "long")])] * 2,
        }
    )
    live = LiveAdapter(
        ExecutionEngine(_adapter(fake)),
        cast(Any, _StateStore()),
        ALPACA_LIVE_ADAPTER_POLICY,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _s: None, clock=lambda: 0.0),
    )
    empty = SimpleNamespace(pending_orders=(), restored_exit_instruments=frozenset(), trades=())
    live.reconcile_at_startup(cast(Any, empty))
    first = live.settle_held_orders(lambda _instrument: book)
    again = live.settle_held_orders(lambda _instrument: book + sum(booked, Decimal("0")))
    trades = [s.trade.quantity for s in first + again if s.trade is not None]
    assert trades == booked


class _EchoingAlpaca(FakeAlpaca):
    """``FakeAlpaca`` whose order POST answers with the client id it was sent."""

    def request(self, method, url, *args, **kwargs):
        if method == "POST":
            self.calls.append((method, url, kwargs["json"]))
            body = {"id": "venue-1", "client_order_id": kwargs["json"]["client_order_id"]}
            return _response(200, body)
        return super().request(method, url, *args, **kwargs)


def _bar(close: float) -> Bar:
    return Bar(
        instrument_id=INSTRUMENT,
        timestamp=datetime(2026, 12, 7, tzinfo=timezone.utc),
        frequency=Frequency.M_1,
        open=close,
        high=close,
        low=close,
        close=close,
        volume=1.0,
        trade_count=1,
        is_sealed=True,
    )


@pytest.mark.parametrize(
    ("held", "quantity", "sent"),
    [
        ("0", "2", {"type": "market", "side": "buy"}),
        ("2", "-2", {"type": "market", "side": "sell"}),
    ],
)
def test_a_market_order_stays_market_for_both_entries_and_exits(
    held: str, quantity: str, sent: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    holding = [_position("AAPL", held, "long")] if held != "0" else []
    filled = _order_row(status="filled", qty="2", filled_qty="2", side=sent["side"])
    fake = _EchoingAlpaca(
        {
            ("GET", "/v2/positions"): [_response(200, holding)] * 4,
            ("GET", "/v2/positions/AAPL"): [
                _response(200, {**_position("AAPL", held, "long"), "qty_available": held})
            ],
            ("GET", "/v2/orders/venue-1"): [_response(200, filled)] * 4,
            ("GET", "/v2/orders"): [_response(200, [])],
        }
    )
    adapter = _adapter(fake)
    adapter.get_pending_orders([INSTRUMENT])  # binds the ticker, as the startup reconcile does
    live = LiveAdapter(
        ExecutionEngine(adapter),
        None,
        ALPACA_LIVE_ADAPTER_POLICY,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _s: None, clock=lambda: 0.0),
    )

    result = live.try_fill_market_order(
        MarketFillRequest(INSTRUMENT, "engine-1", Decimal(quantity), reduce_only=False),
        _bar(100.019),
        datetime(2026, 12, 7, tzinfo=timezone.utc),
    )

    posted = [
        payload for method, _url, payload in fake.calls if method == "POST" and payload is not None
    ]
    assert len(posted) == 1
    assert {key: posted[0][key] for key in sent} == sent
    assert "limit_price" in posted[0] if sent["type"] == "limit" else "limit_price" not in posted[0]
    assert result.filled


@pytest.mark.parametrize("has_mark_price", [True, False])
def test_oversized_reduce_only_protective_market_exit_stays_market(
    has_mark_price: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    holding = [_position("AAPL", "2", "long")]
    filled = _order_row(status="filled", qty="2", filled_qty="2", side="sell")
    fake = _EchoingAlpaca(
        {
            ("GET", "/v2/positions"): [_response(200, holding)] * 4,
            ("GET", "/v2/positions/AAPL"): [
                _response(200, {**_position("AAPL", "2", "long"), "qty_available": "2"})
            ],
            ("GET", "/v2/orders/venue-1"): [_response(200, filled)] * 8,
            ("GET", ALPACA_ACCOUNT_PATH): [_response(200, NO_SHORTING)],
            ("GET", "/v2/orders"): [_response(200, [])],
        }
    )
    adapter = _adapter(fake)
    adapter.read_account_snapshot()
    adapter.get_pending_orders([INSTRUMENT])
    engine = ExecutionEngine(adapter)
    submitted: list[Order] = []
    real_submit = engine.submit_order

    def _record_submit(order: Order):
        submitted.append(order)
        return real_submit(order)

    monkeypatch.setattr(engine, "submit_order", _record_submit)
    ticks = iter((0.0, 100.0, 200.0))
    live = LiveAdapter(
        engine,
        None,
        ALPACA_LIVE_ADAPTER_POLICY,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _s: None, clock=lambda: next(ticks, 1000.0)),
    )
    if not has_mark_price:
        monkeypatch.setattr(live, "_mark_price", lambda _bar: None)

    result = live.try_fill_stop_order(
        StopFillRequest(INSTRUMENT, "engine-stop", Decimal("-5"), Decimal("99.5"), None),
        _bar(100.019),
        datetime(2026, 12, 7, tzinfo=timezone.utc),
    )

    assert result.declined is None
    assert result.filled
    assert len(submitted) == 1
    assert submitted[0].order_type is SignalOrderType.MARKET
    assert submitted[0].reduce_only is True
    assert submitted[0].limit_price is None
    posted = [
        payload for method, _url, payload in fake.calls if method == "POST" and payload is not None
    ]
    assert len(posted) == 1
    assert posted[0]["type"] == "market"
    assert posted[0]["side"] == "sell"
    assert "limit_price" not in posted[0]


def _sent_close(
    venue_id: str | None, *, position_before: Decimal | None = Decimal("3")
) -> InFlightOrder:
    return InFlightOrder(
        "client-1",
        INSTRUMENT,
        "sell",
        Decimal("2"),
        True,
        sent_at=datetime.now(timezone.utc),
        exchange_order_id=venue_id,
        position_before=position_before,
    )


@pytest.mark.parametrize("answered", [True, False])
def test_a_close_call_is_found_after_a_restart(answered: bool) -> None:
    """The close carries no id of ours. Only the number in Alpaca's own answer proves it: an order
    that just looks like it may be the customer's and is never cancelled."""
    row = _close_row(status="new", filled_qty="0")
    fake = FakeAlpaca(
        {
            ("GET", "/v2/orders/venue-7"): [_response(200, row)] * 4,
            ("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [_response(404)],
            ("GET", ALPACA_ORDERS_PATH): [_response(200, [row])],
            ("DELETE", "/v2/orders/venue-7"): [_response(204)],
        }
    )
    adapter = _adapter(fake)

    found = adapter.recover_sent_order(_sent_close("venue-7" if answered else None))

    assert found is not None and (found.exchange_order_id, found.side) == ("venue-7", "sell")
    adapter.cancel_order("client-1")
    assert fake.count("DELETE") == int(answered)


def test_a_close_call_nothing_shows_is_held_after_a_restart() -> None:
    fake = FakeAlpaca(
        {
            ("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [_response(404)] * 2,
            ("GET", ALPACA_ORDERS_PATH): [_response(200, [])] * 2,
            ("GET", POSITION_PATH): [_response(200, HELD_THREE)] * 2,
        }
    )
    adapter = _adapter(fake)

    with pytest.raises(OrderStateUnknownError):
        adapter.recover_sent_order(_sent_close(None))
    assert adapter.get_order_by_client_id(INSTRUMENT, "client-1") is None


@pytest.mark.parametrize("position_before", [Decimal("100"), None])
def test_a_recovered_partial_close_never_confirms_absent_when_position_dropped_or_unbaselined(
    position_before: Decimal | None,
) -> None:
    """A 40-of-100 partial close that filled leaves 60 shares (non-None) and must stay unknown
    when the order list lags, rather than confirming absent and triggering a duplicate exit."""
    remaining = {**HELD_THREE, "qty": "60", "qty_available": "60"}
    fake = FakeAlpaca(
        {
            ("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [_response(404)] * 2,
            ("GET", ALPACA_ORDERS_PATH): [_response(200, [])] * 2,
            ("GET", POSITION_PATH): [_response(200, remaining)] * 2,
        }
    )
    adapter = _adapter(fake)
    record = InFlightOrder(
        "cid-partial-close",
        INSTRUMENT,
        "sell",
        Decimal("40"),
        True,
        sent_at=datetime.now(timezone.utc),
        position_before=position_before,
    )

    with pytest.raises(AlpacaApiError):
        adapter.recover_sent_order(record)
    with pytest.raises(AlpacaApiError):
        adapter.get_order_by_client_id(INSTRUMENT, "cid-partial-close")


def test_recover_sent_order_does_not_shadow_later_client_id_lookup_on_regular_exit() -> None:
    """After startup 404 lag on a regular POST reduce-only market sell, later reconcile lookups
    still query by client_order_id and keep cancel authority when found by client id."""
    row = _order_row(status="new", qty="40", filled_qty="0", side="sell") | {
        "id": "venue-regular",
        "client_order_id": "cid-regular-post",
    }
    held_100 = {**HELD_THREE, "qty": "100", "qty_available": "100"}
    fake = FakeAlpaca(
        {
            ("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH): [_response(404), _response(200, row)],
            ("GET", ALPACA_ORDERS_PATH): [_response(200, [])],
            ("GET", POSITION_PATH): [_response(200, held_100)],
            ("DELETE", "/v2/orders/venue-regular"): [_response(204)],
        }
    )
    adapter = _adapter(fake)
    record = InFlightOrder(
        "cid-regular-post",
        INSTRUMENT,
        "sell",
        Decimal("40"),
        True,
        sent_at=datetime.now(timezone.utc),
        position_before=Decimal("100"),
    )

    with pytest.raises(OrderStateUnknownError):
        adapter.recover_sent_order(record)
    found = adapter.get_order_by_client_id(INSTRUMENT, "cid-regular-post")

    assert found is not None
    assert found.exchange_order_id == "venue-regular"
    assert fake.paths.count(("GET", ALPACA_ORDER_BY_CLIENT_ID_PATH)) == 2
    assert adapter.cancel_order("cid-regular-post") is True
    assert fake.count("DELETE") == 1


def test_a_number_that_was_only_matched_is_never_called_proven() -> None:
    fake, adapter, order = _exit(
        True,
        {
            ("DELETE", POSITION_PATH): [LOST],
            ("GET", ALPACA_ORDERS_PATH): [_response(200, [_close_row()])],
        },
    )
    submission = adapter.submit_order(order)
    assert (submission.exchange_order_id, submission.number_from_listing) == ("venue-7", True)


def test_get_positions_with_zero_price_maps_to_none_and_reconcile_fails_closed() -> None:
    zero_entry_row = {**_position("AAPL", "40", "long"), "avg_entry_price": "0"}
    fake = FakeAlpaca(
        {
            ACCOUNT_PATH: [_response(200, NO_SHORTING)],
            ("GET", ALPACA_ORDERS_PATH): [_response(200, [])],
            POSITIONS_PATH: [_response(200, [zero_entry_row]), _response(200, [zero_entry_row])],
        }
    )
    adapter = _adapter(fake)
    paused: list[str] = []
    comparisons = AccountComparisonTracker()

    def record_sample(
        state: InstrumentAccountState,
        now: datetime | None = None,
        *,
        force_confirm: bool = False,
    ) -> object:
        at = datetime.now(timezone.utc) if now is None else now
        return comparisons.record_sample(state, at, force_confirm=force_confirm)

    tracker = PortfolioTracker(Decimal("10000"))
    tracker.seed_position(INSTRUMENT, Decimal("10"), Decimal("400"), Decimal("400"))
    cash_before = tracker.cash
    engine = cast(
        TradingEngine,
        SimpleNamespace(
            _tracker=tracker,
            _trades=[],
            adopted_order_ids=frozenset(),
            known_customer_orders=None,
            customer_orders=(),
            recovered_working=SimpleNamespace(instruments=frozenset()),
            had_prior_record=True,
            is_settled_unclaimed=lambda _i, _q, _s: False,
            record_account_comparison_sample=record_sample,
            pause_instrument_basis_mismatch=paused.append,
        ),
    )
    adapter.reconcile_at_startup(engine)
    assert comparisons.comparison(INSTRUMENT).status is AccountComparisonStatus.POSSIBLE_SPLIT
    assert tracker.portfolio.positions[INSTRUMENT].entry_price == Decimal("400")
    assert tracker.cash == cash_before

    positions = adapter.get_positions()
    assert positions[INSTRUMENT].quantity == Decimal("40")
    assert positions[INSTRUMENT].entry_price is None
    assert positions[INSTRUMENT].mark_price is None
