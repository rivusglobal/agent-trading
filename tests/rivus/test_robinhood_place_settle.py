"""What becomes of a Robinhood place-order: accepted, declined or held.

``settle_place`` decides. These tests drive the real ``RobinhoodExchangeAdapter`` over the real
``RobinhoodMCPAdapter`` and an in-memory MCP server (``httpx.MockTransport``) that answers the
post with real-shaped bodies and lists orders as ``get_equity_orders`` spells them. Robinhood
takes no client order id, so its listing matches by fingerprint, and a fingerprint match is never
proof of a refusal. Nothing reaches a venue.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from functools import partial
from types import SimpleNamespace
from typing import cast

import httpx
import pytest

from rivus.adapters.local.brokers.trading_authorization import TradingAuthorizationStore
from rivus.adapters.robinhood.live_wiring import VENUE_LIVE_ADAPTER_POLICY
from rivus.adapters.robinhood.market_data_exchange import (
    RobinhoodExchangeAdapter,
    RobinhoodOpenBuyOrderError,
)
from rivus.adapters.robinhood.trading.constant import (
    VENUE_CONFIRM_CLOCK_SKEW_SECONDS,
    VENUE_TEXT_MAX_CHARS,
)
from rivus.adapters.robinhood.trading.mcp_adapter import RobinhoodMCPAdapter
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.account_comparison import (
    AccountComparisonTracker,
    InstrumentAccountState,
)
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter, LiveAdapterPacing
from rivus.core.trading.engine.orders.admission import AllAdmissionGates
from rivus.core.trading.engine.orders.types import MarketFillRequest
from rivus.core.trading.engine.portfolio.tracker import PortfolioTracker
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.exchange import Order, OrderStatus
from rivus.core.trading.live.constant import PLACE_SETTLE_DEADLINE_SECONDS
from rivus.core.trading.live.execution_engine import ExecutionEngine, OrderStateUnknownError
from rivus.core.trading.live.state_records import InFlightOrder

INSTRUMENT = "alpaca_equity:AAPL"
LIMIT_BUY = Order(
    "o-1", INSTRUMENT, SignalOrderType.LIMIT, "buy", Decimal("3"), limit_price=Decimal("101.25")
)
REFUSAL: JsonValue = {"success": False, "error": "confirmation timed out"}


def _data(value: JsonValue) -> JsonValue:
    return {"result": {"data": value}}


def _row(venue_id: str, *, age: timedelta = timedelta(0), **fields: JsonValue) -> JsonValue:
    """A ``get_equity_orders`` row matching ``LIMIT_BUY``'s fingerprint, created ``age`` ago."""
    row: dict[str, JsonValue] = {
        "id": venue_id,
        "symbol": "AAPL",
        "side": "buy",
        "quantity": "3",
        "type": "limit",
        "price": "101.25",
        "state": "queued",
        "created_at": (datetime.now(timezone.utc) - age).isoformat(),
    }
    row.update(fields)
    return row


class _Server:
    """One Robinhood account behind the MCP ``tools/call`` endpoint."""

    def __init__(self) -> None:
        self.post: httpx.Response = httpx.Response(200, json=_data({"id": "rh-1"}))
        self.landed: list[JsonValue] = []  # rows the post leaves listed, whatever it answered
        self.rows: list[JsonValue] = []
        self.positions: list[JsonValue] = []
        self.post_raises: Exception | None = None
        self.listing_fails = False
        self.listing_not_an_object = False
        self.listing_rate_limited = False
        self.posts = 0

    def handle(self, request: httpx.Request) -> httpx.Response:
        params = json.loads(request.content)["params"]
        tool = params["name"]
        if tool == "get_portfolio":
            return httpx.Response(200, json=_data({"equity": "1000", "cash": "1000"}))
        if tool == "get_equity_positions":
            return httpx.Response(200, json=_data(list(self.positions)))
        if tool == "get_equity_orders":
            if self.listing_fails:
                return httpx.Response(503, text="unavailable")
            if self.listing_not_an_object:
                return httpx.Response(200, json={"result": ["not", "an", "object"]})
            if self.listing_rate_limited:
                return httpx.Response(429)
            return httpx.Response(200, json=_data(list(self.rows)))
        if tool == "place_equity_order":
            self.posts += 1
            if self.post_raises is not None:
                raise self.post_raises
            self.rows.extend(self.landed)
            return self.post
        raise AssertionError(f"unexpected MCP tool {tool}")


def _adapter(monkeypatch: pytest.MonkeyPatch, server: _Server) -> RobinhoodExchangeAdapter:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    transport = httpx.MockTransport(server.handle)
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    return RobinhoodExchangeAdapter(
        broker=RobinhoodMCPAdapter(token="token"),
        account_id="RH1",
        user_id="u1",
        instrument_ids=[INSTRUMENT],
        authorization_store=TradingAuthorizationStore(lambda _user: None),
    )


def _submit(
    monkeypatch: pytest.MonkeyPatch, post: httpx.Response, landed: list[JsonValue]
) -> tuple[RobinhoodExchangeAdapter, _Server, Order]:
    server = _Server()
    server.post = post
    server.landed = landed
    return _adapter(monkeypatch, server), server, LIMIT_BUY


def test_an_answer_naming_an_order_is_accepted_and_tracked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post = httpx.Response(200, json=_data({"id": "rh-1", "state": "queued"}))
    adapter, _server, order = _submit(monkeypatch, post, [_row("rh-1")])

    submission = adapter.submit_order(order)

    assert (submission.success, submission.exchange_order_id) == (True, "rh-1")
    assert adapter.get_order_status("o-1") is not None


def test_an_accepted_order_is_tracked_under_its_instrument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post = httpx.Response(200, json=_data({"id": "rh-1", "state": "queued"}))
    filled = _row("rh-1", state="filled", cumulative_quantity="3", average_price="101.25")
    adapter, _server, order = _submit(monkeypatch, post, [filled])
    adapter.submit_order(order)

    fills = adapter.get_fills("o-1")

    assert [(fill.instrument_id, fill.quantity, fill.price) for fill in fills] == [
        (INSTRUMENT, Decimal("3"), Decimal("101.25"))
    ]


def test_an_answer_naming_an_order_is_accepted_before_the_listing_shows_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post = httpx.Response(200, json=_data({"id": "rh-1", "state": "queued"}))
    adapter, _server, order = _submit(monkeypatch, post, [])

    submission = adapter.submit_order(order)

    assert (submission.success, submission.exchange_order_id) == (True, "rh-1")


def test_an_answer_naming_an_order_beside_a_failure_message_is_held_not_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post = httpx.Response(200, json=_data({"id": "rh-9", "error": "account restricted"}))
    adapter, _server, order = _submit(monkeypatch, post, [])

    with pytest.raises(OrderStateUnknownError):
        adapter.submit_order(order)


def test_a_refusal_the_listing_confirms_absent_is_declined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, server, order = _submit(monkeypatch, httpx.Response(200, json=_data(REFUSAL)), [])

    submission = adapter.submit_order(order)

    assert (submission.success, submission.decline_reason) == (
        False,
        OrderDeclineReason.VENUE_REJECTED,
    )
    assert "confirmation timed out" in (submission.error_message or "")
    assert server.posts == 1


@pytest.mark.parametrize(
    "landed",
    [
        pytest.param(lambda: [_row("rh-old", age=timedelta(hours=1))], id="older-identical-order"),
        pytest.param(lambda: [_row("rh-2", side="sell")], id="other-side"),
        pytest.param(lambda: [_row("rh-2", quantity="4")], id="other-size"),
    ],
)
def test_a_refusal_is_declined_when_only_unrelated_orders_are_listed(
    monkeypatch: pytest.MonkeyPatch, landed: Callable[[], list[JsonValue]]
) -> None:
    post = httpx.Response(200, json=_data(REFUSAL))
    adapter, _server, order = _submit(monkeypatch, post, landed())

    submission = adapter.submit_order(order)

    assert submission.decline_reason is OrderDeclineReason.VENUE_REJECTED


@pytest.mark.parametrize("state", ["queued", "filled", "failed", "rejected"])
def test_a_refused_post_the_listing_shows_is_adopted_never_declined(
    monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    post = httpx.Response(200, json=_data(REFUSAL))
    adapter, _server, order = _submit(monkeypatch, post, [_row("rh-landed", state=state)])

    submission = adapter.submit_order(order)

    assert (submission.success, submission.exchange_order_id) == (True, "rh-landed")


def test_a_match_with_a_null_id_is_adopted_under_its_order_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post = httpx.Response(200, json=_data(REFUSAL))
    landed = [_row("rh-ignored", id=None, order_id="rh-5")]
    adapter, _server, order = _submit(monkeypatch, post, landed)

    submission = adapter.submit_order(order)

    assert (submission.success, submission.exchange_order_id) == (True, "rh-5")


class _OwnedLock:
    """The adapter's lock, reporting whether the current thread holds it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.owner: int | None = None

    def __enter__(self) -> None:
        self._lock.acquire()
        self.owner = threading.get_ident()

    def __exit__(self, *_exc: object) -> None:
        self.owner = None
        self._lock.release()


class _LockCheckedOrders:
    """The tracked-order map, recording whether each full read ran under the lock."""

    def __init__(self, lock: _OwnedLock) -> None:
        self._guard = lock
        self._items: dict[str, object] = {}
        self.reads_held: list[bool] = []

    def values(self) -> list[object]:
        self.reads_held.append(self._guard.owner == threading.get_ident())
        return list(self._items.values())

    def get(self, key: str) -> object | None:
        return self._items.get(key)

    def __setitem__(self, key: str, value: object) -> None:
        self._items[key] = value


def test_the_tracked_set_is_read_under_the_adapter_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    post = httpx.Response(200, json=_data(REFUSAL))
    adapter, _server, order = _submit(monkeypatch, post, [_row("rh-landed")])
    lock = _OwnedLock()
    orders = _LockCheckedOrders(lock)
    monkeypatch.setattr(adapter, "_lock", lock)
    monkeypatch.setattr(adapter, "_orders", orders)

    submission = adapter.submit_order(order)

    assert submission.exchange_order_id == "rh-landed"
    assert orders.reads_held == [True]


def test_a_rejection_reason_is_bounded_in_the_hold_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reason = "r" * (VENUE_TEXT_MAX_CHARS * 5)
    post = httpx.Response(200, json=_data({"id": "rh-9", "error": reason}))
    adapter, _server, order = _submit(monkeypatch, post, [])

    with pytest.raises(OrderStateUnknownError) as held:
        adapter.submit_order(order)

    assert "r" * VENUE_TEXT_MAX_CHARS in str(held.value)
    assert "r" * (VENUE_TEXT_MAX_CHARS + 1) not in str(held.value)


UNCLEAR_POSTS = {
    "MCP HTTP 500": httpx.Response(500, text="upstream error"),
    "MCP HTTP 400": httpx.Response(400, text="bad gateway request"),
    "MCP HTTP 429": httpx.Response(429),
    "200 body naming no order": httpx.Response(200, json=_data({"state": "queued"})),
    "200 rejection the MCP adapter did not classify": httpx.Response(
        200, json=_data({"error": "market closed"})
    ),
    "200 failed state naming an order": httpx.Response(
        200, json=_data({"id": "rh-9", "state": "failed", "error": "x"})
    ),
    "200 list body": httpx.Response(200, json=_data([{"id": "rh-9"}])),
}


@pytest.mark.parametrize("post", UNCLEAR_POSTS.values(), ids=UNCLEAR_POSTS.keys())
def test_an_unclear_answer_with_nothing_listed_is_held_never_declined(
    monkeypatch: pytest.MonkeyPatch, post: httpx.Response
) -> None:
    adapter, server, order = _submit(monkeypatch, post, [])

    with pytest.raises(OrderStateUnknownError):
        adapter.submit_order(order)
    assert server.posts == 1


@pytest.mark.parametrize("post", UNCLEAR_POSTS.values(), ids=UNCLEAR_POSTS.keys())
def test_an_unclear_answer_the_listing_shows_is_adopted(
    monkeypatch: pytest.MonkeyPatch, post: httpx.Response
) -> None:
    adapter, _server, order = _submit(monkeypatch, post, [_row("rh-landed")])

    submission = adapter.submit_order(order)

    assert (submission.success, submission.exchange_order_id) == (True, "rh-landed")


def test_an_order_this_adapter_already_tracks_is_never_adopted_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _Server()
    server.post = httpx.Response(200, json=_data({"id": "rh-1"}))
    server.landed = [_row("rh-1")]
    adapter = _adapter(monkeypatch, server)
    adapter.submit_order(LIMIT_BUY)
    server.post = httpx.Response(200, json=_data(REFUSAL))
    server.landed = []

    submission = adapter.submit_order(
        Order(
            "o-2",
            INSTRUMENT,
            SignalOrderType.LIMIT,
            "buy",
            Decimal("3"),
            limit_price=Decimal("101.25"),
        )
    )

    assert submission.decline_reason is OrderDeclineReason.VENUE_REJECTED


@pytest.mark.parametrize(
    "landed",
    [
        pytest.param(lambda: [_row("rh-a"), _row("rh-b")], id="two-matches"),
        pytest.param(lambda: [_row("rh-a", created_at=None)], id="match-without-creation-time"),
        pytest.param(lambda: [_row("rh-a", created_at="yesterday")], id="unreadable-creation-time"),
        pytest.param(lambda: [_row("rh-a", quantity="three")], id="unreadable-quantity"),
        pytest.param(lambda: ["an order"], id="row-not-an-object"),
        pytest.param(lambda: [_row("rh-a", id="", order_id="rh-a")], id="match-with-a-blank-id"),
    ],
)
def test_a_refusal_with_an_ambiguous_listing_is_held(
    monkeypatch: pytest.MonkeyPatch, landed: Callable[[], list[JsonValue]]
) -> None:
    post = httpx.Response(200, json=_data(REFUSAL))
    adapter, _server, order = _submit(monkeypatch, post, landed())

    with pytest.raises(OrderStateUnknownError):
        adapter.submit_order(order)


class _LateClock:
    """The settle deadline is set at 0 s; the first listing read ends at ``read_ended``."""

    def __init__(self, read_ended: float) -> None:
        self._readings = iter([0.0, 0.0])
        self._read_ended = read_ended

    def monotonic(self) -> float:
        return next(self._readings, self._read_ended)

    def sleep(self, _seconds: float, /) -> None:
        return None


@pytest.mark.parametrize("read_ended", [PLACE_SETTLE_DEADLINE_SECONDS, 31.0])
def test_a_listing_read_that_ends_at_or_after_the_settle_deadline_is_held(
    monkeypatch: pytest.MonkeyPatch, read_ended: float
) -> None:
    post = httpx.Response(200, json=_data(REFUSAL))
    adapter, _server, order = _submit(monkeypatch, post, [_row("rh-landed")])
    clock = _LateClock(read_ended)
    monkeypatch.setattr("rivus.adapters.robinhood.market_data_exchange.time", clock)

    with pytest.raises(OrderStateUnknownError):
        adapter.submit_order(order)


@pytest.mark.parametrize(
    "failure", ["listing_fails", "listing_not_an_object", "listing_rate_limited"]
)
def test_a_refusal_with_an_unreadable_listing_is_held(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    adapter, server, order = _submit(monkeypatch, httpx.Response(200, json=_data(REFUSAL)), [])
    setattr(server, failure, True)

    with pytest.raises(OrderStateUnknownError):
        adapter.submit_order(order)


SENT_AT = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)


class _SteppingClock:
    """The first ``now()`` is the send time; every later one is an hour on."""

    def __init__(self) -> None:
        self._calls = 0

    def now(self, tz: timezone) -> datetime:
        self._calls += 1
        return SENT_AT + timedelta(hours=self._calls - 1)


def test_an_order_created_exactly_one_skew_before_the_send_is_ours(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The listing window opens at the send time less the clock-skew allowance, inclusive."""
    post = httpx.Response(200, json=_data(REFUSAL))
    edge = SENT_AT - timedelta(seconds=VENUE_CONFIRM_CLOCK_SKEW_SECONDS)
    adapter, _server, order = _submit(
        monkeypatch, post, [_row("rh-landed", created_at=edge.isoformat())]
    )
    monkeypatch.setattr("rivus.adapters.robinhood.market_data_exchange.datetime", _SteppingClock())

    submission = adapter.submit_order(order)

    assert (submission.success, submission.exchange_order_id) == (True, "rh-landed")


def test_a_reduce_only_order_is_matched_by_the_size_it_was_clamped_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A landed clamped exit is ours; declining it would send the exit a second time."""
    landed = _row("rh-landed", side="sell", quantity="3")
    adapter, server, _order = _submit(
        monkeypatch, httpx.Response(200, json=_data(REFUSAL)), [landed]
    )
    server.positions = [{"symbol": "AAPL", "quantity": "3"}]
    exit_order = Order(
        "o-9",
        INSTRUMENT,
        SignalOrderType.LIMIT,
        "sell",
        Decimal("5"),
        limit_price=Decimal("101.25"),
        reduce_only=True,
    )

    submission = adapter.submit_order(exit_order)

    assert (submission.success, submission.exchange_order_id) == (True, "rh-landed")


def test_an_identical_order_just_older_than_the_skew_allowance_is_not_ours(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    older = _row("rh-old", age=timedelta(seconds=VENUE_CONFIRM_CLOCK_SKEW_SECONDS + 1))
    adapter, _server, order = _submit(
        monkeypatch, httpx.Response(200, json=_data(REFUSAL)), [older]
    )

    submission = adapter.submit_order(order)

    assert submission.decline_reason is OrderDeclineReason.VENUE_REJECTED


def test_an_unreadable_unrelated_row_does_not_hold_the_order_that_landed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unrelated = _row("rh-x", symbol="MSFT", id="")
    landed = [unrelated, _row("rh-landed")]
    adapter, _server, order = _submit(monkeypatch, httpx.Response(200, json=_data(REFUSAL)), landed)

    submission = adapter.submit_order(order)

    assert (submission.success, submission.exchange_order_id) == (True, "rh-landed")


def test_a_tracked_order_listed_with_a_blank_id_is_skipped_by_its_order_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _Server()
    adapter = _adapter(monkeypatch, server)
    adapter.submit_order(LIMIT_BUY)
    server.post = httpx.Response(200, json=_data(REFUSAL))
    server.rows = [_row("rh-1", id="", order_id="rh-1")]

    submission = adapter.submit_order(
        Order(
            "o-2",
            INSTRUMENT,
            SignalOrderType.LIMIT,
            "buy",
            Decimal("3"),
            limit_price=Decimal("101.25"),
        )
    )

    assert submission.decline_reason is OrderDeclineReason.VENUE_REJECTED


def test_an_unexpected_failure_at_the_post_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, server, order = _submit(monkeypatch, httpx.Response(200), [])
    server.post_raises = RuntimeError("bug")

    with pytest.raises(RuntimeError, match="bug"):
        adapter.submit_order(order)


class _RecordingServer(_Server):
    def __init__(self) -> None:
        super().__init__()
        self.placed: list[JsonValue] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        params = json.loads(request.content)["params"]
        if params["name"] == "place_equity_order":
            self.placed.append(params["arguments"])
        return super().handle(request)


@pytest.mark.parametrize(
    ("held", "quantity", "landed", "sent"),
    [
        (
            [],
            "3",
            {"side": "buy", "type": "market", "price": None},
            {"order_type": "market"},
        ),
        (
            [{"symbol": "AAPL", "quantity": "3"}],
            "-3",
            {"side": "sell", "type": "market", "price": None},
            {"order_type": "market"},
        ),
    ],
)
def test_a_market_order_stays_market_for_both_entries_and_exits(
    monkeypatch: pytest.MonkeyPatch,
    held: list[JsonValue],
    quantity: str,
    landed: dict[str, JsonValue],
    sent: dict[str, str],
) -> None:
    server = _RecordingServer()
    server.positions = held
    server.landed = [
        {
            **cast(
                dict[str, JsonValue],
                _row("rh-1", state="filled", cumulative_quantity="3", average_price="101.25"),
            ),
            **landed,
        }
    ]
    live = LiveAdapter(
        ExecutionEngine(_adapter(monkeypatch, server)),
        None,
        VENUE_LIVE_ADAPTER_POLICY,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _s: None, clock=lambda: 0.0),
    )
    now = datetime(2026, 12, 7, tzinfo=timezone.utc)
    bar = Bar(INSTRUMENT, now, Frequency.M_1, 101.257, 101.257, 101.257, 101.257, 1.0, 1, True)

    result = live.try_fill_market_order(
        MarketFillRequest(INSTRUMENT, "engine-1", Decimal(quantity), reduce_only=False), bar, now
    )

    assert len(server.placed) == 1
    placed = server.placed[0]
    assert isinstance(placed, dict)
    assert {key: placed.get(key) for key in sent} == sent
    assert ("limit_price" in placed) == (sent["order_type"] == "limit")
    assert result.filled


def _without(row: JsonValue, field: str) -> JsonValue:
    return {key: value for key, value in cast(dict[str, JsonValue], row).items() if key != field}


def _startup_engine(*, had_prior_record: bool = False) -> TradingEngine:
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
            _tracker=PortfolioTracker(Decimal("1000")),
            _record_trade=lambda _trade: None,
            _trades=[],
            adopted_order_ids=frozenset(),
            recovered_working=SimpleNamespace(instruments=frozenset()),
            had_prior_record=had_prior_record,
            customer_orders=(),
            known_customer_orders=None,
            is_settled_unclaimed=lambda _i, _q, _s: False,
            record_account_comparison_sample=record_sample,
        ),
    )


@pytest.mark.parametrize(
    ("resting", "refused"),
    [
        (_row("rh-9"), True),
        (_row("rh-9", state="cancelled"), False),
        (_row("rh-9", symbol="MSFT"), False),
        (_row("rh-9", side="sell"), False),
        (_row("rh-9", state="some_new_state"), True),
        (_without(_row("rh-9", symbol="MSFT"), "quantity"), False),
        (_without(_row("rh-9", side="sell"), "quantity"), False),
    ],
)
def test_a_buy_open_on_an_engine_symbol_refuses_the_start_until_the_owner_cancels_it(
    monkeypatch: pytest.MonkeyPatch, resting: JsonValue, refused: bool
) -> None:
    server = _Server()
    server.rows = [resting]
    adapter = _adapter(monkeypatch, server)

    if refused:
        with pytest.raises(RobinhoodOpenBuyOrderError, match=r"rh-9 \(AAPL\)"):
            adapter.reconcile_at_startup(_startup_engine(had_prior_record=True))
    else:
        adapter.reconcile_at_startup(_startup_engine(had_prior_record=True))
    assert server.posts == 0


def test_an_unreadable_order_listing_refuses_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _Server()
    server.listing_fails = True

    with pytest.raises(RobinhoodOpenBuyOrderError, match="could not be read"):
        _adapter(monkeypatch, server).reconcile_at_startup(_startup_engine())


@pytest.mark.parametrize(
    "booted",
    [
        _without(_row("rh-9", state="filled", dollar_based_amount="50"), "quantity"),
        _row("rh-9", state="cancelled", created_at="2026-12-01T10:00:00"),
    ],
)
def test_a_finished_buy_the_full_parse_cannot_read_does_not_refuse_the_start(
    monkeypatch: pytest.MonkeyPatch, booted: JsonValue
) -> None:
    server = _Server()
    server.rows = [booted]

    _adapter(monkeypatch, server).reconcile_at_startup(_startup_engine())


@pytest.mark.parametrize(
    ("unreadable", "named"),
    [
        (_without(_row("rh-9", dollar_based_amount="50"), "quantity"), r"rh-9 \(AAPL\)"),
        (_without(_row("rh-9"), "symbol"), "'rh-9' names no readable symbol"),
    ],
)
def test_an_open_buy_the_full_parse_cannot_read_refuses_the_start_by_name(
    monkeypatch: pytest.MonkeyPatch, unreadable: JsonValue, named: str
) -> None:
    server = _Server()
    server.rows = [unreadable]

    with pytest.raises(RobinhoodOpenBuyOrderError, match=named):
        _adapter(monkeypatch, server).reconcile_at_startup(_startup_engine())


def _record(**fields: object) -> InFlightOrder:
    record = InFlightOrder(
        "o-1",
        INSTRUMENT,
        "buy",
        Decimal("3"),
        False,
        sent_at=datetime.now(timezone.utc),
        limit_price=Decimal("101.25"),
        position_before=Decimal("0"),
    )
    return replace(record, **fields)


def _three_shares() -> JsonValue:
    return {"symbol": "AAPL", "quantity": "3", "average_cost": "101", "current_price": "101"}


@pytest.mark.parametrize("number", ["rh-9", None], ids=["saved-number", "made-before-the-send"])
def test_an_order_from_before_the_restart_is_found(
    monkeypatch: pytest.MonkeyPatch, number: str | None
) -> None:
    """Without a saved number, an order made before the send is the owner's: it is not cancelled,
    and an open buy still refuses the start."""
    server = _Server()
    server.rows = [_row("rh-9", age=timedelta(seconds=20))]
    adapter = _adapter(monkeypatch, server)

    found = adapter.recover_sent_order(_record(exchange_order_id=number))

    assert found is not None and found.exchange_order_id == "rh-9"
    if number is None:
        assert not adapter.cancel_order("o-1")
        with pytest.raises(RobinhoodOpenBuyOrderError):
            adapter.reconcile_at_startup(_startup_engine())
    else:
        adapter.reconcile_at_startup(_startup_engine())


def test_an_unlisted_buy_counts_as_filled_only_when_the_account_holds_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _Server()
    server.positions = [_three_shares()]
    adapter = _adapter(monkeypatch, server)

    found = adapter.recover_sent_order(_record())

    assert found is not None and found.status is OrderStatus.FILLED
    assert adapter.get_fills("o-1") == [], "the holdings already count it"


def test_an_unlisted_buy_that_nothing_shows_stays_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _adapter(monkeypatch, _Server())
    with pytest.raises(OrderStateUnknownError):
        adapter.recover_sent_order(_record())
    with pytest.raises(OrderStateUnknownError):
        adapter.get_order_by_client_id(INSTRUMENT, "o-1")


def test_an_unlisted_exit_is_given_up(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _adapter(monkeypatch, _Server())
    assert adapter.recover_sent_order(_record(side="sell", reduce_only=True)) is None


def test_an_exit_is_freed_by_a_good_read_after_the_one_at_the_start_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _Server()
    server.listing_fails = True
    adapter = _adapter(monkeypatch, server)
    with pytest.raises(OrderStateUnknownError):
        adapter.recover_sent_order(_record(side="sell", reduce_only=True))
    with pytest.raises(OrderStateUnknownError):
        adapter.get_order_by_client_id(INSTRUMENT, "o-1")

    server.listing_fails = False

    assert adapter.get_order_by_client_id(INSTRUMENT, "o-1") is None


def test_an_unanswered_exit_is_freed_within_the_run_by_a_good_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, server, order = _submit(monkeypatch, httpx.Response(503, text="unclear"), [])
    server.positions = [_three_shares()]
    with pytest.raises(OrderStateUnknownError):
        adapter.submit_order(replace(order, side="sell", reduce_only=True))

    server.listing_fails = True
    with pytest.raises(OrderStateUnknownError):
        adapter.get_order_by_client_id(INSTRUMENT, "o-1")
    server.listing_fails = False

    assert adapter.get_order_by_client_id(INSTRUMENT, "o-1") is None


@pytest.mark.parametrize(
    "age", [20, 1, 0, -1], ids=["long-before", "before", "at-the-send", "after"]
)
def test_the_owners_equal_order_is_never_cancelled(
    monkeypatch: pytest.MonkeyPatch, age: int
) -> None:
    owners = _row("rh-owner", age=timedelta(seconds=age))
    adapter, _server, order = _submit(monkeypatch, httpx.Response(503, text="unclear"), [owners])

    submission = adapter.submit_order(order)

    assert submission.exchange_order_id == "rh-owner"
    assert not adapter.cancel_order("o-1")
