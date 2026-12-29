"""The Polymarket US adapter: what it sends, what it seeds and what it refuses.

The real REST client runs over a fake HTTP session shaped like the public API docs.
"""

from __future__ import annotations

import base64
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from typing import cast
from urllib.parse import urlsplit

import pytest
import requests

from rivus.adapters.local.brokers.trading_authorization import (
    TradingAuthorizationStore,
    TradingCaps,
)
from rivus.adapters.polymarket_us.trading.exchange_adapter import (
    PolymarketUsAccountUnusableError,
    PolymarketUsExchangeAdapter,
    PolymarketUsUnexpectedHoldingError,
)
from rivus.adapters.polymarket_us.trading.live_order_permit import PolymarketUsLiveOrderPermit
from rivus.adapters.polymarket_us.trading.rest_client import PolymarketUsRestClient
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.trading.engine.account.snapshot_reader import AccountSnapshotReader
from rivus.core.trading.engine.portfolio.tracker import PortfolioTracker
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.exchange import Order
from tests.support.trading_record_rows import TradingRecordRows

_SLUG = "aec-nfl-kc-buf-2026-12-13"
_ID = f"polymarket_us:{_SLUG}"


class _Response:
    status_code = 200
    content = b"{}"

    def __init__(self, body: dict[str, object]) -> None:
        self._body = body

    def json(self) -> dict[str, object]:
        return self._body

    def raise_for_status(self) -> None:
        return None


class _Venue:
    """The HTTP session: one market on a half-cent tick that trades whole contracts."""

    def __init__(self) -> None:
        self.market: dict[str, object] = {"orderPriceMinTickSize": 0.005, "minimumTradeQty": 1}
        self.positions: dict[str, object] = {}
        self.balance: dict[str, object] = {
            "currency": "USD",
            "currentBalance": 100.0,
            "buyingPower": 80.0,
            "assetNotional": 30.0,
        }
        self.posts: list[tuple[dict[str, object], dict[str, str]]] = []
        self.open_orders: list[dict[str, object]] = []
        self.offers: list[dict[str, object]] = []
        self.post_status = 200
        self.listed = True

    def hold(self, slug: str, net: str) -> None:
        self.positions[slug] = {
            "netPositionDecimal": net,
            "cost": {"value": "1.20", "currency": "USD"},
            "updateTime": "2026-12-07T00:00:00Z",
        }

    def get(self, url: str, **_: object) -> _Response:
        if not self.listed and "/v1/market" in url:
            raise requests.HTTPError("404 no such market")
        level = {"px": {"value": "0.40", "currency": "USD"}}
        bodies: dict[str, dict[str, object]] = {
            f"/v1/market/slug/{_SLUG}": {"market": self.market},
            f"/v1/markets/{_SLUG}/book": {"marketData": {"bids": [level], "offers": self.offers}},
            "/v1/orders/open": {"orders": self.open_orders},
            "/v1/portfolio/positions": {"positions": self.positions, "eof": True},
            "/v1/account/balances": {"balances": [self.balance]},
        }
        return _Response(bodies[urlsplit(url).path])

    def post(
        self, url: str, *, json: dict[str, object], headers: dict[str, str], **_: object
    ) -> _Response:
        self.posts.append((json, headers))
        if self.post_status == 400:
            rejected = _Response({"message": "price is not on the market tick"})
            rejected.status_code = 400
            return rejected
        return _Response({"id": f"V{len(self.posts)}"})

    def rest(self, side: str, quantity: int) -> None:
        self.open_orders.append(
            {
                "id": "LEFT-BY-EARLIER-PROCESS",
                "marketSlug": _SLUG,
                "side": f"ORDER_SIDE_{side}",
                "type": "ORDER_TYPE_LIMIT",
                "price": {"value": "0.60", "currency": "USD"},
                "quantity": quantity,
                "cumQuantity": 0,
                "leavesQuantity": quantity,
                "tif": "TIME_IN_FORCE_GOOD_TILL_CANCEL",
                "intent": f"ORDER_INTENT_{side}_LONG",
                "state": "ORDER_STATE_NEW",
                "insertTime": "2026-12-06T00:00:00+00:00",
                "createTime": "2026-12-06T00:00:00+00:00",
            }
        )


@pytest.fixture
def venue(monkeypatch: pytest.MonkeyPatch) -> _Venue:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    return _Venue()


def _adapter(
    venue: _Venue, store: TradingAuthorizationStore | None = None
) -> PolymarketUsExchangeAdapter:
    client = PolymarketUsRestClient(
        cast(requests.Session, venue),
        lambda: 1_800_000_000_000,
        "key-id",
        base64.b64encode(bytes(32)).decode(),
    )
    return PolymarketUsExchangeAdapter(
        client=client,
        permit=PolymarketUsLiveOrderPermit(authorization_id="test", issued_to="test"),
        now=lambda: datetime(2026, 12, 7, tzinfo=timezone.utc),
        instrument_ids=[_ID],
        authorization_store=store or TradingAuthorizationStore(lambda _user: None),
    )


def _engine() -> TradingEngine:
    tracker = PortfolioTracker(Decimal("100"))
    return cast(
        TradingEngine,
        SimpleNamespace(
            _tracker=tracker,
            _record_trade=tracker.apply_trade,
            _trades=[],
            recovered_working=SimpleNamespace(instruments=frozenset()),
        ),
    )


def _buy(quantity: str, price: str, order_id: str = "E1") -> Order:
    return Order(order_id, _ID, SignalOrderType.LIMIT, "buy", Decimal(quantity), Decimal(price))


def test_create_is_on_the_market_grid_automatic_and_keyed_per_placement(venue: _Venue) -> None:
    adapter = _adapter(venue)

    assert adapter.submit_order(_buy("2.7", "0.553")).success
    assert adapter.submit_order(_buy("1", "0.55", "E2")).success

    (body, headers), (_, second_headers) = venue.posts
    assert body["price"] == {"value": "0.55", "currency": "USD"}
    assert body["quantity"] == 2.0
    assert body["manualOrderIndicator"] == "MANUAL_ORDER_INDICATOR_AUTOMATIC"
    assert headers["Idempotency-Key"] != second_headers["Idempotency-Key"]
    assert adapter.unplaceable_below(_ID) == Decimal("1")


def test_an_order_that_names_its_id_is_keyed_by_it(venue: _Venue) -> None:
    order = replace(_buy("2", "0.55"), client_order_id="from-the-stop")

    assert _adapter(venue).submit_order(order).success

    ((_, headers),) = venue.posts
    assert headers["Idempotency-Key"] == "from-the-stop"


@pytest.mark.parametrize(
    ("quantity", "price", "tick", "reason"),
    [
        ("0.5", "0.55", 0.005, OrderDeclineReason.BELOW_VENUE_MINIMUM),
        ("1", "0.995", 0.005, OrderDeclineReason.LOCAL_VALIDATION_FAILED),
        ("1", "0.005", 0.001, OrderDeclineReason.LOCAL_VALIDATION_FAILED),
        ("1", "0.55", None, OrderDeclineReason.ORDER_BOOK_UNAVAILABLE),
    ],
)
def test_an_order_the_market_cannot_take_is_never_sent(
    venue: _Venue, quantity: str, price: str, tick: float | None, reason: OrderDeclineReason
) -> None:
    venue.market["orderPriceMinTickSize"] = tick

    result = _adapter(venue).submit_order(_buy(quantity, price))

    assert result.decline_reason is reason
    assert venue.posts == []


def test_a_restarted_engine_is_seeded_and_can_close_what_it_inherited(venue: _Venue) -> None:
    venue.hold(_SLUG, "3.0000")
    adapter, engine = _adapter(venue), _engine()
    assert isinstance(adapter, AccountSnapshotReader)

    adapter.reconcile_at_startup(engine)

    seeded = engine._tracker.portfolio.positions[_ID]
    assert (seeded.quantity, seeded.entry_price, seeded.current_price) == (
        Decimal("3"),
        Decimal("0.4"),
        Decimal("0.40"),
    )
    stop = Order("S1", _ID, SignalOrderType.MARKET, "sell", Decimal("3"), reduce_only=True)
    assert adapter.submit_order(stop).success
    body = venue.posts[0][0]
    assert (body["intent"], body["tif"], body["price"]) == (
        "ORDER_INTENT_SELL_LONG",
        "TIME_IN_FORCE_IMMEDIATE_OR_CANCEL",
        {"value": "0.01", "currency": "USD"},
    )


@pytest.mark.parametrize(("slug", "net"), [(_SLUG, "-2.0000"), ("another-market", "2.0000")])
def test_startup_halts_on_a_holding_the_engine_cannot_manage(
    venue: _Venue, slug: str, net: str
) -> None:
    venue.hold(slug, net)
    adapter, engine = _adapter(venue), _engine()

    with pytest.raises(PolymarketUsUnexpectedHoldingError):
        adapter.reconcile_at_startup(engine)

    assert engine._tracker.portfolio.positions == {}
    assert adapter.get_positions()[f"polymarket_us:{slug}"].quantity == Decimal(net)


def test_a_holding_removed_from_the_strategy_stays_managed_while_the_book_holds_it(
    venue: _Venue,
) -> None:
    venue.hold(_SLUG, "2.0000")
    adapter, engine = _adapter(venue), _engine()
    adapter._instrument_ids = []
    engine._tracker.seed_position(_ID, Decimal("3"), Decimal("0.4"), Decimal("0.4"))

    adapter.reconcile_at_startup(engine)

    assert engine._tracker.get_position_quantity(_ID) == Decimal("2")


def test_a_removed_market_the_venue_no_longer_lists_leaves_the_book(venue: _Venue) -> None:
    adapter, engine = _adapter(venue), _engine()
    adapter._instrument_ids = []
    venue.listed = False
    engine._tracker.seed_position(_ID, Decimal("3"), Decimal("0.4"), Decimal("0.4"))

    adapter.reconcile_at_startup(engine)

    assert engine._tracker.get_position_quantity(_ID) == 0


def test_account_snapshot_never_counts_securities_as_equity(venue: _Venue) -> None:
    adapter = _adapter(venue)

    snapshot = adapter.read_account_snapshot()

    assert (snapshot.equity, snapshot.gross_exposure) == (Decimal("80"), Decimal("30"))
    del venue.balance["assetNotional"]
    with pytest.raises(PolymarketUsAccountUnusableError):
        adapter.read_account_snapshot()


def _sell(quantity: str, order_id: str) -> Order:
    return Order(order_id, _ID, SignalOrderType.LIMIT, "sell", Decimal(quantity), Decimal("0.40"))


def test_a_sell_an_earlier_process_left_resting_is_never_sold_again(venue: _Venue) -> None:
    venue.hold(_SLUG, "3.0000")
    venue.rest("SELL", 2)
    adapter = _adapter(venue)
    adapter.reconcile_at_startup(_engine())

    refused = adapter.submit_order(_sell("2", "S1"))

    assert refused.decline_reason is OrderDeclineReason.EXCEEDS_HELD_TOKEN
    assert venue.posts == []
    assert adapter.submit_order(_sell("1", "S2")).success
    assert venue.posts[0][0]["quantity"] == 1.0


def test_a_venue_rejection_makes_the_next_order_reread_the_market_tick(venue: _Venue) -> None:
    adapter = _adapter(venue)
    venue.post_status = 400
    assert adapter.submit_order(_buy("1", "0.555")).decline_reason is (
        OrderDeclineReason.VENUE_REJECTED
    )
    venue.market["orderPriceMinTickSize"] = 0.01
    venue.post_status = 200

    assert adapter.submit_order(_buy("1", "0.555", "E2")).success

    assert venue.posts[1][0]["price"] == {"value": "0.55", "currency": "USD"}


def test_a_buy_an_earlier_process_left_resting_stops_startup(venue: _Venue) -> None:
    venue.rest("BUY", 5)
    adapter, engine = _adapter(venue), _engine()

    with pytest.raises(PolymarketUsAccountUnusableError):
        adapter.reconcile_at_startup(engine)

    assert engine._tracker.portfolio.positions == {}


def test_a_market_buy_is_capped_at_the_price_it_is_sent_at(venue: _Venue) -> None:
    rows = TradingRecordRows()
    store = TradingAuthorizationStore(lambda _user: rows)
    store.record(
        "test",
        "polymarket_us",
        consent_version="v1",
        authorized_at="2026-12-13T00:00:00+00:00",
        caps=TradingCaps(max_order_notional=Decimal("5"), max_position_notional=Decimal("50")),
    )
    venue.offers.append({"px": {"value": "0.60", "currency": "USD"}})
    adapter = _adapter(venue, store)
    market = Order("M1", _ID, SignalOrderType.MARKET, "buy", Decimal("10"))

    assert adapter.submit_order(market).decline_reason is OrderDeclineReason.ORDER_CAP_EXCEEDED
    assert venue.posts == []
    assert adapter.submit_order(replace(market, order_id="M2", quantity=Decimal("8"))).success
    assert venue.posts[0][0]["price"] == {"value": "0.6", "currency": "USD"}


def test_an_order_found_only_by_what_was_sent_is_never_cancelled(
    venue: _Venue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bot's order never arrived; the owner placed the same one at that moment."""
    requests_sent: list[str] = []

    def lose_the_answer(url: str, **_: object) -> _Response:
        requests_sent.append(urlsplit(url).path)
        venue.rest("BUY", 2)
        venue.open_orders[0] |= {
            "id": "OWNERS",
            "insertTime": "2026-12-07T00:00:00+00:00",
            "createTime": "2026-12-07T00:00:00+00:00",
        }
        raise requests.ConnectionError("no answer")

    adapter = _adapter(venue)
    monkeypatch.setattr(venue, "post", lose_the_answer)

    submission = adapter.submit_order(_buy("2", "0.60"))

    assert submission.exchange_order_id == "OWNERS"
    assert not adapter.cancel_order("E1")
    assert len(requests_sent) == 1
