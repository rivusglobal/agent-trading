"""An order whose place answer was lost is looked up by client id outside the engine state lock,
however long that read takes, and then settled by the step. A failed read keeps it held, and
nothing is sent for it again."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

from rivus.adapters.coinbase.exchange import COINBASE_PRODUCTION_URL, CoinbaseExchangeAdapter
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter, LiveAdapterPacing
from rivus.core.trading.engine.orders.types import MarketFillRequest
from rivus.core.trading.exchange import OrderStatus
from rivus.core.trading.live.execution_engine import (
    ExchangeAdapter,
    ExecutionEngine,
    OrderStateUnknownError,
    RecoveredVenueOrder,
)

INSTRUMENT = "coinbase_spot:BTC-USD"
ENGINE_ID = "intent-1"
SIZE = Decimal("0.5")
PAGES = 40
NOW = datetime(2026, 12, 7, tzinfo=timezone.utc)
BAR = Bar(
    instrument_id=INSTRUMENT,
    timestamp=NOW,
    frequency=Frequency.M_1,
    open=50000.0,
    high=50000.0,
    low=50000.0,
    close=50000.0,
    volume=1.0,
    trade_count=1,
    is_sealed=True,
)


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


class _Coinbase(requests.Session):
    """Takes the place-order and loses the answer. Its order list is ``PAGES`` pages of one second
    each with ours on the last; the order is ``state`` (``OPEN`` until cancelled, or ``FILLED``).
    A read of the path ending ``broken`` fails."""

    def __init__(self, clock: _Clock, state: str) -> None:
        super().__init__()
        self._clock = clock
        self.state = state
        self.broken = "none"
        self.client_ids: list[str] = []
        self.reads: list[str] = []
        self.cancels = 0

    def _order(self, client_order_id: str) -> dict[str, object]:
        return {
            "order_id": "cb-1" if client_order_id == self.client_ids[0] else "cb-other",
            "client_order_id": client_order_id,
            "product_id": "BTC-USD",
            "side": "BUY",
            "status": self.state,
            "filled_size": str(SIZE) if self.state == "FILLED" else "0",
            "average_filled_price": "50000" if self.state == "FILLED" else "",
            "order_configuration": {"market_market_ioc": {"base_size": str(SIZE)}},
        }

    def _reply(self, body: dict[str, object]) -> requests.Response:
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(body).encode()
        return response

    def post(self, url: str, data: str = "", **_kwargs: object) -> requests.Response:
        if url.endswith("batch_cancel"):
            self.cancels += 1
            if self.state == "OPEN":
                self.state = "CANCELLED"
            return self._reply({"results": [{"success": self.state == "CANCELLED"}]})
        self.client_ids.append(json.loads(data)["client_order_id"])
        raise requests.exceptions.ReadTimeout("answer lost")

    def get(
        self, url: str, params: dict[str, str] | None = None, **_kwargs: object
    ) -> requests.Response:
        path = url.removeprefix(COINBASE_PRODUCTION_URL)
        self.reads.append(path.rsplit("/", 1)[-1])
        if path.endswith(f"/{self.broken}"):
            refused = self._reply({"error": "refused"})
            refused.status_code = 400
            return refused
        if "/products/" in path:
            return self._reply({"base_increment": "0.00000001", "price_increment": "0.01"})
        if path.endswith("/accounts"):
            return self._reply({"accounts": [], "has_next": False, "cursor": ""})
        if path.endswith("/historical/cb-1"):
            return self._reply({"order": self._order(self.client_ids[0])})
        if path.endswith("/historical/batch"):
            self._clock.now += 1.0
            page = int((params or {}).get("cursor", "0"))
            last = page == PAGES - 1
            row = self._order(self.client_ids[0] if last else f"other-{page}")
            return self._reply({"orders": [row], "has_next": not last, "cursor": str(page + 1)})
        fill = {
            "trade_id": "t-1",
            "order_id": "cb-1",
            "product_id": "BTC-USD",
            "trade_time": "2026-12-07T00:00:00Z",
            "size": str(SIZE),
            "price": "50000",
            "commission": "1",
            "size_in_quote": False,
        }
        return self._reply({"fills": [fill] if self.state == "FILLED" else [], "cursor": ""})


def _live_adapter(venue: ExchangeAdapter, clock: _Clock) -> LiveAdapter:
    return LiveAdapter(
        execution_engine=ExecutionEngine(exchange_adapter=venue),
        pacing=LiveAdapterPacing(
            fill_timeout_seconds=0.0, sleeper=lambda _: None, clock=clock.monotonic
        ),
        order_admission=SimpleNamespace(admit=lambda _request: None),
    )


def _coinbase(clock: _Clock, state: str) -> tuple[LiveAdapter, _Coinbase]:
    venue = _Coinbase(clock, state)
    exchange = CoinbaseExchangeAdapter(
        token_provider=lambda: "t", rate_limit_per_second=1000, http_client=venue
    )
    return _live_adapter(exchange, clock), venue


def _send(adapter: LiveAdapter, instrument_id: str = INSTRUMENT, engine_id: str = ENGINE_ID):
    request = MarketFillRequest(
        instrument_id=instrument_id,
        order_id=engine_id,
        quantity=SIZE,
        reduce_only=engine_id != ENGINE_ID,  # a halted adapter still sends exits
    )
    return adapter.try_fill_market_order(request, BAR, NOW)


def _bar(adapter: LiveAdapter, venue: _Coinbase, clock: _Clock):
    """One sealed bar as the runner drives it: the step (under the state lock), then reconcile."""
    clock.now += 3600.0
    venue.reads.clear()
    settled = adapter.settle_held_orders(lambda _instrument: Decimal("0"))
    assert "batch" not in venue.reads
    adapter.reconcile(threading.Lock())
    return settled


@pytest.fixture(autouse=True)
def _deployed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake, real = _Clock(), time.monotonic
    monkeypatch.setattr(time, "monotonic", lambda: real() + fake.now)
    monkeypatch.setattr(
        "rivus.adapters.coinbase.exchange.time",
        SimpleNamespace(monotonic=fake.monotonic, sleep=lambda _: None, time=time.time),
    )
    return fake


@pytest.mark.parametrize("state", ["OPEN", "FILLED"])
def test_a_slow_order_list_still_ends_the_held_order(clock: _Clock, state: str) -> None:
    adapter, venue = _coinbase(clock, state)
    assert _send(adapter).declined is OrderDeclineReason.ORDER_STATE_UNRESOLVED
    venue.reads.clear()
    assert _send(adapter).declined is OrderDeclineReason.ORDER_STATE_UNRESOLVED
    assert "batch" not in venue.reads

    assert _bar(adapter, venue, clock) == []  # reconcile finds it; the next step settles it
    assert _send(adapter).declined is OrderDeclineReason.ORDER_STATE_UNRESOLVED
    assert venue.cancels == 0

    (order,) = [order for _ in range(3) for order in _bar(adapter, venue, clock)]
    assert order.order_id == ENGINE_ID
    if state == "FILLED":
        assert order.trade is not None and order.trade.quantity == SIZE
    else:
        assert order.trade is None
        assert venue.cancels == 1
    assert not adapter.has_tracked_order(ENGINE_ID)
    assert adapter.halt is None
    assert len(venue.client_ids) == 1


@pytest.mark.parametrize("broken", ["batch", "cb-1", "fills"], ids=["lookup", "status", "fills"])
def test_a_failed_read_keeps_the_order_held_until_it_answers(clock: _Clock, broken: str) -> None:
    adapter, venue = _coinbase(clock, "FILLED")
    venue.broken = broken
    _send(adapter)

    assert [order for _ in range(4) for order in _bar(adapter, venue, clock)] == []
    assert adapter.has_tracked_order(ENGINE_ID)
    assert len(venue.client_ids) == 1

    venue.broken = "none"
    (order,) = [order for _ in range(4) for order in _bar(adapter, venue, clock)]
    assert order.trade is not None and order.trade.quantity == SIZE


def test_the_stop_drain_cancels_an_unacknowledged_order(clock: _Clock) -> None:
    adapter, venue = _coinbase(clock, "OPEN")
    _send(adapter)

    assert adapter.cancel_all_resting() == []
    assert venue.cancels == 1


def test_a_slow_failing_lookup_does_not_starve_another_orders() -> None:
    clock = _Clock()
    other = "coinbase_spot:ETH-USD"

    def lookup(instrument_id: str, _client_id: str) -> RecoveredVenueOrder:
        if instrument_id == INSTRUMENT:
            clock.now += 60.0  # past the pass budget: no second read starts after it
            raise TimeoutError("order list")
        return RecoveredVenueOrder("x", other, "buy", SIZE, None, OrderStatus.OPEN, Decimal("0"))

    venue = MagicMock(spec=ExchangeAdapter)
    # A plain function: ``ClientOrderIdLookup`` membership does not see a mock's child.
    venue.get_order_by_client_id = lookup
    venue.submit_order.side_effect = OrderStateUnknownError("answer lost")
    venue.unplaceable_below.return_value = Decimal("0")
    adapter = _live_adapter(venue, clock)
    _send(adapter)
    _send(adapter, other, "intent-2")

    for _ in range(3):
        clock.now += 3600.0
        adapter.reconcile(threading.Lock())

    assert adapter.has_acknowledged_order("intent-2")
    assert not adapter.has_acknowledged_order(ENGINE_ID)
