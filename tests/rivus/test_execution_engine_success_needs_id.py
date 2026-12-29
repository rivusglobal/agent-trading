"""The engine holds as unknown what no venue answer proves: a success naming no venue order, and a
place settle whose listing read failed."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import ProposalTimeInForce
from rivus.core.contracts.venue.live_execution_venue import EXCHANGE_ADAPTER
from rivus.core.infra.process import deployed_env
from rivus.core.trading.exchange import Fill, Order
from rivus.core.trading.live.execution_engine import (
    ExecutionEngine,
    OrderStateUnknownError,
    OrderStatusUpdate,
    OrderSubmission,
    VenuePosition,
)
from rivus.core.trading.live.place_settlement import ListedPlacement, PlaceAnswer, settle_place

ORDER = Order(
    order_id="client-1",
    instrument_id="okx_swap:BTC-USDT-SWAP",
    order_type=SignalOrderType.MARKET,
    side="buy",
    quantity=Decimal("1"),
)


class _Answering:
    """An ``ExchangeAdapter`` whose every submit succeeds with the given venue order id."""

    execution_venue = EXCHANGE_ADAPTER

    def __init__(self, exchange_order_id: str | None) -> None:
        self.exchange_order_id = exchange_order_id

    def submit_order(self, order: Order) -> OrderSubmission:
        return OrderSubmission(
            order_id=order.order_id, success=True, exchange_order_id=self.exchange_order_id
        )

    def cancel_order(self, order_id: str) -> bool:
        return False

    def get_order_status(self, order_id: str) -> OrderStatusUpdate | None:
        return None

    def get_positions(self) -> dict[str, VenuePosition]:
        return {}

    def get_fills(self, order_id: str) -> list[Fill]:
        return []

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def position_quantum(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        return ProposalTimeInForce.GTC


@pytest.fixture(autouse=True)
def _deployed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        deployed_env,
        "OUTBOUND_DELIVERY_ENVS",
        deployed_env.OUTBOUND_DELIVERY_ENVS | {deployed_env.get_rivus_env()},
    )


@pytest.mark.parametrize("exchange_order_id", [None, ""])
def test_a_success_without_a_venue_order_id_is_an_unknown_outcome(
    exchange_order_id: str | None,
) -> None:
    engine = ExecutionEngine(_Answering(exchange_order_id))
    with pytest.raises(OrderStateUnknownError):
        engine.submit_order(ORDER)


def test_a_success_naming_its_venue_order_is_accepted() -> None:
    result = ExecutionEngine(_Answering("venue-1")).submit_order(ORDER)
    assert (result.success, result.exchange_order_id) == (True, "venue-1")


class _ListingDown:
    def find_placed(
        self, order: Order, *, sent_at: datetime, deadline: float
    ) -> Sequence[ListedPlacement]:
        raise ConnectionResetError("listing read reset")


class _Clock:
    def monotonic(self) -> float:
        return 0.0

    def sleep(self, seconds: float) -> None:
        return None


class _SettlingAfterTimeout(_Answering):
    def submit_order(self, order: Order) -> OrderSubmission:
        answer = PlaceAnswer(venue_order_id=None, http_status=None, refusal=None, cause="timeout")
        return settle_place(
            order,
            answer,
            _ListingDown(),
            sent_at=datetime(2026, 12, 8, tzinfo=timezone.utc),
            clock=_Clock(),
        )


def test_a_settle_whose_listing_read_fails_is_held_by_the_engine() -> None:
    with pytest.raises(OrderStateUnknownError):
        ExecutionEngine(_SettlingAfterTimeout(None)).submit_order(ORDER)
