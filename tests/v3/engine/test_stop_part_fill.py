"""A stop that fills only in part reports its unsigned unsold size until closed, and the rest
stays covered by the stop."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.contracts.protective_exit import ProtectiveExitParams
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.trading.engine.orders.stop_quote import StopQuote
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.live.execution_engine import OrderStatusUpdate, OrderSubmission
from tests.v3.engine.test_protective_exit_live_send import (
    Process,
    Venue,
    _deployed_env,
    venue,
)
from tests.v3.engine.test_protective_exit_timing import (
    FLAT,
    INST,
    MINUTE,
    T0,
    TEN,
    Ohlc,
    StopStrategy,
    Target,
    both_sides,
    make_bar,
    mirrored,
    run_engine,
    settings,
)

D = Decimal
ZERO = D(0)
STOP_95 = D(95)
DIP_AND_RECOVER = (100.0, 100.0, 90.0, 97.0)
CLOSE_THROUGH = (100.0, 100.0, 90.0, 91.0)
ABOVE = (99.0, 100.0, 98.0, 99.0)
__all__ = ["_deployed_env", "venue"]


def _hard(step: int, _: MarketContext) -> ProtectiveExitParams | None:
    return settings(hard=5) if step == 1 else None


def _none(step: int, _: MarketContext) -> ProtectiveExitParams | None:
    return None


class _OwnStop(StopStrategy):
    def __init__(
        self,
        quantity: Decimal = TEN,
        *,
        stop_price: Decimal = STOP_95,
        target: Decimal = ZERO,
        targets: dict[int, Target] | None = None,
    ) -> None:
        super().__init__(_none, quantity, targets=targets or {})
        self._stop_price = stop_price
        self._target = target

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        signals = super().generate_signals(context)
        if self._step == 1:
            signals.append(
                Signal(
                    signal_id="own-stop",
                    strategy_id="stop-timing",
                    instrument_id=INST,
                    timestamp=context.timestamp,
                    confidence=1.0,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=self._target,
                    order_type=SignalOrderType.STOP,
                    stop_price=self._stop_price,
                )
            )
        return signals


def _turned(ohlc: Ohlc, side: int) -> Ohlc:
    return ohlc if side > 0 else mirrored(ohlc)


@both_sides
@pytest.mark.parametrize("paper", [False, True], ids=["backtest", "paper"])
@pytest.mark.parametrize("kind", ["engine", "own"])
def test_the_unsold_size_of_a_stop_is_shown_until_it_is_closed(
    kind: str, paper: bool, side: int
) -> None:
    def make_strategy() -> StopStrategy:
        if kind == "engine":
            return StopStrategy(_hard, TEN * side)
        return _OwnStop(TEN * side, stop_price=D(95) if side > 0 else D(105))

    bars = [
        make_bar(0, _turned(FLAT, side)),
        make_bar(1, _turned(FLAT, side)),
        replace(make_bar(2, _turned(DIP_AND_RECOVER, side)), volume=4.0),
    ]

    engine = run_engine(make_strategy(), [*bars, make_bar(3, _turned(ABOVE, side))], paper=paper)

    assert engine.portfolio.positions[INST].quantity == D(6) * side
    (report,) = engine.protective_exits_not_submitted
    assert (
        report.instrument_id,
        report.position_quantity,
        report.decline_reason,
        report.unsold_quantity,
        report.consecutive_bars,
    ) == (INST, D(6) * side, OrderDeclineReason.STOP_NOT_FILLED, D(6), 2)
    assert D(str(report.to_record()["unsold_quantity"])) == D(6)

    closed = run_engine(
        make_strategy(),
        [*bars, make_bar(3, _turned(ABOVE, side)), make_bar(4, _turned(DIP_AND_RECOVER, side))],
        paper=paper,
    )

    assert INST not in closed.portfolio.positions
    assert closed.protective_exits_not_submitted == ()


@both_sides
@pytest.mark.parametrize("paper", [False, True], ids=["backtest", "paper"])
def test_a_part_filled_engine_stop_that_closes_through_tracks_each_open_slice(
    paper: bool, side: int
) -> None:
    bars = [
        make_bar(0, _turned(FLAT, side)),
        make_bar(1, _turned(FLAT, side)),
        replace(make_bar(2, _turned(CLOSE_THROUGH, side)), volume=4.0),
    ]

    after_first = run_engine(StopStrategy(_hard, TEN * side), bars, paper=paper)
    (first,) = after_first.protective_exits_not_submitted
    assert (first.position_quantity, first.unsold_quantity, first.consecutive_bars) == (
        D(6) * side,
        D(6),
        1,
    )

    after_second = run_engine(
        StopStrategy(_hard, TEN * side),
        [*bars, replace(make_bar(3, _turned(ABOVE, side)), volume=2.0)],
        paper=paper,
    )
    (second,) = after_second.protective_exits_not_submitted
    assert (second.position_quantity, second.unsold_quantity, second.consecutive_bars) == (
        D(4) * side,
        D(4),
        2,
    )

    closed = run_engine(
        StopStrategy(_hard, TEN * side),
        [
            *bars,
            replace(make_bar(3, _turned(ABOVE, side)), volume=2.0),
            make_bar(4, _turned(ABOVE, side)),
        ],
        paper=paper,
    )
    assert INST not in closed.portfolio.positions
    assert closed.protective_exits_not_submitted == ()


def test_a_part_stop_clears_when_its_own_remainder_fills_and_shrinks_with_manual_sales() -> None:
    bars = [
        make_bar(0, FLAT),
        make_bar(1, FLAT),
        replace(make_bar(2, DIP_AND_RECOVER), volume=4.0),
    ]

    # Stop targets 4 (size -6): 4 filled on bar 2, leaving 6 held and 2 unsold on the stop.
    after_dip = run_engine(_OwnStop(TEN, target=D(4)), bars)
    (report,) = after_dip.protective_exits_not_submitted
    assert (report.position_quantity, report.unsold_quantity) == (D(6), D(2))

    # Next dip fills the remaining 2 of the stop; 4 stay held and the report clears.
    finished = run_engine(_OwnStop(TEN, target=D(4)), [*bars, make_bar(3, DIP_AND_RECOVER)])
    assert finished.portfolio.positions[INST].quantity == D(4)
    assert finished.protective_exits_not_submitted == ()

    # Manual sale of 5 out of 6 on bar 3 caps unsold_quantity of a full stop to the 1 still held.
    reduced = run_engine(
        _OwnStop(TEN, targets={2: Target(1)}),
        [*bars, make_bar(3, ABOVE)],
    )
    (capped,) = reduced.protective_exits_not_submitted
    assert (capped.position_quantity, capped.unsold_quantity) == (D(1), D(1))


class _PartFillVenue(Venue):
    """Fills at most ``cap`` units of each sell order and leaves the rest cancelled."""

    cap: Decimal = D(4)

    def submit_order(self, order: Order) -> OrderSubmission:
        if self.answer == "refused":
            return super().submit_order(order)
        self.sent.append(order)
        fill_qty = min(order.quantity, self.cap) if order.side == "sell" else order.quantity
        self.held += fill_qty if order.side == "buy" else -fill_qty
        self.fills[order.order_id] = Fill(
            fill_id=f"f-{len(self.sent)}",
            order_id=order.order_id,
            instrument_id=INST,
            timestamp=T0,
            quantity=fill_qty,
            price=self.price,
        )
        return OrderSubmission(order.order_id, True, exchange_order_id=order.order_id)

    def get_order_status(self, order_id: str) -> OrderStatusUpdate | None:
        fill = self.fills.get(order_id)
        order = next((o for o in self.sent if o.order_id == order_id), None)
        if fill is None or order is None:
            return None
        status = OrderStatus.FILLED if fill.quantity == order.quantity else OrderStatus.CANCELLED
        return OrderStatusUpdate(order_id, order_id, status, fill.quantity, fill.price)

    def cancel_order(self, order_id: str) -> bool:
        return True


def test_a_live_part_filled_engine_stop_reports_unsold_and_covers_the_rest(tmp_path: Path) -> None:
    part_venue = _PartFillVenue()
    live = Process(part_venue, tmp_path, sent=settings(hard=5))
    live.seal(0, FLAT)
    live.seal(1, FLAT)
    live.seal(2, DIP_AND_RECOVER)

    assert live.book == D(6)
    (report,) = live.engine.protective_exits_not_submitted
    assert (report.instrument_id, report.decline_reason, report.unsold_quantity) == (
        INST,
        OrderDeclineReason.STOP_NOT_FILLED,
        D(6),
    )
    assert D(str(report.to_record()["unsold_quantity"])) == D(6)

    part_venue.answer = "refused"
    live.seal(3, ABOVE)
    assert live.book == D(6)
    (still,) = live.engine.protective_exits_not_submitted
    assert (still.unsold_quantity, still.consecutive_bars) == (D(6), 2)

    part_venue.answer = "filled"
    part_venue.cap = TEN
    live.seal(4, ABOVE)
    assert live.book == ZERO
    assert live.engine.protective_exits_not_submitted == ()


def test_a_live_part_filled_own_stop_reports_unsold_size(tmp_path: Path) -> None:
    part_venue = _PartFillVenue()
    live = Process(part_venue, tmp_path, strategy=_OwnStop(TEN))
    live.seal(0, FLAT)
    live.seal(1, FLAT)
    live.seal(2, DIP_AND_RECOVER)

    assert live.book == D(6)
    (report,) = live.engine.protective_exits_not_submitted
    assert (report.instrument_id, report.decline_reason, report.unsold_quantity) == (
        INST,
        OrderDeclineReason.STOP_NOT_FILLED,
        D(6),
    )


def test_a_quote_part_filled_stop_reports_unsold_size(tmp_path: Path) -> None:
    part_venue = _PartFillVenue()
    live = Process(part_venue, tmp_path, strategy=_OwnStop(TEN))
    live.seal(0, FLAT)
    live.seal(1, FLAT)
    live.engine.trigger_stops_on_quote(
        INST, quote=StopQuote(D(94), D(95)), timestamp=T0 + 2 * MINUTE + timedelta(seconds=10)
    )
    assert live.book == D(6)
    (report,) = live.engine.protective_exits_not_submitted
    assert (report.instrument_id, report.decline_reason, report.unsold_quantity) == (
        INST,
        OrderDeclineReason.STOP_NOT_FILLED,
        D(6),
    )
