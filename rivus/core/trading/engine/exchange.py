"""The engine's only view of order state: an ``Exchange`` it submits to and reads events from.

The engine sends commands (``submit``, ``cancel``, ``cancel_matching``), advances the exchange
with ``on_bar`` / ``on_quote`` / ``expire_due`` / ``tick`` / ``expire_all`` and consumes the
returned :class:`ExchangeEvent` lists. The book is read-only through ``open_orders()`` and
``snapshot()``; the engine never touches the queue behind it and never decides a fill. Venue
transport stays behind ``ExecutionAdapter``.
Not to be confused with ``rivus.core.contracts.exchange.Exchange``, the venue-name enum.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal
from typing import Callable, Optional, Protocol

from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Portfolio, Trade
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.trading.engine.exchange_snapshot import ExchangeSnapshot
from rivus.core.trading.engine.execution.adapter import ExecutionAdapter, FillResult
from rivus.core.trading.engine.market.exchange_event import ExchangeEvent
from rivus.core.trading.engine.orders.lifecycle_counts import OrderLifecycleCounts
from rivus.core.trading.engine.orders.open_exits import OpenExits
from rivus.core.trading.engine.orders.stop_quote import StopQuote
from rivus.core.trading.engine.orders.stop_types import StopFillRequest, StopSize
from rivus.core.trading.engine.orders.types import BarTurn, CancelOrder, SubmitOrder


class Exchange(Protocol):
    @property
    def held_orders(self) -> Mapping[str, PendingOrder]: ...

    @property
    def last_declined_closes(self) -> Mapping[str, OrderDeclineReason]: ...

    @property
    def restored_exits(self) -> dict[str, str]:
        """Instrument to reason of each protective exit that was decided when the restored book
        was saved."""
        ...

    @property
    def order_lifecycle(self) -> OrderLifecycleCounts: ...

    def bind(
        self, adapter: Callable[[], ExecutionAdapter], portfolio: Callable[[], Portfolio]
    ) -> None: ...

    def submit(
        self, cmd: SubmitOrder, *, engine_owned: bool = False, last_bar: Optional[Bar] = None
    ) -> list[ExchangeEvent]:
        """``last_bar`` is the last bar of the instrument that the sender knows."""
        ...

    def cancel(self, cmd: CancelOrder) -> list[ExchangeEvent]: ...

    def cancel_matching(
        self,
        instrument_id: str,
        order_type: Optional[SignalOrderType] = None,
        direction_positive: Optional[bool] = None,
        order_filter: Optional[Callable[[PendingOrder], bool]] = None,
    ) -> list[ExchangeEvent]: ...

    def confirm_release(self, orders: list[PendingOrder]) -> list[ExchangeEvent]: ...

    def settle_held(self) -> list[Trade]:
        """Late fills of orders whose venue state was unresolved, not yet booked."""
        ...

    def is_rest_due(self, order: PendingOrder, fills: Sequence[Trade], held: Decimal) -> bool:
        """Whether ``order`` is the rest of a close that ``fills`` do not make outdated. ``held``
        is the position before them."""
        ...

    @property
    def open_exits(self) -> OpenExits:
        """The exits a real venue has not completed."""
        ...

    def note_exit(self, request: StopFillRequest, result: FillResult, at: datetime) -> None:
        """Keep an exit the engine sent itself, as far as it did not trade."""
        ...

    def retry_exit(self, bar: Bar, at: datetime) -> list[Trade]:
        """Try the instrument's open exit again if it is due; its trades are not booked yet."""
        ...

    def on_bar(
        self,
        bar: Bar,
        end_ts: datetime,
        *,
        reference_bar: Optional[Bar] = None,
        turn: Optional[BarTurn] = None,
        engine_stop: Optional[Decimal] = None,
    ) -> list[ExchangeEvent]:
        """``turn`` fills only the orders of that turn; the bar must come again, without one, for
        the rest. ``engine_stop`` is the protective stop this bar reaches."""
        ...

    def judge_waiting(self, bar: Bar, end_ts: datetime) -> None:
        """``bar`` has closed and is not offered to the orders of its instrument."""
        ...

    def set_close_only(self, close_only: bool) -> None:
        """Enforce close-only capping on every non-engine-owned fill."""
        ...

    def on_decision_step(
        self,
        bar: Bar,
        end_ts: datetime,
        *,
        reference_bar: Optional[Bar] = None,
        order_ids: Optional[frozenset[str]] = None,
    ) -> list[ExchangeEvent]: ...

    def unsent_orders(self, order_type: SignalOrderType) -> tuple[PendingOrder, ...]:
        """The orders a real venue has not seen, in queue order. None in a simulated run."""
        ...

    def send(self, order: PendingOrder, bar: Bar, at: datetime) -> list[ExchangeEvent]:
        """Offer one unsent order to the venue, priced from ``bar``, the bar that just closed."""
        ...

    def confirm_fills_saved(self) -> None:
        """Notify the adapter that returned fills and queue updates are durably persisted."""
        ...

    def offer_triggered_stops(
        self,
        instrument_ids: set[str],
        bar_for: Callable[[str], Optional[Bar]],
        timestamp: datetime,
    ) -> list[Trade]:
        """Offer unplaced triggered stops after limit fills increase held positions."""
        ...

    def set_market_fill_gate(
        self, gate: Optional[Callable[[PendingOrder, Bar], Optional[str]]]
    ) -> None:
        """Install a venue rule a MARKET order must pass before it fills on a bar."""
        ...

    def set_stop_size(self, size: StopSize) -> None:
        """Install how much of a stop order may trade on a bar, by the engine's book."""
        ...

    def set_cut_buy_size(self, size: Callable[[str, Decimal], Decimal]) -> None:
        """Install the venue size rules for a buy cut to the cash there is."""
        ...

    def opening_buys_last(self, bars: Sequence[Bar], portfolio: Portfolio) -> list[Bar]:
        """The step's bars in the order their orders are filled."""
        ...

    def on_quote(
        self,
        instrument_id: str,
        quote: StopQuote,
        timestamp: datetime,
    ) -> list[ExchangeEvent]: ...

    def expire_due(self, step_end: datetime) -> list[ExchangeEvent]: ...

    def tick(self, instrument_id: str, at: datetime) -> list[ExchangeEvent]: ...

    def expire_all(self) -> list[ExchangeEvent]: ...

    def record_unsubmitted(self, order_type: SignalOrderType) -> None: ...

    def note_cash_refusal(self, instrument_id: str, decided_at: datetime) -> None:
        """Count a simulated purchase that cash left no room to send."""
        ...

    def note_stop_limit_submitted(self, count: int = 1) -> None:
        """Count protective stop-limit orders armed outside the pending queue."""
        ...

    def open_orders(self) -> tuple[PendingOrder, ...]: ...

    @property
    def orders_version(self) -> int: ...

    def take_stop_declines(self) -> dict[str, OrderDeclineReason]:
        """Instrument -> why its live stop did not protect it, since the last call."""
        ...

    def has_any_orders(self) -> bool: ...

    def open_order_instruments(self) -> tuple[str, ...]: ...

    def orders_for_instrument(self, instrument_id: str) -> tuple[PendingOrder, ...]: ...

    def is_closing_order(self, order_id: str) -> bool: ...

    def is_engine_owned(self, order_id: str) -> bool: ...

    def placed_at_for(self, order_id: str) -> Optional[datetime]: ...

    def changed_instruments_since(self, since_version: int) -> Optional[frozenset[str]]: ...

    def snapshot(self) -> ExchangeSnapshot: ...

    def checkpoint(self, decided_exits: Sequence[PendingOrder] = ()) -> dict[str, object]: ...

    def restore(self, state: Mapping[str, object]) -> None: ...

    def restore_order_lifecycle(self, counts: OrderLifecycleCounts) -> None: ...

    def apply_split(
        self, instrument_id: str, ratio: Decimal, *, adjust_history: bool = True
    ) -> None: ...
