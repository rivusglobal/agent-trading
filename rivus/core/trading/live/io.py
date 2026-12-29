"""The live engine's real-world effects, installed by the process entry point.

Retry backoff sleeps, the monotonic clock and the durable state store are effects the framework
only names. The entry point installs them once through ``set_live_io`` (from
``rivus.entry.compose.compose``); a framework builder that needs
one calls
``require_live_io`` and raises when the process never installed it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from types import TracebackType
from typing import Callable, Collection, Dict, List, Optional, Protocol, Tuple, Union

from rivus.core.contracts.portfolio import Portfolio, Trade
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.infra.wire_adapter import JsonObject
from rivus.core.trading.live.state_records import InFlightOrder, WalSplitEvent


class StateStore(Protocol):
    """The durable engine state the live engine reads and writes (WAL, snapshots, in-flight
    orders, the pending-order checkpoint). ``StateManager`` is the file-backed implementation."""

    corrupted_wal_line_count: int

    def __enter__(self) -> "StateStore": ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...

    def close(self) -> None: ...

    def validate_trade(self, trade: Trade) -> None: ...

    def save_trade(self, trade: Trade) -> None: ...

    def save_split(self, instrument_id: str, ratio: Decimal, timestamp: datetime) -> None: ...

    def save_portfolio_snapshot(self, portfolio: Portfolio) -> None: ...

    def recover(self) -> Tuple[Optional[Portfolio], List[Trade]]: ...

    def recover_wal_events(self) -> List[Union[Trade, WalSplitEvent]]: ...

    def get_trade_history(
        self, since: Optional[datetime] = None, limit: Optional[int] = None
    ) -> List[Trade]: ...

    def get_funding_lines(self) -> List[Trade]: ...

    def record_inflight_order(self, engine_order_id: str, order: InFlightOrder) -> None: ...

    def name_inflight_order(self, client_order_id: str, exchange_order_id: str) -> None: ...

    def clear_inflight_order(self, client_order_id: str) -> None: ...

    def recover_inflight_orders(self) -> Dict[str, InFlightOrder]: ...

    def hold_fills(self, fills: List[Trade]) -> None: ...

    def save_customer_orders(self, exchange_order_ids: Collection[str]) -> None: ...

    def recover_customer_orders(self) -> Optional[frozenset[str]]: ...
    def save_pending_orders_snapshot(self, snapshot: Dict[str, object]) -> None: ...

    def recover_pending_orders(self) -> Optional[Dict[str, JsonValue]]: ...

    def save_loss_guard_state(self, state: Dict[str, object]) -> None: ...

    def recover_loss_guard_state(self) -> Optional[Dict[str, JsonValue]]: ...

    def loss_guard_was_saved(self) -> bool: ...

    def save_protective_exits_snapshot(self, snapshot: JsonObject) -> None: ...

    def recover_protective_exits(self) -> Optional[Dict[str, JsonValue]]: ...

    def save_strategy_state(self, snapshot: JsonObject) -> None: ...

    def recover_strategy_state(self) -> Optional[Dict[str, JsonValue]]: ...


@dataclass(frozen=True)
class LiveIo:
    """``sleeper`` waits seconds, ``monotonic`` reads the monotonic clock in seconds,
    ``open_state_store`` opens (creating it when absent) the state store rooted at a directory."""

    sleeper: Callable[[float], None]
    monotonic: Callable[[], float]
    open_state_store: Callable[[Path], StateStore]


_live_io: LiveIo | None = None


def set_live_io(live_io: LiveIo) -> None:
    """Install this process's live effects."""
    global _live_io
    _live_io = live_io


def require_live_io() -> LiveIo:
    """The installed live effects; raises when this process never installed them."""
    if _live_io is None:
        raise RuntimeError(
            "live engine effects are not installed; "
            "the program's start-up code must install them "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _live_io
