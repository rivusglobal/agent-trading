"""What a run attaches to a ``TradingEngine`` beyond its strategy, adapter, config and exchange:
the durable state store, an injected venue-minimum source and the observers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Callable, Final, List, Optional, Protocol, runtime_checkable

from rivus.core.backtesting.strategy_evaluation_diagnostics import StrategyEvaluationDiagnostics
from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Portfolio, Trade
from rivus.core.contracts.signal import Signal
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.infra.wire_adapter import JsonObject
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.trading.engine.perp_funding import PerpFundingCharger
from rivus.core.trading.engine.run_spec import NO_RUN_SPEC, RunSpec
from rivus.core.trading.engine.strategy.evaluation import StrategyEvaluationDetail
from rivus.core.trading.engine.structured_logger import StrategyExecutionState
from rivus.core.trading.engine.venue.constraints_source import VenueConstraintsSource


class EngineStateSink(Protocol):
    """The durable store a paper/live engine writes its fills and its order book through."""

    def validate_trade(self, trade: Trade) -> None: ...

    def save_trade(self, trade: Trade) -> None: ...

    def hold_fills(self, fills: List[Trade]) -> None:
        """The next order-book snapshot records ``fills`` too, in the same write."""

    def save_pending_orders_snapshot(self, snapshot: dict[str, object]) -> None: ...

    def save_loss_guard_state(self, state: dict[str, object]) -> None: ...

    def save_protective_exits_snapshot(self, snapshot: JsonObject) -> None: ...

    def recover_protective_exits(self) -> Optional[dict[str, JsonValue]]: ...

    def save_strategy_state(self, snapshot: JsonObject) -> None: ...


@runtime_checkable
class PortfolioSnapshotSink(Protocol):
    """Optional snapshot persistence capability of a durable state store."""

    def save_portfolio_snapshot(self, portfolio: Portfolio) -> None: ...


@runtime_checkable
class SplitEventSink(Protocol):
    """Optional split WAL persistence capability of a durable state store."""

    def save_split(self, instrument_id: str, ratio: Decimal, timestamp: datetime) -> None: ...


class _TimestampedWalEvent(Protocol):
    @property
    def instrument_id(self) -> str: ...

    @property
    def timestamp(self) -> datetime: ...


@runtime_checkable
class WalEventReader(Protocol):
    """Optional WAL-event read capability of a durable state store."""

    def recover_wal_events(self) -> Sequence[_TimestampedWalEvent]: ...


@dataclass(frozen=True)
class EngineAttachments:
    """Every field is optional; an engine with none attached is a plain backtest engine.

    Evaluation observers see the raw strategy result before any filtering.
    ``venue_constraints`` is the live venue's own minimum-size reader (leave unset when
    ``EngineConfig.venue_order_rules`` models a static minimum: both is refused); ``perp_funding``
    charges held perps from construction. ``on_intent_rejected(instrument_id, reason)``
    turns an over-sized intent from a run-ending error into a refused order (paper/live).
    """

    state_persistence: Optional[EngineStateSink] = None
    venue_constraints: Optional[VenueConstraintsSource] = None
    perp_funding: Optional[PerpFundingCharger] = None
    run_spec: RunSpec = NO_RUN_SPEC
    on_trade: Optional[Callable[[Trade], None]] = None
    on_signal: Optional[Callable[[Signal], None]] = None
    on_bar: Optional[Callable[[Bar], None]] = None
    on_order_queued: Optional[Callable[[PendingOrder], None]] = None
    on_strategy_evaluation: Optional[
        Callable[[Bar, List[Signal], StrategyExecutionState], None]
    ] = None
    on_strategy_evaluation_diagnostics: Optional[
        Callable[
            [
                Bar,
                List[Signal],
                StrategyExecutionState,
                Optional[StrategyEvaluationDiagnostics],
            ],
            None,
        ]
    ] = None
    on_strategy_evaluation_with_detail: Optional[
        Callable[[Bar, List[Signal], StrategyExecutionState, StrategyEvaluationDetail], None]
    ] = None
    on_strategy_evaluation_skipped: Optional[Callable[[Bar, str], None]] = None
    on_intent_rejected: Optional[Callable[[str, str], None]] = None


NO_ATTACHMENTS: Final[EngineAttachments] = EngineAttachments()
