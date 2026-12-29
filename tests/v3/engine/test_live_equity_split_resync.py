"""Core tests for live equity broker-authoritative sync, fresh-data stop recomputation,
and basis-consistency guard / intraday late-booked split handling."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, cast
from urllib.parse import urlsplit

import httpx
import pytest
import requests
from hypothesis import given
from hypothesis import strategies as st

from rivus.adapters.alpaca.constant import (
    ALPACA_ACCOUNT_PATH,
    ALPACA_ACTIVITIES_FILL_PATH,
    ALPACA_ORDER_BY_CLIENT_ID_PATH,
    ALPACA_ORDERS_PATH,
    ALPACA_POSITIONS_PATH,
)
from rivus.adapters.alpaca.trading.exchange import (
    AlpacaEnv,
    AlpacaExchangeAdapter,
    AlpacaOwnerAccount,
)
from rivus.adapters.local.brokers.models import (
    AccountBalance,
    BrokerAccount,
    Holding,
    PortfolioData,
)
from rivus.adapters.local.brokers.trading_authorization import TradingAuthorizationStore
from rivus.adapters.local.state_manager import StateManager
from rivus.adapters.robinhood import market_data_exchange
from rivus.adapters.robinhood.descriptor import ROBINHOOD_CONFIRM_SPEC
from rivus.adapters.robinhood.market_data_exchange import RobinhoodExchangeAdapter
from rivus.adapters.robinhood.trading.mcp_adapter import RobinhoodMCPAdapter
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.portfolio import (
    SPLIT_CASH_IN_LIEU_REASON,
    Portfolio,
    Position,
    Trade,
    is_split_cash_in_lieu_line,
)
from rivus.core.contracts.portfolio import apply_split as apply_split_pure
from rivus.core.contracts.portfolio import apply_trade as apply_trade_pure
from rivus.core.contracts.protective_exit import ProtectiveExitParams
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.catalog.index_membership import MembershipSchedule
from rivus.core.research.analysis.trade.analyzer import TradeAnalyzer
from rivus.core.trading.engine.account_comparison import (
    AccountComparisonStatus,
    InstrumentAccountState,
)
from rivus.core.trading.engine.attachments import EngineAttachments
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.confirm.gate_adapter import ConfirmGateAdapter
from rivus.core.trading.engine.execution.adapter import (
    is_live_equity_adapter,
    read_broker_positions_for,
)
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter, LiveAdapterPacing
from rivus.core.trading.engine.orders.admission import AllAdmissionGates
from rivus.core.trading.engine.orders.stop_quote import StopQuote
from rivus.core.trading.engine.portfolio.tracker import PortfolioTracker
from rivus.core.trading.engine.proposal_port import EngineProposalPort
from rivus.core.trading.engine.risk.protective_exit import (
    EntryBar,
    ProtectiveExitRecomputeContext,
    recompute_protective_exit_from_fresh_data,
)
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.engine.venue.reconciliation import (
    EquitySplitQuote,
    EquitySplitSyncRecord,
    confirm_equity_split_ratio,
    is_notional_preserving_split,
    is_price_basis_mismatched,
    reconcile_equity_positions,
    reconcile_flat_instruments,
    sync_broker_authoritative_position,
)
from rivus.core.trading.engine.venue.types import VenuePositionSeed
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.live.confirm_no_send_adapter import ConfirmNoSendAdapter
from rivus.core.trading.live.execution_engine import (
    ExecutionEngine,
    OrderStatusUpdate,
    OrderSubmission,
    VenuePosition,
)
from rivus.core.trading.live.state_records import UnpersistableValueError, WalSplitEvent

_T0 = datetime(2026, 12, 1, 14, 0, tzinfo=timezone.utc)
_AAPL = "alpaca_equity:AAPL"
_MSFT = "alpaca_equity:MSFT"


class _TrailStrategy(StrategyBase):
    """Strategy emitting proportional ATR-like TRAIL distances plus target weights."""

    def __init__(
        self,
        weights: Dict[str, Optional[Decimal]],
        trail_pct: Decimal = Decimal("0.05"),
        frequency: str = "1h",
    ) -> None:
        self.weights = dict(weights)
        self.trail_pct = trail_pct
        self.frequency = frequency
        self._seq = 0

    def generate_signals(self, context: MarketContext) -> List[Signal]:
        signals: List[Signal] = []
        for iid, weight in self.weights.items():
            bars = context.get_bars(iid, 1, self.frequency)
            if not bars:
                continue
            price = Decimal(str(bars[-1].close))
            self._seq += 1
            signals.append(
                Signal(
                    signal_id=f"trail-{self._seq}",
                    strategy_id="trail-test",
                    instrument_id=iid,
                    timestamp=context.timestamp,
                    signal_type=SignalType.TARGET_WEIGHT,
                    value=Decimal("0"),
                    confidence=1.0,
                    order_type=SignalOrderType.TRAIL,
                    trail_distance=price * self.trail_pct,
                    arm_distance=price * Decimal("0.04"),
                    hard_stop_distance=price * Decimal("0.08"),
                    stop_limit_slip_bps=10,
                    min_hold_bars=1,
                    min_hold_seconds=0,
                )
            )
            if weight is None:
                continue
            self._seq += 1
            signals.append(
                Signal(
                    signal_id=f"target-{self._seq}",
                    strategy_id="trail-test",
                    instrument_id=iid,
                    timestamp=context.timestamp,
                    signal_type=SignalType.TARGET_WEIGHT,
                    value=weight,
                    confidence=0.9,
                    order_type=SignalOrderType.MARKET,
                )
            )
        return signals


class _FakeEquityBroker:
    def __init__(
        self,
        venue: str = "alpaca_equity",
        initial: Optional[Dict[str, tuple[Decimal, Decimal, Decimal]]] = None,
    ) -> None:
        self.execution_venue = LiveExecutionVenue(venue)
        self.holdings: Dict[str, tuple[Decimal, Decimal, Decimal]] = dict(initial or {})
        self.placed: List[tuple[str, str, Decimal]] = []
        self._fills: Dict[str, List[Fill]] = {}
        self._exchange_ids: Dict[str, str] = {}
        self.reject_next: int = 0

    def submit_order(self, order: Order) -> OrderSubmission:
        if self.reject_next > 0:
            self.reject_next -= 1
            return OrderSubmission(
                order_id=order.order_id,
                success=False,
                error_message="venue_busy",
                decline_reason=OrderDeclineReason.STOP_NOT_FILLED,
            )
        qty = order.quantity.to_integral_value()
        cur_qty, cur_entry, cur_mark = self.holdings.get(
            order.instrument_id, (Decimal("0"), Decimal("100"), Decimal("100"))
        )
        new_qty = cur_qty + qty if order.side == "buy" else cur_qty - qty
        if new_qty == 0:
            self.holdings.pop(order.instrument_id, None)
        else:
            self.holdings[order.instrument_id] = (new_qty, cur_entry, cur_mark)
        self.placed.append((order.instrument_id, order.side, qty))
        vid = f"v-{len(self.placed)}"
        fill = Fill(
            fill_id=f"f-{vid}",
            order_id=order.order_id,
            instrument_id=order.instrument_id,
            timestamp=_T0,
            quantity=qty,
            price=cur_mark,
            fees=Decimal("0"),
        )
        self._fills[order.order_id] = [fill]
        self._fills[vid] = [fill]
        self._exchange_ids[order.order_id] = vid
        self._exchange_ids[vid] = vid
        return OrderSubmission(order_id=order.order_id, success=True, exchange_order_id=vid)

    def cancel_order(self, order_id: str) -> bool:
        del order_id
        return True

    def get_order_status(self, order_id: str) -> Optional[OrderStatusUpdate]:
        fills = self._fills.get(order_id, [])
        if not fills:
            return None
        filled = sum((f.quantity for f in fills), Decimal("0"))
        return OrderStatusUpdate(
            order_id=order_id,
            exchange_order_id=self._exchange_ids.get(order_id, order_id),
            status=OrderStatus.FILLED,
            filled_quantity=filled,
            average_fill_price=fills[0].price,
        )

    def get_fills(self, order_id: str) -> List[Fill]:
        return list(self._fills.get(order_id, []))

    def get_positions(self) -> Dict[str, VenuePosition]:
        return {
            iid: VenuePosition(
                instrument_id=iid,
                quantity=qty,
                entry_price=entry,
                mark_price=mark,
            )
            for iid, (qty, entry, mark) in self.holdings.items()
            if qty != 0
        }

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        del instrument_id
        return Decimal("0")

    def position_quantum(self, instrument_id: str) -> Decimal:
        del instrument_id
        return Decimal("0")

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        del instrument_id
        return Decimal("1")

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        del instrument_id
        return ProposalTimeInForce.DAY


def _bar(
    instrument_id: str,
    offset: int,
    close: float,
    *,
    high_low: Optional[tuple[float, float]] = None,
    freq: Frequency = Frequency.H_1,
) -> Bar:
    delta = timedelta(hours=1) if freq is Frequency.H_1 else timedelta(days=1)
    high, low = (close, close) if high_low is None else high_low
    return Bar(
        instrument_id=instrument_id,
        timestamp=_T0 + offset * delta,
        frequency=freq,
        open=close,
        high=high,
        low=low,
        close=close,
        volume=1_000_000.0,
        trade_count=100,
        vwap=close,
        is_sealed=True,
        split_factor=float("nan"),
    )


def _live_engine(
    broker: _FakeEquityBroker,
    strategy: StrategyBase,
    *,
    frequency: str = "1h",
    state_manager: Optional[StateManager] = None,
) -> TradingEngine:
    clock = [0.0]

    def _now() -> float:
        clock[0] += 0.01
        return clock[0]

    exec_engine = ExecutionEngine(exchange_adapter=broker)
    adapter = LiveAdapter(
        execution_engine=exec_engine,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _: None, clock=_now, fill_timeout_seconds=0.0),
    )
    config = EngineConfig(
        initial_capital=Decimal("100000"),
        frequencies=[frequency],
        primary_frequency=frequency,
    )
    engine = TradingEngine(
        strategy=strategy,
        execution_adapter=adapter,
        config=config,
        attachments=EngineAttachments(state_persistence=state_manager),
    )
    engine.enable_realtime_resolution_handling()
    return engine


def test_price_basis_mismatch_and_notional_split_predicates() -> None:
    # Vendor-first 4:1 lag (broker 400 vs bar 100) and broker-first 4:1 lag (broker 100 vs bar 400)
    assert is_price_basis_mismatched(Decimal("400"), Decimal("100")) is True
    assert is_price_basis_mismatched(Decimal("100"), Decimal("400")) is True
    # 1:10 reverse split both directions
    assert is_price_basis_mismatched(Decimal("100"), Decimal("1000")) is True
    assert is_price_basis_mismatched(Decimal("1000"), Decimal("100")) is True
    # Normal move within +/-25%
    assert is_price_basis_mismatched(Decimal("112"), Decimal("100")) is False
    assert is_price_basis_mismatched(Decimal("82"), Decimal("100")) is False

    # Notional-preserving splits: 4:1 forward, 1:10 reverse
    assert (
        is_notional_preserving_split(Decimal("100"), Decimal("400"), Decimal("400"), Decimal("100"))
        is True
    )
    assert (
        is_notional_preserving_split(Decimal("500"), Decimal("100"), Decimal("50"), Decimal("1000"))
        is True
    )
    # Manual buy / manual sell do not preserve notional
    assert (
        is_notional_preserving_split(Decimal("100"), Decimal("100"), Decimal("150"), Decimal("105"))
        is False
    )
    assert (
        is_notional_preserving_split(Decimal("100"), Decimal("100"), Decimal("50"), Decimal("100"))
        is False
    )


def test_sync_broker_authoritative_position_updates_qty_entry_mark_without_double_debit(
    tmp_path: Path,
) -> None:
    broker = _FakeEquityBroker()
    state = StateManager(tmp_path)
    try:
        engine = _live_engine(broker, _TrailStrategy({_AAPL: Decimal("0.4")}), state_manager=state)
        engine._tracker.seed_position(_AAPL, Decimal("100"), Decimal("400"), Decimal("400"))
        assert engine._tracker.cash == Decimal("60000")

        # 4:1 split overnight: 400 shares @ $100 avg_cost, $105 mark -> cash invariant ($60k)
        changed = sync_broker_authoritative_position(
            engine,
            VenuePositionSeed(_AAPL, Decimal("400"), Decimal("100"), Decimal("105")),
            dust=Decimal("1"),
        )
        assert changed is True
        pos = engine.portfolio.positions[_AAPL]
        assert (pos.quantity, pos.entry_price, pos.current_price) == (
            Decimal("400"),
            Decimal("100"),
            Decimal("105"),
        )
        assert engine._tracker.cash == Decimal("60000")
        assert engine.portfolio.total_equity == Decimal("102000")

        # Manual owner buy while off: +100 shares @ $120 -> 500 shares @ $104 avg_cost
        changed2 = sync_broker_authoritative_position(
            engine,
            VenuePositionSeed(_AAPL, Decimal("500"), Decimal("104"), Decimal("120")),
            dust=Decimal("1"),
        )
        assert changed2 is True
        pos2 = engine.portfolio.positions[_AAPL]
        assert (pos2.quantity, pos2.entry_price, pos2.current_price) == (
            Decimal("500"),
            Decimal("104"),
            Decimal("120"),
        )
        # Incremental cost = 500*104 - 400*100 = 52000 - 40000 = 12000 -> cash = 48000
        assert engine._tracker.cash == Decimal("48000")

        # Same quantity, updated entry_price alone still syncs
        changed3 = sync_broker_authoritative_position(
            engine,
            VenuePositionSeed(_AAPL, Decimal("500"), Decimal("106"), Decimal("120")),
            dust=Decimal("1"),
        )
        assert changed3 is True
        assert engine.portfolio.positions[_AAPL].entry_price == Decimal("106")
        assert engine._tracker.cash == Decimal("47000")
    finally:
        state.close()


def test_reconcile_flat_instruments_evicts_orphaned_protective_exit_state(tmp_path: Path) -> None:
    broker = _FakeEquityBroker()
    state = StateManager(tmp_path)
    try:
        engine = _live_engine(broker, _TrailStrategy({_AAPL: Decimal("0.4")}), state_manager=state)
        engine._tracker.seed_position(_AAPL, Decimal("100"), Decimal("100"), Decimal("100"))
        engine._protective_exit.on_entry(
            _AAPL,
            Decimal("100"),
            1,
            EntryBar(bar_index=0, timestamp=_T0),
        )
        engine._persist_protective_exits()
        assert engine._protective_exit.has_state(_AAPL)

        # Broker reports flat -> flattens book and evicts protective exit state
        reconcile_flat_instruments(engine, [_AAPL], (), dust=lambda _: Decimal("1"))
        assert engine._tracker.get_position_quantity(_AAPL) == Decimal("0")
        assert not engine._protective_exit.has_state(_AAPL)
        assert not engine._protective_exit.has_recovered_state(_AAPL)
    finally:
        state.close()


def test_recompute_protective_exit_from_fresh_data_uniform_1d_and_1h() -> None:
    entry_ts = _T0 + timedelta(hours=1)
    pos = Position(
        instrument_id=_AAPL,
        quantity=Decimal("400"),
        entry_price=Decimal("100"),
        current_price=Decimal("106"),
        unrealized_pnl=Decimal("2400"),
        realized_pnl=Decimal("0"),
    )
    bars_1h = [
        _bar(_AAPL, 0, 99.0, high_low=(150.0, 50.0), freq=Frequency.H_1),
        _bar(_AAPL, 1, 104.0, high_low=(110.0, 101.0), freq=Frequency.H_1),
        _bar(_AAPL, 2, 106.0, high_low=(108.0, 103.0), freq=Frequency.H_1),
    ]
    params = ProtectiveExitParams(
        instrument_id=_AAPL,
        trail_distance=Decimal("5"),
        arm_distance=Decimal("4"),
        hard_stop_distance=Decimal("8"),
        min_hold_bars=1,
        min_hold_seconds=0,
    )
    state = recompute_protective_exit_from_fresh_data(
        _AAPL,
        pos,
        bars_1h,
        params,
        ProtectiveExitRecomputeContext(
            entry_timestamp=entry_ts,
            now=_T0 + timedelta(hours=4),
        ),
    )
    assert state.entry_price == Decimal("100")
    assert state.highest_since_entry == Decimal("110")  # pre-entry $150 excluded!
    assert state.lowest_since_entry == Decimal(
        "100"
    )  # initialized with [entry_price, current_price]
    assert state.trail_stop == Decimal("105")
    assert state.trail_armed is True
    assert state.trail_active is True
    assert state.bars_since_entry == 2

    # Newly discovered at broker (no entry_timestamp) -> clamped conservatively to now
    now = _T0 + timedelta(hours=4)
    discovered = recompute_protective_exit_from_fresh_data(
        _AAPL,
        pos,
        bars_1h,
        params,
        ProtectiveExitRecomputeContext(entry_timestamp=None, now=now),
    )
    assert discovered.entry_timestamp == now
    assert discovered.highest_since_entry == Decimal("106")
    assert discovered.lowest_since_entry == Decimal("100")
    assert discovered.bars_since_entry == 0
    assert discovered.trail_armed is False


def test_per_bar_basis_mismatch_pauses_only_affected_instrument_and_auto_recovers(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "staging")
    broker = _FakeEquityBroker(
        initial={
            _AAPL: (Decimal("100"), Decimal("400"), Decimal("400")),
            _MSFT: (Decimal("50"), Decimal("200"), Decimal("200")),
        }
    )
    strategy = _TrailStrategy({_AAPL: Decimal("0.4"), _MSFT: Decimal("0.2")})
    engine = _live_engine(broker, strategy, frequency="1h")
    reconcile_equity_positions(engine, broker.get_positions(), dust=broker.unplaceable_below)
    engine.set_historical_bars(
        {
            _AAPL: {"1h": [_bar(_AAPL, 0, 400.0, high_low=(404.0, 396.0))]},
            _MSFT: {"1h": [_bar(_MSFT, 0, 200.0, high_low=(202.0, 198.0))]},
        }
    )
    engine.recompute_live_equity_protective_exit(_AAPL, now=_T0 + timedelta(hours=1))
    engine.recompute_live_equity_protective_exit(_MSFT, now=_T0 + timedelta(hours=1))

    # Bar 1: Vendor-first 4:1 split on AAPL ($100 bar vs $400 broker mark). MSFT normal ($205).
    with caplog.at_level(logging.WARNING):
        engine.process_step(
            [
                _bar(_AAPL, 1, 100.0, high_low=(102.0, 98.0)),
                _bar(_MSFT, 1, 205.0, high_low=(208.0, 202.0)),
            ]
        )

    assert engine.is_instrument_basis_mismatched(_AAPL) is True
    assert engine.is_instrument_basis_mismatched(_MSFT) is False
    # Zero spurious protective exit on AAPL despite $98 << pre-split $368 hard stop;
    # MSFT's deciding-step rebalance sends at the end of step 1.
    assert engine._tracker.get_position_quantity(_AAPL) == Decimal("100")
    assert [o for o in broker.placed if o[0] == _AAPL] == []
    assert [o for o in broker.placed if o[0] == _MSFT] == [(_MSFT, "buy", Decimal("48"))]
    # MSFT evaluated normally and ratcheted its highest_since_entry to $208
    msft_state = engine._protective_exit.get_state(_MSFT)
    assert msft_state is not None
    assert msft_state.highest_since_entry == Decimal("208")
    assert any(r.message == "equity_price_basis_mismatch" for r in caplog.records)

    # Bar 2: Broker catches up on AAPL (400 sh @ $100 avg_cost, $102 mark) -> auto-resync + resume!
    broker.holdings[_AAPL] = (Decimal("400"), Decimal("100"), Decimal("102"))
    engine.process_step(
        [
            _bar(_AAPL, 2, 102.0, high_low=(104.0, 101.0)),
            _bar(_MSFT, 2, 206.0, high_low=(209.0, 204.0)),
        ]
    )

    assert engine.is_instrument_basis_mismatched(_AAPL) is False
    aapl_pos = engine.portfolio.positions[_AAPL]
    assert aapl_pos.quantity == Decimal("400")
    assert aapl_pos.entry_price == Decimal("100")
    aapl_state = engine._protective_exit.get_state(_AAPL)
    assert aapl_state is not None
    assert aapl_state.entry_price == Decimal("100")
    assert aapl_state.params is not None
    assert aapl_state.params.hard_stop_distance < Decimal("20")
    # Zero spurious AAPL orders while sibling MSFT traded normally toward its 20% target
    assert [o for o in broker.placed if o[0] == _AAPL] == []
    assert any(o[0] == _MSFT and o[1] == "buy" for o in broker.placed)


def test_intraday_notional_preserving_broker_split_triggers_resync_without_split_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "staging")
    broker = _FakeEquityBroker(initial={_AAPL: (Decimal("100"), Decimal("400"), Decimal("400"))})
    strategy = _TrailStrategy({_AAPL: Decimal("0.4")})
    engine = _live_engine(broker, strategy, frequency="1h")
    reconcile_equity_positions(engine, broker.get_positions(), dust=broker.unplaceable_below)
    engine.set_historical_bars({_AAPL: {"1h": [_bar(_AAPL, 0, 400.0, high_low=(408.0, 398.0))]}})
    engine.recompute_live_equity_protective_exit(_AAPL, now=_T0 + timedelta(hours=1))

    refreshed_calls: List[tuple[str, str]] = []

    def _refresh(instrument_id: str, frequency: str) -> List[Bar]:
        refreshed_calls.append((instrument_id, frequency))
        return [_bar(instrument_id, 0, 100.0, high_low=(102.0, 99.5), freq=Frequency.H_1)]

    engine.set_bar_refresh_hook(_refresh)

    # Intraday 1h bar has NO split_factor (NaN), broker & vendor both moved to 4:1 post-split basis
    broker.holdings[_AAPL] = (Decimal("400"), Decimal("100"), Decimal("101"))
    engine.process_bar(_bar(_AAPL, 1, 101.0, high_low=(103.0, 100.0), freq=Frequency.H_1))

    assert refreshed_calls == [(_AAPL, "1h")]
    assert engine.portfolio.positions[_AAPL].quantity == Decimal("400")
    assert engine.portfolio.positions[_AAPL].entry_price == Decimal("100")
    state = engine._protective_exit.get_state(_AAPL)
    assert state is not None
    assert state.entry_price == Decimal("100")
    assert state.highest_since_entry == Decimal("103")
    assert broker.placed == []


@pytest.mark.parametrize("lag_direction", ["broker_first", "vendor_first"])
def test_basis_mismatch_pause_preserves_total_equity_and_sibling_sizing_in_both_lag_directions(
    monkeypatch: pytest.MonkeyPatch,
    lag_direction: str,
) -> None:
    """BLOCK-1 regression: paused basis-mismatched positions must NOT mark to mismatched bars."""
    monkeypatch.setenv("RIVUS_ENV", "staging")
    if lag_direction == "broker_first":
        # Broker already booked 4:1 split (400 sh @ $100 = $40k); vendor bar still pre-split ($404)
        aapl_holding = (Decimal("400"), Decimal("100"), Decimal("100"))
        mismatched_bar_close = 404.0
        seed_bar_close = 100.0
    else:
        # Vendor already restated ($100); broker still pre-split (100 sh @ $400 = $40k)
        aapl_holding = (Decimal("100"), Decimal("400"), Decimal("400"))
        mismatched_bar_close = 100.0
        seed_bar_close = 400.0

    broker = _FakeEquityBroker(
        initial={
            _AAPL: aapl_holding,
            _MSFT: (Decimal("100"), Decimal("200"), Decimal("200")),  # $20k = 20% of $100k
        }
    )
    strategy = _TrailStrategy({_AAPL: Decimal("0.4"), _MSFT: Decimal("0.2")})
    engine = _live_engine(broker, strategy, frequency="1h")
    reconcile_equity_positions(engine, broker.get_positions(), dust=broker.unplaceable_below)
    assert engine.portfolio.total_equity == Decimal("100000")

    engine.set_historical_bars(
        {
            _AAPL: {"1h": [_bar(_AAPL, 0, seed_bar_close)]},
            _MSFT: {"1h": [_bar(_MSFT, 0, 200.0)]},
        }
    )
    engine.recompute_live_equity_protective_exit(_AAPL, now=_T0 + timedelta(hours=1))
    engine.recompute_live_equity_protective_exit(_MSFT, now=_T0 + timedelta(hours=1))

    # Mismatched AAPL bar arrives alongside flat $200 MSFT bar
    engine.process_step(
        [
            _bar(_AAPL, 1, mismatched_bar_close),
            _bar(_MSFT, 1, 200.0),
        ]
    )

    assert engine.is_instrument_basis_mismatched(_AAPL) is True
    # Total equity MUST remain $100,000 (not inflated to $221.6k or deflated to $70k!)
    assert engine.portfolio.total_equity == Decimal("100000")
    assert engine.portfolio.positions[_AAPL].current_price == aapl_holding[2]
    # Because equity was uncorrupted, MSFT stayed at exact 20% target with ZERO over/under-sizing
    assert broker.placed == []


def test_bar_refresh_failure_empty_or_stale_fails_closed_without_wiping_history(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """BLOCK-2 regression: failed/empty/stale refresh must never crash, wipe bars, or unpause."""
    monkeypatch.setenv("RIVUS_ENV", "staging")
    broker = _FakeEquityBroker(initial={_AAPL: (Decimal("400"), Decimal("100"), Decimal("100"))})
    strategy = _TrailStrategy({_AAPL: Decimal("0.4")})
    engine = _live_engine(broker, strategy, frequency="1h")
    engine._trades.append(
        Trade(
            trade_id="entry-0",
            instrument_id=_AAPL,
            timestamp=_T0,
            quantity=Decimal("100"),
            price=Decimal("400"),
            fees=Decimal("0"),
        )
    )
    reconcile_equity_positions(engine, broker.get_positions(), dust=broker.unplaceable_below)
    pre_split_bars = [_bar(_AAPL, 0, 400.0, high_low=(412.0, 396.0))]
    engine.set_historical_bars({_AAPL: {"1h": list(pre_split_bars)}})
    engine.pause_instrument_basis_mismatch(_AAPL)

    refresh_mode = ["raise"]

    def _hook(instrument_id: str, frequency: str) -> List[Bar]:
        del frequency
        if refresh_mode[0] == "raise":
            raise RuntimeError("transient vendor 503")
        if refresh_mode[0] == "empty_prior":
            # Only bar at or after current_bar timestamp -> prior_bars is empty
            return [_bar(instrument_id, 10, 102.0)]
        if refresh_mode[0] == "stale_basis":
            # Still pre-split $400 bars despite current bar at $102
            return [_bar(instrument_id, 0, 400.0, high_low=(412.0, 396.0))]
        return [
            _bar(instrument_id, 0, 100.0, high_low=(104.0, 99.0)),
            _bar(instrument_id, 1, 101.0, high_low=(105.0, 100.0)),
        ]

    engine.set_bar_refresh_hook(_hook)

    # 1. Hook raises -> process_step survives, history intact, remains paused, no stop armed
    with caplog.at_level(logging.WARNING):
        engine.process_bar(_bar(_AAPL, 1, 102.0))
    assert engine.is_instrument_basis_mismatched(_AAPL) is True
    assert len(engine._historical_bars[_AAPL]["1h"]) >= 1
    assert engine._protective_exit.get_state(_AAPL) is None
    assert any(r.message == "equity_bar_refresh_failed" for r in caplog.records)

    # 2. Hook returns empty prior_bars -> history NOT wiped, remains paused
    refresh_mode[0] = "empty_prior"
    engine.process_bar(_bar(_AAPL, 2, 102.0))
    assert engine.is_instrument_basis_mismatched(_AAPL) is True
    assert len(engine._historical_bars[_AAPL]["1h"]) >= 2
    assert engine._protective_exit.get_state(_AAPL) is None

    # 3. Hook returns stale pre-split $400 bars -> rejected, remains paused
    refresh_mode[0] = "stale_basis"
    engine.process_bar(_bar(_AAPL, 3, 102.0))
    assert engine.is_instrument_basis_mismatched(_AAPL) is True
    assert engine._protective_exit.get_state(_AAPL) is None

    # 4. Hook returns verified post-split bars -> clears pause and recomputes post-split stop!
    refresh_mode[0] = "fresh"
    engine.process_bar(_bar(_AAPL, 4, 102.0, high_low=(103.0, 101.0)))
    assert engine.is_instrument_basis_mismatched(_AAPL) is False
    state = engine._protective_exit.get_state(_AAPL)
    assert state is not None
    assert state.entry_price == Decimal("100")
    assert state.highest_since_entry == Decimal("105")
    assert state.params is not None
    assert state.params.hard_stop_distance < Decimal("15")


def test_basis_mismatch_pause_blocks_leaver_exits_and_protective_exit_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BLOCK-3 regression: paused instrument must not emit leaver exits or tick stops."""
    monkeypatch.setenv("RIVUS_ENV", "staging")
    broker = _FakeEquityBroker(initial={_AAPL: (Decimal("100"), Decimal("400"), Decimal("400"))})
    strategy = _TrailStrategy({_AAPL: Decimal("0.4")})
    membership = MembershipSchedule.from_snapshots(
        [
            (_T0.date(), frozenset({_MSFT})),  # AAPL is an index leaver!
        ]
    )
    exec_engine = ExecutionEngine(exchange_adapter=broker)
    adapter = LiveAdapter(
        execution_engine=exec_engine,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(
            sleeper=lambda _: None, clock=lambda: 0.0, fill_timeout_seconds=0.0
        ),
    )
    engine = TradingEngine(
        strategy=strategy,
        execution_adapter=adapter,
        config=EngineConfig(
            initial_capital=Decimal("100000"),
            frequencies=["1h"],
            primary_frequency="1h",
            universe_membership=membership,
        ),
    )
    engine.enable_realtime_resolution_handling()
    reconcile_equity_positions(engine, broker.get_positions(), dust=broker.unplaceable_below)
    engine.set_historical_bars({_AAPL: {"1h": [_bar(_AAPL, 0, 400.0)]}})
    engine.recompute_live_equity_protective_exit(_AAPL, now=_T0 + timedelta(hours=1))
    state = engine._protective_exit.get_state(_AAPL)
    assert state is not None
    state.bars_since_entry = 2

    # Mismatched post-split $100 bar arrives while broker still holds $400 -> paused!
    engine.process_bar(_bar(_AAPL, 1, 100.0))

    assert engine.is_instrument_basis_mismatched(_AAPL) is True
    assert broker.placed == []  # Leaver exit suppressed while paused!
    assert not engine._exchange.open_orders()
    assert state.bars_since_entry == 2  # Not ticked while paused!


def test_non_positive_and_non_finite_broker_prices_fail_closed_and_pause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """BLOCK-4 regression: zero/negative/NaN broker prices never poison cost basis or cash."""
    tracker = PortfolioTracker(initial_capital=Decimal("100000"))
    tracker.seed_position(_AAPL, Decimal("100"), Decimal("400"), Decimal("400"))
    for bad_entry, bad_mark in (
        (Decimal("0"), Decimal("100")),
        (Decimal("-10"), Decimal("100")),
        (Decimal("NaN"), Decimal("100")),
        (Decimal("100"), Decimal("0")),
        (Decimal("100"), Decimal("NaN")),
    ):
        with pytest.raises(ValueError):
            tracker.sync_broker_position(_AAPL, Decimal("400"), bad_entry, bad_mark)

    broker = _FakeEquityBroker(initial={_AAPL: (Decimal("100"), Decimal("400"), Decimal("400"))})
    engine = _live_engine(broker, _TrailStrategy({_AAPL: Decimal("0.4")}), frequency="1h")
    engine._tracker.seed_position(_AAPL, Decimal("100"), Decimal("400"), Decimal("400"))
    cash_before = engine._tracker.cash

    with caplog.at_level(logging.WARNING):
        changed = sync_broker_authoritative_position(
            engine,
            VenuePositionSeed(_AAPL, Decimal("400"), Decimal("0"), Decimal("100")),
            dust=Decimal("1"),
        )
    assert changed is False
    assert engine.is_instrument_basis_mismatched(_AAPL) is True
    assert engine.portfolio.positions[_AAPL].entry_price == Decimal("400")
    assert engine._tracker.cash == cash_before
    assert any(r.message == "startup_equity_position_invalid_price" for r in caplog.records)

    # reconcile_equity_positions with entry_price=None / mark_price=None pauses fail-closed
    engine2 = _live_engine(broker, _TrailStrategy({_AAPL: Decimal("0.4")}), frequency="1h")
    engine2._tracker.seed_position(_AAPL, Decimal("100"), Decimal("400"), Decimal("400"))
    reconcile_equity_positions(
        engine2,
        {
            _AAPL: VenuePosition(
                instrument_id=_AAPL,
                quantity=Decimal("400"),
                entry_price=None,
                mark_price=None,
            )
        },
        dust=broker.unplaceable_below,
    )
    assert engine2.is_instrument_basis_mismatched(_AAPL) is True
    assert engine2.portfolio.positions[_AAPL].entry_price == Decimal("400")
    assert engine2._tracker.cash == cash_before


@pytest.mark.parametrize(
    ("initial", "synced", "expected_cash"),
    [
        # Short position growth: -10 @ $100 -> -20 @ $100 credits +$1,000 cash
        (
            (Decimal("-10"), Decimal("100")),
            (Decimal("-20"), Decimal("100"), Decimal("100")),
            Decimal("102000"),
        ),
        # Short position reduction: -20 @ $100 -> -10 @ $100 debits $1,000 cash
        (
            (Decimal("-20"), Decimal("100")),
            (Decimal("-10"), Decimal("100"), Decimal("100")),
            Decimal("101000"),
        ),
        # Long-to-short flip: +10 @ $100 -> -10 @ $100 credits +$2,000 cash
        (
            (Decimal("10"), Decimal("100")),
            (Decimal("-10"), Decimal("100"), Decimal("100")),
            Decimal("101000"),
        ),
        # Short-to-long flip: -10 @ $100 -> +10 @ $100 debits $2,000 cash
        (
            (Decimal("-10"), Decimal("100")),
            (Decimal("10"), Decimal("100"), Decimal("100")),
            Decimal("99000"),
        ),
        # Long stock split invariance: +10 @ $100 -> +20 @ $50 leaves cash at $99,000
        (
            (Decimal("10"), Decimal("100")),
            (Decimal("20"), Decimal("50"), Decimal("50")),
            Decimal("99000"),
        ),
        # Short stock split invariance: -10 @ $100 -> -20 @ $50 leaves cash at $101,000
        (
            (Decimal("-10"), Decimal("100")),
            (Decimal("-20"), Decimal("50"), Decimal("50")),
            Decimal("101000"),
        ),
    ],
)
def test_sync_broker_position_signed_cash_and_split_invariants(
    initial: tuple[Decimal, Decimal],
    synced: tuple[Decimal, Decimal, Decimal],
    expected_cash: Decimal,
) -> None:
    initial_qty, initial_entry = initial
    next_qty, next_entry, next_mark = synced
    initial_capital = Decimal("100000")
    tracker = PortfolioTracker(initial_capital=initial_capital)
    tracker.apply_trade(
        Trade(
            trade_id="open-1",
            instrument_id=_AAPL,
            timestamp=_T0,
            quantity=initial_qty,
            price=initial_entry,
            fees=Decimal("0"),
        )
    )
    assert tracker.equity == initial_capital

    changed = tracker.sync_broker_position(_AAPL, next_qty, next_entry, next_mark)
    assert changed is True
    pos = tracker.portfolio.positions[_AAPL]
    assert (pos.quantity, pos.entry_price, pos.current_price) == (next_qty, next_entry, next_mark)
    assert tracker.cash == expected_cash
    assert tracker.equity == initial_capital + next_qty * (next_mark - next_entry)

    # Closing the synced position brings cash and equity back to initial_capital + unrealized PnL.
    tracker.apply_trade(
        Trade(
            trade_id="close-1",
            instrument_id=_AAPL,
            timestamp=_T0 + timedelta(hours=1),
            quantity=-next_qty,
            price=next_mark,
            fees=Decimal("0"),
        )
    )
    assert tracker.portfolio.positions == {}
    assert tracker.cash == initial_capital + next_qty * (next_mark - next_entry)
    assert tracker.equity == tracker.cash


def test_sync_broker_position_new_short_position_credits_proceeds_and_preserves_equity() -> None:
    initial_capital = Decimal("100000")
    tracker = PortfolioTracker(initial_capital=initial_capital)

    changed = tracker.sync_broker_position(_AAPL, Decimal("-10"), Decimal("100"), Decimal("95"))
    assert changed is True
    pos = tracker.portfolio.positions[_AAPL]
    assert (pos.quantity, pos.entry_price, pos.current_price, pos.unrealized_pnl) == (
        Decimal("-10"),
        Decimal("100"),
        Decimal("95"),
        Decimal("50"),
    )
    assert tracker.cash == Decimal("101000")
    assert tracker.equity == Decimal("100050")

    # Closing the synced short at $95 realizes the exact +$50 profit.
    tracker.apply_trade(
        Trade(
            trade_id="close-new-short",
            instrument_id=_AAPL,
            timestamp=_T0 + timedelta(hours=1),
            quantity=Decimal("10"),
            price=Decimal("95"),
            fees=Decimal("0"),
        )
    )
    assert tracker.portfolio.positions == {}
    assert tracker.cash == Decimal("100050")
    assert tracker.equity == Decimal("100050")


_NONZERO_QTY = st.decimals(min_value=Decimal("-500"), max_value=Decimal("500"), places=2).filter(
    lambda x: x != 0
)
_POS_PRICE = st.decimals(min_value=Decimal("1"), max_value=Decimal("500"), places=2)


@given(
    first=st.tuples(_NONZERO_QTY, _POS_PRICE, _POS_PRICE),
    second=st.tuples(_NONZERO_QTY, _POS_PRICE, _POS_PRICE),
    split_ratio=st.sampled_from(
        [Decimal("2"), Decimal("4"), Decimal("10"), Decimal("0.5"), Decimal("0.25"), Decimal("0.1")]
    ),
)
def test_property_sync_broker_position_preserves_signed_cash_equity_and_split_invariance(
    first: tuple[Decimal, Decimal, Decimal],
    second: tuple[Decimal, Decimal, Decimal],
    split_ratio: Decimal,
) -> None:
    q1, e1, m1 = first
    q2, e2, m2 = second
    initial_capital = Decimal("1000000")
    tracker = PortfolioTracker(initial_capital=initial_capital)

    # 1. Sync new position (long or short)
    tracker.sync_broker_position(_AAPL, q1, e1, m1)
    assert tracker.cash == initial_capital - q1 * e1
    assert tracker.equity == initial_capital + q1 * (m1 - e1)

    # 2. Notional-preserving split (long or short) leaves cash and equity invariant
    split_qty = q1 * split_ratio
    split_entry = e1 / split_ratio
    split_mark = m1 / split_ratio
    if (split_qty, split_entry, split_mark) != (q1, e1, m1):
        cash_before_split = tracker.cash
        equity_before_split = tracker.equity
        tracker.sync_broker_position(_AAPL, split_qty, split_entry, split_mark)
        assert tracker.cash == cash_before_split
        assert tracker.equity == equity_before_split

    # 3. Arbitrary subsequent broker state (grow, reduce, or flip) preserves signed invariants
    tracker.sync_broker_position(_AAPL, q2, e2, m2)
    assert tracker.cash == initial_capital - q2 * e2
    assert tracker.equity == initial_capital + q2 * (m2 - e2)
    pos = tracker.portfolio.positions[_AAPL]
    assert pos.unrealized_pnl == q2 * (m2 - e2)

    # 4. Closing at mark m2 collapses to cash == equity
    tracker.apply_trade(
        Trade(
            trade_id="prop-close",
            instrument_id=_AAPL,
            timestamp=_T0 + timedelta(hours=1),
            quantity=-q2,
            price=m2,
            fees=Decimal("0"),
        )
    )
    assert tracker.portfolio.positions == {}
    assert tracker.cash == initial_capital + q2 * (m2 - e2)
    assert tracker.equity == tracker.cash


def test_sending_pass_skips_prequeued_order_while_basis_mismatched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unsent order already queued before a basis mismatch must not send while paused."""
    monkeypatch.setenv("RIVUS_ENV", "staging")
    broker = _FakeEquityBroker(initial={_AAPL: (Decimal("100"), Decimal("400"), Decimal("400"))})
    engine = _live_engine(broker, _TrailStrategy({}), frequency="1h")
    reconcile_equity_positions(engine, broker.get_positions(), dust=broker.unplaceable_below)
    engine.set_historical_bars({_AAPL: {"1h": [_bar(_AAPL, 0, 400.0)]}})
    stale_signal = Signal(
        signal_id="prequeued-market",
        strategy_id="trail-test",
        instrument_id=_AAPL,
        timestamp=_T0 + timedelta(hours=1),
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("120"),
        confidence=0.9,
        order_type=SignalOrderType.MARKET,
    )
    engine._queue_market_order(stale_signal, Decimal("20"), _T0 + timedelta(hours=1))

    engine.process_bar(_bar(_AAPL, 1, 100.0))

    assert engine.is_instrument_basis_mismatched(_AAPL) is True
    assert broker.placed == []
    assert len(engine._exchange.open_orders()) == 1


@pytest.mark.parametrize(
    ("qty", "stop_bar_price"),
    [(Decimal("100"), 360.0), (Decimal("-100"), 440.0)],
    ids=["long", "short"],
)
def test_retry_open_exits_skips_basis_mismatched_and_resumes(
    monkeypatch: pytest.MonkeyPatch,
    qty: Decimal,
    stop_bar_price: float,
) -> None:
    """An active OpenExit must not submit retries while basis-mismatched and resumes cleanly."""
    monkeypatch.setenv("RIVUS_ENV", "staging")
    broker = _FakeEquityBroker(initial={_AAPL: (qty, Decimal("400"), Decimal("400"))})
    engine = _live_engine(broker, _TrailStrategy({_AAPL: None}), frequency="1h")
    reconcile_equity_positions(engine, broker.get_positions(), dust=broker.unplaceable_below)
    engine.set_historical_bars({_AAPL: {"1h": [_bar(_AAPL, 0, 400.0)]}})
    engine.recompute_live_equity_protective_exit(_AAPL, now=_T0 + timedelta(hours=1))

    broker.reject_next = 1
    engine.process_bar(_bar(_AAPL, 1, stop_bar_price))
    assert broker.placed == []
    assert _AAPL in engine._exchange.open_exits

    engine.process_bar(_bar(_AAPL, 2, 100.0))
    assert engine.is_instrument_basis_mismatched(_AAPL) is True
    assert broker.placed == []
    assert _AAPL in engine._exchange.open_exits
    assert engine._tracker.get_position_quantity(_AAPL) == qty

    quote_fills = engine.trigger_stops_on_quote(
        _AAPL,
        quote=StopQuote(bid=Decimal("99"), ask=Decimal("101")),
        timestamp=_T0 + timedelta(hours=2, minutes=15),
    )
    assert quote_fills == []
    assert broker.placed == []

    engine.process_bar(_bar(_AAPL, 3, 400.0))
    expected_side = "sell" if qty > 0 else "buy"
    assert engine.is_instrument_basis_mismatched(_AAPL) is False
    assert broker.placed == [(_AAPL, expected_side, abs(qty))]
    assert engine._tracker.get_position_quantity(_AAPL) == Decimal("0")
    assert _AAPL not in engine._exchange.open_exits


def _replay_wal_into_engine(
    engine: TradingEngine,
    state: StateManager,
) -> Portfolio:
    """Replay ``trades.wal`` (trades and split events) onto ``engine``'s tracker."""
    events = state.recover_wal_events()
    book = Portfolio(timestamp=_T0, cash=engine._tracker.cash)
    for event in events:
        if isinstance(event, Trade):
            engine._tracker.apply_trade(event)
            engine._trades.append(event)
            book = apply_trade_pure(book, event, event.timestamp)
        else:
            engine._tracker.apply_split(event.instrument_id, event.ratio)
            book = apply_split_pure(book, event.instrument_id, event.ratio)
    if events:
        engine.had_prior_record = True
    return book


def _http_response(status: int, body: object = None) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = b"" if body is None else json.dumps(body).encode()
    return response


class _AlpacaSplitSession(requests.Session):
    """Stateful in-memory Alpaca HTTP transport for real-adapter startup & Bar-1 stop tests."""

    def __init__(
        self,
        *,
        account_number: str,
        symbol: str,
        qty: Decimal,
        avg_entry_price: Decimal,
        current_price: Decimal,
    ) -> None:
        super().__init__()
        self.account_number = account_number
        self.symbol = symbol
        self.qty = qty
        self.avg_entry_price = avg_entry_price
        self.current_price = current_price
        self.orders: list[dict[str, object]] = []
        self._orders_by_id: dict[str, dict[str, object]] = {}
        self._orders_by_cid: dict[str, dict[str, object]] = {}

    def request(self, method, url, *args, **kwargs):
        del args
        path = urlsplit(url).path
        params = kwargs.get("params") or {}
        if method == "GET" and path == ALPACA_ACCOUNT_PATH:
            return _http_response(
                200,
                {
                    "account_number": self.account_number,
                    "shorting_enabled": False,
                    "equity": "100000",
                    "long_market_value": str(self.qty * self.current_price),
                    "short_market_value": "0",
                },
            )
        if method == "GET" and path == ALPACA_POSITIONS_PATH:
            if self.qty == 0:
                return _http_response(200, [])
            return _http_response(
                200,
                [
                    {
                        "symbol": self.symbol,
                        "qty": str(self.qty),
                        "qty_available": str(self.qty),
                        "side": "long",
                        "avg_entry_price": str(self.avg_entry_price),
                        "current_price": str(self.current_price),
                    }
                ],
            )
        if method == "GET" and path == f"{ALPACA_POSITIONS_PATH}/{self.symbol}":
            if self.qty == 0:
                return _http_response(404, {"message": "position does not exist"})
            return _http_response(
                200,
                {
                    "symbol": self.symbol,
                    "qty": str(self.qty),
                    "qty_available": str(self.qty),
                    "side": "long",
                    "avg_entry_price": str(self.avg_entry_price),
                    "current_price": str(self.current_price),
                },
            )
        if method == "GET" and path == ALPACA_ORDERS_PATH:
            if params.get("status") == "open":
                return _http_response(200, [])
            return _http_response(200, list(self.orders))
        if method == "POST" and path == ALPACA_ORDERS_PATH:
            payload = dict(kwargs.get("json") or {})
            filled_qty = Decimal(str(payload["qty"]))
            side = str(payload["side"])
            self.qty = self.qty + filled_qty if side == "buy" else self.qty - filled_qty
            vid = f"alp-ord-{len(self.orders) + 1}"
            row: dict[str, object] = {
                "id": vid,
                "client_order_id": payload["client_order_id"],
                "symbol": payload["symbol"],
                "side": side,
                "qty": str(filled_qty),
                "filled_qty": str(filled_qty),
                "filled_avg_price": str(self.current_price),
                "status": "filled",
                "filled_at": "2026-12-01T16:00:00Z",
                "updated_at": "2026-12-01T16:00:00Z",
            }
            self.orders.append(row)
            self._orders_by_id[vid] = row
            self._orders_by_cid[str(payload["client_order_id"])] = row
            return _http_response(200, row)
        if method == "GET" and path == ALPACA_ORDER_BY_CLIENT_ID_PATH:
            cid = str(params.get("client_order_id", ""))
            row_opt = self._orders_by_cid.get(cid)
            return _http_response(200, row_opt) if row_opt else _http_response(404)
        if method == "GET" and path == ALPACA_ACTIVITIES_FILL_PATH:
            return _http_response(200, [])
        if method == "GET" and path.startswith(f"{ALPACA_ORDERS_PATH}/"):
            vid = path.rsplit("/", 1)[-1]
            row_opt = self._orders_by_id.get(vid)
            return _http_response(200, row_opt) if row_opt else _http_response(404)
        raise AssertionError(f"unexpected Alpaca request: {method} {path}")


class _RobinhoodSplitServer:
    """Stateful in-memory Robinhood MCP server for real-adapter startup & Bar-1 stop tests."""

    def __init__(
        self,
        *,
        account_id: str,
        symbol: str,
        qty: Decimal,
        avg_cost: Decimal,
        current_price: Decimal,
    ) -> None:
        self.account_id = account_id
        self.symbol = symbol
        self.qty = qty
        self.avg_cost = avg_cost
        self.current_price = current_price
        self.orders: list[dict[str, JsonValue]] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        params = json.loads(request.content)["params"]
        tool = str(params["name"])
        arguments = dict(params["arguments"])
        if tool == "get_portfolio":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "data": {
                            "account_number": self.account_id,
                            "equity": "100000",
                            "cash": "90000",
                            "buying_power": "90000",
                        }
                    }
                },
            )
        if tool == "get_equity_positions":
            rows: list[dict[str, JsonValue]] = []
            if self.qty != 0:
                rows.append(
                    {
                        "symbol": self.symbol,
                        "quantity": str(self.qty),
                        "average_buy_price": str(self.avg_cost),
                        "current_price": str(self.current_price),
                    }
                )
            return httpx.Response(200, json={"result": {"data": rows}})
        if tool == "get_equity_orders":
            return httpx.Response(200, json={"result": {"data": list(self.orders)}})
        if tool == "place_equity_order":
            qty = Decimal(str(arguments["quantity"]))
            side = str(arguments["side"])
            self.qty = self.qty + qty if side == "buy" else self.qty - qty
            oid = f"rh-ord-{len(self.orders) + 1}"
            row: dict[str, JsonValue] = {
                "id": oid,
                "symbol": str(arguments["symbol"]),
                "side": side,
                "quantity": str(qty),
                "filled_quantity": str(qty),
                "average_price": str(self.current_price),
                "type": str(arguments["order_type"]),
                "price": arguments.get("limit_price"),
                "state": "filled",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self.orders.append(row)
            return httpx.Response(200, json={"result": {"data": row}})
        raise AssertionError(f"unexpected Robinhood MCP tool {tool}")


class _InstantClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _alpaca_adapter(
    session: _AlpacaSplitSession,
    *,
    account_number: str,
) -> AlpacaExchangeAdapter:
    return AlpacaExchangeAdapter(
        account=AlpacaOwnerAccount(
            env=AlpacaEnv.PAPER,
            access_token="tok",
            account_number=account_number,
            instrument_ids=(_AAPL,),
            admissions=(),
        ),
        http_client=session,
        clock=_InstantClock(),
    )


def _real_adapter_engine(
    exchange_adapter: AlpacaExchangeAdapter | RobinhoodExchangeAdapter | ConfirmNoSendAdapter,
    strategy: StrategyBase,
    *,
    state_manager: Optional[StateManager] = None,
    frequency: str = "1h",
) -> tuple[TradingEngine, LiveAdapter]:
    clock = [0.0]

    def _now() -> float:
        clock[0] += 0.01
        return clock[0]

    exec_engine = ExecutionEngine(exchange_adapter=exchange_adapter)
    live_adapter = LiveAdapter(
        execution_engine=exec_engine,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _: None, clock=_now, fill_timeout_seconds=0.0),
    )
    engine = TradingEngine(
        strategy=strategy,
        execution_adapter=live_adapter,
        config=EngineConfig(
            initial_capital=Decimal("100000"),
            frequencies=[frequency],
            primary_frequency=frequency,
        ),
        attachments=EngineAttachments(state_persistence=state_manager),
    )
    engine.enable_realtime_resolution_handling()
    return engine, live_adapter


def test_confirm_equity_split_ratio_explicit_notional_discrete_and_rejects_manual_fills() -> None:
    # (a) Explicit split factor confirms even non-standard ratios when broker basis matches
    non_standard = Decimal("1") / Decimal("17")
    assert (
        confirm_equity_split_ratio(
            EquitySplitQuote(Decimal("34"), Decimal("10"), Decimal("2"), Decimal("170")),
            explicit_split_ratio=non_standard,
        )
        == non_standard
    )
    # Explicit ratio is rejected when broker still reports pre-split cost basis
    assert (
        confirm_equity_split_ratio(
            EquitySplitQuote(Decimal("10"), Decimal("1000"), Decimal("15"), Decimal("1000")),
            explicit_split_ratio=Decimal("10"),
        )
        is None
    )

    # (b) Notional-preserving forward and reverse splits
    assert confirm_equity_split_ratio(
        EquitySplitQuote(Decimal("10"), Decimal("1000"), Decimal("100"), Decimal("100"))
    ) == Decimal("10")
    assert confirm_equity_split_ratio(
        EquitySplitQuote(Decimal("500"), Decimal("100"), Decimal("50"), Decimal("1000"))
    ) == Decimal("0.1")

    # (c) Discrete forward/reverse splits with fractional cash-in-lieu (floor or round)
    assert confirm_equity_split_ratio(
        EquitySplitQuote(Decimal("15"), Decimal("100"), Decimal("1"), Decimal("1000"))
    ) == Decimal("0.1")
    assert confirm_equity_split_ratio(
        EquitySplitQuote(Decimal("15"), Decimal("100"), Decimal("2"), Decimal("1000"))
    ) == Decimal("0.1")
    assert confirm_equity_split_ratio(
        EquitySplitQuote(Decimal("10"), Decimal("90"), Decimal("3"), Decimal("270"))
    ) == Decimal("1") / Decimal("3")
    assert confirm_equity_split_ratio(
        EquitySplitQuote(Decimal("5"), Decimal("150"), Decimal("7"), Decimal("100"))
    ) == Decimal("1.5")

    # Non-split manual buys and sells MUST NOT spoof a split
    assert (
        confirm_equity_split_ratio(
            EquitySplitQuote(Decimal("10"), Decimal("100"), Decimal("15"), Decimal("105"))
        )
        is None
    )
    assert (
        confirm_equity_split_ratio(
            EquitySplitQuote(Decimal("10"), Decimal("100"), Decimal("5"), Decimal("100"))
        )
        is None
    )
    assert (
        confirm_equity_split_ratio(
            EquitySplitQuote(Decimal("15"), Decimal("100"), Decimal("1"), Decimal("100"))
        )
        is None
    )

    # Non-finite, zero, and sign-flip inputs fail safely with None (no ZeroDivisionError)
    for bad_quote in (
        EquitySplitQuote(Decimal("0"), Decimal("100"), Decimal("10"), Decimal("100")),
        EquitySplitQuote(Decimal("10"), Decimal("100"), Decimal("0"), Decimal("100")),
        EquitySplitQuote(Decimal("10"), Decimal("100"), Decimal("-10"), Decimal("100")),
        EquitySplitQuote(Decimal("10"), Decimal("0"), Decimal("100"), Decimal("10")),
        EquitySplitQuote(Decimal("10"), Decimal("100"), Decimal("100"), Decimal("0")),
        EquitySplitQuote(Decimal("NaN"), Decimal("100"), Decimal("100"), Decimal("10")),
        EquitySplitQuote(Decimal("10"), Decimal("Infinity"), Decimal("100"), Decimal("10")),
    ):
        assert confirm_equity_split_ratio(bad_quote) is None


def test_real_alpaca_startup_forward_split_syncs_fires_bar1_stop_and_survives_second_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "staging")
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        state.save_trade(
            Trade(
                trade_id="open-aapl",
                instrument_id=_AAPL,
                timestamp=_T0,
                quantity=Decimal("10"),
                price=Decimal("1000"),
                fees=Decimal("0"),
                fill_type="market",
            )
        )

    session = _AlpacaSplitSession(
        account_number="PA-SPLIT-1",
        symbol="AAPL",
        qty=Decimal("100"),
        avg_entry_price=Decimal("100"),
        current_price=Decimal("102"),
    )
    alpaca = _alpaca_adapter(session, account_number="PA-SPLIT-1")

    # Restart #1: real Alpaca reconcile_at_startup confirms 10:1 split and writes WalSplitEvent
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        engine, _ = _real_adapter_engine(alpaca, _TrailStrategy({_AAPL: None}), state_manager=state)
        _replay_wal_into_engine(engine, state)
        alpaca.reconcile_at_startup(engine)

        pos = engine.portfolio.positions[_AAPL]
        assert (pos.quantity, pos.entry_price, pos.current_price) == (
            Decimal("100"),
            Decimal("100"),
            Decimal("102"),
        )
        cmp = engine.account_comparison(_AAPL)
        assert cmp is not None and cmp.status is AccountComparisonStatus.MATCHED
        assert engine.closable_quantity(pos) == Decimal("-100")

        wal_events = state.recover_wal_events()
        assert [type(e) for e in wal_events] == [Trade, WalSplitEvent]
        assert isinstance(wal_events[1], WalSplitEvent)
        assert wal_events[1].ratio == Decimal("10")

    # Restart #2: WAL-only replay preserves 100 @ $100 with zero revert and zero double-split
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        engine2, _ = _real_adapter_engine(
            alpaca, _TrailStrategy({_AAPL: None}), state_manager=state
        )
        replayed_book = _replay_wal_into_engine(engine2, state)
        assert replayed_book.positions[_AAPL].quantity == Decimal("100")
        assert replayed_book.positions[_AAPL].entry_price == Decimal("100")
        assert replayed_book.cash == Decimal("90000")

        alpaca.reconcile_at_startup(engine2)
        cmp2 = engine2.account_comparison(_AAPL)
        assert cmp2 is not None and cmp2.status is AccountComparisonStatus.MATCHED
        # Still exactly one WalSplitEvent (no double split on second restart)
        assert [type(e) for e in state.recover_wal_events()] == [Trade, WalSplitEvent]

        # Arm protective exit from fresh post-split bar (hard stop = $100 - $8 = $92)
        engine2.set_historical_bars({_AAPL: {"1h": [_bar(_AAPL, 0, 100.0)]}})
        exit_state = engine2.recompute_live_equity_protective_exit(
            _AAPL, now=_T0 + timedelta(hours=1)
        )
        assert exit_state is not None
        assert exit_state.entry_price == Decimal("100")
        assert exit_state.params is not None
        assert exit_state.params.hard_stop_distance == Decimal("8.00")

        # Bar 1 breaches $92 post-split hard stop -> stop fires immediately on Bar 1!
        session.current_price = Decimal("85")
        engine2.process_bar(_bar(_AAPL, 1, 85.0, high_low=(95.0, 85.0)))
        assert len(session.orders) == 1
        assert session.orders[0]["side"] == "sell"
        assert session.orders[0]["qty"] == "100"
        assert engine2._tracker.get_position_quantity(_AAPL) == Decimal("0")


def test_real_alpaca_startup_reverse_split_cash_in_lieu_syncs_and_survives_second_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "staging")
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        state.save_trade(
            Trade(
                trade_id="open-rev",
                instrument_id=_AAPL,
                timestamp=_T0,
                quantity=Decimal("15"),
                price=Decimal("100"),
                fees=Decimal("0"),
                fill_type="market",
            )
        )

    session = _AlpacaSplitSession(
        account_number="PA-REV-1",
        symbol="AAPL",
        qty=Decimal("1"),
        avg_entry_price=Decimal("1000"),
        current_price=Decimal("1010"),
    )
    alpaca = _alpaca_adapter(session, account_number="PA-REV-1")

    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        engine, _ = _real_adapter_engine(alpaca, _TrailStrategy({_AAPL: None}), state_manager=state)
        _replay_wal_into_engine(engine, state)
        alpaca.reconcile_at_startup(engine)

        pos = engine.portfolio.positions[_AAPL]
        assert (pos.quantity, pos.entry_price, pos.current_price) == (
            Decimal("1"),
            Decimal("1000"),
            Decimal("1010"),
        )
        assert engine._tracker.cash == Decimal("99000")
        cmp = engine.account_comparison(_AAPL)
        assert cmp is not None and cmp.status is AccountComparisonStatus.MATCHED

        engine.set_historical_bars({_AAPL: {"1h": [_bar(_AAPL, 0, 1000.0)]}})
        exit_state = engine.recompute_live_equity_protective_exit(
            _AAPL, now=_T0 + timedelta(hours=1)
        )
        assert exit_state is not None
        assert exit_state.entry_price == Decimal("1000")
        assert exit_state.params is not None
        assert exit_state.params.hard_stop_distance == Decimal("80.00")

        wal_events = state.recover_wal_events()
        assert [type(e) for e in wal_events] == [Trade, WalSplitEvent, Trade]
        assert isinstance(wal_events[1], WalSplitEvent) and wal_events[1].ratio == Decimal("0.1")
        assert isinstance(wal_events[2], Trade) and wal_events[2].quantity == Decimal("-0.5")

    # Second WAL-only restart replays exact 1 @ $1000 and $99,000 cash with zero double-split
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        engine2, _ = _real_adapter_engine(
            alpaca, _TrailStrategy({_AAPL: None}), state_manager=state
        )
        replayed = _replay_wal_into_engine(engine2, state)
        assert replayed.positions[_AAPL].quantity == Decimal("1")
        assert replayed.positions[_AAPL].entry_price == Decimal("1000")
        assert replayed.cash == Decimal("99000")

        alpaca.reconcile_at_startup(engine2)
        cmp2 = engine2.account_comparison(_AAPL)
        assert cmp2 is not None and cmp2.status is AccountComparisonStatus.MATCHED
        assert len(state.recover_wal_events()) == 3


@pytest.mark.parametrize(
    ("broker_qty", "broker_entry"),
    [(Decimal("15"), Decimal("105")), (Decimal("5"), Decimal("100"))],
    ids=["manual-buy", "manual-partial-sell"],
)
def test_real_alpaca_startup_manual_owner_fill_stays_possible_split_without_mutating_book(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    broker_qty: Decimal,
    broker_entry: Decimal,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "staging")
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        state.save_trade(
            Trade(
                trade_id="open-manual",
                instrument_id=_AAPL,
                timestamp=_T0,
                quantity=Decimal("10"),
                price=Decimal("100"),
                fees=Decimal("0"),
                fill_type="market",
            )
        )

    session = _AlpacaSplitSession(
        account_number="PA-MANUAL-1",
        symbol="AAPL",
        qty=broker_qty,
        avg_entry_price=broker_entry,
        current_price=Decimal("110"),
    )
    alpaca = _alpaca_adapter(session, account_number="PA-MANUAL-1")

    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        engine, _ = _real_adapter_engine(alpaca, _TrailStrategy({_AAPL: None}), state_manager=state)
        _replay_wal_into_engine(engine, state)
        alpaca.reconcile_at_startup(engine)

        # Book must remain untouched and comparison paused under POSSIBLE_SPLIT
        pos = engine.portfolio.positions[_AAPL]
        assert (pos.quantity, pos.entry_price) == (Decimal("10"), Decimal("100"))
        cmp = engine.account_comparison(_AAPL)
        assert cmp is not None and cmp.status is AccountComparisonStatus.POSSIBLE_SPLIT
        assert engine.closable_quantity(pos) == Decimal("0")
        assert [type(e) for e in state.recover_wal_events()] == [Trade]


def _robinhood_adapter(
    monkeypatch: pytest.MonkeyPatch,
    server: _RobinhoodSplitServer,
) -> RobinhoodExchangeAdapter:
    monkeypatch.setenv("RIVUS_ENV", "staging")
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(market_data_exchange, "require_trading_authorization", lambda *_: None)
    transport = httpx.MockTransport(server.handle)
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    broker = RobinhoodMCPAdapter(token="tok", token_provider=lambda: "tok")
    return RobinhoodExchangeAdapter(
        broker=broker,
        account_id=server.account_id,
        user_id="owner-1",
        instrument_ids=[_AAPL],
        authorization_store=TradingAuthorizationStore(lambda _user: None),
    )


def test_real_robinhood_startup_forward_split_syncs_and_fires_bar1_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        state.save_trade(
            Trade(
                trade_id="rh-open-fwd",
                instrument_id=_AAPL,
                timestamp=_T0,
                quantity=Decimal("10"),
                price=Decimal("1000"),
                fees=Decimal("0"),
                fill_type="market",
            )
        )
    fwd_server = _RobinhoodSplitServer(
        account_id="RH-1",
        symbol="AAPL",
        qty=Decimal("100"),
        avg_cost=Decimal("100"),
        current_price=Decimal("102"),
    )
    rh_fwd = _robinhood_adapter(monkeypatch, fwd_server)
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        engine, _ = _real_adapter_engine(rh_fwd, _TrailStrategy({_AAPL: None}), state_manager=state)
        _replay_wal_into_engine(engine, state)
        rh_fwd.reconcile_at_startup(engine)

        assert engine.portfolio.positions[_AAPL].quantity == Decimal("100")
        assert engine.portfolio.positions[_AAPL].entry_price == Decimal("100")
        cmp = engine.account_comparison(_AAPL)
        assert cmp is not None and cmp.status is AccountComparisonStatus.MATCHED
        assert [type(e) for e in state.recover_wal_events()] == [Trade, WalSplitEvent]

        engine.set_historical_bars({_AAPL: {"1h": [_bar(_AAPL, 0, 100.0)]}})
        engine.recompute_live_equity_protective_exit(_AAPL, now=_T0 + timedelta(hours=1))
        fwd_server.current_price = Decimal("85")
        engine.process_bar(_bar(_AAPL, 1, 85.0, high_low=(95.0, 85.0)))
        assert len(fwd_server.orders) == 1
        assert fwd_server.orders[0]["side"] == "sell"
        assert fwd_server.orders[0]["quantity"] == "100"


def test_real_robinhood_startup_reverse_split_cash_in_lieu_and_manual_fill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rev_dir = tmp_path / "rh_rev"
    with StateManager(rev_dir, min_disk_space_mb=0) as state:
        state.save_trade(
            Trade(
                trade_id="rh-open-rev",
                instrument_id=_AAPL,
                timestamp=_T0,
                quantity=Decimal("15"),
                price=Decimal("100"),
                fees=Decimal("0"),
                fill_type="market",
            )
        )
    rev_server = _RobinhoodSplitServer(
        account_id="RH-2",
        symbol="AAPL",
        qty=Decimal("1"),
        avg_cost=Decimal("1000"),
        current_price=Decimal("1005"),
    )
    rh_rev = _robinhood_adapter(monkeypatch, rev_server)
    with StateManager(rev_dir, min_disk_space_mb=0) as state:
        engine, _ = _real_adapter_engine(rh_rev, _TrailStrategy({_AAPL: None}), state_manager=state)
        _replay_wal_into_engine(engine, state)
        rh_rev.reconcile_at_startup(engine)
        assert engine.portfolio.positions[_AAPL].quantity == Decimal("1")
        assert engine.portfolio.positions[_AAPL].entry_price == Decimal("1000")
        cmp = engine.account_comparison(_AAPL)
        assert cmp is not None and cmp.status is AccountComparisonStatus.MATCHED

    with StateManager(rev_dir, min_disk_space_mb=0) as state:
        engine2, _ = _real_adapter_engine(
            rh_rev, _TrailStrategy({_AAPL: None}), state_manager=state
        )
        replayed = _replay_wal_into_engine(engine2, state)
        assert replayed.positions[_AAPL].quantity == Decimal("1")
        assert replayed.positions[_AAPL].entry_price == Decimal("1000")
        assert replayed.cash == Decimal("99000")
        rh_rev.reconcile_at_startup(engine2)
        cmp2 = engine2.account_comparison(_AAPL)
        assert cmp2 is not None and cmp2.status is AccountComparisonStatus.MATCHED
        assert len(state.recover_wal_events()) == 3

    man_dir = tmp_path / "rh_manual"
    with StateManager(man_dir, min_disk_space_mb=0) as state:
        state.save_trade(
            Trade(
                trade_id="rh-open-man",
                instrument_id=_AAPL,
                timestamp=_T0,
                quantity=Decimal("10"),
                price=Decimal("100"),
                fees=Decimal("0"),
                fill_type="market",
            )
        )
    man_server = _RobinhoodSplitServer(
        account_id="RH-3",
        symbol="AAPL",
        qty=Decimal("15"),
        avg_cost=Decimal("105"),
        current_price=Decimal("110"),
    )
    rh_man = _robinhood_adapter(monkeypatch, man_server)
    with StateManager(man_dir, min_disk_space_mb=0) as state:
        engine3, _ = _real_adapter_engine(
            rh_man, _TrailStrategy({_AAPL: None}), state_manager=state
        )
        _replay_wal_into_engine(engine3, state)
        rh_man.reconcile_at_startup(engine3)
        assert engine3.portfolio.positions[_AAPL].quantity == Decimal("10")
        cmp3 = engine3.account_comparison(_AAPL)
        assert cmp3 is not None and cmp3.status is AccountComparisonStatus.POSSIBLE_SPLIT
        assert [type(e) for e in state.recover_wal_events()] == [Trade]


def test_real_alpaca_startup_explicit_warmup_split_factor_confirms_nonstandard_ratio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "staging")
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        state.save_trade(
            Trade(
                trade_id="open-nonstd",
                instrument_id=_AAPL,
                timestamp=_T0,
                quantity=Decimal("35"),
                price=Decimal("10"),
                fees=Decimal("0"),
                fill_type="market",
            )
        )
    session = _AlpacaSplitSession(
        account_number="PA-WARMUP-1",
        symbol="AAPL",
        qty=Decimal("2"),
        avg_entry_price=Decimal("170"),
        current_price=Decimal("172"),
    )
    alpaca = _alpaca_adapter(session, account_number="PA-WARMUP-1")
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        engine, _ = _real_adapter_engine(alpaca, _TrailStrategy({_AAPL: None}), state_manager=state)
        _replay_wal_into_engine(engine, state)
        warmup_split_bar = Bar(
            instrument_id=_AAPL,
            timestamp=_T0 + timedelta(hours=2),
            frequency=Frequency.H_1,
            open=170.0,
            high=173.0,
            low=169.0,
            close=172.0,
            volume=1_000_000.0,
            trade_count=100,
            vwap=171.0,
            is_sealed=True,
            split_factor=1.0 / 17.0,
        )
        engine.set_historical_bars({_AAPL: {"1h": [warmup_split_bar]}})
        alpaca.reconcile_at_startup(engine)

        assert engine.portfolio.positions[_AAPL].quantity == Decimal("2")
        assert abs(engine.portfolio.positions[_AAPL].entry_price - Decimal("170")) < Decimal(
            "1e-12"
        )
        cmp = engine.account_comparison(_AAPL)
        assert cmp is not None and cmp.status is AccountComparisonStatus.MATCHED


def test_bar1_resync_persists_wal_split_clears_possible_split_and_fires_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "staging")
    broker = _FakeEquityBroker(initial={_AAPL: (Decimal("100"), Decimal("100"), Decimal("90"))})
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        state.save_trade(
            Trade(
                trade_id="open-bar1",
                instrument_id=_AAPL,
                timestamp=_T0,
                quantity=Decimal("10"),
                price=Decimal("1000"),
                fees=Decimal("0"),
                fill_type="market",
            )
        )
        engine = _live_engine(broker, _TrailStrategy({_AAPL: None}), state_manager=state)
        _replay_wal_into_engine(engine, state)
        engine.set_historical_bars({_AAPL: {"1h": [_bar(_AAPL, 0, 1000.0)]}})
        # Start with POSSIBLE_SPLIT blocking protective exits before Bar 1 arrives
        engine.record_account_comparison_sample(
            InstrumentAccountState(
                instrument_id=_AAPL,
                record_quantity=Decimal("10"),
                account_quantity=Decimal("100"),
                free_quantity=Decimal("100"),
                order_step=Decimal("1"),
                is_contract=False,
                is_equity=True,
            ),
            now=_T0 + timedelta(minutes=30),
            force_confirm=True,
        )
        before_cmp = engine.account_comparison(_AAPL)
        assert (
            before_cmp is not None and before_cmp.status is AccountComparisonStatus.POSSIBLE_SPLIT
        )

        # Bar 1 confirms 10:1 split, clears POSSIBLE_SPLIT -> MATCHED, persists WAL, and fires stop
        engine.process_bar(_bar(_AAPL, 1, 90.0, high_low=(95.0, 85.0)))

        after_cmp = engine.account_comparison(_AAPL)
        assert after_cmp is not None and after_cmp.status is AccountComparisonStatus.MATCHED
        assert broker.placed == [(_AAPL, "sell", Decimal("100"))]
        assert engine._tracker.get_position_quantity(_AAPL) == Decimal("0")

        # WAL replay of Trade(10) -> WalSplitEvent(10) -> Trade(-100) ends cleanly flat
        events = state.recover_wal_events()
        assert [type(e) for e in events] == [Trade, WalSplitEvent, Trade]
        assert isinstance(events[1], WalSplitEvent) and events[1].ratio == Decimal("10")
        book = Portfolio(timestamp=_T0, cash=Decimal("100000"))
        for event in events:
            if isinstance(event, Trade):
                book = apply_trade_pure(book, event, event.timestamp)
            else:
                book = apply_split_pure(book, event.instrument_id, event.ratio)
        assert book.positions == {}


def test_confirm_no_send_adapter_excluded_from_live_equity_resync_without_fail_closed_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "staging")
    no_send = ConfirmNoSendAdapter(spec=ROBINHOOD_CONFIRM_SPEC, account_id="RH-CONFIRM-1")
    engine, live_adapter = _real_adapter_engine(no_send, _TrailStrategy({_AAPL: None}))
    gate_adapter = ConfirmGateAdapter(
        inner=live_adapter,
        port=cast(EngineProposalPort, object()),
        user_id="owner-1",
        engine_id="eng-confirm-1",
        clock=lambda: _T0,
    )

    assert is_live_equity_adapter(live_adapter) is False
    assert is_live_equity_adapter(gate_adapter) is False

    engine._tracker.seed_position(_AAPL, Decimal("10"), Decimal("100"), Decimal("100"))
    engine.set_historical_bars({_AAPL: {"1h": [_bar(_AAPL, 0, 100.0)]}})

    with caplog.at_level(logging.WARNING):
        assert read_broker_positions_for(live_adapter) is None
        assert read_broker_positions_for(gate_adapter) is None
        # >25% move without explicit split must not call get_positions or latch basis mismatch
        engine.process_bar(_bar(_AAPL, 1, 60.0, high_low=(62.0, 58.0)))
        # Explicit split bar adjusts locally without calling get_positions
        split_bar = Bar(
            instrument_id=_AAPL,
            timestamp=_T0 + timedelta(hours=2),
            frequency=Frequency.H_1,
            open=30.0,
            high=31.0,
            low=29.0,
            close=30.0,
            volume=1_000_000.0,
            trade_count=100,
            vwap=30.0,
            is_sealed=True,
            split_factor=2.0,
        )
        engine.process_bar(split_bar)

    assert engine.is_instrument_basis_mismatched(_AAPL) is False
    assert engine.portfolio.positions[_AAPL].quantity == Decimal("20")
    assert not any("fail_closed" in r.getMessage() for r in caplog.records)
    assert not any("NotImplementedError" in str(getattr(r, "error", "")) for r in caplog.records)


@pytest.mark.parametrize(
    ("qty", "trail_distance", "arm_distance"),
    [
        (Decimal("100"), Decimal("-1"), Decimal("-1")),
        (Decimal("-100"), Decimal("-1"), Decimal("-1")),
        (Decimal("100"), Decimal("-1"), Decimal("4")),
    ],
    ids=["long-both-neg", "short-both-neg", "long-trail-neg"],
)
def test_recompute_protective_exit_hard_stop_only_negative_sentinels_leave_trail_none(
    qty: Decimal,
    trail_distance: Decimal,
    arm_distance: Decimal,
) -> None:
    pos = Position(
        instrument_id=_AAPL,
        quantity=qty,
        entry_price=Decimal("100"),
        current_price=Decimal("105"),
        unrealized_pnl=qty * Decimal("5"),
        realized_pnl=Decimal("0"),
    )
    params = ProtectiveExitParams(
        instrument_id=_AAPL,
        trail_distance=trail_distance,
        arm_distance=arm_distance,
        hard_stop_distance=Decimal("10"),
        min_hold_bars=1,
        min_hold_seconds=0,
    )
    state = recompute_protective_exit_from_fresh_data(
        _AAPL,
        pos,
        [_bar(_AAPL, 1, 105.0, high_low=(108.0, 99.0))],
        params,
        ProtectiveExitRecomputeContext(
            entry_timestamp=_T0,
            now=_T0 + timedelta(hours=2),
        ),
    )
    assert state.trail_stop is None
    assert state.trail_armed is False
    assert state.trail_active is False
    assert state.params is params
    assert state.params.hard_stop_distance == Decimal("10")


def test_recompute_protective_exit_positive_trail_negative_arm_matches_tighten_and_active() -> None:
    pos = Position(
        instrument_id=_AAPL,
        quantity=Decimal("100"),
        entry_price=Decimal("100"),
        current_price=Decimal("105"),
        unrealized_pnl=Decimal("500"),
        realized_pnl=Decimal("0"),
    )
    params = ProtectiveExitParams(
        instrument_id=_AAPL,
        trail_distance=Decimal("5"),
        arm_distance=Decimal("-1"),
        hard_stop_distance=Decimal("10"),
        min_hold_bars=1,
        min_hold_seconds=0,
    )
    state = recompute_protective_exit_from_fresh_data(
        _AAPL,
        pos,
        [_bar(_AAPL, 1, 105.0, high_low=(108.0, 99.0))],
        params,
        ProtectiveExitRecomputeContext(
            entry_timestamp=_T0,
            now=_T0 + timedelta(hours=2),
        ),
    )
    assert state.trail_stop == Decimal("103")
    assert state.trail_armed is False
    assert state.trail_active is False


def test_manual_buy_during_basis_mismatch_pause_never_hallucinates_split_or_liquidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "staging")
    broker = _FakeEquityBroker(initial={_AAPL: (Decimal("10"), Decimal("100"), Decimal("100"))})
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        state.save_trade(
            Trade(
                trade_id="open-manual-pause",
                instrument_id=_AAPL,
                timestamp=_T0,
                quantity=Decimal("10"),
                price=Decimal("100"),
                fees=Decimal("0"),
                fill_type="market",
            )
        )
        engine = _live_engine(broker, _TrailStrategy({_AAPL: None}), state_manager=state)
        _replay_wal_into_engine(engine, state)
        engine.set_historical_bars({_AAPL: {"1h": [_bar(_AAPL, 0, 100.0)]}})
        engine.recompute_live_equity_protective_exit(_AAPL, now=_T0 + timedelta(hours=1))

        # Bar 1: >25% move pauses instrument on basis mismatch
        engine.process_bar(_bar(_AAPL, 1, 60.0, high_low=(62.0, 58.0)))
        assert engine.is_instrument_basis_mismatched(_AAPL) is True

        # Owner manually buys 5 shares at $60 -> 15 @ $86.67, mark $60
        broker.holdings[_AAPL] = (Decimal("15"), Decimal("86.67"), Decimal("60"))
        engine.process_bar(_bar(_AAPL, 2, 60.0, high_low=(61.0, 50.0)))

        # Must NOT hallucinate a 1.5x split, rescale bars, write WAL split, or liquidate manual qty
        assert engine.portfolio.positions[_AAPL].quantity == Decimal("10")
        assert engine.portfolio.positions[_AAPL].entry_price == Decimal("100")
        assert engine._historical_bars[_AAPL]["1h"][0].close == pytest.approx(100.0)
        assert [type(e) for e in state.recover_wal_events()] == [Trade]
        cmp = engine.account_comparison(_AAPL)
        assert cmp is not None and cmp.status is AccountComparisonStatus.POSSIBLE_SPLIT
        assert broker.placed == []


@pytest.mark.parametrize(
    ("old_qty", "old_entry", "broker_qty", "broker_entry"),
    [
        (Decimal("100"), Decimal("100"), Decimal("101"), Decimal("100")),
        (Decimal("100"), Decimal("100"), Decimal("99"), Decimal("100")),
        (Decimal("200"), Decimal("100"), Decimal("202"), Decimal("100")),
        (Decimal("-100"), Decimal("100"), Decimal("-99"), Decimal("100")),
        (Decimal("100"), Decimal("100"), Decimal("200"), Decimal("50.50")),
        (Decimal("10"), Decimal("100"), Decimal("15"), Decimal("67.00")),
        (Decimal("1"), Decimal("100"), Decimal("2"), Decimal("50.50")),
    ],
    ids=[
        "buy-1-of-100",
        "sell-1-of-100",
        "buy-2-of-200",
        "short-cover-1-of-100",
        "crash-to-1-buy-100",
        "crash-to-1-buy-5",
        "crash-to-1-buy-1",
    ],
)
def test_confirm_equity_split_ratio_rejects_all_manual_trade_spoof_pocs(
    old_qty: Decimal,
    old_entry: Decimal,
    broker_qty: Decimal,
    broker_entry: Decimal,
) -> None:
    assert is_notional_preserving_split(old_qty, old_entry, broker_qty, broker_entry) is False
    assert (
        confirm_equity_split_ratio(EquitySplitQuote(old_qty, old_entry, broker_qty, broker_entry))
        is None
    )
    assert (
        confirm_equity_split_ratio(
            EquitySplitQuote(old_qty, old_entry, broker_qty, broker_entry, Decimal("1"))
        )
        is None
    )
    # Also verify a penny-crash manual buy at $0.05 (0.05% error) is rejected when mark is provided
    assert (
        confirm_equity_split_ratio(
            EquitySplitQuote(
                Decimal("100"),
                Decimal("100"),
                Decimal("200"),
                Decimal("50.025"),
                Decimal("0.05"),
            )
        )
        is None
    )


def test_robinhood_reconcile_at_startup_guards_nan_and_inf_prices_without_raising(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _RobinhoodSplitServer(
        account_id="RH-NAN-1",
        symbol="AAPL",
        qty=Decimal("100"),
        avg_cost=Decimal("100"),
        current_price=Decimal("100"),
    )
    rh = _robinhood_adapter(monkeypatch, server)
    bad_portfolio = PortfolioData(
        account=BrokerAccount(
            account_id="RH-NAN-1",
            account_name="Main",
            brokerage_name="Robinhood",
            account_type="individual",
        ),
        balance=AccountBalance(
            total_value=Decimal("100000"),
            cash=Decimal("90000"),
            buying_power=Decimal("90000"),
        ),
        holdings=[
            Holding(
                symbol="AAPL",
                name="Apple",
                quantity=Decimal("100"),
                current_price=Decimal("Infinity"),
                average_cost=Decimal("NaN"),
                market_value=Decimal("0"),
                unrealized_pnl=None,
                unrealized_pnl_pct=None,
                asset_class="stock",
            )
        ],
    )
    monkeypatch.setattr(rh, "_portfolio", lambda: bad_portfolio)
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        state.save_trade(
            Trade(
                trade_id="rh-nan-open",
                instrument_id=_AAPL,
                timestamp=_T0,
                quantity=Decimal("10"),
                price=Decimal("1000"),
                fees=Decimal("0"),
                fill_type="market",
            )
        )
        engine, _ = _real_adapter_engine(rh, _TrailStrategy({_AAPL: None}), state_manager=state)
        _replay_wal_into_engine(engine, state)
        rh.reconcile_at_startup(engine)

        assert engine.portfolio.positions[_AAPL].quantity == Decimal("10")
        cmp = engine.account_comparison(_AAPL)
        assert cmp is not None and cmp.status is AccountComparisonStatus.POSSIBLE_SPLIT
        positions = rh.get_positions()
        assert positions[_AAPL].entry_price is None
        assert positions[_AAPL].mark_price is None


def test_persist_broker_synced_split_atomic_idempotent_replay_exact_and_analyzer_clean(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "staging")
    broker = _FakeEquityBroker()

    # 1. Atomicity: invalid residual price raises BEFORE appending any WalSplitEvent
    atomic_dir = tmp_path / "atomic"
    with StateManager(atomic_dir, min_disk_space_mb=0) as state:
        engine = _live_engine(broker, _TrailStrategy({_AAPL: None}), state_manager=state)
        bad_record = EquitySplitSyncRecord(
            instrument_id=_AAPL,
            ratio=Decimal("0.1"),
            pre_split_quantity=Decimal("15"),
            broker_quantity=Decimal("1"),
            split_entry_price=Decimal("1e200"),
            timestamp=_T0 + timedelta(hours=1),
        )
        with pytest.raises(UnpersistableValueError):
            engine._persist_broker_synced_split(bad_record)
        assert state.recover_wal_events() == []

    # 2. Idempotency + exact entry-price replay parity + TradeAnalyzer exclusion
    idem_dir = tmp_path / "idem"
    with StateManager(idem_dir, min_disk_space_mb=0) as state:
        open_trade = Trade(
            trade_id="open-15",
            instrument_id=_AAPL,
            timestamp=_T0,
            quantity=Decimal("15"),
            price=Decimal("100"),
            fees=Decimal("0"),
            fill_type="market",
        )
        state.save_trade(open_trade)
        engine = _live_engine(broker, _TrailStrategy({_AAPL: None}), state_manager=state)
        _replay_wal_into_engine(engine, state)
        record = EquitySplitSyncRecord(
            instrument_id=_AAPL,
            ratio=Decimal("0.1"),
            pre_split_quantity=Decimal("15"),
            broker_quantity=Decimal("1"),
            split_entry_price=Decimal("1000"),
            timestamp=_T0 + timedelta(hours=1),
        )
        engine._persist_broker_synced_split(record)
        engine._persist_broker_synced_split(record)

        events = state.recover_wal_events()
        assert [type(e) for e in events] == [Trade, WalSplitEvent, Trade]
        assert len(state.get_trade_history()) == 1
        report = TradeAnalyzer().analyze(engine.trades, Decimal("100000"))
        assert report.round_trips == []
        assert "split_cash_in_lieu" not in report.exit_reason_distribution

    # 3. Slight broker entry-price rounding within tolerance leaves zero replay PnL drift
    drift_dir = tmp_path / "drift"
    with StateManager(drift_dir, min_disk_space_mb=0) as state:
        state.save_trade(
            Trade(
                trade_id="open-drift",
                instrument_id=_AAPL,
                timestamp=_T0,
                quantity=Decimal("15"),
                price=Decimal("100"),
                fees=Decimal("0"),
                fill_type="market",
            )
        )
    session = _AlpacaSplitSession(
        account_number="PA-DRIFT-1",
        symbol="AAPL",
        qty=Decimal("1"),
        avg_entry_price=Decimal("1001"),
        current_price=Decimal("1010"),
    )
    alpaca = _alpaca_adapter(session, account_number="PA-DRIFT-1")
    with StateManager(drift_dir, min_disk_space_mb=0) as state:
        engine, _ = _real_adapter_engine(alpaca, _TrailStrategy({_AAPL: None}), state_manager=state)
        _replay_wal_into_engine(engine, state)
        alpaca.reconcile_at_startup(engine)
        live_pos = engine.portfolio.positions[_AAPL]
        live_cash = engine._tracker.cash

    with StateManager(drift_dir, min_disk_space_mb=0) as state:
        engine2, _ = _real_adapter_engine(
            alpaca, _TrailStrategy({_AAPL: None}), state_manager=state
        )
        replayed = _replay_wal_into_engine(engine2, state)
        replayed_pos = replayed.positions[_AAPL]
        assert replayed_pos.quantity == live_pos.quantity == Decimal("1")
        assert replayed_pos.entry_price == live_pos.entry_price == Decimal("1000")
        assert replayed_pos.realized_pnl == Decimal("0")
        assert replayed.cash == live_cash == Decimal("99000")


def test_explicit_split_ratio_since_last_wal_event_skips_already_applied_bar1_split(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "staging")
    broker = _FakeEquityBroker(initial={_AAPL: (Decimal("100"), Decimal("100"), Decimal("102"))})
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        state.save_trade(
            Trade(
                trade_id="open-bar1-ts",
                instrument_id=_AAPL,
                timestamp=_T0,
                quantity=Decimal("10"),
                price=Decimal("1000"),
                fees=Decimal("0"),
                fill_type="market",
            )
        )
        engine = _live_engine(broker, _TrailStrategy({_AAPL: None}), state_manager=state)
        _replay_wal_into_engine(engine, state)
        engine.set_historical_bars({_AAPL: {"1h": [_bar(_AAPL, 0, 1000.0)]}})

        bar1 = Bar(
            instrument_id=_AAPL,
            timestamp=_T0 + timedelta(hours=1),
            frequency=Frequency.H_1,
            open=100.0,
            high=103.0,
            low=99.0,
            close=102.0,
            volume=1_000_000.0,
            trade_count=100,
            vwap=101.0,
            is_sealed=True,
            split_factor=10.0,
        )
        engine.process_bar(bar1)
        assert engine.explicit_split_ratio_since_last_wal_event(_AAPL) is None


def test_confirm_equity_split_ratio_handles_extreme_decimal_exponents_without_crashing() -> None:
    huge = Decimal("1e99999999")
    neg_huge = Decimal("-1e99999999")
    tiny = Decimal("1e-99999999")
    assert is_notional_preserving_split(huge, Decimal("100"), Decimal("100"), tiny) is False
    assert is_notional_preserving_split(neg_huge, Decimal("100"), -Decimal("100"), tiny) is False
    assert (
        confirm_equity_split_ratio(
            EquitySplitQuote(Decimal("10"), huge, Decimal("100"), Decimal("10")),
            explicit_split_ratio=tiny,
        )
        is None
    )
    assert (
        confirm_equity_split_ratio(
            EquitySplitQuote(huge, Decimal("100"), Decimal("100"), tiny),
        )
        is None
    )
    assert confirm_equity_split_ratio(
        EquitySplitQuote(Decimal("10"), Decimal("100"), Decimal("20"), Decimal("50"), huge),
    ) == Decimal("2")


def test_is_split_cash_in_lieu_line_requires_synthetic_trade_id_prefix() -> None:
    spoofed = Trade(
        trade_id="user-fill-1",
        instrument_id=_AAPL,
        timestamp=_T0,
        quantity=Decimal("-5"),
        price=Decimal("100"),
        fees=Decimal("0"),
        reason=SPLIT_CASH_IN_LIEU_REASON,
        fill_type="market",
    )
    synthetic = Trade(
        trade_id=f"split-cash-in-lieu:{_AAPL}:{_T0.isoformat()}",
        instrument_id=_AAPL,
        timestamp=_T0,
        quantity=Decimal("-0.5"),
        price=Decimal("1000"),
        fees=Decimal("0"),
        reason=SPLIT_CASH_IN_LIEU_REASON,
        fill_type="market",
    )
    assert is_split_cash_in_lieu_line(spoofed) is False
    assert is_split_cash_in_lieu_line(synthetic) is True
    open_fill = Trade(
        trade_id="user-open-1",
        instrument_id=_AAPL,
        timestamp=_T0 - timedelta(hours=1),
        quantity=Decimal("5"),
        price=Decimal("90"),
        fees=Decimal("0"),
        fill_type="market",
    )
    report = TradeAnalyzer().analyze([open_fill, spoofed], Decimal("100000"))
    assert len(report.round_trips) == 1


def test_bar1_resync_persists_pending_orders_after_scaling_split(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "staging")
    broker = _FakeEquityBroker(initial={_AAPL: (Decimal("100"), Decimal("100"), Decimal("102"))})
    with StateManager(tmp_path, min_disk_space_mb=0) as state:
        state.save_trade(
            Trade(
                trade_id="open-pending",
                instrument_id=_AAPL,
                timestamp=_T0,
                quantity=Decimal("10"),
                price=Decimal("1000"),
                fees=Decimal("0"),
                fill_type="market",
            )
        )
        engine = _live_engine(broker, _TrailStrategy({_AAPL: None}), state_manager=state)
        _replay_wal_into_engine(engine, state)
        engine.set_historical_bars({_AAPL: {"1h": [_bar(_AAPL, 0, 1000.0)]}})
        pending_sig = Signal(
            signal_id="pending-mkt-1",
            strategy_id="trail-test",
            instrument_id=_AAPL,
            timestamp=_T0 + timedelta(minutes=10),
            signal_type=SignalType.TARGET_QUANTITY,
            value=Decimal("15"),
            confidence=0.9,
            order_type=SignalOrderType.MARKET,
        )
        engine._queue_market_order(pending_sig, Decimal("5"), _T0 + timedelta(minutes=10))
        engine._persist_pending_orders()
        bar1 = _bar(_AAPL, 1, 102.0, high_low=(104.0, 101.0))
        broker_pos = broker.get_positions()[_AAPL]
        assert (
            engine._apply_live_equity_bar_resync(
                bar1,
                broker_pos,
                step_timestamp=bar1.end_ts,
                was_paused=False,
                confirmed_split_ratio=Decimal("10"),
            )
            is True
        )

        saved = state.recover_pending_orders()
        assert saved is not None
        orders_text = json.dumps(saved)
        assert '"50"' in orders_text
