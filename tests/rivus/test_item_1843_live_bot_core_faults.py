"""Regression tests for core live-bot faults."""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from rivus.adapters.local.state_manager import StateManager
from rivus.adapters.polymarket.trading.exchange_adapter import (
    PolymarketExchangeAdapter,
    VenueHolding,
)
from rivus.adapters.polymarket.trading.positions import _parse_page
from rivus.adapters.polymarket.trading.read_view import _holding
from rivus.adapters.robinhood.descriptor import ROBINHOOD_LIMIT_TIME_IN_FORCE
from rivus.adapters.robinhood.market_data_exchange import RobinhoodExchangeAdapter
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.confirmations.trade_proposal import TradeProposal
from rivus.core.trading.confirmations.transition_outcome import TransitionOutcome
from rivus.core.trading.confirmations.types import ProposalSide
from rivus.core.trading.engine.attachments import EngineAttachments
from rivus.core.trading.engine.confirm.gate_adapter import ConfirmGateAdapter
from rivus.core.trading.engine.constant import TOO_SMALL_FOR_ONE_SHARE_REASON
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter
from rivus.core.trading.engine.orders.errors import OrderCancelHeldError
from rivus.core.trading.engine.orders.limit_request import LimitFillRequest
from rivus.core.trading.engine.orders.types import SubmitOrder
from rivus.core.trading.engine.proposal_port import EngineProposalPort
from rivus.core.trading.engine.risk.protective_exit import EntryBar
from rivus.core.trading.engine.trading_engine import EngineConfig, TradingEngine
from rivus.core.trading.engine.venue.constraints_source import WholeShareEquityConstraints
from rivus.core.trading.engine.venue.order_rules import (
    SubMinimumExitDisposition,
    VenueOrderRules,
)
from rivus.core.trading.exchange import Order


def _bar(
    instrument_id: str,
    ts: datetime,
    price: float,
    *,
    high: float | None = None,
    low: float | None = None,
) -> Bar:
    return Bar(
        instrument_id=instrument_id,
        frequency=Frequency("1m"),
        timestamp=ts,
        open=price,
        high=price if high is None else high,
        low=price if low is None else low,
        close=price,
        volume=1000.0,
    )


class _SilentStrategy(StrategyBase):
    @classmethod
    def required_warmup_bars(cls) -> dict[str, int]:
        return {"1m": 0}

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        return []


# ---------------------------------------------------------------------------
# Row 8: Polymarket reconcile rollback on partial failure + entry-only drops
# ---------------------------------------------------------------------------


def test_polymarket_reconcile_rolls_back_holdings_on_halfway_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = object.__new__(PolymarketExchangeAdapter)
    adapter._holdings = {}
    adapter._reconcile_retries = {}
    adapter._fill_state_lock = threading.RLock()
    adapter._manual_holdings_excluded = set()
    monkeypatch.setattr(
        adapter, "_contract_specs", lambda: {"polymarket:cond-1": object()}, raising=False
    )

    def _halfway_fail(_engine: object, inst: str, _spec: object) -> None:
        adapter._holdings[inst] = cast(
            VenueHolding, SimpleNamespace()
        )  # simulates reconcile_holdings succeeding before reconcile_perp_positions raises
        raise RuntimeError("state_manager_boom")

    monkeypatch.setattr(adapter, "reconcile_instrument", _halfway_fail)
    with pytest.raises(RuntimeError, match="state_manager_boom"):
        adapter._reconcile_registered_instrument_exclusive(
            cast(TradingEngine, SimpleNamespace()), "polymarket:cond-1"
        )
    assert "polymarket:cond-1" not in adapter._holdings


def test_drop_pending_entries_preserves_reduce_only_exits_and_propagates_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ts = datetime(2026, 6, 1, 15, 0, tzinfo=timezone.utc)
    engine = TradingEngine(
        strategy=_SilentStrategy(),
        execution_adapter=SimulatedAdapter(),
        config=EngineConfig(initial_capital=Decimal("1000"), primary_frequency="1m"),
    )
    engine._tracker.seed_position(
        instrument_id="polymarket:cond-1",
        quantity=Decimal("10"),
        entry_price=Decimal("0.50"),
        current_price=Decimal("0.50"),
    )
    entry_sig = Signal(
        signal_id="s-entry",
        strategy_id="t",
        instrument_id="polymarket:cond-1",
        timestamp=ts,
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("15"),
        confidence=1.0,
        order_type=SignalOrderType.LIMIT,
        limit_price=Decimal("0.50"),
    )
    exit_sig = Signal(
        signal_id="s-exit",
        strategy_id="t",
        instrument_id="polymarket:cond-1",
        timestamp=ts,
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("0"),
        confidence=1.0,
        order_type=SignalOrderType.LIMIT,
        limit_price=Decimal("0.60"),
    )
    engine._submit_order(
        SubmitOrder(
            order_id="ord-entry",
            instrument_id="polymarket:cond-1",
            order_type=SignalOrderType.LIMIT,
            quantity=Decimal("5"),
            signal=entry_sig,
            stop_price=None,
            created_bar_end=ts,
            ttl_bars=5,
            limit_price=Decimal("0.50"),
            reduce_only=False,
        )
    )
    engine._submit_order(
        SubmitOrder(
            order_id="ord-exit",
            instrument_id="polymarket:cond-1",
            order_type=SignalOrderType.LIMIT,
            quantity=Decimal("-10"),
            signal=exit_sig,
            stop_price=None,
            created_bar_end=ts,
            ttl_bars=5,
            limit_price=Decimal("0.60"),
            reduce_only=True,
        )
    )

    dropped = engine.drop_pending_entries_for_instrument("polymarket:cond-1")
    assert dropped == 1
    remaining_ids = [o.order_id for o in engine._exchange.open_orders()]
    assert remaining_ids == ["ord-exit"]

    # Held cancels must propagate rather than being silently swallowed.
    engine._submit_order(
        SubmitOrder(
            order_id="ord-held",
            instrument_id="polymarket:cond-1",
            order_type=SignalOrderType.LIMIT,
            quantity=Decimal("5"),
            signal=entry_sig,
            stop_price=None,
            created_bar_end=ts,
            ttl_bars=5,
            limit_price=Decimal("0.50"),
            reduce_only=False,
        )
    )

    def _raise_held(_order_id: str) -> bool:
        raise OrderCancelHeldError("ord-held", "polymarket:cond-1", Decimal("5"))

    monkeypatch.setattr(engine._adapter, "cancel_order", _raise_held)
    with pytest.raises(OrderCancelHeldError):
        engine.drop_pending_entries_for_instrument("polymarket:cond-1")


# ---------------------------------------------------------------------------
# Row 9: Whole-share rounding on Robinhood, Confirm gate, and equity sizing
# ---------------------------------------------------------------------------


def test_robinhood_whole_shares_floors_above_one_and_declines_below_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert RobinhoodExchangeAdapter._whole_shares("us_equity:AAPL", "o-1", Decimal("2.75")) == 2
    assert RobinhoodExchangeAdapter._whole_shares("us_equity:AAPL", "o-2", Decimal("-3.9")) == 3
    assert RobinhoodExchangeAdapter._whole_shares("us_equity:AAPL", "o-3", Decimal("0.4")) == 0

    exchange = object.__new__(RobinhoodExchangeAdapter)
    monkeypatch.setattr(exchange, "_broker_position", lambda _sym: Decimal("0"))
    order = Order(
        order_id="o-tiny",
        instrument_id="us_equity:AAPL",
        order_type=SignalOrderType.LIMIT,
        side="buy",
        quantity=Decimal("0.4"),
        limit_price=Decimal("200"),
    )
    submission = exchange.submit_order(order)
    assert submission.success is False
    assert submission.decline_reason is OrderDeclineReason.QUANTITY_ROUNDS_TO_ZERO


def test_confirm_gate_floors_equity_declines_below_one_and_rejects_crypto_as_non_equity() -> None:
    created: list[tuple[ProposalSide, Decimal, Decimal]] = []

    class _FakePort:
        def get_by_engine_order(
            self, _user_id: str, _engine_id: str, _engine_order_id: str
        ) -> TradeProposal | None:
            return None

        def create(self, proposal: TradeProposal) -> TransitionOutcome:
            created.append((proposal.side, proposal.quantity, proposal.limit_price))
            return TransitionOutcome(proposal=proposal, moved=True)

    ts = datetime(2026, 6, 1, 15, 0, tzinfo=timezone.utc)
    whole_share_venue = next(iter(require_venue_descriptors().confirm_whole_share_venues()))
    fake_inner = SimpleNamespace(
        execution_venue=whole_share_venue,
        account_id="acct-1",
        limit_time_in_force=lambda _inst: ROBINHOOD_LIMIT_TIME_IN_FORCE,
    )
    gate = ConfirmGateAdapter(
        inner=cast(LiveAdapter, fake_inner),
        port=cast(EngineProposalPort, _FakePort()),
        user_id="u-alice",
        engine_id="eng-confirm-1",
        clock=lambda: ts,
    )
    bar = _bar("us_equity:AAPL", ts, 200.0)

    # Crypto on a whole-share confirm venue is still declined as non-equity, NOT rounds-to-zero.
    crypto_res = gate.try_fill_limit_order(
        LimitFillRequest(
            instrument_id="crypto:BTC-USD",
            order_id="ord-crypto",
            quantity=Decimal("0.05"),
            limit_price=Decimal("60000"),
            reduce_only=False,
        ),
        _bar("crypto:BTC-USD", ts, 60000.0),
        ts,
    )
    assert crypto_res.filled is False
    assert crypto_res.declined is OrderDeclineReason.ORDER_KIND_UNSUPPORTED

    # Equity below 1 share -> cleanly declined with QUANTITY_ROUNDS_TO_ZERO.
    tiny = gate.try_fill_limit_order(
        LimitFillRequest(
            instrument_id="us_equity:AAPL",
            order_id="ord-tiny",
            quantity=Decimal("0.49"),
            limit_price=Decimal("200"),
            reduce_only=False,
        ),
        bar,
        ts,
    )
    assert tiny.filled is False
    assert tiny.declined is OrderDeclineReason.QUANTITY_ROUNDS_TO_ZERO
    assert created == []

    # Equity fractional >= 1 -> floored to whole shares and proposed cleanly.
    whole = gate.try_fill_limit_order(
        LimitFillRequest(
            instrument_id="us_equity:AAPL",
            order_id="ord-whole",
            quantity=Decimal("2.85"),
            limit_price=Decimal("200"),
            reduce_only=False,
        ),
        bar,
        ts,
    )
    assert whole.declined is None
    assert created == [(ProposalSide.BUY, Decimal("2"), Decimal("200"))]


def test_whole_share_equity_constraints_exempts_crypto_and_handles_fractional_exits() -> None:
    constraints = WholeShareEquityConstraints()
    assert constraints.constraints_for("us_equity:AAPL") is not None
    assert constraints.constraints_for("crypto:BTC-USD") is None

    ts = datetime(2026, 6, 1, 15, 0, tzinfo=timezone.utc)
    bar = _bar("us_equity:AAPL", ts, 200.0)

    # Under TOP_UP_AND_SELL, a held 0.5-share fractional residual NEVER queues a +1 top-up buy loop.
    dust_engine = TradingEngine(
        strategy=_SilentStrategy(),
        execution_adapter=SimulatedAdapter(),
        config=EngineConfig(
            initial_capital=Decimal("1000"),
            primary_frequency="1m",
            venue_order_rules=VenueOrderRules(
                sub_minimum_exit=SubMinimumExitDisposition.TOP_UP_AND_SELL,
                max_topup_cost_usd=Decimal("500"),
            ),
        ),
        attachments=EngineAttachments(venue_constraints=WholeShareEquityConstraints()),
    )
    dust_engine._tracker.seed_position(
        instrument_id="us_equity:AAPL",
        quantity=Decimal("0.5"),
        entry_price=Decimal("200"),
        current_price=Decimal("200"),
    )
    dust_engine.process_bar(bar)
    reason = dust_engine._process_signal_with_reason(
        Signal(
            signal_id="sig-dust-exit",
            strategy_id="t",
            instrument_id="us_equity:AAPL",
            timestamp=ts,
            signal_type=SignalType.TARGET_QUANTITY,
            value=Decimal("0"),
            confidence=1.0,
            order_type=SignalOrderType.MARKET,
        ),
        bar,
    )
    assert reason == TOO_SMALL_FOR_ONE_SHARE_REASON
    assert dust_engine._exchange.open_orders() == ()

    # Held 2.5 shares exiting to 0 sells the 2 whole shares cleanly instead of queuing -2.5.
    frac_engine = TradingEngine(
        strategy=_SilentStrategy(),
        execution_adapter=SimulatedAdapter(),
        config=EngineConfig(initial_capital=Decimal("1000"), primary_frequency="1m"),
        attachments=EngineAttachments(venue_constraints=WholeShareEquityConstraints()),
    )
    frac_engine._tracker.seed_position(
        instrument_id="us_equity:AAPL",
        quantity=Decimal("2.5"),
        entry_price=Decimal("200"),
        current_price=Decimal("200"),
    )
    frac_engine.process_bar(bar)
    frac_reason = frac_engine._process_signal_with_reason(
        Signal(
            signal_id="sig-frac-exit",
            strategy_id="t",
            instrument_id="us_equity:AAPL",
            timestamp=ts,
            signal_type=SignalType.TARGET_QUANTITY,
            value=Decimal("0"),
            confidence=1.0,
            order_type=SignalOrderType.MARKET,
        ),
        bar,
    )
    assert frac_reason is None
    pending = frac_engine._exchange.open_orders()
    assert len(pending) == 1
    assert pending[0].quantity == Decimal("-2")


# ---------------------------------------------------------------------------
# Row 13: Polymarket positions display market name & side instead of raw token id
# ---------------------------------------------------------------------------


def test_polymarket_positions_parse_and_display_market_title_and_outcome() -> None:
    token_id = "123456789012345678901234567890"
    payload = {
        "data": [
            {
                "token_id": token_id,
                "current_size": "10",
                "avg_price": "0.40",
                "current_value": "5.50",
                "title": "Will BTC hit $100k in June?",
                "outcome": "Yes",
            }
        ],
        "pagination": {"has_more": False, "next_cursor": None},
    }
    records, next_cursor = _parse_page(payload)
    assert next_cursor is None
    assert len(records) == 1

    holding = _holding(records[0])
    assert holding.symbol == token_id
    assert holding.name == "Will BTC hit $100k in June? (Yes)"

    bare = _holding({"asset": token_id, "size": "10", "avgPrice": "0.40", "currentValue": "5.50"})
    assert bare.name == token_id


# ---------------------------------------------------------------------------
# Row 15: Trailing / hard stop state persists across restart & startup deltas
# ---------------------------------------------------------------------------


class _EntryThenSilentTrailStrategy(StrategyBase):
    """Enters on bar 0, emits TRAIL params on bar >= 1, then stays quiet across restart."""

    def __init__(self, *, emit_entry_and_trail: bool) -> None:
        self._emit = emit_entry_and_trail
        self._bar_count = 0

    @classmethod
    def required_warmup_bars(cls) -> dict[str, int]:
        return {"1m": 0}

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        if not self._emit:
            return []
        idx = self._bar_count
        self._bar_count += 1
        if idx == 0:
            return [
                Signal(
                    signal_id="entry-1",
                    strategy_id="trail_restart_test",
                    instrument_id="crypto:BTC-USD",
                    timestamp=context.timestamp,
                    signal_type=SignalType.TARGET_WEIGHT,
                    value=Decimal("0.5"),
                    confidence=1.0,
                    order_type=SignalOrderType.MARKET,
                )
            ]
        if idx >= 1:
            return [
                Signal(
                    signal_id=f"trail-{idx}",
                    strategy_id="trail_restart_test",
                    instrument_id="crypto:BTC-USD",
                    timestamp=context.timestamp,
                    signal_type=SignalType.TARGET_WEIGHT,
                    value=Decimal("0"),
                    confidence=1.0,
                    order_type=SignalOrderType.TRAIL,
                    hard_stop_distance=Decimal("5"),
                    arm_distance=Decimal("10"),
                    trail_distance=Decimal("3"),
                    min_hold_bars=2,
                    min_hold_seconds=0,
                )
            ]
        return []


def test_protective_exit_params_and_bars_since_entry_survive_restart_and_startup_delta(
    tmp_path: Path,
) -> None:
    t0 = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    state_dir = tmp_path / "engine-state"

    with StateManager(state_dir) as sm1:
        eng1 = TradingEngine(
            strategy=_EntryThenSilentTrailStrategy(emit_entry_and_trail=True),
            execution_adapter=SimulatedAdapter(),
            config=EngineConfig(initial_capital=Decimal("1000"), primary_frequency="1m"),
            attachments=EngineAttachments(state_persistence=sm1),
        )
        eng1.process_bar(_bar("crypto:BTC-USD", t0, 100.0))
        eng1.process_bar(_bar("crypto:BTC-USD", t0 + timedelta(minutes=1), 100.0))
        eng1.process_bar(_bar("crypto:BTC-USD", t0 + timedelta(minutes=2), 112.0))
        eng1.process_bar(_bar("crypto:BTC-USD", t0 + timedelta(minutes=3), 112.0))
        saved_state = eng1._protective_exit.get_state("crypto:BTC-USD")
        assert saved_state is not None
        assert saved_state.params is not None
        assert saved_state.bars_since_entry == 2
        assert saved_state.highest_since_entry == Decimal("112.0")
        sm1.save_portfolio_snapshot(eng1._tracker.portfolio)

    # Simulate restart where a startup delta trade hits on_entry(armed_at_recovery=False)
    # BEFORE _arm_protective_exit_for_recovered_positions runs.
    with StateManager(state_dir) as sm2:
        eng2 = TradingEngine(
            strategy=_EntryThenSilentTrailStrategy(emit_entry_and_trail=False),
            execution_adapter=SimulatedAdapter(),
            config=EngineConfig(initial_capital=Decimal("1000"), primary_frequency="1m"),
            attachments=EngineAttachments(state_persistence=sm2),
        )
        _, trades = sm2.recover()
        assert trades
        for trade in trades:
            eng2._tracker.apply_trade(trade)
        eng2._trades.extend(trades)
        pos = eng2._tracker.portfolio.positions["crypto:BTC-USD"]

        # Startup delta calls on_entry(armed_at_recovery=False) -> must NOT wipe recovered params!
        eng2._protective_exit.on_entry(
            instrument_id="crypto:BTC-USD",
            entry_price=pos.entry_price,
            side=1,
            entry_bar=EntryBar(bar_index=0, timestamp=t0 + timedelta(minutes=4)),
            armed_at_recovery=False,
        )
        assert eng2._protective_exit.has_recovered_state("crypto:BTC-USD") is True

        # Recovery arming restores the persisted params and bars_since_entry intact.
        eng2._protective_exit.on_entry(
            instrument_id="crypto:BTC-USD",
            entry_price=pos.entry_price,
            side=1,
            entry_bar=EntryBar(bar_index=0, timestamp=t0 + timedelta(minutes=4)),
            armed_at_recovery=True,
        )
        restored = eng2._protective_exit.get_state("crypto:BTC-USD")
        assert restored is not None
        assert restored.params is not None
        assert restored.params.hard_stop_distance == Decimal("5")
        assert restored.bars_since_entry == 2
        assert restored.highest_since_entry == Decimal("112.0")
        assert restored.armed_at_recovery is False

        # First bar after restart crosses below trail stop (112 - 3 = 109) -> exits immediately!
        eng2.process_bar(
            _bar("crypto:BTC-USD", t0 + timedelta(minutes=5), 108.0, high=110.0, low=107.0)
        )
        post = eng2._tracker.portfolio.get_position("crypto:BTC-USD")
        assert post is None or post.is_flat
