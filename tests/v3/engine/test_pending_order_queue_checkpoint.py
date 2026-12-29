"""Rollback-safe checkpoint serialization tests for PendingOrderQueue."""

from __future__ import annotations

import json
import logging
from dataclasses import fields
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from rivus.adapters.local.state_manager import StateManager
from rivus.core.backtesting.checkpoint_codec import (
    _FIELDS_ADDED_WITH_DEFAULT,
    decode_checkpoint_value,
    encode_checkpoint_value,
)
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.attachments import EngineAttachments
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.constant import PROTECTIVE_STOP_ORDER_ID_PREFIX
from rivus.core.trading.engine.execution.adapter import (
    FillResult,
    SimulatedAdapter,
    SimulatedFillSettings,
)
from rivus.core.trading.engine.orders.pending_order_queue import PendingOrderQueue, _as_saved
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.orders.types import PartialRemainderPolicy
from rivus.core.trading.engine.simulation_exchange import SimulationExchange
from rivus.core.trading.engine.structured_logger import StructuredEventType, structured_logger
from rivus.core.trading.engine.trading_engine import TradingEngine

_T0 = datetime(2026, 7, 1, 12, 0, 0, tzinfo=timezone.utc)
_T1 = _T0 + timedelta(hours=1)
_T2 = _T1 + timedelta(hours=1)

# Exact PendingOrder field set accepted by an image predating ``signal_bar_price``.
_LEGACY_PRE_SIGNAL_BAR_PRICE_FIELDS = frozenset(
    item.name for item in fields(PendingOrder) if item.name != "signal_bar_price"
)
_LEGACY_DEFAULTS = {
    name: default
    for name, default in _FIELDS_ADDED_WITH_DEFAULT["PendingOrder"].items()
    if name != "signal_bar_price"
}


def _assert_matches_legacy_pending_order_schema(encoded_order: object) -> None:
    """Validate against the pre-``signal_bar_price`` ``PendingOrder`` checkpoint schema."""
    assert isinstance(encoded_order, dict)
    assert encoded_order.get("$type") == "PendingOrder"
    raw_fields = encoded_order.get("fields")
    assert isinstance(raw_fields, dict)
    filled = {
        **{name: val for name, val in _LEGACY_DEFAULTS.items() if name not in raw_fields},
        **raw_fields,
    }
    if set(filled) != _LEGACY_PRE_SIGNAL_BAR_PRICE_FIELDS:
        raise ValueError("checkpoint PendingOrder fields do not match schema")
    assert "signal_bar_price" not in raw_fields


def _signal(
    instrument_id: str,
    *,
    order_type: SignalOrderType = SignalOrderType.MARKET,
    limit_price: Optional[Decimal] = None,
    stop_price: Optional[Decimal] = None,
    reason: Optional[str] = None,
) -> Signal:
    return Signal(
        signal_id=f"sig-{instrument_id}",
        strategy_id="test-strat",
        instrument_id=instrument_id,
        timestamp=_T0,
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("1"),
        confidence=1.0,
        order_type=order_type,
        limit_price=limit_price,
        stop_price=stop_price,
        reason=reason,
    )


def _bar(instrument_id: str, ts: datetime, close: float) -> Bar:
    return Bar(
        instrument_id=instrument_id,
        timestamp=ts,
        frequency=Frequency.H_1,
        open=Decimal(str(close)),
        high=Decimal(str(close + 1.0)),
        low=Decimal(str(close - 1.0)),
        close=Decimal(str(close)),
        volume=Decimal("1000"),
        trade_count=10,
        vwap=Decimal(str(close)),
        is_sealed=True,
    )


class _OneShotCheckpointStrategy(StrategyBase):
    def __init__(self, instrument_id: str) -> None:
        self._instrument_id = instrument_id
        self._sent = False

    def supports_backtest_continuation(self) -> bool:
        return True

    def export_backtest_state(self) -> Dict[str, object]:
        return {"sent": self._sent}

    def restore_backtest_state(self, state: Dict[str, object]) -> None:
        self._sent = bool(state["sent"])

    def generate_signals(self, context: MarketContext) -> List[Signal]:
        if self._sent:
            return []
        self._sent = True
        return [
            Signal(
                signal_id="sig-one-shot",
                strategy_id="one-shot-ckpt",
                instrument_id=self._instrument_id,
                timestamp=context.timestamp,
                signal_type=SignalType.TARGET_WEIGHT,
                value=Decimal("0.2"),
                confidence=1.0,
                order_type=SignalOrderType.MARKET,
            )
        ]


def test_export_checkpoint_omits_signal_bar_price_across_all_branches_and_preserves_in_memory() -> (
    None
):
    """Every ``_as_saved`` branch and ``decided_exits`` omit ``signal_bar_price`` on save while
    leaving live in-memory ``PendingOrder.signal_bar_price`` untouched."""
    queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)

    mkt = PendingOrder(
        order_id="ord-mkt",
        signal=_signal("okx_spot:BTC-USDT", order_type=SignalOrderType.MARKET),
        instrument_id="okx_spot:BTC-USDT",
        quantity=Decimal("1"),
        order_type=SignalOrderType.MARKET,
        trigger_price=None,
        limit_price=None,
        created_bar_timestamp=_T0,
        ttl_bars=1,
        signal_bar_price=Decimal("100.25"),
    )
    lmt_plain = PendingOrder(
        order_id="ord-lmt-plain",
        signal=_signal(
            "okx_spot:ETH-USDT",
            order_type=SignalOrderType.LIMIT,
            limit_price=Decimal("99"),
        ),
        instrument_id="okx_spot:ETH-USDT",
        quantity=Decimal("2"),
        order_type=SignalOrderType.LIMIT,
        trigger_price=None,
        limit_price=Decimal("99"),
        created_bar_timestamp=_T0,
        ttl_bars=4,
        is_marketable=None,
        signal_bar_price=Decimal("101.50"),
    )
    lmt_mkt_target = PendingOrder(
        order_id="ord-lmt-mkt-target",
        signal=_signal(
            "okx_spot:SOL-USDT",
            order_type=SignalOrderType.LIMIT,
            limit_price=Decimal("105"),
        ),
        instrument_id="okx_spot:SOL-USDT",
        quantity=Decimal("3"),
        order_type=SignalOrderType.LIMIT,
        trigger_price=None,
        limit_price=Decimal("105"),
        created_bar_timestamp=_T0,
        ttl_bars=4,
        is_marketable=True,
        target=Decimal("5"),
        signal_bar_price=Decimal("102.75"),
    )
    lmt_passive = PendingOrder(
        order_id="ord-lmt-passive",
        signal=_signal(
            "okx_spot:AVAX-USDT",
            order_type=SignalOrderType.LIMIT,
            limit_price=Decimal("95"),
        ),
        instrument_id="okx_spot:AVAX-USDT",
        quantity=Decimal("4"),
        order_type=SignalOrderType.LIMIT,
        trigger_price=None,
        limit_price=Decimal("95"),
        created_bar_timestamp=_T0,
        ttl_bars=4,
        is_marketable=False,
        signal_bar_price=Decimal("103.00"),
    )
    stop_limit_waiting = PendingOrder(
        order_id="ord-stop-limit-waiting",
        signal=_signal(
            "okx_spot:LINK-USDT",
            order_type=SignalOrderType.STOP,
            stop_price=Decimal("90"),
            limit_price=Decimal("89"),
        ),
        instrument_id="okx_spot:LINK-USDT",
        quantity=Decimal("-1"),
        order_type=SignalOrderType.STOP,
        trigger_price=Decimal("90"),
        limit_price=Decimal("89"),
        created_bar_timestamp=_T0,
        ttl_bars=4,
        triggered_at=None,
        signal_bar_price=Decimal("104.00"),
    )
    stop_limit_triggered = PendingOrder(
        order_id="ord-stop-limit-triggered",
        signal=_signal(
            "okx_spot:ARB-USDT",
            order_type=SignalOrderType.STOP,
            stop_price=Decimal("90"),
            limit_price=Decimal("89"),
        ),
        instrument_id="okx_spot:ARB-USDT",
        quantity=Decimal("-1"),
        order_type=SignalOrderType.STOP,
        trigger_price=Decimal("90"),
        limit_price=Decimal("89"),
        created_bar_timestamp=_T0,
        ttl_bars=4,
        triggered_at=_T1,
        is_marketable=False,
        signal_bar_price=Decimal("105.00"),
    )
    plain_stop_untriggered = PendingOrder(
        order_id="ord-plain-stop-untriggered",
        signal=_signal(
            "okx_spot:OP-USDT",
            order_type=SignalOrderType.STOP,
            stop_price=Decimal("90"),
        ),
        instrument_id="okx_spot:OP-USDT",
        quantity=Decimal("-1"),
        order_type=SignalOrderType.STOP,
        trigger_price=Decimal("90"),
        limit_price=None,
        created_bar_timestamp=_T0,
        ttl_bars=None,
        triggered_at=None,
        signal_bar_price=Decimal("106.00"),
    )
    plain_stop_unanswered = PendingOrder(
        order_id="ord-plain-stop-unanswered",
        signal=_signal(
            "okx_spot:SUI-USDT",
            order_type=SignalOrderType.STOP,
            stop_price=Decimal("90"),
        ),
        instrument_id="okx_spot:SUI-USDT",
        quantity=Decimal("-1"),
        order_type=SignalOrderType.STOP,
        trigger_price=Decimal("90"),
        limit_price=None,
        created_bar_timestamp=_T0,
        ttl_bars=None,
        triggered_at=_T1,
        signal_bar_price=Decimal("107.00"),
    )
    plain_stop_unclear = PendingOrder(
        order_id="ord-plain-stop-unclear",
        signal=_signal(
            "okx_spot:ADA-USDT",
            order_type=SignalOrderType.STOP,
            stop_price=Decimal("90"),
        ),
        instrument_id="okx_spot:ADA-USDT",
        quantity=Decimal("-1"),
        order_type=SignalOrderType.STOP,
        trigger_price=Decimal("90"),
        limit_price=None,
        created_bar_timestamp=_T0,
        ttl_bars=None,
        triggered_at=_T1,
        signal_bar_price=Decimal("108.00"),
    )
    plain_stop_triggered = PendingOrder(
        order_id="ord-plain-stop-triggered",
        signal=_signal(
            "okx_spot:DOT-USDT",
            order_type=SignalOrderType.STOP,
            stop_price=Decimal("90"),
        ),
        instrument_id="okx_spot:DOT-USDT",
        quantity=Decimal("-1"),
        order_type=SignalOrderType.STOP,
        trigger_price=Decimal("90"),
        limit_price=None,
        created_bar_timestamp=_T0,
        ttl_bars=None,
        triggered_at=_T1,
        signal_bar_price=Decimal("109.00"),
    )
    decided_exit = PendingOrder(
        order_id=f"{PROTECTIVE_STOP_ORDER_ID_PREFIX}okx_spot:XRP-USDT",
        signal=_signal(
            "okx_spot:XRP-USDT",
            order_type=SignalOrderType.MARKET,
            reason="hard_stop",
        ),
        instrument_id="okx_spot:XRP-USDT",
        quantity=Decimal("-2"),
        order_type=SignalOrderType.MARKET,
        trigger_price=None,
        limit_price=None,
        created_bar_timestamp=_T1,
        ttl_bars=None,
        signal_bar_price=Decimal("110.00"),
    )

    queued = [
        mkt,
        lmt_plain,
        lmt_mkt_target,
        lmt_passive,
        stop_limit_waiting,
        stop_limit_triggered,
        plain_stop_untriggered,
        plain_stop_unanswered,
        plain_stop_unclear,
        plain_stop_triggered,
    ]
    for order in queued:
        queue.add(order)
    queue._unanswered_stops.add(plain_stop_unanswered.order_id)
    queue.open_exits.note(
        StopFillRequest(
            instrument_id=plain_stop_unclear.instrument_id,
            order_id=plain_stop_unclear.order_id,
            quantity=plain_stop_unclear.quantity,
            stop_price=Decimal("90"),
            limit_price=None,
            triggered_at=_T1,
        ),
        FillResult(filled=False, trade=None, declined=OrderDeclineReason.ORDER_STATE_UNRESOLVED),
        _T1,
    )

    expected_prices = {order.order_id: order.signal_bar_price for order in queued}
    state = queue.export_checkpoint_state(decided_exits=[decided_exit])
    wire = json.dumps(state)
    assert "signal_bar_price" not in wire

    encoded_orders = state["orders"]
    assert isinstance(encoded_orders, list)
    assert len(encoded_orders) == len(queued) + 1
    for entry in encoded_orders:
        _assert_matches_legacy_pending_order_schema(entry)

    # Direct module-level ``_as_saved`` also clears ``signal_bar_price`` without mutating input.
    direct_saved = _as_saved(mkt)
    assert direct_saved.signal_bar_price is None
    assert mkt.signal_bar_price == Decimal("100.25")
    _assert_matches_legacy_pending_order_schema(encode_checkpoint_value(direct_saved))

    # In-memory live orders and passed ``decided_exit`` still retain their ``signal_bar_price``.
    assert {o.order_id: o.signal_bar_price for o in queue.orders} == expected_prices
    assert decided_exit.signal_bar_price == Decimal("110.00")

    # Round-trip decode through JSON into a fresh queue succeeds with ``signal_bar_price is None``.
    restored = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    restored.restore_checkpoint_state(json.loads(wire))
    taken_exits = restored.take_decided_exits()
    assert len(taken_exits) == 1
    assert taken_exits[0].order_id == decided_exit.order_id
    assert taken_exits[0].signal_bar_price is None
    assert {o.order_id for o in restored.orders} == {o.order_id for o in queued}
    assert all(o.signal_bar_price is None for o in restored.orders)


def test_strict_legacy_schema_rejects_raw_signal_bar_price_and_accepts_exported_queue() -> None:
    """Confirm the legacy schema assertion catches a raw ``signal_bar_price`` payload and passes
    on ``PendingOrderQueue.export_checkpoint_state()``."""
    order = PendingOrder(
        order_id="ord-strict",
        signal=_signal("okx_spot:BTC-USDT"),
        instrument_id="okx_spot:BTC-USDT",
        quantity=Decimal("1"),
        order_type=SignalOrderType.MARKET,
        trigger_price=None,
        limit_price=None,
        created_bar_timestamp=_T0,
        ttl_bars=1,
        signal_bar_price=Decimal("50000"),
    )
    raw_encoded = encode_checkpoint_value(order)
    with pytest.raises(ValueError, match="checkpoint PendingOrder fields do not match schema"):
        _assert_matches_legacy_pending_order_schema(raw_encoded)

    queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)
    queue.add(order)
    exported = queue.export_checkpoint_state()
    exported_orders = exported["orders"]
    assert isinstance(exported_orders, list)
    assert len(exported_orders) == 1
    _assert_matches_legacy_pending_order_schema(exported_orders[0])

    decoded = decode_checkpoint_value(exported_orders[0])
    assert isinstance(decoded, PendingOrder)
    assert decoded.signal_bar_price is None


def test_pending_orders_json_omits_signal_bar_price_and_keeps_telemetry(tmp_path: Path) -> None:
    """Persisted ``pending_orders.json`` omits ``signal_bar_price`` while runtime telemetry emits
    it from the intact in-memory ``PendingOrder``."""
    inst = "okx_spot:BTC-USDT"
    captured: List[Dict[str, object]] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(json.loads(record.getMessage()))

    handler = _CaptureHandler(level=logging.INFO)
    previous_level = structured_logger.level
    structured_logger.setLevel(logging.INFO)
    structured_logger.addHandler(handler)
    try:
        state_manager = StateManager(tmp_path)
        config = EngineConfig(
            initial_capital=Decimal("10000"),
            primary_frequency="1h",
            frequencies=["1h"],
            slippage_bps=0.0,
        )
        engine = TradingEngine(
            _OneShotCheckpointStrategy(inst),
            SimulatedAdapter(
                SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
            ),
            config,
            exchange=SimulationExchange.for_config(config, placement_clock=lambda: _T0),
            attachments=EngineAttachments(state_persistence=state_manager),
        )
        engine.process_bar(_bar(inst, _T0, 100.0))
    finally:
        structured_logger.removeHandler(handler)
        structured_logger.setLevel(previous_level)

    assert len(engine.pending_orders) == 1
    assert engine.pending_orders[0].signal_bar_price == Decimal("100.0")
    order_events = [
        ev for ev in captured if ev.get("event_type") == StructuredEventType.ORDER_TELEMETRY.value
    ]
    assert len(order_events) == 1
    assert order_events[0]["signal_bar_price"] == "100.0"

    raw_disk = (tmp_path / "pending_orders.json").read_text()
    assert "signal_bar_price" not in raw_disk
    recovered = state_manager.recover_pending_orders()
    assert recovered is not None
    recovered_orders = recovered["orders"]
    assert isinstance(recovered_orders, list)
    assert len(recovered_orders) == 1
    _assert_matches_legacy_pending_order_schema(recovered_orders[0])

    reloaded_exchange = SimulationExchange.for_config(config)
    reloaded_exchange.restore(recovered)
    restored_orders = reloaded_exchange.open_orders()
    assert len(restored_orders) == 1
    assert restored_orders[0].signal_bar_price is None


def test_engine_checkpoint_omits_signal_bar_price_and_restores_cleanly() -> None:
    """``TradingEngine.export_checkpoint_state()`` omits ``signal_bar_price`` from pending orders
    while keeping live in-memory orders intact and restoring cleanly."""
    inst = "okx_spot:BTC-USDT"
    ckpt_config = EngineConfig(
        initial_capital=Decimal("10000"),
        primary_frequency="1h",
        frequencies=["1h"],
        slippage_bps=0.0,
    )
    ckpt_engine = TradingEngine(
        _OneShotCheckpointStrategy(inst),
        SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        ckpt_config,
        exchange=SimulationExchange.for_config(ckpt_config),
    )
    ckpt_engine.process_bar(_bar(inst, _T0, 100.0))
    assert len(ckpt_engine.pending_orders) == 1
    assert ckpt_engine.pending_orders[0].signal_bar_price == Decimal("100.0")

    engine_state, strategy_state = ckpt_engine.export_checkpoint_state()
    pending_block = engine_state["pending_orders"]
    assert isinstance(pending_block, dict)
    assert "signal_bar_price" not in json.dumps(pending_block)
    pending_entries = pending_block["orders"]
    assert isinstance(pending_entries, list)
    assert len(pending_entries) == 1
    _assert_matches_legacy_pending_order_schema(pending_entries[0])
    assert ckpt_engine.pending_orders[0].signal_bar_price == Decimal("100.0")

    resumed_engine = TradingEngine(
        _OneShotCheckpointStrategy(inst),
        SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        ckpt_config,
        exchange=SimulationExchange.for_config(ckpt_config),
    )
    resumed_engine.restore_checkpoint_state(
        json.loads(json.dumps(engine_state)),
        json.loads(json.dumps(strategy_state)),
    )
    assert len(resumed_engine.pending_orders) == 1
    assert resumed_engine.pending_orders[0].signal_bar_price is None
    resumed_engine.process_bar(_bar(inst, _T1, 105.0))
    assert len(resumed_engine.pending_orders) == 0
    assert len(resumed_engine.trades) == 1
