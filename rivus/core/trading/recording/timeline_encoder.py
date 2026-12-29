"""Arrow encoding for ``BarSnapshot`` rows.

Shared by the in-memory timeline and the write-through sink so the published
artifact and the spill cannot drift (bytes pinned by
``tests/v3/backtest/test_backtest_timeline_streaming.py``).
Free functions: nothing here may depend on the ``BacktestTimeline`` container.
"""

from datetime import datetime, timezone
from decimal import Decimal
from typing import Final, Optional, Sequence

import pyarrow as pa

from rivus.core.backtesting.bar_snapshot import BarSnapshot
from rivus.core.contracts.signal import SignalOrderType

ARROW_DECIMAL = pa.decimal128(38, 8)

EQUITY_CURVE_SCHEMA = pa.schema(
    [
        pa.field("timestamp", pa.timestamp("us", tz="UTC")),
        pa.field("bar_index", pa.int32()),
        pa.field("equity", ARROW_DECIMAL),
        pa.field("cash", ARROW_DECIMAL),
        pa.field("is_warmup", pa.bool_()),
    ]
)

SIGNALS_SCHEMA = pa.schema(
    [
        pa.field("timestamp", pa.timestamp("us", tz="UTC")),
        pa.field("bar_index", pa.int32()),
        pa.field("signal_id", pa.string()),
        pa.field("signal_type", pa.string()),
        pa.field("instrument_id", pa.string()),
        pa.field("value", ARROW_DECIMAL),
        pa.field("confidence", pa.float64()),
        pa.field("order_type", pa.string()),
        pa.field("is_suppressed", pa.bool_()),
        pa.field("suppression_reason", pa.string()),
        pa.field("score", pa.float64(), nullable=True),  # Strategy-specific signal strength
    ]
)

TRADES_SCHEMA = pa.schema(
    [
        pa.field("timestamp", pa.timestamp("us", tz="UTC")),
        pa.field("bar_index", pa.int32()),
        pa.field("trade_id", pa.string()),
        pa.field("instrument_id", pa.string()),
        pa.field("quantity", ARROW_DECIMAL),
        pa.field("price", ARROW_DECIMAL),
        pa.field("fees", ARROW_DECIMAL),
    ]
)

POSITION_STRUCT = pa.struct(
    [
        pa.field("instrument_id", pa.string()),
        pa.field("quantity", ARROW_DECIMAL),
        pa.field("entry_price", ARROW_DECIMAL),
        pa.field("current_price", ARROW_DECIMAL),
    ]
)

PORTFOLIO_SNAPSHOTS_SCHEMA = pa.schema(
    [
        pa.field("timestamp", pa.timestamp("us", tz="UTC")),
        pa.field("bar_index", pa.int32()),
        pa.field("cash", ARROW_DECIMAL),
        pa.field("positions", pa.list_(POSITION_STRUCT)),
    ]
)


_SIGNAL_ROW: Final = "signal"
_OPEN_ORDER_ROW: Final = "open_order"

# One row per signal as the strategy sent it, and one per open order and bar. A column that
# belongs to the other kind of row is null.
ORDERS_SCHEMA = pa.schema(
    [
        pa.field("kind", pa.string()),
        pa.field("timestamp", pa.timestamp("us", tz="UTC")),
        pa.field("bar_index", pa.int32()),
        pa.field("id", pa.string()),
        pa.field("instrument_id", pa.string()),
        pa.field("order_type", pa.string()),
        pa.field("quantity", ARROW_DECIMAL),
        pa.field("limit_price", ARROW_DECIMAL),
        pa.field("stop_price", ARROW_DECIMAL),
        pa.field("post_only", pa.bool_()),
        pa.field("trail_distance", ARROW_DECIMAL),
        pa.field("hard_stop_distance", ARROW_DECIMAL),
        pa.field("arm_distance", ARROW_DECIMAL),
        pa.field("stop_limit_slip_bps", pa.int64()),
        pa.field("exit_on_arm", pa.bool_()),
        pa.field("min_hold_bars", pa.int64()),
        pa.field("min_hold_seconds", pa.int64()),
        pa.field("created_bar_timestamp", pa.timestamp("us", tz="UTC")),
        pa.field("ttl_bars", pa.int64()),
        pa.field("bars_elapsed", pa.int64()),
        # Gone at its next bar unless that bar fills it.
        pa.field("expires_next_bar", pa.bool_()),
    ]
)

# One row per position with an engine stop and bar.
PROTECTIVE_STOPS_SCHEMA = pa.schema(
    [
        pa.field("timestamp", pa.timestamp("us", tz="UTC")),
        pa.field("bar_index", pa.int32()),
        pa.field("instrument_id", pa.string()),
        pa.field("position_side", pa.int32()),
        pa.field("entry_price", ARROW_DECIMAL),
        pa.field("hard_stop_distance", ARROW_DECIMAL),
        pa.field("arm_distance", ARROW_DECIMAL),
        pa.field("trail_distance", ARROW_DECIMAL),
        pa.field("trail_stop", ARROW_DECIMAL),
        pa.field("trail_active", pa.bool_()),
        pa.field("stop_price", ARROW_DECIMAL),
    ]
)


_ARROW_QUANTIZE = Decimal("0.00000001")  # 8 decimal places for Arrow decimal encoding.


def decimal_for_arrow(d: Decimal) -> Decimal:
    """Quantize a Decimal to 8 decimal places for Arrow decimal encoding.

    This bounds recorded precision for every consumer of these schemas.
    """
    return d.quantize(_ARROW_QUANTIZE)


def ensure_utc(dt: datetime) -> datetime:
    """Ensure datetime has UTC timezone for Arrow timestamp encoding."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def build_equity_curve_table(snapshots: Sequence[BarSnapshot]) -> pa.Table:
    timestamps = []
    bar_indices = []
    equities = []
    cashes = []
    is_warmups = []

    for snap in snapshots:
        timestamps.append(ensure_utc(snap.timestamp))
        bar_indices.append(snap.bar_index)
        equities.append(decimal_for_arrow(snap.equity))
        cashes.append(decimal_for_arrow(snap.portfolio.cash))
        is_warmups.append(snap.is_warmup)

    return pa.table(
        {
            "timestamp": pa.array(timestamps, type=pa.timestamp("us", tz="UTC")),
            "bar_index": pa.array(bar_indices, type=pa.int32()),
            "equity": pa.array(equities, type=ARROW_DECIMAL),
            "cash": pa.array(cashes, type=ARROW_DECIMAL),
            "is_warmup": pa.array(is_warmups, type=pa.bool_()),
        },
        schema=EQUITY_CURVE_SCHEMA,
    )


def build_signals_table(snapshots: Sequence[BarSnapshot]) -> pa.Table:
    timestamps = []
    bar_indices = []
    signal_ids = []
    signal_types = []
    instrument_ids = []
    values = []
    confidences = []
    order_types = []
    is_suppressed_list = []
    suppression_reasons = []
    scores = []

    for snap in snapshots:
        for signal in snap.signals_generated:
            timestamps.append(ensure_utc(snap.timestamp))
            bar_indices.append(snap.bar_index)
            signal_ids.append(signal.signal_id)
            signal_types.append(signal.signal_type.value)
            instrument_ids.append(signal.instrument_id)
            values.append(decimal_for_arrow(signal.value))
            confidences.append(signal.confidence)
            order_types.append(
                signal.order_type.value
                if isinstance(signal.order_type, SignalOrderType)
                else str(signal.order_type)
            )
            is_suppressed_list.append(False)
            suppression_reasons.append("")
            scores.append(signal.score)

        for i, signal in enumerate(snap.signals_suppressed):
            timestamps.append(ensure_utc(snap.timestamp))
            bar_indices.append(snap.bar_index)
            signal_ids.append(signal.signal_id)
            signal_types.append(signal.signal_type.value)
            instrument_ids.append(signal.instrument_id)
            values.append(decimal_for_arrow(signal.value))
            confidences.append(signal.confidence)
            order_types.append(
                signal.order_type.value
                if isinstance(signal.order_type, SignalOrderType)
                else str(signal.order_type)
            )
            is_suppressed_list.append(True)
            reason = snap.suppression_reasons[i] if i < len(snap.suppression_reasons) else ""
            suppression_reasons.append(reason)
            scores.append(signal.score)

    return pa.table(
        {
            "timestamp": pa.array(timestamps, type=pa.timestamp("us", tz="UTC")),
            "bar_index": pa.array(bar_indices, type=pa.int32()),
            "signal_id": pa.array(signal_ids, type=pa.string()),
            "signal_type": pa.array(signal_types, type=pa.string()),
            "instrument_id": pa.array(instrument_ids, type=pa.string()),
            "value": pa.array(values, type=ARROW_DECIMAL),
            "confidence": pa.array(confidences, type=pa.float64()),
            "order_type": pa.array(order_types, type=pa.string()),
            "is_suppressed": pa.array(is_suppressed_list, type=pa.bool_()),
            "suppression_reason": pa.array(suppression_reasons, type=pa.string()),
            "score": pa.array(scores, type=pa.float64()),
        },
        schema=SIGNALS_SCHEMA,
    )


def build_trades_table(snapshots: Sequence[BarSnapshot]) -> pa.Table:
    timestamps = []
    bar_indices = []
    trade_ids = []
    instrument_ids = []
    quantities = []
    prices = []
    fees_list = []

    for snap in snapshots:
        for trade in snap.trades_filled:
            timestamps.append(ensure_utc(snap.timestamp))
            bar_indices.append(snap.bar_index)
            trade_ids.append(trade.trade_id)
            instrument_ids.append(trade.instrument_id)
            quantities.append(decimal_for_arrow(trade.quantity))
            prices.append(decimal_for_arrow(trade.price))
            fees_list.append(decimal_for_arrow(trade.fees))

    return pa.table(
        {
            "timestamp": pa.array(timestamps, type=pa.timestamp("us", tz="UTC")),
            "bar_index": pa.array(bar_indices, type=pa.int32()),
            "trade_id": pa.array(trade_ids, type=pa.string()),
            "instrument_id": pa.array(instrument_ids, type=pa.string()),
            "quantity": pa.array(quantities, type=ARROW_DECIMAL),
            "price": pa.array(prices, type=ARROW_DECIMAL),
            "fees": pa.array(fees_list, type=ARROW_DECIMAL),
        },
        schema=TRADES_SCHEMA,
    )


def build_portfolio_snapshots_table(snapshots: Sequence[BarSnapshot]) -> pa.Table:
    timestamps = []
    bar_indices = []
    cashes = []
    positions_list = []

    for snap in snapshots:
        timestamps.append(ensure_utc(snap.timestamp))
        bar_indices.append(snap.bar_index)
        cashes.append(decimal_for_arrow(snap.portfolio.cash))

        pos_structs = []
        for pos in snap.portfolio.positions.values():
            # Flat positions (zero quantity) carry no exposure and linger in
            # the frozen ``Portfolio.positions`` dict after settlement/close.
            # A 1s run keeps ~480 flat positions in every one of ~836k
            # snapshots, making this serialization O(T*K) and the confirmed
            # OOM trigger. Omitting them is information-preserving: equity,
            # cash, and ``has_position`` already treat a flat position as no
            # position, and ``POSITION_STRUCT`` never persisted
            # ``realized_pnl``/``unrealized_pnl`` (``from_parquet`` recomputes
            # unrealized from price/qty and never restored realized), so a
            # flat row carried no recoverable P&L to begin with.
            if pos.is_flat:
                continue
            pos_structs.append(
                {
                    "instrument_id": pos.instrument_id,
                    "quantity": decimal_for_arrow(pos.quantity),
                    "entry_price": decimal_for_arrow(pos.entry_price),
                    "current_price": decimal_for_arrow(pos.current_price),
                }
            )
        positions_list.append(pos_structs)

    return pa.table(
        {
            "timestamp": pa.array(timestamps, type=pa.timestamp("us", tz="UTC")),
            "bar_index": pa.array(bar_indices, type=pa.int32()),
            "cash": pa.array(cashes, type=ARROW_DECIMAL),
            "positions": pa.array(positions_list, type=pa.list_(POSITION_STRUCT)),
        },
        schema=PORTFOLIO_SNAPSHOTS_SCHEMA,
    )


def _optional_decimal(value: Optional[Decimal]) -> Optional[Decimal]:
    return None if value is None else decimal_for_arrow(value)


class _OrdersColumns:
    """Columnar buffers for ``build_orders_table`` (avoids per-row dicts)."""

    __slots__ = (
        "kinds",
        "timestamps",
        "bar_indices",
        "ids",
        "instrument_ids",
        "order_types",
        "quantities",
        "limit_prices",
        "stop_prices",
        "post_only_list",
        "trail_distances",
        "hard_stop_distances",
        "arm_distances",
        "stop_limit_slip_bps_list",
        "exit_on_arm_list",
        "min_hold_bars_list",
        "min_hold_seconds_list",
        "created_bar_timestamps",
        "ttl_bars_list",
        "bars_elapsed_list",
        "expires_next_bar_list",
    )

    def __init__(self) -> None:
        self.kinds: list[str] = []
        self.timestamps: list[datetime] = []
        self.bar_indices: list[int] = []
        self.ids: list[str] = []
        self.instrument_ids: list[str] = []
        self.order_types: list[str] = []
        self.quantities: list[Optional[Decimal]] = []
        self.limit_prices: list[Optional[Decimal]] = []
        self.stop_prices: list[Optional[Decimal]] = []
        self.post_only_list: list[Optional[bool]] = []
        self.trail_distances: list[Optional[Decimal]] = []
        self.hard_stop_distances: list[Optional[Decimal]] = []
        self.arm_distances: list[Optional[Decimal]] = []
        self.stop_limit_slip_bps_list: list[Optional[int]] = []
        self.exit_on_arm_list: list[Optional[bool]] = []
        self.min_hold_bars_list: list[Optional[int]] = []
        self.min_hold_seconds_list: list[Optional[int]] = []
        self.created_bar_timestamps: list[Optional[datetime]] = []
        self.ttl_bars_list: list[Optional[int]] = []
        self.bars_elapsed_list: list[Optional[int]] = []
        self.expires_next_bar_list: list[Optional[bool]] = []

    def append_signals(self, snap: BarSnapshot, snap_ts: datetime) -> None:
        bar_idx = snap.bar_index
        for signal in (*snap.signals_generated, *snap.signals_suppressed):
            self.kinds.append(_SIGNAL_ROW)
            self.timestamps.append(snap_ts)
            self.bar_indices.append(bar_idx)
            self.ids.append(signal.signal_id)
            self.instrument_ids.append(signal.instrument_id)
            self.order_types.append(signal.order_type.value)
            self.quantities.append(None)
            self.limit_prices.append(_optional_decimal(signal.limit_price))
            self.stop_prices.append(_optional_decimal(signal.stop_price))
            self.post_only_list.append(signal.post_only)
            self.trail_distances.append(_optional_decimal(signal.trail_distance))
            self.hard_stop_distances.append(_optional_decimal(signal.hard_stop_distance))
            self.arm_distances.append(_optional_decimal(signal.arm_distance))
            self.stop_limit_slip_bps_list.append(signal.stop_limit_slip_bps)
            self.exit_on_arm_list.append(signal.exit_on_arm)
            self.min_hold_bars_list.append(signal.min_hold_bars)
            self.min_hold_seconds_list.append(signal.min_hold_seconds)
            self.created_bar_timestamps.append(None)
            self.ttl_bars_list.append(None)
            self.bars_elapsed_list.append(None)
            self.expires_next_bar_list.append(None)

    def append_open_orders(self, snap: BarSnapshot, snap_ts: datetime) -> None:
        bar_idx = snap.bar_index
        expiring = {order.order_id for order in snap.orders_expired}
        for order in snap.pending_orders:
            self.kinds.append(_OPEN_ORDER_ROW)
            self.timestamps.append(snap_ts)
            self.bar_indices.append(bar_idx)
            self.ids.append(order.order_id)
            self.instrument_ids.append(order.instrument_id)
            self.order_types.append(order.order_type)
            self.quantities.append(decimal_for_arrow(order.quantity))
            self.limit_prices.append(_optional_decimal(order.price))
            self.stop_prices.append(_optional_decimal(order.trigger_price))
            self.post_only_list.append(None)
            self.trail_distances.append(None)
            self.hard_stop_distances.append(None)
            self.arm_distances.append(None)
            self.stop_limit_slip_bps_list.append(None)
            self.exit_on_arm_list.append(None)
            self.min_hold_bars_list.append(None)
            self.min_hold_seconds_list.append(None)
            self.created_bar_timestamps.append(ensure_utc(order.created_bar_timestamp))
            self.ttl_bars_list.append(order.ttl_bars)
            self.bars_elapsed_list.append(order.bars_elapsed)
            self.expires_next_bar_list.append(order.order_id in expiring)

    def to_table(self) -> pa.Table:
        return pa.table(
            {
                "kind": pa.array(self.kinds, type=pa.string()),
                "timestamp": pa.array(self.timestamps, type=pa.timestamp("us", tz="UTC")),
                "bar_index": pa.array(self.bar_indices, type=pa.int32()),
                "id": pa.array(self.ids, type=pa.string()),
                "instrument_id": pa.array(self.instrument_ids, type=pa.string()),
                "order_type": pa.array(self.order_types, type=pa.string()),
                "quantity": pa.array(self.quantities, type=ARROW_DECIMAL),
                "limit_price": pa.array(self.limit_prices, type=ARROW_DECIMAL),
                "stop_price": pa.array(self.stop_prices, type=ARROW_DECIMAL),
                "post_only": pa.array(self.post_only_list, type=pa.bool_()),
                "trail_distance": pa.array(self.trail_distances, type=ARROW_DECIMAL),
                "hard_stop_distance": pa.array(self.hard_stop_distances, type=ARROW_DECIMAL),
                "arm_distance": pa.array(self.arm_distances, type=ARROW_DECIMAL),
                "stop_limit_slip_bps": pa.array(self.stop_limit_slip_bps_list, type=pa.int64()),
                "exit_on_arm": pa.array(self.exit_on_arm_list, type=pa.bool_()),
                "min_hold_bars": pa.array(self.min_hold_bars_list, type=pa.int64()),
                "min_hold_seconds": pa.array(self.min_hold_seconds_list, type=pa.int64()),
                "created_bar_timestamp": pa.array(
                    self.created_bar_timestamps, type=pa.timestamp("us", tz="UTC")
                ),
                "ttl_bars": pa.array(self.ttl_bars_list, type=pa.int64()),
                "bars_elapsed": pa.array(self.bars_elapsed_list, type=pa.int64()),
                "expires_next_bar": pa.array(self.expires_next_bar_list, type=pa.bool_()),
            },
            schema=ORDERS_SCHEMA,
        )


def build_orders_table(snapshots: Sequence[BarSnapshot]) -> pa.Table:
    cols = _OrdersColumns()
    for snap in snapshots:
        snap_ts = ensure_utc(snap.timestamp)
        cols.append_signals(snap, snap_ts)
        cols.append_open_orders(snap, snap_ts)
    return cols.to_table()


def build_protective_stops_table(snapshots: Sequence[BarSnapshot]) -> pa.Table:
    timestamps: list[datetime] = []
    bar_indices: list[int] = []
    instrument_ids: list[str] = []
    position_sides: list[int] = []
    entry_prices: list[Decimal] = []
    hard_stop_distances: list[Decimal] = []
    arm_distances: list[Decimal] = []
    trail_distances: list[Decimal] = []
    trail_stops: list[Optional[Decimal]] = []
    trail_actives: list[bool] = []
    stop_prices: list[Optional[Decimal]] = []

    for snap in snapshots:
        snap_ts = ensure_utc(snap.timestamp)
        bar_idx = snap.bar_index
        for stop in snap.protective_stops:
            timestamps.append(snap_ts)
            bar_indices.append(bar_idx)
            instrument_ids.append(stop.instrument_id)
            position_sides.append(stop.position_side)
            entry_prices.append(decimal_for_arrow(stop.entry_price))
            hard_stop_distances.append(decimal_for_arrow(stop.hard_stop_distance))
            arm_distances.append(decimal_for_arrow(stop.arm_distance))
            trail_distances.append(decimal_for_arrow(stop.trail_distance))
            trail_stops.append(_optional_decimal(stop.trail_stop))
            trail_actives.append(stop.trail_active)
            stop_prices.append(_optional_decimal(stop.stop_price))

    return pa.table(
        {
            "timestamp": pa.array(timestamps, type=pa.timestamp("us", tz="UTC")),
            "bar_index": pa.array(bar_indices, type=pa.int32()),
            "instrument_id": pa.array(instrument_ids, type=pa.string()),
            "position_side": pa.array(position_sides, type=pa.int32()),
            "entry_price": pa.array(entry_prices, type=ARROW_DECIMAL),
            "hard_stop_distance": pa.array(hard_stop_distances, type=ARROW_DECIMAL),
            "arm_distance": pa.array(arm_distances, type=ARROW_DECIMAL),
            "trail_distance": pa.array(trail_distances, type=ARROW_DECIMAL),
            "trail_stop": pa.array(trail_stops, type=ARROW_DECIMAL),
            "trail_active": pa.array(trail_actives, type=pa.bool_()),
            "stop_price": pa.array(stop_prices, type=ARROW_DECIMAL),
        },
        schema=PROTECTIVE_STOPS_SCHEMA,
    )
