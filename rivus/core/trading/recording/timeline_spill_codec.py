"""Lossless Arrow codec for ``BarSnapshot`` spill rows.

Not the published timeline schema, which is deliberately lossy. ``EngineResult``
reads go through the spill, so it keeps every contract field;
``tests/v3/recording/test_timeline_spill_codec.py`` pins the struct fields to
``dataclasses.fields`` so a new field fails loudly.
"""

from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Callable, List, Optional, Sequence, TypedDict

import pyarrow as pa

from rivus.core.backtesting.bar_snapshot import (
    BarSnapshot,
    PendingOrderSnapshot,
    ProtectiveStopSnapshot,
)
from rivus.core.contracts.portfolio import Portfolio, Position, Trade
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import TimestampSemantic
from rivus.core.market_data.bars.bar_builder import Bar, Frequency, float_or_nan
from rivus.core.trading.recording.codec import RecordingCodec
from rivus.core.trading.recording.portfolio_snapshot_spill_codec import (
    FULL_POSITION_STRUCT,
    encode_position,
)
from rivus.core.trading.recording.timeline_encoder import (
    ARROW_DECIMAL,
    decimal_for_arrow,
    ensure_utc,
)

_TIMESTAMP = pa.timestamp("us", tz="UTC")

# ``Bar`` numerics are ``Numeric = float | Decimal``; they are stored as
# float64. ``Bar`` is a frozen dataclass with field-wise ``__eq__`` and Python
# compares ``Decimal("1") == 1.0`` as True, so value equality survives the
# type change on read-back.
BAR_STRUCT = pa.struct(
    [
        pa.field("instrument_id", pa.string()),
        pa.field("timestamp", _TIMESTAMP),
        pa.field("frequency", pa.string()),
        pa.field("open", pa.float64()),
        pa.field("high", pa.float64()),
        pa.field("low", pa.float64()),
        pa.field("close", pa.float64()),
        pa.field("volume", pa.float64()),
        pa.field("trade_count", pa.int64()),
        pa.field("vwap", pa.float64()),
        pa.field("is_sealed", pa.bool_()),
        pa.field("quote_volume", pa.float64()),
        pa.field("base_volume", pa.float64()),
        # The NBA per-game taker split (the
        # NaN-when-not-carried / compare=False pattern is the one already used on Bar). Added to
        # Bar after this struct was written, so without the columns anything
        # reading a spilled bar back lost the split.
        pa.field("buy_volume", pa.float64()),
        pa.field("sell_volume", pa.float64()),
        pa.field("price_scale_factor", pa.float64()),
    ]
)

SIGNAL_STRUCT = pa.struct(
    [
        pa.field("signal_id", pa.string()),
        pa.field("strategy_id", pa.string()),
        pa.field("instrument_id", pa.string()),
        pa.field("timestamp", _TIMESTAMP),
        pa.field("signal_type", pa.string()),
        pa.field("value", ARROW_DECIMAL),
        pa.field("confidence", pa.float64()),
        pa.field("horizon_seconds", pa.int64()),
        pa.field("order_type", pa.string()),
        pa.field("limit_price", ARROW_DECIMAL),
        pa.field("stop_price", ARROW_DECIMAL),
        pa.field("trail_distance", ARROW_DECIMAL),
        pa.field("arm_distance", ARROW_DECIMAL),
        pa.field("hard_stop_distance", ARROW_DECIMAL),
        pa.field("stop_limit_slip_bps", pa.int64()),
        pa.field("exit_on_arm", pa.bool_()),
        pa.field("min_hold_bars", pa.int64()),
        pa.field("min_hold_seconds", pa.int64()),
        pa.field("max_position_size", ARROW_DECIMAL),
        pa.field("stop_loss_pct", pa.float64()),
        pa.field("reason", pa.string()),
        pa.field("data_version", pa.string()),
        pa.field("score", pa.float64()),
        pa.field("entries_only", pa.bool_()),
        pa.field("valid_for", pa.duration("us")),
        pa.field("post_only", pa.bool_()),
    ]
)

TRADE_STRUCT = pa.struct(
    [
        pa.field("trade_id", pa.string()),
        pa.field("instrument_id", pa.string()),
        pa.field("timestamp", _TIMESTAMP),
        pa.field("quantity", ARROW_DECIMAL),
        pa.field("price", ARROW_DECIMAL),
        pa.field("fees", ARROW_DECIMAL),
        pa.field("requested_price", ARROW_DECIMAL),
        pa.field("slippage_bps", ARROW_DECIMAL),
        pa.field("reason", pa.string()),
        pa.field("fill_proportion", ARROW_DECIMAL),
        pa.field("fill_type", pa.string()),
        pa.field("timestamp_semantic", pa.string()),
        pa.field("bar_index", pa.int64()),
        pa.field("ordered_quantity", ARROW_DECIMAL),
    ]
)

PENDING_ORDER_STRUCT = pa.struct(
    [
        pa.field("order_id", pa.string()),
        pa.field("instrument_id", pa.string()),
        pa.field("order_type", pa.string()),
        pa.field("quantity", ARROW_DECIMAL),
        pa.field("price", ARROW_DECIMAL),
        pa.field("trigger_price", ARROW_DECIMAL),
        pa.field("created_bar_timestamp", _TIMESTAMP),
        pa.field("ttl_bars", pa.int64()),
        pa.field("bars_elapsed", pa.int64()),
    ]
)

PROTECTIVE_STOP_STRUCT = pa.struct(
    [
        pa.field("instrument_id", pa.string()),
        pa.field("position_side", pa.int64()),
        pa.field("entry_price", ARROW_DECIMAL),
        pa.field("hard_stop_distance", ARROW_DECIMAL),
        pa.field("arm_distance", ARROW_DECIMAL),
        pa.field("trail_distance", ARROW_DECIMAL),
        pa.field("trail_stop", ARROW_DECIMAL),
        pa.field("trail_active", pa.bool_()),
    ]
)

PORTFOLIO_STRUCT = pa.struct(
    [
        pa.field("timestamp", _TIMESTAMP),
        pa.field("cash", ARROW_DECIMAL),
        pa.field("positions", pa.list_(FULL_POSITION_STRUCT)),
        pa.field("account_id", pa.string()),
    ]
)

BAR_SNAPSHOT_SCHEMA = pa.schema(
    [
        pa.field("timestamp", _TIMESTAMP),
        pa.field("bar_index", pa.int64()),
        pa.field("bar", BAR_STRUCT),
        pa.field("signals_generated", pa.list_(SIGNAL_STRUCT)),
        pa.field("signals_suppressed", pa.list_(SIGNAL_STRUCT)),
        pa.field("suppression_reasons", pa.list_(pa.string())),
        pa.field("trades_filled", pa.list_(TRADE_STRUCT)),
        pa.field("pending_orders", pa.list_(PENDING_ORDER_STRUCT)),
        pa.field("orders_expired", pa.list_(PENDING_ORDER_STRUCT)),
        pa.field("portfolio", PORTFOLIO_STRUCT),
        pa.field("equity", ARROW_DECIMAL),
        pa.field("is_warmup", pa.bool_()),
        pa.field("protective_stops", pa.list_(PROTECTIVE_STOP_STRUCT)),
    ]
)


def _optional_decimal(value: Optional[Decimal]) -> Optional[Decimal]:
    return None if value is None else decimal_for_arrow(value)


def _encode_bar(bar: Bar) -> dict[str, object]:
    return {
        "instrument_id": bar.instrument_id,
        "timestamp": ensure_utc(bar.timestamp),
        "frequency": bar.frequency.value,
        "open": float(bar.open),
        "high": float(bar.high),
        "low": float(bar.low),
        "close": float(bar.close),
        "volume": float(bar.volume),
        "trade_count": bar.trade_count,
        "vwap": float(bar.vwap),
        "is_sealed": bar.is_sealed,
        "quote_volume": float_or_nan(bar.quote_volume),
        "base_volume": float_or_nan(bar.base_volume),
        "buy_volume": float_or_nan(bar.buy_volume),
        "sell_volume": float_or_nan(bar.sell_volume),
        "price_scale_factor": float_or_nan(bar.price_scale_factor),
    }


def _encode_signal(signal: Signal) -> dict[str, object]:
    return {
        "signal_id": signal.signal_id,
        "strategy_id": signal.strategy_id,
        "instrument_id": signal.instrument_id,
        "timestamp": ensure_utc(signal.timestamp),
        "signal_type": signal.signal_type.value,
        "value": decimal_for_arrow(signal.value),
        "confidence": signal.confidence,
        "horizon_seconds": signal.horizon_seconds,
        "order_type": signal.order_type.value,
        "limit_price": _optional_decimal(signal.limit_price),
        "stop_price": _optional_decimal(signal.stop_price),
        "trail_distance": _optional_decimal(signal.trail_distance),
        "arm_distance": _optional_decimal(signal.arm_distance),
        "hard_stop_distance": _optional_decimal(signal.hard_stop_distance),
        "stop_limit_slip_bps": signal.stop_limit_slip_bps,
        "exit_on_arm": signal.exit_on_arm,
        "min_hold_bars": signal.min_hold_bars,
        "min_hold_seconds": signal.min_hold_seconds,
        "max_position_size": _optional_decimal(signal.max_position_size),
        "stop_loss_pct": signal.stop_loss_pct,
        "reason": signal.reason,
        "data_version": signal.data_version,
        "score": signal.score,
        "entries_only": signal.entries_only,
        "valid_for": signal.valid_for,
        "post_only": signal.post_only,
    }


def _encode_trade(trade: Trade) -> dict[str, object]:
    return {
        "trade_id": trade.trade_id,
        "instrument_id": trade.instrument_id,
        "timestamp": ensure_utc(trade.timestamp),
        "quantity": decimal_for_arrow(trade.quantity),
        "price": decimal_for_arrow(trade.price),
        "fees": decimal_for_arrow(trade.fees),
        "requested_price": _optional_decimal(trade.requested_price),
        "slippage_bps": _optional_decimal(trade.slippage_bps),
        "reason": trade.reason,
        "fill_proportion": _optional_decimal(trade.fill_proportion),
        "fill_type": trade.fill_type,
        "timestamp_semantic": (
            None if trade.timestamp_semantic is None else trade.timestamp_semantic.value
        ),
        "bar_index": trade.bar_index,
        "ordered_quantity": _optional_decimal(trade.ordered_quantity),
    }


def _encode_pending_order(order: PendingOrderSnapshot) -> dict[str, object]:
    return {
        "order_id": order.order_id,
        "instrument_id": order.instrument_id,
        "order_type": order.order_type,
        "quantity": decimal_for_arrow(order.quantity),
        "price": _optional_decimal(order.price),
        "trigger_price": _optional_decimal(order.trigger_price),
        "created_bar_timestamp": ensure_utc(order.created_bar_timestamp),
        "ttl_bars": order.ttl_bars,
        "bars_elapsed": order.bars_elapsed,
    }


class _ProtectiveStopRow(TypedDict):
    instrument_id: str
    position_side: int
    entry_price: Decimal
    hard_stop_distance: Decimal
    arm_distance: Decimal
    trail_distance: Decimal
    trail_stop: Optional[Decimal]
    trail_active: bool


def _encode_protective_stop(stop: ProtectiveStopSnapshot) -> _ProtectiveStopRow:
    return {
        "instrument_id": stop.instrument_id,
        "position_side": stop.position_side,
        "entry_price": decimal_for_arrow(stop.entry_price),
        "hard_stop_distance": decimal_for_arrow(stop.hard_stop_distance),
        "arm_distance": decimal_for_arrow(stop.arm_distance),
        "trail_distance": decimal_for_arrow(stop.trail_distance),
        "trail_stop": _optional_decimal(stop.trail_stop),
        "trail_active": stop.trail_active,
    }


def _encode_portfolio(portfolio: Portfolio) -> dict[str, object]:
    return {
        "timestamp": ensure_utc(portfolio.timestamp),
        "cash": decimal_for_arrow(portfolio.cash),
        "positions": [encode_position(p) for p in portfolio.positions.values()],
        "account_id": portfolio.account_id,
    }


def _utc_datetimes(array: pa.Array) -> list[datetime]:
    """UTC-aware datetimes without pyarrow's per-value tz conversion (the pytz hot spot)."""
    if array.type.tz != "UTC":
        raise ValueError(f"spill timestamp column must be tz=UTC, got {array.type}")
    naive = array.cast(pa.timestamp(array.type.unit)).to_pylist()
    return [value.replace(tzinfo=timezone.utc) for value in naive]


def _to_pylist(array: pa.Array) -> list:
    if pa.types.is_timestamp(array.type):
        return _utc_datetimes(array)
    return array.to_pylist()


def _struct_columns(array: pa.StructArray) -> dict[str, list]:
    """Field name -> one Python list per field. Nested list fields are not supported."""
    if array.null_count:
        raise ValueError(f"null struct rows in spill column of type {array.type}")
    names = [array.type.field(i).name for i in range(array.type.num_fields)]
    return {name: _to_pylist(child) for name, child in zip(names, array.flatten(), strict=False)}


def _unnest(array: pa.ListArray, convert: Callable[[pa.Array], list]) -> list[list]:
    """Convert the flattened values once, then slice them back into one list per row."""
    if array.null_count:
        raise ValueError(f"null list rows in spill column of type {array.type}")
    offsets = array.offsets.to_pylist()
    flat = convert(array.flatten())
    if offsets[0] != 0 or len(flat) != offsets[-1]:
        raise ValueError(f"list offsets must be zero-based and match values: {offsets[:2]}..")
    return [flat[start:stop] for start, stop in zip(offsets, offsets[1:], strict=False)]


def _enum_column(values: list, enum_cls: type[Enum], nullable: bool = False) -> list:
    lookup: dict = {member.value: member for member in enum_cls}
    if nullable:
        lookup[None] = None
    return [lookup[value] for value in values]


def _require(values: list, name: str) -> list:
    if None in values:
        raise ValueError(f"null in required spill column {name!r}")
    return values


def _build(cls: type, columns: dict[str, list], required: Sequence[str] = ()) -> list:
    for name in required:
        _require(columns[name], name)
    names = tuple(columns)
    return [
        cls(**dict(zip(names, row, strict=False))) for row in zip(*columns.values(), strict=False)
    ]


def _decode_bars(array: pa.StructArray) -> list[Bar]:
    columns = _struct_columns(array)
    columns["frequency"] = _enum_column(columns["frequency"], Frequency)
    # A spill written before the taker split has no such column, and a source that
    # never carried the split reads back as None: both mean "not carried" and decode
    # to NaN (upgrade-on-read, the same treatment as Signal.valid_for).
    for name in ("buy_volume", "sell_volume", "price_scale_factor"):
        columns[name] = [float_or_nan(v) for v in columns.get(name, [None] * len(array))]
    return _build(Bar, columns)


def _decode_signals(array: pa.StructArray) -> list[Signal]:
    columns = _struct_columns(array)
    columns["signal_type"] = _enum_column(columns["signal_type"], SignalType)
    columns["order_type"] = _enum_column(columns["order_type"], SignalOrderType)
    # Spill files written before the column existed carry none: upgrade-on-read to None.
    columns.setdefault("valid_for", [None] * len(array))
    return _build(Signal, columns, required=("value",))


def _decode_trades(array: pa.StructArray) -> list[Trade]:
    columns = _struct_columns(array)
    columns["timestamp_semantic"] = _enum_column(
        columns["timestamp_semantic"], TimestampSemantic, nullable=True
    )
    # Spill files written before the column existed carry none: upgrade-on-read to None.
    columns.setdefault("bar_index", [None] * len(array))
    columns.setdefault("ordered_quantity", [None] * len(array))
    return _build(Trade, columns, required=("quantity", "price", "fees"))


def _decode_pending_orders(array: pa.StructArray) -> list[PendingOrderSnapshot]:
    return _build(PendingOrderSnapshot, _struct_columns(array), required=("quantity",))


def _decode_protective_stops(array: pa.StructArray) -> list[ProtectiveStopSnapshot]:
    return _build(
        ProtectiveStopSnapshot,
        _struct_columns(array),
        required=("entry_price", "hard_stop_distance", "arm_distance", "trail_distance"),
    )


def _decode_positions(array: pa.StructArray) -> list[Position]:
    return _build(
        Position,
        _struct_columns(array),
        required=("quantity", "entry_price", "current_price", "unrealized_pnl", "realized_pnl"),
    )


def _decode_portfolios(array: pa.StructArray) -> list[Portfolio]:
    names = [array.type.field(i).name for i in range(array.type.num_fields)]
    children = dict(zip(names, array.flatten(), strict=False))
    position_lists = _unnest(children["positions"], _decode_positions)
    return [
        Portfolio(
            timestamp=timestamp,
            cash=cash,
            positions={p.instrument_id: p for p in positions},
            account_id=account_id,
        )
        for timestamp, cash, positions, account_id in zip(
            _utc_datetimes(children["timestamp"]),
            _require(children["cash"].to_pylist(), "cash"),
            position_lists,
            children["account_id"].to_pylist(),
            strict=False,
        )
    ]


class TimelineSpillCodec(RecordingCodec[BarSnapshot]):
    """One nested row per ``BarSnapshot``, preserving every contract field."""

    @property
    def filename(self) -> str:
        return "bar_snapshots.parquet"

    @property
    def schema(self) -> pa.Schema:
        return BAR_SNAPSHOT_SCHEMA

    def encode(self, rows: Sequence[BarSnapshot]) -> pa.Table:
        return pa.table(
            {
                "timestamp": pa.array([ensure_utc(row.timestamp) for row in rows], type=_TIMESTAMP),
                "bar_index": pa.array([row.bar_index for row in rows], type=pa.int64()),
                "bar": pa.array([_encode_bar(row.bar) for row in rows], type=BAR_STRUCT),
                "signals_generated": pa.array(
                    [[_encode_signal(s) for s in row.signals_generated] for row in rows],
                    type=pa.list_(SIGNAL_STRUCT),
                ),
                "signals_suppressed": pa.array(
                    [[_encode_signal(s) for s in row.signals_suppressed] for row in rows],
                    type=pa.list_(SIGNAL_STRUCT),
                ),
                "suppression_reasons": pa.array(
                    [list(row.suppression_reasons) for row in rows],
                    type=pa.list_(pa.string()),
                ),
                "trades_filled": pa.array(
                    [[_encode_trade(t) for t in row.trades_filled] for row in rows],
                    type=pa.list_(TRADE_STRUCT),
                ),
                "pending_orders": pa.array(
                    [[_encode_pending_order(o) for o in row.pending_orders] for row in rows],
                    type=pa.list_(PENDING_ORDER_STRUCT),
                ),
                "orders_expired": pa.array(
                    [[_encode_pending_order(o) for o in row.orders_expired] for row in rows],
                    type=pa.list_(PENDING_ORDER_STRUCT),
                ),
                "portfolio": pa.array(
                    [_encode_portfolio(row.portfolio) for row in rows], type=PORTFOLIO_STRUCT
                ),
                "equity": pa.array(
                    [decimal_for_arrow(row.equity) for row in rows], type=ARROW_DECIMAL
                ),
                "is_warmup": pa.array([row.is_warmup for row in rows], type=pa.bool_()),
                "protective_stops": pa.array(
                    [[_encode_protective_stop(s) for s in row.protective_stops] for row in rows],
                    type=pa.list_(PROTECTIVE_STOP_STRUCT),
                ),
            },
            schema=BAR_SNAPSHOT_SCHEMA,
        )

    def decode(self, table: pa.Table) -> List[BarSnapshot]:
        arrays = {name: table.column(name).combine_chunks() for name in BAR_SNAPSHOT_SCHEMA.names}
        return [
            BarSnapshot(
                timestamp=timestamp,
                bar_index=bar_index,
                bar=bar,
                signals_generated=signals_generated,
                signals_suppressed=signals_suppressed,
                suppression_reasons=suppression_reasons,
                trades_filled=trades_filled,
                pending_orders=pending_orders,
                orders_expired=orders_expired,
                portfolio=portfolio,
                equity=equity,
                is_warmup=is_warmup,
                protective_stops=protective_stops,
            )
            for (
                timestamp,
                bar_index,
                bar,
                signals_generated,
                signals_suppressed,
                suppression_reasons,
                trades_filled,
                pending_orders,
                orders_expired,
                portfolio,
                equity,
                is_warmup,
                protective_stops,
            ) in zip(
                _utc_datetimes(arrays["timestamp"]),
                arrays["bar_index"].to_pylist(),
                _decode_bars(arrays["bar"]),
                _unnest(arrays["signals_generated"], _decode_signals),
                _unnest(arrays["signals_suppressed"], _decode_signals),
                _unnest(arrays["suppression_reasons"], pa.Array.to_pylist),
                _unnest(arrays["trades_filled"], _decode_trades),
                _unnest(arrays["pending_orders"], _decode_pending_orders),
                _unnest(arrays["orders_expired"], _decode_pending_orders),
                _decode_portfolios(arrays["portfolio"]),
                _require(arrays["equity"].to_pylist(), "equity"),
                arrays["is_warmup"].to_pylist(),
                _unnest(arrays["protective_stops"], _decode_protective_stops),
                strict=False,
            )
        ]
