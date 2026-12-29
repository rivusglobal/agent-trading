"""Backtest Timeline"""

import logging
from collections.abc import Callable, Sequence
from datetime import datetime
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

from rivus.core.backtesting.bar_snapshot import BarSnapshot
from rivus.core.backtesting.checkpoint_codec import decode_checkpoint_value, encode_checkpoint_value
from rivus.core.contracts.portfolio import Portfolio, Position, Trade
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.recording.buffer_timeline_writer import BufferTimelineWriter

# The Arrow schemas and row builders live in the recording package so the
# write-through sink and this in-memory container share exactly one encoder.
# They are re-exported here because this module was their original
# home and both names and behavior are unchanged.
from rivus.core.trading.recording.constant import DEFAULT_FLUSH_ROWS
from rivus.core.trading.recording.io import require_recording_io
from rivus.core.trading.recording.timeline_encoder import (
    ARROW_DECIMAL,
    EQUITY_CURVE_SCHEMA,
    PORTFOLIO_SNAPSHOTS_SCHEMA,
    POSITION_STRUCT,
    SIGNALS_SCHEMA,
    TRADES_SCHEMA,
    build_equity_curve_table,
    build_portfolio_snapshots_table,
    build_signals_table,
    build_trades_table,
    decimal_for_arrow,
    ensure_utc,
)
from rivus.core.trading.recording.timeline_promoter import (
    chunk_snapshots,
    publish_timeline_writers,
)
from rivus.core.trading.recording.timeline_writer import TimelineWriter

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend

logger = logging.getLogger(__name__)

__all__ = [
    "ARROW_DECIMAL",
    "EQUITY_CURVE_SCHEMA",
    "PORTFOLIO_SNAPSHOTS_SCHEMA",
    "POSITION_STRUCT",
    "SIGNALS_SCHEMA",
    "TIMELINE_ROW_GROUP_SNAPSHOTS",
    "TRADES_SCHEMA",
    "BacktestTimeline",
    "decimal_for_arrow",
    "ensure_utc",
]

# Number of per-bar snapshots materialized into a single Parquet row group when
# serializing the timeline. The timeline is written AFTER the simulation loop and
# the result manifest are already complete (see
# ``report_writer.print_and_save_results``), so this serialization is the last
# large allocation before the sandboxed backtest child exits. Building one row
# group at a time bounds the transient row MATERIALIZATION (parallel Python lists
# + Arrow arrays) to O(chunk) rather than O(total bars): a 1s-frequency single-day
# run records hundreds of thousands of per-bar snapshots, and materializing them
# all at once roughly DOUBLED the timeline's already-large resident footprint —
# enough to breach the backtest container's 4 GiB cgroup and OOM-kill the child
# (exit -9) right after ``sandbox_backtest_result_manifest_written``. Removing that
# duplicate pass is the fix; the compressed Parquet output itself still scales with
# total row count on the backend-write path (see ``_write_chunked``), but its
# columnar bytes are a small fraction of the per-row Python objects, so the peak is
# cut substantially (measured ~40-45% of the timeline-serialization peak at
# 90k-500k snapshots). 15s-frequency runs (~15x fewer bars) never approached the
# limit and are unaffected: their whole timeline fits in a single chunk, so they
# still produce a single row group per file, byte-equivalent to the prior output.
TIMELINE_ROW_GROUP_SNAPSHOTS: int = DEFAULT_FLUSH_ROWS


class BacktestTimeline:
    """Container for per-bar snapshots of a backtest run."""

    def __init__(self, snapshots: Optional[List[BarSnapshot]] = None):
        self._snapshots: List[BarSnapshot] = list(snapshots) if snapshots else []

    def append(self, snapshot: BarSnapshot) -> None:
        """Append a bar snapshot to the timeline."""
        self._snapshots.append(snapshot)

    @property
    def snapshots(self) -> List[BarSnapshot]:
        """Return a copy of all snapshots."""
        return list(self._snapshots)

    def __len__(self) -> int:
        return len(self._snapshots)

    def __iter__(self):
        return iter(self._snapshots)

    def __getitem__(self, index):
        return self._snapshots[index]

    def export_checkpoint_state(self) -> dict[str, object]:

        return {"snapshots": encode_checkpoint_value(self._snapshots)}

    def restore_checkpoint_state(self, state: dict[str, object]) -> None:

        if set(state) != {"snapshots"}:
            raise ValueError("BacktestTimeline checkpoint fields do not match schema")
        snapshots = decode_checkpoint_value(state["snapshots"])
        if not isinstance(snapshots, list) or not all(
            isinstance(item, BarSnapshot) for item in snapshots
        ):
            raise ValueError("invalid BacktestTimeline checkpoint snapshots")
        self._snapshots = snapshots

    def at(self, timestamp: datetime) -> Optional[BarSnapshot]:
        """Get the snapshot at a specific timestamp (exact match)."""
        for snap in self._snapshots:
            if snap.timestamp == timestamp:
                return snap
        return None

    def bars_with_signals(self) -> List[BarSnapshot]:
        """Return bars where at least one signal was generated."""
        return [s for s in self._snapshots if s.signals_generated]

    def bars_with_trades(self) -> List[BarSnapshot]:
        """Return bars where at least one trade was filled."""
        return [s for s in self._snapshots if s.trades_filled]

    def equity_curve(self) -> List[Tuple[datetime, Decimal]]:
        """Return the equity curve as (timestamp, equity) pairs."""
        return [(s.timestamp, s.equity) for s in self._snapshots]

    def slice(self, start: datetime, end: datetime) -> "BacktestTimeline":
        """Return a new timeline containing only bars within [start, end]."""
        filtered = [s for s in self._snapshots if start <= s.timestamp <= end]
        return BacktestTimeline(filtered)

    def to_parquet(
        self,
        directory: Path,
        backend: Optional["StorageBackend"] = None,
    ) -> None:
        """Save timeline to a multi-file Parquet directory.

        Written in bounded row-group chunks: building every row at once OOM-kills high-frequency
        runs.
        """
        specs = (
            ("equity_curve.parquet", EQUITY_CURVE_SCHEMA, self._build_equity_curve_table),
            ("signals.parquet", SIGNALS_SCHEMA, self._build_signals_table),
            ("trades.parquet", TRADES_SCHEMA, self._build_trades_table),
            (
                "portfolio_snapshots.parquet",
                PORTFOLIO_SNAPSHOTS_SCHEMA,
                self._build_portfolio_snapshots_table,
            ),
        )
        if backend is None:
            directory = Path(directory)
            for filename, schema, build in specs:
                self._write_chunked(
                    partial(
                        require_recording_io().open_timeline_writer,
                        schema,
                        build,
                        directory / filename,
                    )
                )
        else:
            prefix = str(directory)
            for filename, schema, build in specs:
                self._write_chunked(
                    partial(BufferTimelineWriter, schema, build, backend, f"{prefix}/{filename}")
                )

        logger.info(
            "Timeline saved to %s (%d bars, %d signals, %d trades)",
            directory,
            len(self._snapshots),
            sum(len(s.signals_generated) + len(s.signals_suppressed) for s in self._snapshots),
            sum(len(s.trades_filled) for s in self._snapshots),
        )

    @classmethod
    def from_parquet(
        cls,
        directory: Path,
        backend: Optional["StorageBackend"] = None,
    ) -> "BacktestTimeline":
        """Load timeline from a multi-file Parquet directory."""
        if backend is None:
            directory = Path(directory)
            equity_table = pq.read_table(directory / "equity_curve.parquet")
            signals_table = pq.read_table(directory / "signals.parquet")
            trades_table = pq.read_table(directory / "trades.parquet")
            portfolio_table = pq.read_table(directory / "portfolio_snapshots.parquet")
        else:
            prefix = str(directory)
            equity_table = pq.read_table(
                pa.BufferReader(backend.read_bytes(f"{prefix}/equity_curve.parquet"))
            )
            signals_table = pq.read_table(
                pa.BufferReader(backend.read_bytes(f"{prefix}/signals.parquet"))
            )
            trades_table = pq.read_table(
                pa.BufferReader(backend.read_bytes(f"{prefix}/trades.parquet"))
            )
            portfolio_table = pq.read_table(
                pa.BufferReader(backend.read_bytes(f"{prefix}/portfolio_snapshots.parquet"))
            )

        return cls._reconstruct_from_tables(
            equity_table,
            signals_table,
            trades_table,
            portfolio_table,
        )

    # These four are delegations on purpose. ``tests/v3/backtest/
    # test_backtest_timeline_streaming.py`` monkeypatches
    # ``BacktestTimeline._build_portfolio_snapshots_table`` and asserts the spy
    # sees only chunk-sized slices; keeping the methods keeps that row-group
    # bound observable while the encoding itself lives in one shared place.

    def _build_equity_curve_table(
        self, snapshots: Optional[Sequence[BarSnapshot]] = None
    ) -> pa.Table:
        return build_equity_curve_table(self._snapshots if snapshots is None else snapshots)

    def _build_signals_table(self, snapshots: Optional[Sequence[BarSnapshot]] = None) -> pa.Table:
        return build_signals_table(self._snapshots if snapshots is None else snapshots)

    def _build_trades_table(self, snapshots: Optional[Sequence[BarSnapshot]] = None) -> pa.Table:
        return build_trades_table(self._snapshots if snapshots is None else snapshots)

    def _build_portfolio_snapshots_table(
        self, snapshots: Optional[Sequence[BarSnapshot]] = None
    ) -> pa.Table:
        return build_portfolio_snapshots_table(self._snapshots if snapshots is None else snapshots)

    def _write_chunked(
        self,
        writer_factory: Callable[[], TimelineWriter],
    ) -> None:
        """Write one Parquet file as bounded row-group chunks.

        ``build`` is passed as a bound method so monkeypatching the builder still sees every chunk.
        """
        publish_timeline_writers(
            [writer_factory], chunk_snapshots(self._snapshots, TIMELINE_ROW_GROUP_SNAPSHOTS)
        )

    @staticmethod
    def _group_signals_by_bar(signals_table: pa.Table) -> dict:
        """Group signal rows by bar_index into generated / suppressed / reasons."""
        signals_by_bar: dict = {}
        for i in range(signals_table.num_rows):
            bar_idx = signals_table.column("bar_index")[i].as_py()
            if bar_idx not in signals_by_bar:
                signals_by_bar[bar_idx] = {"generated": [], "suppressed": [], "reasons": []}

            signal_data = {
                "signal_id": signals_table.column("signal_id")[i].as_py(),
                "signal_type": signals_table.column("signal_type")[i].as_py(),
                "instrument_id": signals_table.column("instrument_id")[i].as_py(),
                "value": Decimal(str(signals_table.column("value")[i].as_py())),
                "confidence": signals_table.column("confidence")[i].as_py(),
                "order_type": signals_table.column("order_type")[i].as_py(),
                "timestamp": signals_table.column("timestamp")[i].as_py(),
            }
            is_suppressed = signals_table.column("is_suppressed")[i].as_py()
            reason = signals_table.column("suppression_reason")[i].as_py()

            if is_suppressed:
                signals_by_bar[bar_idx]["suppressed"].append(signal_data)
                signals_by_bar[bar_idx]["reasons"].append(reason or "")
            else:
                signals_by_bar[bar_idx]["generated"].append(signal_data)
        return signals_by_bar

    @staticmethod
    def _group_trades_by_bar(trades_table: pa.Table) -> dict:
        """Group trade rows by bar_index."""
        trades_by_bar: dict = {}
        for i in range(trades_table.num_rows):
            bar_idx = trades_table.column("bar_index")[i].as_py()
            if bar_idx not in trades_by_bar:
                trades_by_bar[bar_idx] = []
            trades_by_bar[bar_idx].append(
                {
                    "trade_id": trades_table.column("trade_id")[i].as_py(),
                    "instrument_id": trades_table.column("instrument_id")[i].as_py(),
                    "timestamp": trades_table.column("timestamp")[i].as_py(),
                    "quantity": Decimal(str(trades_table.column("quantity")[i].as_py())),
                    "price": Decimal(str(trades_table.column("price")[i].as_py())),
                    "fees": Decimal(str(trades_table.column("fees")[i].as_py())),
                }
            )
        return trades_by_bar

    @staticmethod
    def _group_portfolio_by_bar(portfolio_table: pa.Table) -> dict:
        """Rebuild one Portfolio per bar_index from the portfolio snapshot rows."""

        portfolio_by_bar: dict = {}
        for i in range(portfolio_table.num_rows):
            bar_idx = portfolio_table.column("bar_index")[i].as_py()
            positions_raw = portfolio_table.column("positions")[i].as_py()
            positions_dict = {}
            for pos_data in positions_raw:
                inst_id = pos_data["instrument_id"]
                qty = Decimal(str(pos_data["quantity"]))
                entry_px = Decimal(str(pos_data["entry_price"]))
                current_px = Decimal(str(pos_data["current_price"]))
                unrealized = qty * (current_px - entry_px)
                positions_dict[inst_id] = Position(
                    instrument_id=inst_id,
                    quantity=qty,
                    entry_price=entry_px,
                    current_price=current_px,
                    unrealized_pnl=unrealized,
                )

            ts = portfolio_table.column("timestamp")[i].as_py()
            cash = Decimal(str(portfolio_table.column("cash")[i].as_py()))
            portfolio_by_bar[bar_idx] = Portfolio(
                timestamp=ts,
                cash=cash,
                positions=positions_dict,
            )
        return portfolio_by_bar

    @classmethod
    def _reconstruct_from_tables(
        cls,
        equity_table: pa.Table,
        signals_table: pa.Table,
        trades_table: pa.Table,
        portfolio_table: pa.Table,
    ) -> "BacktestTimeline":
        """Reconstruct timeline from Parquet tables."""

        # Build lookup dicts keyed by bar_index
        equity_by_bar = {}
        for i in range(equity_table.num_rows):
            bar_idx = equity_table.column("bar_index")[i].as_py()
            equity_by_bar[bar_idx] = {
                "timestamp": equity_table.column("timestamp")[i].as_py(),
                "equity": Decimal(str(equity_table.column("equity")[i].as_py())),
                "cash": Decimal(str(equity_table.column("cash")[i].as_py())),
                "is_warmup": equity_table.column("is_warmup")[i].as_py(),
            }

        signals_by_bar = cls._group_signals_by_bar(signals_table)
        trades_by_bar = cls._group_trades_by_bar(trades_table)
        portfolio_by_bar = cls._group_portfolio_by_bar(portfolio_table)

        # Reconstruct BarSnapshots
        snapshots: List[BarSnapshot] = []
        for bar_idx in sorted(equity_by_bar.keys()):
            eq = equity_by_bar[bar_idx]
            ts = eq["timestamp"]

            generated_signals = []
            suppressed_signals = []
            suppression_reasons = []
            sig_data = signals_by_bar.get(
                bar_idx, {"generated": [], "suppressed": [], "reasons": []}
            )

            for sd in sig_data["generated"]:
                generated_signals.append(
                    Signal(
                        signal_id=sd["signal_id"],
                        strategy_id="reconstructed",
                        instrument_id=sd["instrument_id"],
                        timestamp=sd["timestamp"],
                        signal_type=SignalType(sd["signal_type"]),
                        value=sd["value"],
                        confidence=sd["confidence"],
                        order_type=SignalOrderType(sd["order_type"]),
                    )
                )

            for sd in sig_data["suppressed"]:
                suppressed_signals.append(
                    Signal(
                        signal_id=sd["signal_id"],
                        strategy_id="reconstructed",
                        instrument_id=sd["instrument_id"],
                        timestamp=sd["timestamp"],
                        signal_type=SignalType(sd["signal_type"]),
                        value=sd["value"],
                        confidence=sd["confidence"],
                        order_type=SignalOrderType(sd["order_type"]),
                    )
                )
            suppression_reasons = sig_data["reasons"]

            trade_objects = []
            for td in trades_by_bar.get(bar_idx, []):
                trade_objects.append(
                    Trade(
                        trade_id=td["trade_id"],
                        instrument_id=td["instrument_id"],
                        timestamp=td["timestamp"],
                        quantity=td["quantity"],
                        price=td["price"],
                        fees=td["fees"],
                    )
                )

            portfolio = portfolio_by_bar.get(
                bar_idx,
                Portfolio(
                    timestamp=ts,
                    cash=eq["cash"],
                    positions={},
                ),
            )

            placeholder_bar = Bar(
                instrument_id="reconstructed:placeholder",
                timestamp=ts,
                frequency=Frequency.H_1,
                open=0.0,
                high=0.0,
                low=0.0,
                close=0.0,
                volume=0.0,
                trade_count=0,
            )

            snapshots.append(
                BarSnapshot(
                    timestamp=ts,
                    bar_index=bar_idx,
                    bar=placeholder_bar,
                    signals_generated=generated_signals,
                    signals_suppressed=suppressed_signals,
                    suppression_reasons=suppression_reasons,
                    trades_filled=trade_objects,
                    pending_orders=[],
                    orders_expired=[],
                    portfolio=portfolio,
                    equity=eq["equity"],
                    is_warmup=eq["is_warmup"],
                )
            )

        return cls(snapshots)
