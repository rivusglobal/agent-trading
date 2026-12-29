"""Persistent state for live-trading crash recovery: the trade log, which is the whole book, the
pending, in-flight and customer order files, a disk-space circuit breaker and a multi-process
exclusive lock.
"""

import fcntl
import json
import logging
import os
import shutil
import tempfile
import threading
from collections import Counter
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Collection, Dict, List, Mapping, Optional, Tuple, Union

from rivus.core.contracts.portfolio import (
    Portfolio,
    Trade,
    is_funding_line,
    is_split_cash_in_lieu_line,
)
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.trading.live.constant import (
    PENDING_ORDERS_CHECKPOINT_READ_VERSIONS,
    PENDING_ORDERS_CHECKPOINT_REMEDY,
    PENDING_ORDERS_CHECKPOINT_WRITE_VERSION,
    SNAPSHOT_CORRUPTION_ERRORS,
    STRATEGY_STATE_FILE_NAME,
    STRATEGY_STATE_SCHEMA_VERSION,
    WAL_LINE_CORRUPTION_ERRORS,
)
from rivus.core.trading.live.state_records import (
    DecimalEncoder,
    DiskSpaceError,
    InFlightOrder,
    StateCorruptionError,
    StateManagerLockError,
    WalCorruptionError,
    WalSplitEvent,
    deserialize_trade,
    deserialize_wal_event,
    persisted_decimal,
    serialize_portfolio,
    serialize_split,
    serialize_trade,
    validate_persistable_trade,
)

logger = logging.getLogger(__name__)

_UNLOGGED_FILLS = "unlogged_fills"


def _optional_decimal_text(value: Optional[Decimal], field: str) -> Optional[str]:
    return None if value is None else persisted_decimal(value, field)


def _optional_decimal(text: Optional[str]) -> Optional[Decimal]:
    return None if text is None else Decimal(text)


def _optional_time(text: Optional[str]) -> Optional[datetime]:
    return None if text is None else datetime.fromisoformat(text)


class StateManager:
    """Manages persistent state for crash recovery.

    Files under ``storage_path``: ``trades.wal`` (append-only, one JSON per line),
    ``pending_orders.json``, ``inflight_orders.json``, ``customer_orders.json`` and
    ``.state_manager.lock`` (fcntl exclusive lock). Files and the directory are fsynced. The log is
    the whole book: a ``latest_snapshot.json`` next to it is written but never read.
    """

    def __init__(
        self,
        storage_path: Path,
        min_disk_space_mb: int = 100,
        max_wal_corruption_ratio: float = 0.1,
    ):
        """Initialize state manager."""
        self.storage_path = Path(storage_path)
        self.min_disk_space_mb = min_disk_space_mb
        self.max_wal_corruption_ratio = max_wal_corruption_ratio

        self._disk_failure_count = 0
        self._circuit_breaker_threshold = 3

        # Corruption tracking
        self.corrupted_wal_line_count = 0

        self._unlogged_fills: Dict[Tuple[str, str, datetime], Dict[str, object]] = {}

        # Thread safety
        self._wal_lock = threading.Lock()
        self._snapshot_lock = threading.Lock()
        self._inflight_lock = threading.Lock()
        self._pending_orders_lock = threading.Lock()
        self._protective_exits_lock = threading.Lock()
        self._strategy_state_lock = threading.Lock()

        # Create directories
        self.storage_path.mkdir(parents=True, exist_ok=True)
        (self.storage_path / "snapshots").mkdir(exist_ok=True)

        # Multi-process exclusive lock (CRITICAL FIX #5)
        self._lock_file: Optional[int] = None
        self._acquire_exclusive_lock()

        logger.info(
            f"StateManager initialized: storage_path={self.storage_path}, "
            f"min_disk_space_mb={min_disk_space_mb}"
        )

    def __enter__(self) -> "StateManager":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit - releases lock."""
        self.close()

    @property
    def circuit_breaker_open(self) -> bool:
        """Check if circuit breaker is open due to disk failures."""
        return self._disk_failure_count >= self._circuit_breaker_threshold

    @property
    def _wal_path(self) -> Path:
        """Path to the write-ahead log file."""
        return self.storage_path / "trades.wal"

    @property
    def _latest_snapshot_path(self) -> Path:
        """Path to the latest snapshot file."""
        return self.storage_path / "latest_snapshot.json"

    @property
    def _snapshots_dir(self) -> Path:
        """Path to the snapshots directory."""
        return self.storage_path / "snapshots"

    @property
    def _lock_path(self) -> Path:
        """Path to the lock file."""
        return self.storage_path / ".state_manager.lock"

    @property
    def _inflight_orders_path(self) -> Path:
        """Path to the in-flight (engine order id -> venue submission) map."""
        return self.storage_path / "inflight_orders.json"

    @property
    def _customer_orders_path(self) -> Path:
        """Path to the record of the account owner's orders left resting at the venue."""
        return self.storage_path / "customer_orders.json"

    @property
    def _pending_orders_path(self) -> Path:
        """Path to the persisted ``PendingOrderQueue`` snapshot (WORKSTREAM F6)."""
        return self.storage_path / "pending_orders.json"

    @property
    def _protective_exits_path(self) -> Path:
        """Path to the persisted ``ProtectiveExitEvaluator`` snapshot."""
        return self.storage_path / "protective_exits.json"

    @property
    def _strategy_state_path(self) -> Path:
        """Path to the persisted strategy runtime state snapshot."""
        return self.storage_path / STRATEGY_STATE_FILE_NAME

    def _acquire_exclusive_lock(self) -> None:
        """Acquire exclusive lock on storage path.

        Raises:
            StateManagerLockError: If another instance holds the lock
        """
        try:
            self._lock_file = os.open(
                str(self._lock_path),
                os.O_CREAT | os.O_RDWR,
            )
            fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Write PID to lock file for debugging
            os.ftruncate(self._lock_file, 0)
            os.write(self._lock_file, str(os.getpid()).encode())
            os.fsync(self._lock_file)
        except (OSError, IOError) as e:
            if self._lock_file is not None:
                os.close(self._lock_file)
                self._lock_file = None
            raise StateManagerLockError(
                f"Cannot acquire exclusive lock on {self._lock_path}. "
                f"Another instance may be running: {e}"
            ) from e

    def _release_exclusive_lock(self) -> None:
        """Release exclusive lock on storage path; closing the descriptor drops the flock."""
        if self._lock_file is not None:
            descriptor, self._lock_file = self._lock_file, None
            os.close(descriptor)

    def _check_disk_space(self) -> None:
        """Check available disk space before write operations."""
        if self.circuit_breaker_open:
            raise DiskSpaceError(
                f"Circuit breaker open after {self._disk_failure_count} disk failures. "
                "Refusing all write operations."
            )

        try:
            usage = shutil.disk_usage(str(self.storage_path))
            available_mb = usage.free / (1024 * 1024)

            if available_mb < self.min_disk_space_mb:
                self._disk_failure_count += 1
                raise DiskSpaceError(
                    f"Insufficient disk space: {available_mb:.1f} MB available, "
                    f"{self.min_disk_space_mb} MB required. "
                    f"Failure count: {self._disk_failure_count}"
                )
        except DiskSpaceError:
            raise
        except OSError as e:
            self._disk_failure_count += 1
            raise DiskSpaceError(f"Failed to check disk space: {e}") from e

    def _fsync_directory(self, dir_path: Path) -> None:
        """
        Fsync directory to ensure rename durability.

        CRITICAL FIX #4: Directory must be fsynced after rename
        to ensure the metadata change is persisted.
        """
        dir_fd = os.open(str(dir_path), os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

    def close(self) -> None:
        """
        Close the StateManager and release resources.

        Must be called when done with the StateManager to release
        the exclusive lock.
        """
        self._release_exclusive_lock()
        logger.info("StateManager closed")

    def hold_fills(self, fills: List[Trade]) -> None:
        """Carry ``fills`` in the pending-order file until ``save_trade`` has logged each one.

        The next snapshot both drops their orders and records them, in one atomic write.
        """
        serialized = [
            ((fill.trade_id, fill.instrument_id, fill.timestamp), serialize_trade(fill))
            for fill in fills
        ]
        if not serialized:
            return
        with self._pending_orders_lock:
            for key, payload in serialized:
                self._unlogged_fills[key] = payload

    def validate_trade(self, trade: Trade) -> None:
        """Raise ``UnpersistableValueError`` if ``save_trade`` would refuse this fill.

        The engine calls this BEFORE it applies the fill to the book, so a refused fill never
        mutates in-memory state that the WAL cannot represent.
        """
        validate_persistable_trade(trade)

    def _append_wal_record(self, payload: Mapping[str, object]) -> None:
        """Append one JSON record atomically to ``trades.wal``."""
        self._check_disk_space()
        line_json = json.dumps(payload, cls=DecimalEncoder)
        with self._wal_lock:
            # Append to WAL file. A crash mid-append can leave a torn last line
            # with no newline; start a new line first so this acknowledged record
            # is not glued onto it (recover() would skip the merged line). The
            # last byte is read on every append, not cached: an external
            # truncation can change the tail between appends.
            record = (line_json + "\n").encode()
            with open(self._wal_path, "ab+") as f:
                if f.seek(0, os.SEEK_END) > 0:
                    f.seek(-1, os.SEEK_END)
                    if f.read(1) != b"\n":
                        record = b"\n" + record
                f.write(record)
                f.flush()
                os.fsync(f.fileno())

    def save_trade(self, trade: Trade) -> None:
        """Append trade to write-ahead log atomically.

        Uses file locking for thread safety and atomic append.
        """
        self._append_wal_record(serialize_trade(trade))
        with self._pending_orders_lock:
            self._unlogged_fills.pop((trade.trade_id, trade.instrument_id, trade.timestamp), None)
        logger.debug(f"Trade saved to WAL: {trade.trade_id}")

    def save_split(self, instrument_id: str, ratio: Decimal, timestamp: datetime) -> None:
        """Append a stock-split adjustment chronologically to ``trades.wal``."""
        self._append_wal_record(serialize_split(instrument_id, ratio, timestamp))
        logger.debug("Split saved to WAL: %s ratio=%s", instrument_id, ratio)

    def save_portfolio_snapshot(self, portfolio: Portfolio) -> None:
        """Save full portfolio state snapshot."""
        # CRITICAL FIX #2: Check disk space before write
        self._check_disk_space()

        portfolio_data = serialize_portfolio(portfolio)

        with self._snapshot_lock:
            # Generate timestamp-based filename
            ts_str = portfolio.timestamp.strftime("%Y%m%d_%H%M%S_%f")
            snapshot_filename = f"portfolio_{ts_str}.json"
            snapshot_path = self._snapshots_dir / snapshot_filename

            # Atomic write to snapshot file
            self._atomic_write_json(snapshot_path, portfolio_data)

            # Update latest snapshot
            self._atomic_write_json(self._latest_snapshot_path, portfolio_data)

        logger.info(f"Portfolio state saved: {snapshot_filename}")

    def _checked_wal_events(self) -> List[Union[Trade, WalSplitEvent]]:
        events, corrupted_count, total_lines = self._load_wal_events_with_stats()
        self.corrupted_wal_line_count = corrupted_count

        if total_lines > 0 and corrupted_count > 0:
            corruption_ratio = corrupted_count / total_lines
            if corruption_ratio > self.max_wal_corruption_ratio:
                raise WalCorruptionError(
                    f"WAL corruption ratio {corruption_ratio:.1%} exceeds "
                    f"threshold {self.max_wal_corruption_ratio:.1%}. "
                    f"{corrupted_count} corrupted lines out of {total_lines} total."
                )
        return events

    def recover_wal_events(self) -> List[Union[Trade, WalSplitEvent]]:
        """Every readable trade and stock split in ``trades.wal``, in write order."""
        return self._checked_wal_events()

    def recover(self) -> Tuple[Optional[Portfolio], List[Trade]]:
        """The whole trade log in the order it was written, which is the order the book took the
        fills. The first element is always ``None``: a saved book cannot say which fills it already
        holds, because a venue stamps a fill earlier or later than the bar the book was saved at."""
        trades = [e for e in self._checked_wal_events() if isinstance(e, Trade)]
        return None, trades

    def get_trade_history(
        self,
        since: Optional[datetime] = None,
        limit: Optional[int] = None,
    ) -> List[Trade]:
        """Get fills from the WAL, optionally filtered. Funding lines are not fills."""
        events, _, _ = self._load_wal_events_with_stats()
        trades = [
            e
            for e in events
            if isinstance(e, Trade) and not is_funding_line(e) and not is_split_cash_in_lieu_line(e)
        ]

        # Sort by timestamp
        trades.sort(key=lambda t: t.timestamp)

        # Filter by since
        if since is not None:
            trades = [t for t in trades if t.timestamp >= since]

        # Apply limit (take most recent)
        if limit is not None and len(trades) > limit:
            trades = trades[-limit:]

        return trades

    def get_funding_lines(self) -> List[Trade]:
        """The funding charges in the WAL, oldest first."""
        events, _, _ = self._load_wal_events_with_stats()
        lines = [e for e in events if isinstance(e, Trade) and is_funding_line(e)]
        return sorted(lines, key=lambda t: t.timestamp)

    def record_inflight_order(self, engine_order_id: str, order: InFlightOrder) -> None:
        """Persist that ``engine_order_id``'s venue submission is in flight.

        Call BEFORE the place-order request is sent, so a crash before the acknowledgement leaves a
        record to look up at the venue; ``clear_inflight_order`` once the submission resolves.
        The newest order has the engine order id as its key. An earlier one of the same engine
        order that is not cleared yet moves to its own client order id.
        """
        self._check_disk_space()
        with self._inflight_lock:
            orders = self._read_inflight_orders_raw()
            earlier = orders.get(engine_order_id)
            if earlier is not None and earlier["client_order_id"] != order.client_order_id:
                orders[earlier["client_order_id"]] = {**earlier, "engine_order_id": engine_order_id}
            orders[engine_order_id] = {
                "client_order_id": order.client_order_id,
                "instrument_id": order.instrument_id,
                "side": order.side,
                "quantity": persisted_decimal(order.quantity, "quantity"),
                "reduce_only": order.reduce_only,
                **({"is_stop_exit": True} if order.is_stop_exit else {}),
                "sent_at": None if order.sent_at is None else order.sent_at.isoformat(),
                "limit_price": _optional_decimal_text(order.limit_price, "limit_price"),
                "attempt": order.attempt,
                "position_before": _optional_decimal_text(order.position_before, "position_before"),
                "exchange_order_id": order.exchange_order_id,
                "outside_book": _optional_decimal_text(order.outside_book, "outside_book"),
            }
            self._atomic_write_json(self._inflight_orders_path, orders)

    def name_inflight_order(self, client_order_id: str, exchange_order_id: str) -> None:
        """Add the exchange's own order number to the record of ``client_order_id``."""
        with self._inflight_lock:
            orders = self._read_inflight_orders_raw()
            for row in orders.values():
                if row["client_order_id"] == client_order_id:
                    row["exchange_order_id"] = exchange_order_id
                    self._atomic_write_json(self._inflight_orders_path, orders)
                    return

    def clear_inflight_order(self, client_order_id: str) -> None:
        """Remove the record of the order sent as ``client_order_id``."""
        with self._inflight_lock:
            orders = self._read_inflight_orders_raw()
            left = {
                key: row for key, row in orders.items() if row["client_order_id"] != client_order_id
            }
            if len(left) != len(orders):
                self._atomic_write_json(self._inflight_orders_path, left)

    def recover_inflight_orders(self) -> Dict[str, InFlightOrder]:
        """Every in-flight order record left behind for startup adoption.

        Read fresh from disk (not a cache) — the point is recovering what a
        PREVIOUS process (possibly this one, before a crash) persisted, which
        a brand-new ``StateManager`` instance has never written itself.
        """
        with self._inflight_lock:
            raw = self._read_inflight_orders_raw()
        return {
            engine_order_id: InFlightOrder(
                client_order_id=row["client_order_id"],
                instrument_id=row["instrument_id"],
                side=row["side"],
                quantity=Decimal(row["quantity"]),
                reduce_only=bool(row["reduce_only"]),
                is_stop_exit=bool(row["is_stop_exit"]) if "is_stop_exit" in row else False,
                sent_at=_optional_time(row.get("sent_at")),
                limit_price=_optional_decimal(row.get("limit_price")),
                attempt=int(row.get("attempt", 0)),
                position_before=_optional_decimal(row.get("position_before")),
                exchange_order_id=row.get("exchange_order_id"),
                engine_order_id=row.get("engine_order_id"),
                outside_book=_optional_decimal(row.get("outside_book")),
            )
            for engine_order_id, row in raw.items()
        }

    def save_loss_guard_state(self, state: dict[str, object]) -> None:
        """Persist what a restart must not forget about the loss limits."""
        self._check_disk_space()
        with self._pending_orders_lock:
            self._atomic_write_json(self._pending_orders_path.with_name("loss_guard.json"), state)
            # Written second, so its presence means the state file existed.
            self._pending_orders_path.with_name("loss_guard.saved").touch()

    def loss_guard_was_saved(self) -> bool:
        return self._pending_orders_path.with_name("loss_guard.saved").exists()

    def recover_loss_guard_state(self) -> Optional[dict[str, JsonValue]]:
        """The saved loss-limit state, or ``None`` if never written; unreadable raises."""
        path = self._pending_orders_path.with_name("loss_guard.json")
        with self._pending_orders_lock:
            if not path.exists():
                return None
            try:
                state = json.loads(path.read_text())
            except SNAPSHOT_CORRUPTION_ERRORS as e:
                raise StateCorruptionError(f"Corrupted {path}: {e}. Refusing to start.") from e
        if not isinstance(state, dict):
            raise StateCorruptionError(f"Corrupted {path}: not an object. Refusing to start.")
        return state

    def save_customer_orders(self, exchange_order_ids: Collection[str]) -> None:
        """Record that the engine started, and the customer's own orders it left resting."""
        self._check_disk_space()
        self._atomic_write_json(
            self._customer_orders_path, {"exchange_order_ids": sorted(exchange_order_ids)}
        )

    def recover_customer_orders(self) -> Optional[frozenset[str]]:
        """The orders the last start left resting, or ``None`` when this engine never ran: no
        record of a start, no trade log and no order file.

        Raises:
            StateCorruptionError: the file cannot be read as such a record.
        """
        if not self._customer_orders_path.exists():
            ran = (self._wal_path, self._inflight_orders_path, self._pending_orders_path)
            return frozenset() if any(path.exists() for path in ran) else None
        try:
            with open(self._customer_orders_path, "r") as f:
                return frozenset(json.load(f)["exchange_order_ids"])
        except SNAPSHOT_CORRUPTION_ERRORS as e:
            raise StateCorruptionError(
                f"Corrupted {self._customer_orders_path}: {e}. It names the orders of the account "
                "owner that this engine must leave alone. Fix the file, or delete it if the "
                "engine has a trade log."
            ) from e

    def save_pending_orders_snapshot(self, snapshot: dict[str, object]) -> None:
        """Persist ``PendingOrderQueue.export_checkpoint_state()``.

        Written atomically after every queue mutation, so a recovered venue order is
        re-added to the queue after a restart (``recover_pending_orders``) instead of
        surviving only as unreachable in-flight bookkeeping.
        """
        self._check_disk_space()
        with self._pending_orders_lock:
            payload = (
                {**snapshot, _UNLOGGED_FILLS: list(self._unlogged_fills.values())}
                if self._unlogged_fills
                else snapshot
            )
            self._atomic_write_json(self._pending_orders_path, payload)

    def recover_pending_orders(self) -> Optional[dict[str, JsonValue]]:
        """The persisted ``PendingOrderQueue`` snapshot, or ``None`` if never written.

        First appends to the trade log any fill the file carries that a crash kept out of it, so
        call this before ``recover``.

        An unparseable file is corruption, not an empty queue. The schema version is checked
        here too, so a refusal (an image rollback meeting a newer file) names the file.

        Raises:
            StateCorruptionError: Invalid JSON, or a schema_version this image cannot read.
        """
        with self._pending_orders_lock:
            if not self._pending_orders_path.exists():
                return None
            try:
                with open(self._pending_orders_path, "r") as f:
                    snapshot = json.load(f)
                if not isinstance(snapshot, dict):
                    raise TypeError("pending-orders file is not an object")
                unlogged = [deserialize_trade(row) for row in snapshot.pop(_UNLOGGED_FILLS, [])]
            except SNAPSHOT_CORRUPTION_ERRORS as e:
                raise StateCorruptionError(
                    f"Corrupted {self._pending_orders_path}: {e}. Refusing to silently "
                    "drop the persisted pending-order queue -- fix the file. Never delete "
                    "a non-empty pending-order file: that orphans its pending orders and "
                    "their venue submissions (WORKSTREAM F5/F6)."
                ) from e
        version = snapshot.get("schema_version") if isinstance(snapshot, dict) else None
        if version not in PENDING_ORDERS_CHECKPOINT_READ_VERSIONS:
            raise StateCorruptionError(
                f"{self._pending_orders_path} has pending-order checkpoint schema_version "
                f"{version!r}; this image reads {sorted(PENDING_ORDERS_CHECKPOINT_READ_VERSIONS)} "
                f"and writes {PENDING_ORDERS_CHECKPOINT_WRITE_VERSION}. Refusing to start "
                f"rather than drop the persisted pending-order queue. "
                f"{PENDING_ORDERS_CHECKPOINT_REMEDY}"
            )
        if unlogged:
            logged = {
                (t.trade_id, t.instrument_id, t.timestamp)
                for t in self._load_wal_events_with_stats()[0]
                if isinstance(t, Trade)
            }
            for fill in unlogged:
                if (fill.trade_id, fill.instrument_id, fill.timestamp) not in logged:
                    logger.warning("unlogged_fill_recovered", extra={"trade_id": fill.trade_id})
                    self.save_trade(fill)
            with self._pending_orders_lock:
                self._atomic_write_json(self._pending_orders_path, snapshot)
        return snapshot

    def save_protective_exits_snapshot(self, snapshot: dict[str, object]) -> None:
        """Persist ``ProtectiveExitEvaluator.export_checkpoint_state()`` atomically."""
        self._check_disk_space()
        with self._protective_exits_lock:
            self._atomic_write_json(self._protective_exits_path, snapshot)

    def recover_protective_exits(self) -> Optional[dict[str, JsonValue]]:
        """The persisted protective-exit snapshot, or ``None`` if never written."""
        with self._protective_exits_lock:
            if not self._protective_exits_path.exists():
                return None
            try:
                with open(self._protective_exits_path, "r") as f:
                    snapshot = json.load(f)
                if not isinstance(snapshot, dict):
                    raise TypeError("protective-exits file is not an object")
            except SNAPSHOT_CORRUPTION_ERRORS as e:
                raise StateCorruptionError(
                    f"Corrupted {self._protective_exits_path}: {e}. Refusing to silently "
                    "drop persisted protective-exit state."
                ) from e
        return snapshot

    def save_strategy_state(self, snapshot: dict[str, object]) -> None:
        """Persist the strategy's runtime state atomically across restarts."""
        self._check_disk_space()
        with self._strategy_state_lock:
            self._atomic_write_json(self._strategy_state_path, snapshot)

    def recover_strategy_state(self) -> Optional[dict[str, JsonValue]]:
        """The persisted strategy runtime state snapshot, or ``None`` if never written.

        Raises:
            StateCorruptionError: Invalid JSON, non-object payload, or unsupported schema version.
        """
        with self._strategy_state_lock:
            if not self._strategy_state_path.exists():
                return None
            try:
                with open(self._strategy_state_path, "r") as f:
                    snapshot = json.load(f)
                if not isinstance(snapshot, dict):
                    raise TypeError("strategy-state file is not an object")
            except SNAPSHOT_CORRUPTION_ERRORS as e:
                raise StateCorruptionError(
                    f"Corrupted {self._strategy_state_path}: {e}. Refusing to silently "
                    "drop persisted strategy schedule/memory -- fix or remove the file."
                ) from e
        version = snapshot.get("schema_version")
        if version != STRATEGY_STATE_SCHEMA_VERSION:
            raise StateCorruptionError(
                f"{self._strategy_state_path} has strategy-state schema_version {version!r}; "
                f"expected {STRATEGY_STATE_SCHEMA_VERSION}. Refusing to silently drop "
                "persisted strategy schedule/memory."
            )
        return snapshot

    def _read_inflight_orders_raw(self) -> Dict[str, Any]:
        """The persisted in-flight-order map, or ``{}`` if the file is absent.

        An unparseable file raises: treating it as empty would drop recovery records for
        orders that may still be live at the venue.

        Raises:
            StateCorruptionError: If the file exists but is not valid JSON.
        """
        if not self._inflight_orders_path.exists():
            return {}
        try:
            with open(self._inflight_orders_path, "r") as f:
                orders = json.load(f)
            if not isinstance(orders, dict):
                raise TypeError("in-flight orders file is not an object")
        except SNAPSHOT_CORRUPTION_ERRORS as e:
            raise StateCorruptionError(
                f"Corrupted {self._inflight_orders_path}: {e}. Refusing to silently "
                "drop in-flight order recovery records -- fix or remove the file."
            ) from e
        return orders

    def _atomic_write_json(self, path: Path, data: Dict[str, Any]) -> None:
        """Write JSON data atomically using temp file + rename pattern."""
        # Write to temporary file in same directory
        dir_path = path.parent
        fd = None
        temp_path = None

        try:
            fd, temp_path = tempfile.mkstemp(dir=str(dir_path), suffix=".tmp")

            # CRITICAL FIX #3: Handle fdopen failure by closing fd first
            try:
                f = os.fdopen(fd, "w")
                fd = None  # fd is now owned by file object
            except OSError:
                # fdopen failed, fd is still valid, close it
                if fd is not None:
                    os.close(fd)
                raise

            try:
                json.dump(data, f, cls=DecimalEncoder, indent=2)
                f.flush()
                os.fsync(f.fileno())
            finally:
                f.close()

            # Atomic rename
            os.replace(temp_path, path)

            # CRITICAL FIX #4: Fsync directory to ensure rename durability
            self._fsync_directory(dir_path)

            temp_path = None  # Successfully renamed, don't clean up

        except Exception:
            # Clean up temp file on failure
            if temp_path is not None and os.path.exists(temp_path):
                os.unlink(temp_path)
            raise

    def _load_wal_events_with_stats(self) -> Tuple[List[Union[Trade, WalSplitEvent]], int, int]:
        """Every readable trade/split in the WAL, the count of skipped lines, and the line count."""
        events: List[Union[Trade, WalSplitEvent]] = []
        total_lines = 0
        skipped_by_class: Counter[str] = Counter()

        if not self._wal_path.exists():
            return events, 0, total_lines

        # Binary read: a non-UTF-8 line fails inside json.loads (UnicodeDecodeError)
        # and is skipped like any other corrupt line, instead of aborting the loop.
        with open(self._wal_path, "rb") as f:
            for line_num, raw_line in enumerate(f, 1):
                line = raw_line.strip()
                if not line:
                    continue

                total_lines += 1

                try:
                    data = json.loads(line)
                    events.append(deserialize_wal_event(data))
                except WAL_LINE_CORRUPTION_ERRORS as e:
                    error_class = stored_class_name(e)
                    skipped_by_class[error_class] += 1
                    # Line number and class only: the line text and the exception
                    # message can carry tenant/vendor text.
                    logger.warning(
                        "wal_replay_line_skipped",
                        extra={"wal_line": line_num, "error_class": error_class},
                    )
                    continue

        skipped_count = skipped_by_class.total()
        if skipped_count:
            logger.warning(
                "wal_replay_lines_skipped",
                extra={
                    "skipped_count": skipped_count,
                    "total_lines": total_lines,
                    "skipped_by_class": dict(skipped_by_class),
                },
            )
        return events, skipped_count, total_lines
