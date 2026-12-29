"""Owns one run's sinks and its spill directory."""

import logging
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Set

from rivus.core.backtesting.bar_snapshot import BarSnapshot
from rivus.core.trading.recording.bounded_memory_recording_sink import BoundedMemoryRecordingSink
from rivus.core.trading.recording.codec import RecordingCodec
from rivus.core.trading.recording.io import require_recording_io
from rivus.core.trading.recording.memory_recording_sink import MemoryRecordingSink
from rivus.core.trading.recording.parquet_recording_sink import ParquetRecordingSink
from rivus.core.trading.recording.portfolio_snapshot_spill_codec import PortfolioSnapshotSpillCodec
from rivus.core.trading.recording.recorded_stream import RecordedStream
from rivus.core.trading.recording.score_spill_codec import ScoreSpillCodec
from rivus.core.trading.recording.sink import RecordingSink
from rivus.core.trading.recording.timeline_spill_codec import TimelineSpillCodec
from rivus.core.trading.recording.types import (
    PortfolioSnapshotRow,
    RecordedStreamKind,
    RecordingConfig,
    RecordingMode,
    RecordingStats,
    ScoreRow,
)

logger = logging.getLogger(__name__)

_DISCARDED_ERROR = (
    "RunRecorder was discarded by TradingEngine.stop(); its rows are released "
    "and cannot be read. Read EngineResult streams before stop(), not after."
)


def _codec_for(kind: RecordedStreamKind) -> RecordingCodec[Any]:
    """Return the lossless spill codec for one stream kind."""
    if kind is RecordedStreamKind.TIMELINE:
        return TimelineSpillCodec()
    if kind is RecordedStreamKind.SIGNAL_SCORES:
        return ScoreSpillCodec("signal_scores.parquet")
    if kind is RecordedStreamKind.REBALANCE_RANKINGS:
        return ScoreSpillCodec("rebalance_rankings.parquet")
    if kind is RecordedStreamKind.PORTFOLIO_SNAPSHOTS:
        return PortfolioSnapshotSpillCodec()
    raise ValueError(f"no spill codec registered for {kind}")


class RunRecorder:
    """One run's recording: a sink per stream kind, plus the spill directory.

    The recording methods are typed per stream rather than one
    ``record(kind, row)`` taking a union, so pairing a kind with the wrong row
    type is a type error at the call site instead of a runtime surprise
    hundreds of thousands of bars into a replay.
    The backing store comes only from ``RecordingConfig``, with no downgrade: a run that asked to
    spill either spills or fails.
    """

    def __init__(self, config: RecordingConfig, kinds: Set[RecordedStreamKind]) -> None:
        self._config = config
        self._run_dir: Optional[Path] = None
        self._streams: Optional[Mapping[RecordedStreamKind, RecordedStream[Any]]] = None
        # Sticky terminal flag set by :meth:`discard`. A run's lifecycle is
        # OPEN -> CLOSED (readable, via ``self._streams``) -> RELEASED (this
        # flag). RELEASED is a dead end on purpose: once rows are released,
        # ``close``/``open_stream`` refuse rather than read empty storage or
        # (worse) cache a fresh snapshot that would itself never be released
        # -- see the discard() docstring for why that second failure mode is
        # the one that actually matters here.
        self._discarded = False

        # No streams to record means no directory to create. This is not a
        # mode downgrade -- ``config.mode`` is untouched and any later attempt
        # to record still raises; it just avoids littering the spill root with
        # empty run directories for every engine that records nothing.
        if config.mode is RecordingMode.SPILL and kinds:
            root = config.root
            if root is None:
                raise ValueError("RecordingConfig(mode=SPILL) reached RunRecorder without a root")
            recording_io = require_recording_io()
            self._run_dir = recording_io.new_run_dir(root)
            # Reclaim any run directory whose owning process is provably gone:
            # an OOM kill is SIGKILL, so a dead run never cleaned up after
            # itself and only a later run can.
            recording_io.sweep_dead_run_dirs(root, self._run_dir)

        self._sinks: Dict[RecordedStreamKind, RecordingSink[Any]] = {
            kind: self._build_sink(kind) for kind in sorted(kinds)
        }

    def _build_sink(self, kind: RecordedStreamKind) -> RecordingSink[Any]:
        # Dispatch on the declared mode, not on whether a run directory
        # happened to be created: BOUNDED_MEMORY and IN_MEMORY both leave
        # ``_run_dir`` None, so the old ``if self._run_dir is None`` test would
        # silently serve an unbounded sink to a caller that asked for a bound.
        if self._config.mode is RecordingMode.BOUNDED_MEMORY:
            max_rows = self._config.max_rows
            if max_rows is None:
                raise ValueError(
                    "RecordingConfig(mode=BOUNDED_MEMORY) reached RunRecorder without max_rows"
                )
            return BoundedMemoryRecordingSink(kind, max_rows)
        if self._config.mode is RecordingMode.IN_MEMORY:
            return MemoryRecordingSink(kind)
        if self._run_dir is None:
            raise ValueError("RecordingConfig(mode=SPILL) reached _build_sink without a run dir")
        return ParquetRecordingSink(
            kind=kind,
            codec=_codec_for(kind),
            directory=self._run_dir,
            flush_rows=self._config.flush_rows,
        )

    @property
    def run_dir(self) -> Optional[Path]:
        """This run's spill directory, or None when recording in memory."""
        return self._run_dir

    def kinds(self) -> frozenset[RecordedStreamKind]:
        return frozenset(self._sinks)

    @property
    def is_closed(self) -> bool:
        """True once :meth:`close` has drained every sink.

        The run's writes are over at that point, and any further ``record_*``
        call raises. ``TradingEngine._finalize`` is re-entrant by design
        (``get_result()`` calls it), so it reads this to record its terminal
        settlement snapshot exactly once.
        """
        return self._streams is not None

    def record_timeline(self, snapshot: BarSnapshot) -> None:
        self._sink(RecordedStreamKind.TIMELINE).append(snapshot)

    def record_scores(self, kind: RecordedStreamKind, row: ScoreRow) -> None:
        if kind not in (
            RecordedStreamKind.SIGNAL_SCORES,
            RecordedStreamKind.REBALANCE_RANKINGS,
        ):
            raise ValueError(f"{kind} does not carry ScoreRow rows")
        self._sink(kind).append(row)

    def record_portfolio_snapshot(self, row: PortfolioSnapshotRow) -> None:
        self._sink(RecordedStreamKind.PORTFOLIO_SNAPSHOTS).append(row)

    def stats(self, kind: RecordedStreamKind) -> RecordingStats:
        return self._sink(kind).stats()

    def open_stream(self, kind: RecordedStreamKind) -> RecordedStream[Any]:
        """Read one stream WITHOUT closing the run.

        Used by mid-run readers such as checkpoint export. On a spilled sink
        this raises, because a Parquet file has no readable footer until its
        writer closes -- a loud refusal rather than a partial read.

        Also raises once :meth:`discard` has run: there is no "empty but
        readable" state for a released run, only "read before you release."
        """
        if self._discarded:
            raise RuntimeError(_DISCARDED_ERROR)
        return self._sink(kind).open_stream()

    def close(self) -> Mapping[RecordedStreamKind, RecordedStream[Any]]:
        """Flush and close every sink, returning the read handles.

        Idempotent: the second call returns the same handles rather than reopening closed writers.
        The RELEASED check guards only the FIRST close: a run closed before it was discarded (read,
        then stop) keeps returning its vended handles; only a run never closed before discard has
        nothing to vend.
        """
        if self._streams is None:
            if self._discarded:
                raise RuntimeError(_DISCARDED_ERROR)
            for sink in self._sinks.values():
                sink.close()
            self._streams = {kind: sink.open_stream() for kind, sink in self._sinks.items()}
        return self._streams

    def discard(self) -> None:
        """Release this run's recorded rows (spill directory and/or memory) permanently.

        Called from ``TradingEngine.stop()`` (paper/live only; backtest never, so report handles
        stay valid). Marks RELEASED first, so later ``close``/``open_stream`` raise instead of
        returning empty streams (empty snapshots would silently change Sharpe/drawdown). Do not
        ``close()`` first: that would cache the streams and keep the residency.

        Does not mark append-closed: a bar in flight during ``stop()`` may still call ``record_*``.
        Realtime records in BOUNDED_MEMORY; plain IN_MEMORY is a no-op (checkpointed runs keep
        rows).
        """
        self._discarded = True
        for sink in self._sinks.values():
            sink.discard()
        if self._run_dir is None:
            return
        require_recording_io().remove_run_dir(self._run_dir)
        logger.info("recording_spill_discarded", extra={"run_dir": str(self._run_dir)})
        self._run_dir = None

    def _sink(self, kind: RecordedStreamKind) -> RecordingSink[Any]:
        sink = self._sinks.get(kind)
        if sink is None:
            raise KeyError(
                f"RunRecorder was not constructed to record {kind} "
                f"(recording: {sorted(self._sinks)})"
            )
        return sink
