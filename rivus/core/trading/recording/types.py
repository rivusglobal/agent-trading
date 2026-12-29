"""Small value types and enums of ``rivus.core.trading.recording``."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Dict, Mapping, Optional

from rivus.core.contracts.portfolio import Portfolio


@dataclass(frozen=True)
class InstrumentScore:
    """A single (instrument, score) pair inside a :class:`ScoreRow`."""

    instrument_id: str
    score: float


class RecordingMode(StrEnum):
    """Backing store for every sink in a run."""

    # Rows are held in Python lists for the run's lifetime. This is the
    # older behavior and is what checkpointed (chained) runs use, because
    # a spill directory is per-job scratch that no later chain segment reaches.
    IN_MEMORY = "in_memory"

    # Rows are held in memory but only the most recent
    # ``RecordingConfig.max_rows`` per stream are retained; older rows are
    # evicted and counted in ``RecordingStats.dropped_rows``.
    #
    # This exists for paper/live, which share ``TradingEngine`` with backtest
    # but run indefinitely and never call ``_finalize``, so nothing ever drains
    # an ``IN_MEMORY`` sink there. Spilling is not the answer for them either:
    # a realtime process has no per-job scratch the way a backtest child does.
    # Eviction is lossy BY DESIGN and therefore reported, never silent.
    BOUNDED_MEMORY = "bounded_memory"

    # Rows are written through to Parquet row groups as the run proceeds, so
    # resident rows never exceed one flush buffer per stream.
    SPILL = "spill"


@dataclass(frozen=True)
class RecordingConfig:
    """Backing store and flush granularity for every sink in one run.

    ``root`` (parent of the run's spill directory) is required in SPILL and
    ``max_rows`` (per-stream retention) in BOUNDED_MEMORY; each is forbidden in the
    other modes, so a setting is never silently ignored.
    """

    mode: RecordingMode
    root: Optional[Path]
    flush_rows: int
    max_rows: Optional[int] = None

    def __post_init__(self) -> None:
        if self.mode is RecordingMode.SPILL and self.root is None:
            raise ValueError("RecordingConfig(mode=SPILL) requires a spill root")
        if self.mode is not RecordingMode.SPILL and self.root is not None:
            raise ValueError(
                f"RecordingConfig(mode={self.mode}) must not carry a spill root "
                f"(got {self.root!r}): only a spilling run writes files"
            )
        if self.mode is RecordingMode.BOUNDED_MEMORY:
            if self.max_rows is None:
                raise ValueError(
                    "RecordingConfig(mode=BOUNDED_MEMORY) requires max_rows: the whole "
                    "point of the mode is a declared retention window"
                )
            if self.max_rows <= 0:
                raise ValueError(f"RecordingConfig.max_rows must be positive, got {self.max_rows}")
        elif self.max_rows is not None:
            raise ValueError(
                f"RecordingConfig(mode={self.mode}) must not carry max_rows "
                f"(got {self.max_rows!r}): only BOUNDED_MEMORY evicts rows"
            )
        if self.flush_rows <= 0:
            raise ValueError(f"RecordingConfig.flush_rows must be positive, got {self.flush_rows}")


@dataclass(frozen=True)
class PortfolioSnapshotRow:
    """Portfolio state at one snapshot timestamp, throttled to one row per simulated hour."""

    timestamp: datetime
    portfolio: Portfolio


class RecordedStreamKind(StrEnum):
    """Identifies one recorded stream within a run; each has its own sink and files.

    ``_trades`` is not a stream: it is O(fills) and read from the tail during the run.
    """

    TIMELINE = "timeline"
    SIGNAL_SCORES = "signal_scores"
    REBALANCE_RANKINGS = "rebalance_rankings"
    PORTFOLIO_SNAPSHOTS = "portfolio_snapshots"


@dataclass(frozen=True)
class ScoreRow:
    """Every instrument's score at one timestamp -- one row per bar."""

    timestamp: datetime
    scores: tuple[InstrumentScore, ...]

    @classmethod
    def from_mapping(cls, timestamp: datetime, scores: Mapping[str, float]) -> "ScoreRow":
        """Build a row from the ``{instrument_id: score}`` boundary shape.

        Instruments are sorted by id so a recorded row is a pure function of
        its contents: two runs that score the same universe produce identical
        Parquet bytes regardless of the order signals happened to arrive in.
        """
        return cls(
            timestamp=timestamp,
            scores=tuple(
                InstrumentScore(instrument_id=instrument_id, score=score)
                for instrument_id, score in sorted(scores.items())
            ),
        )

    def as_mapping(self) -> Dict[str, float]:
        """Project back to ``{instrument_id: score}`` for boundary consumers."""
        return {entry.instrument_id: entry.score for entry in self.scores}


@dataclass(frozen=True)
class RecordingStats:
    """Proof that a sink's residency is bar-count-independent.

    ``buffered_rows`` never exceeds ``flush_rows``; ``flush_count`` tells a draining
    buffer from one that never filled. ``dropped_rows`` is non-zero only for
    BOUNDED_MEMORY, whose evictions are real data loss.
    """

    kind: RecordedStreamKind
    buffered_rows: int
    flushed_rows: int
    flush_count: int
    dropped_rows: int = 0

    @property
    def total_rows(self) -> int:
        """Rows recorded so far, resident plus already written out.

        Excludes :attr:`dropped_rows`: those are gone, and counting them here
        would make ``total_rows`` claim a completeness the sink cannot back.
        """
        return self.buffered_rows + self.flushed_rows
