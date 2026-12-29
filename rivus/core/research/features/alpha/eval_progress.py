"""Replay progress of an alpha IC eval, written by the sandbox child and mirrored by the parent."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

from rivus.core.infra.process.env_hook import read_process_env
from rivus.core.market_data.local_file_io import require_local_file_io

EVAL_PROGRESS_ENV = "RIVUS_EVAL_PROGRESS_PATH"
EVAL_PROGRESS_FILENAME = "eval_progress.json"
EVAL_PROGRESS_META_KEY = "eval_progress"
_WRITE_INTERVAL_SECONDS = 10.0
_LOG_INTERVAL_SECONDS = 60.0
logger = logging.getLogger(__name__)
# Below the compute_ic in-child wall clock (44400s): this error, not a kill, ends the run.
EVAL_STAGE_BUDGET_SECONDS = 40_000.0
EVAL_BAR_LOAD_BUDGET_SECONDS = 3_600.0
# The pace projection needs a measurable sample before it can judge.
_MIN_PACE_SAMPLE_SECONDS = 120.0
_MIN_PACE_SAMPLE_FRACTION = 0.005


class EvalProgressStage(StrEnum):
    """``stage`` of the eval progress sidecar."""

    WORKER_STARTED = "worker_started"
    REPLAY = "replay"


class EvalStageBudgetError(RuntimeError):
    """An eval stage cannot finish in its time budget; the job fails with this reason."""


class EvalStageMemoryError(MemoryError):
    """A real MemoryError (so the worker classifies it as resource exhaustion), naming the stage."""

    def __init__(self, stage: str, done: int, total: int, unit: str = "timestamps") -> None:
        super().__init__(
            f"out of memory (a real MemoryError, not a size cap) in the {stage} stage after "
            f"{done}/{total} {unit}"
        )


def require_bar_load_within_budget(load_elapsed: float, n_loaded: int, n_total: int) -> None:
    if load_elapsed > EVAL_BAR_LOAD_BUDGET_SECONDS:
        raise EvalStageBudgetError(
            f"bar load exceeded {EVAL_BAR_LOAD_BUDGET_SECONDS:.0f}s: {n_loaded}/{n_total} "
            f"instruments loaded after {load_elapsed:.0f}s"
        )


def require_replay_pace(run_elapsed: float, replay_elapsed: float, done: int, total: int) -> None:
    """Fail when the replay's measured rate projects past the stage budget."""
    if (
        done <= 0
        or replay_elapsed < _MIN_PACE_SAMPLE_SECONDS
        or done < total * _MIN_PACE_SAMPLE_FRACTION
    ):
        return
    projected = run_elapsed + replay_elapsed * (total - done) / done
    if projected > EVAL_STAGE_BUDGET_SECONDS:
        raise EvalStageBudgetError(
            f"replay at {done}/{total} timestamps after {replay_elapsed:.0f}s projects "
            f"{projected:.0f}s total, above the {EVAL_STAGE_BUDGET_SECONDS:.0f}s budget"
        )


@dataclass(frozen=True)
class EvalProgress:
    stage: str
    timestamps_done: int
    timestamps_total: int


MAX_SIDECAR_BYTES = 4096
_MAX_COUNT = 10**12
_STAGES = frozenset(EvalProgressStage)


def _count(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= _MAX_COUNT:
        raise ValueError("eval progress counts must be ints in 0..10**12")
    return value


def parse_eval_progress(raw: bytes) -> EvalProgress:
    """Strict shape check of the child's untrusted sidecar bytes (size cap, keys, stage, counts)."""
    if len(raw) > MAX_SIDECAR_BYTES:
        raise ValueError("eval progress sidecar exceeds its size cap")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict) or set(parsed) != {
        "stage",
        "timestamps_done",
        "timestamps_total",
    }:
        raise ValueError("eval progress sidecar has an unexpected shape")
    if parsed["stage"] not in _STAGES:
        raise ValueError("eval progress sidecar has an unknown stage")
    return EvalProgress(
        parsed["stage"], _count(parsed["timestamps_done"]), _count(parsed["timestamps_total"])
    )


class EvalProgressWriter:
    """Throttled atomic writer; absent env var means this run reports no progress."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._last_write = 0.0

    @classmethod
    def from_env(cls) -> EvalProgressWriter | None:
        raw = read_process_env(EVAL_PROGRESS_ENV)
        return cls(Path(raw)) if raw else None

    def tick(self, done: int, total: int) -> None:
        now = time.monotonic()
        if done < total and now - self._last_write < _WRITE_INTERVAL_SECONDS:
            return
        self._last_write = now
        payload = json.dumps(asdict(EvalProgress(EvalProgressStage.REPLAY, done, total)))
        require_local_file_io().atomic_write_bytes(self._path, payload.encode("utf-8"))


class EvalStageMeter:
    """One eval stage's progress: sidecar ticks, a periodic log line, and the pace bound."""

    def __init__(self, stage: str, total: int, run_started: float) -> None:
        self._stage = stage
        self._total = total
        self._run_started = run_started
        self._writer = EvalProgressWriter.from_env()
        self._started = time.monotonic()
        self._last_log = self._started
        logger.info("alpha_eval_stage_start", extra={"stage": stage, "total": total})

    def tick(self, done: int) -> None:
        if self._writer is not None:
            self._writer.tick(done, self._total)
        now = time.monotonic()
        if now - self._last_log < _LOG_INTERVAL_SECONDS:
            return
        self._last_log = now
        logger.info(
            "alpha_eval_stage_progress",
            extra={
                "stage": self._stage,
                "done": done,
                "total": self._total,
                "stage_elapsed_s": round(now - self._started, 1),
            },
        )
        require_replay_pace(now - self._run_started, now - self._started, done, self._total)
