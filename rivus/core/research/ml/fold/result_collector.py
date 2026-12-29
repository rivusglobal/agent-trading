"""Collect walk-forward fold results; a failed fold is skipped loudly, never a run abort.

Standing order 13: one unit failing must not fail the whole job. The caller fails the run
only when no fold produced a result (nothing usable remains).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from concurrent.futures import Future, as_completed
from dataclasses import dataclass
from functools import partial

from rivus.core.infra.failures.capture import failure_of, no_detail
from rivus.core.research.ml.constant import MAX_SKIPPED_FOLD_FRACTION

logger = logging.getLogger(__name__)

_REASON_MAX_CHARS = 300

# Reason prefix for a fold that ran but had fewer rows than ``min_train_samples`` (the normal
# expanding-window start): no model, no metrics, and not a failure, so it is reported in its
# own bucket and never counted against the skip cap.
BELOW_MIN_SAMPLES_REASON = "insufficient_samples"


def below_min_samples_reason(n_samples: int, min_samples: int) -> str:
    return f"{BELOW_MIN_SAMPLES_REASON} n={n_samples} < min={min_samples}"


def is_below_min_samples(reason: str) -> bool:
    return reason.startswith(BELOW_MIN_SAMPLES_REASON + " ")


def clip_reason(reason: str) -> str:
    return reason[:_REASON_MAX_CHARS]


@dataclass(frozen=True)
class SkippedFold:
    fold_index: int
    reason: str


def _store_result(results: dict[int, object], fold_i: int, fut: Future) -> None:
    results[fold_i] = fut.result()


def collect_fold_results(
    futures: Mapping[Future, int],
    on_fold_done: Callable[[int], None] | None = None,
) -> tuple[dict[int, object], list[SkippedFold]]:
    """``({fold_index: result}, skipped_folds)``; ``on_fold_done`` fires for successful folds
    only."""
    results: dict[int, object] = {}
    skipped: list[SkippedFold] = []
    for fut in as_completed(futures):
        fold_i = futures[fut]
        # one fold's failure is a unit failure (SO-13), not a run abort
        failure = failure_of(
            "fold_result_collector.fold",
            partial(_store_result, results, fold_i, fut),
            project=no_detail,
        )
        if failure is not None:
            reason = f"{failure.error_type}: {failure.summary}"[:_REASON_MAX_CHARS]
            skipped.append(SkippedFold(fold_index=fold_i, reason=reason))
            logger.warning("ml_fold_skipped", extra={"fold_index": fold_i, "reason": reason})
            continue
        if on_fold_done is not None:
            on_fold_done(fold_i)
    return results, skipped


class FoldSkipLimitError(ValueError):
    """Too many folds failed for the run to stand (nothing usable, latest fold lost, or over
    cap)."""


def enforce_skip_limits(skipped: list[SkippedFold], scheduled_folds: list[int]) -> None:
    """Raise when the skipped folds make the run unusable; the first reason is chained in."""
    if not skipped:
        return
    first = min(skipped, key=lambda s: s.fold_index)
    latest = max(scheduled_folds)
    share = len(skipped) / len(scheduled_folds)
    if any(s.fold_index == latest for s in skipped):
        why = (
            f"the latest fold ({latest}) failed; {len(skipped)}/{len(scheduled_folds)} folds failed"
        )
    elif share > MAX_SKIPPED_FOLD_FRACTION:
        why = (
            f"{len(skipped)}/{len(scheduled_folds)} folds failed (cap "
            f"{MAX_SKIPPED_FOLD_FRACTION:.0%})"
        )
    else:
        return
    raise FoldSkipLimitError(f"{why}; first failure: fold {first.fold_index}: {first.reason}")
