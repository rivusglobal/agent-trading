"""Errors of ``rivus.core.strategies.pipeline.error``."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta

from rivus.core.contracts.types import DatetimeSpan
from rivus.core.strategies.pipeline.constant import WARMUP_ERROR_MAX_WAITING_SHOWN


class BookNeverFormedError(ValueError):
    """Every decision bar of the run was a warmup hold; no book was ever built.

    A leading-warmup hold is legitimate only while the inputs are still starting.
    A run that ends without one decision bar past warmup (an alpha whose first
    score lies after the window, a feed that never accumulates its lookback)
    produced no evidence at all and must not complete as a zero-trade result.
    """

    def __init__(
        self,
        *,
        source: str,
        window: DatetimeSpan,
        held_bars: int,
        held: DatetimeSpan,
        waiting_on: Mapping[str, str],
    ) -> None:
        self.source = source
        self.held_bars = held_bars
        shown = sorted(waiting_on.items())[:WARMUP_ERROR_MAX_WAITING_SHOWN]
        more = len(waiting_on) - len(shown)
        waiting = "; ".join(f"{subject}: {detail}" for subject, detail in shown)
        if more > 0:
            waiting += f"; and {more} more"
        super().__init__(
            f"{source} held flat for warmup on all {held_bars} decision bar(s) "
            f"({held.start.isoformat()} .. {held.end.isoformat()}) of the window "
            f"{window.start.isoformat()} .. {window.end.isoformat()} and never built a book. "
            f"Still waiting on -> {waiting}. Start the window later, or fix/backfill the "
            "inputs so they begin scoring inside it."
        )


class InvalidSignalMetaError(ValueError):
    """The sidecar exists but is not a JSON object, or records an unknown ``bar_frequency``."""

    def __init__(self, key: str, reason: str) -> None:
        self.key = key
        self.reason = reason
        super().__init__(f"signal artifact meta {key!r} is invalid: {reason}")


class StaleAlphaSignalError(RuntimeError):
    """The newest stored score of an alpha is older than the allowed age at ``as_of``.

    Alpha signal parquets are written by offline evaluation only; nothing writes
    scores live. Past an artifact's newest row the as-of read would return that row
    on every bar, so an engine would trade a frozen research-era ranking. Raising
    here turns that silent defect into a first-bar failure with an actionable cause.
    """

    def __init__(
        self,
        *,
        worldview_id: str,
        alpha_id: str,
        signal_frequency: str,
        newest_to_as_of: DatetimeSpan,
        max_age: timedelta,
    ) -> None:
        self.worldview_id = worldview_id
        self.alpha_id = alpha_id
        self.signal_frequency = signal_frequency
        self.newest_score_at: datetime = newest_to_as_of.start
        self.as_of: datetime = newest_to_as_of.end
        self.max_age = max_age
        super().__init__(
            f"Alpha signal {worldview_id}/{alpha_id} is stale at {self.as_of.isoformat()}: its "
            f"newest stored score is at {self.newest_score_at.isoformat()}, "
            f"{self.as_of - self.newest_score_at} behind, more than the allowed {max_age} "
            f"({signal_frequency} signal). Refusing to trade a frozen ranking; an "
            "alpha-blend strategy cannot run past its scores' extent until a live "
            "alpha-score producer exists."
        )
