"""Errors of ``rivus.core.prediction_markets.discovery``."""

from __future__ import annotations

from rivus.core.prediction_markets.discovery.types import UnresolvedExplicitIdReason


class GammaNoUsableMarketsError(ValueError):
    """Gamma answered, but no returned market could become a spec (all skipped, none undated)."""

    def __init__(self, message: str, skipped_conditions: tuple[tuple[str, str], ...] = ()) -> None:
        super().__init__(message)
        self.skipped_conditions = skipped_conditions


class GenericEventLifeRefusedError(ValueError):
    """The venue's ``closedTime`` is not after the market's start: a venue data defect."""

    reason = UnresolvedExplicitIdReason.CLOSED_TIME_NOT_AFTER_MARKET_START


class IntradayBackfillUnconfirmedAfterMaxAttemptsError(Exception):
    """Raised when a date has accumulated
    ``_MAX_UNCONFIRMED_EMPTY_ATTEMPTS_PER_DATE`` consecutive unconfirmed-empty
    attempts. This is the fail-loud escalation that keeps per-date retries
    bounded: once raised, the disposition sidecar has already been written
    recording the exhausted attempt, so the NEXT touch raises again
    immediately rather than silently re-fetching forever.
    """
