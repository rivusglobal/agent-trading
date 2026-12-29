"""TickBackfiller — land OKX public historical trades in the archive.

Writes real exchange prints as ``TradeTick`` day partitions in the live capture format. Where OKX
has no data for a requested day (its history reaches about 3 months), backfill raises
``EmptyBackfillError``; it never synthesizes or estimates prints.
"""

from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Callable, Protocol

from rivus.core.market_data.fetch.errors import TransientVenueError
from rivus.core.market_data.fetch.retry import RetryHooks, VenueRetryPolicy, retry_transient
from rivus.core.market_data.ticks.day_range import EmptyDayError, SkippedDay, run_day_range
from rivus.core.market_data.ticks.records import TradeTick

if TYPE_CHECKING:
    from rivus.core.market_data.ticks.archive_store import TickArchiveStore

logger = logging.getLogger(__name__)

# Bounded retry for a venue throttle (HTTP 429/5xx or OKX body code 50011) on the
# day fetch. A retry restarts the
# whole paginated ``get_historical_trades`` call from scratch since it has no
# partial-resume state; that is safe because the archive dedups on trade_id.
_BACKFILL_MAX_ATTEMPTS = 5
_BACKFILL_BACKOFF_BASE_SECONDS = 0.5
# OKX throttles both channels through ``TransientVenueError``, so a 429 gets no longer
# schedule of its own: both tuples carry the same delays. ``retry_after_cap_seconds``
# mirrors request_governor's per-venue ceiling: a venue-supplied retry hint is
# honored as a lower bound on the delay but can never stall a backfill past it.
_BACKFILL_RETRY_AFTER_CAP_SECONDS = 300.0
_BACKFILL_BACKOFF_SECONDS: tuple[float, ...] = tuple(
    _BACKFILL_BACKOFF_BASE_SECONDS * (2**i) for i in range(_BACKFILL_MAX_ATTEMPTS - 1)
)
_BACKFILL_RETRY_POLICY = VenueRetryPolicy(
    max_attempts=_BACKFILL_MAX_ATTEMPTS,
    rate_limit_backoff_seconds=_BACKFILL_BACKOFF_SECONDS,
    transient_backoff_seconds=_BACKFILL_BACKOFF_SECONDS,
    retry_after_cap_seconds=_BACKFILL_RETRY_AFTER_CAP_SECONDS,
)


class EmptyBackfillError(EmptyDayError):
    """Raised when OKX returns no trades for a requested backfill day."""


class HistoricalTradeClient(Protocol):
    """Protocol satisfied by OKXClient for historical trade backfill."""

    def get_historical_trades(
        self, instrument_id: str, start: datetime, end: datetime
    ) -> list[TradeTick]: ...


def _fetch_day_with_retry(
    client: HistoricalTradeClient,
    instrument_id: str,
    start: datetime,
    end: datetime,
    *,
    sleep: Callable[[float], None],
) -> list[TradeTick]:
    """Fetch one day of trades, retrying transient venue throttling."""

    def _log_retry(attempt: int, error: BaseException, delay: float) -> None:
        logger.warning(
            "tick_backfill_transient_retry",
            extra={
                "instrument_id": instrument_id,
                "day": start.date().isoformat(),
                "attempt": attempt,
                "max_attempts": _BACKFILL_MAX_ATTEMPTS,
                "backoff_seconds": delay,
                "error": str(error),
            },
        )

    def _exhausted(attempts: int, last_error: BaseException) -> BaseException:
        return RuntimeError(
            f"Tick backfill fetch for {instrument_id!r} on {start.date().isoformat()} failed "
            f"after {attempts} attempts: {last_error}"
        )

    return retry_transient(
        lambda: client.get_historical_trades(instrument_id, start, end),
        policy=_BACKFILL_RETRY_POLICY,
        transient_errors=(TransientVenueError,),
        on_exhausted=_exhausted,
        hooks=RetryHooks(on_retry=_log_retry, sleep=sleep),
    )


class TickBackfiller:
    """Backfills historical trades into the tick archive."""

    def __init__(
        self,
        store: "TickArchiveStore",
        client: HistoricalTradeClient,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._store = store
        self._client = client
        self._sleep = sleep
        #: Empty days skipped by the last ``backfill_range`` (standing order 13).
        self.skipped_days: list[SkippedDay] = []

    def backfill_day(self, instrument_id: str, day: date) -> int:
        """Backfill a single UTC day. Returns the number of trades written.

        Raises:
            EmptyBackfillError: if OKX returns no prints for the day (fail loud).
        """
        start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
        end = start + timedelta(days=1)

        ticks = _fetch_day_with_retry(self._client, instrument_id, start, end, sleep=self._sleep)
        if not ticks:
            raise EmptyBackfillError(
                f"OKX returned no historical trades for {instrument_id} on "
                f"{day.isoformat()}. OKX history-trades caps at ~3 months; deeper "
                "history requires a vendor (see tick-depth-vendor-cost-note). "
                "Backfill never synthesizes data."
            )

        self._store.append_trades(ticks)
        logger.info(
            "Backfilled %d trades for %s on %s",
            len(ticks),
            instrument_id,
            day.isoformat(),
        )
        return len(ticks)

    def backfill_range(self, instrument_id: str, start_day: date, end_day: date) -> int:
        """Backfill an inclusive day range. Returns total trades written."""
        if end_day < start_day:
            raise ValueError(f"end_day {end_day} is before start_day {start_day}")
        self.skipped_days.clear()
        return run_day_range(
            lambda day: self.backfill_day(instrument_id, day),
            start_day,
            end_day,
            label=f"tick_backfill:{instrument_id}",
            skipped=self.skipped_days,
        )
