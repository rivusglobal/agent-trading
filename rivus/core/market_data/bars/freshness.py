"""Bar completeness lag, freshness floor and write horizon: when a cached bar window is final.

Pure functions over the trading calendar and the process environment; no I/O, no venue.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.market_data.freq_tolerance import freq_tolerance
from rivus.core.market_data.trading_calendar import (
    calendar_bound_instrument_prefixes,
    is_calendar_bound_instrument,
    last_expected_session,
    session_close,
)

# A bar chunk is only cacheable / provably final once its end is at least this
# far in the past for continuous (24/7) markets and intraday calendar-bound bars:
# near "now" a venue may still be backfilling the tail, so the last bars can
# still change. Single source of truth shared by ``fetch_bars``,
# ``coverage_ledger``, and prediction-market durable-cache materialization.
BAR_COMPLETENESS_LAG = timedelta(hours=24)

# Explicit vendor EOD finality delay after exchange close for calendar-bound
# daily bars (NYSE / XSHG). Matches NYSE extended-hours close (16:00 -> 20:00 ET
# on full sessions, 13:00 -> 17:00 ET on early closes), automatically tracks
# Eastern DST, holidays, and early closes via ``session_close``, and leaves 5-6h
# margin ahead of the 06:00 UTC daily ingestion run.
EQUITY_SESSION_FINALITY_DELAY = timedelta(hours=4)

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_DAILY_WINDOW_EPSILON = timedelta(seconds=1)


def session_final_at(instrument_id: str, session: datetime) -> datetime:
    """UTC instant when ``session``'s daily bar is final: exchange close plus vendor delay."""
    return session_close(instrument_id, session) + EQUITY_SESSION_FINALITY_DELAY


def latest_final_session(instrument_id: str, now: datetime) -> datetime:
    """Newest trading session (UTC midnight) whose daily bar is final at ``now``.

    Single source of truth for calendar-bound daily session finality across read floor,
    cold-store write horizon, coverage ledger, engine required_session, and staleness probes.
    """
    now_utc = now.astimezone(timezone.utc)
    day = FREQUENCY_DELTAS[Frequency.D_1]
    session = last_expected_session(instrument_id, now_utc)
    while session_final_at(instrument_id, session) > now_utc:
        session = last_expected_session(instrument_id, session - day)
    return session


def daily_final_window_end(instrument_id: str, now: datetime) -> datetime:
    """Half-open fetch window end guaranteed to include :func:`latest_final_session` at ``now``.

    A daily bar for session ``S`` closes nominally at ``S + 1d``; a half-open window
    ``[start, end)`` reads it only when ``end > S + 1d``. On EDT normal closes (final at
    exact UTC midnight ``S + 1d``) and early-close / XSHG sessions (final before ``S + 1d``),
    passing ``end = now`` would exclude the newly final session.
    """
    recordable_end = recordable_coverage_end(instrument_id, now, Frequency.D_1)
    return max(now, recordable_end + _DAILY_WINDOW_EPSILON)


def bar_freshness_floor(
    instrument_id: str, end: datetime, frequency: str, now: datetime
) -> datetime:
    """Minimum last-bar timestamp a cache must reach to be "fresh" for ``end``.

    Read-side gate only (``fetch_bars``, ``prewarm_bar_cache``, worldview
    data-contract preflight). Cold-store write-back uses
    :func:`bar_immutability_horizon` — a wider continuous-market cutoff — so
    continuous markets must not share one formula.

    Calendar-aware. A daily A-share / US-equity cache must reach the close of the newest
    session the window reads (its bar closes before ``end``) that is also final at ``now``
    (:func:`latest_final_session`): older sessions are refetched, newer ones are not waited for.
    Intraday ones need the last real session before ``end``. Continuous (24/7) markets require
    the last bar within one ``freq_tolerance`` of ``end`` — NOT a fixed
    one-calendar-day slack, which treats mid-day truncated
    tails as fresh: prewarm then skips the live tail top-up and the sandbox child raises
    ``RIVUS_BAR_NO_BACKFILL`` fetching the endpoint day boundary
    bar.
    """
    tolerance = freq_tolerance(frequency)
    if not is_calendar_bound_instrument(instrument_id):
        return end - tolerance
    if frequency == Frequency.D_1:
        newest_read = end - tolerance - timedelta(microseconds=1)
        session = min(
            last_expected_session(instrument_id, newest_read),
            latest_final_session(instrument_id, now),
        )
        return session + tolerance
    floor = last_expected_session(instrument_id, end) - tolerance
    # An intraday window ending at a session's midnight reads no bar of that session, so the
    # newest readable bar belongs to the session before ``end``. Only ever lowers the floor.
    return min(floor, _last_session_close_before(instrument_id, end) - tolerance)


def _last_session_close_before(instrument_id: str, end: datetime) -> datetime:
    """Close instant of the last trading session that opened before ``end``."""
    session = last_expected_session(instrument_id, end - timedelta(microseconds=1))
    return session_close(instrument_id, session)


def bar_immutability_horizon(instrument_id: str, now: datetime, frequency: str) -> datetime:
    """Latest bar timestamp safe to persist durably to the cold store.

    Write-side counterpart to :func:`bar_freshness_floor`. Continuous venues
    may still backfill or correct the recent tail, so only bars at or before
    ``now - BAR_COMPLETENESS_LAG`` (24h) are durable. Calendar-bound daily bars
    become durable at :func:`latest_final_session` (exchange close plus
    :data:`EQUITY_SESSION_FINALITY_DELAY`), matching the read gate and coverage ledger
    exactly. Calendar-bound intraday bars continue to hold back the newest session.
    """
    if not is_calendar_bound_instrument(instrument_id):
        return now - BAR_COMPLETENESS_LAG
    if frequency == Frequency.D_1:
        return latest_final_session(instrument_id, now)
    return last_expected_session(instrument_id, now) - freq_tolerance(frequency)


def required_coverage_end(
    instrument_id: str, window: tuple[datetime, datetime], frequency: str, now: datetime
) -> datetime:
    """The end instant coverage must reach for ``window`` to count as stored: the freshness floor
    (an END instant, as in :func:`bar_freshness_floor`), but at least one bar past the window
    start and never past its end."""
    start, end = window
    floor = bar_freshness_floor(instrument_id, end, frequency, now)
    return min(end, max(floor, start + FREQUENCY_DELTAS[Frequency(frequency)]))


def recordable_coverage_end(instrument_id: str, now: datetime, frequency: str) -> datetime:
    """The latest end instant a coverage interval may claim at ``now``: the bars the cold store
    persists durably (:func:`bar_immutability_horizon`, whose bar covers one more bar width),
    and for continuous/intraday markets nothing inside :data:`BAR_COMPLETENESS_LAG`."""
    delta = FREQUENCY_DELTAS[Frequency(frequency)]
    durable_end = bar_immutability_horizon(instrument_id, now, frequency) + delta
    if is_calendar_bound_instrument(instrument_id) and frequency == Frequency.D_1:
        return durable_end
    lagged = now - BAR_COMPLETENESS_LAG
    if not is_calendar_bound_instrument(instrument_id):
        # A continuous market's bars are epoch-aligned, so only whole bars are recordable: a
        # mid-bar end names a bar that no write can prove yet, a hole no refetch can fill.
        lagged -= (lagged - _EPOCH) % delta
    return min(lagged, durable_end)


def _calendar_daily_instrument_id(series_key: str) -> str | None:
    """Reconstruct ``<prefix>:<symbol>`` when ``series_key`` names a calendar-bound daily series."""
    slug, sep, frequency = series_key.rpartition("_")
    if not sep or frequency != Frequency.D_1:
        return None
    for prefix in sorted(calendar_bound_instrument_prefixes(), key=len, reverse=True):
        head = f"{prefix}_"
        if slug.startswith(head) and len(slug) > len(head):
            return f"{prefix}:{slug[len(head) :]}"
    return None


def series_key_recordable_end(series_key: str, now: datetime) -> datetime:
    """Latest coverage-interval end the ledger accepts for bar ``series_key`` at ``now``.

    Calendar-bound daily bar series use :func:`recordable_coverage_end`
    (``latest_final_session + 1d``); continuous, intraday, and unrecognized bar keys keep
    ``now - BAR_COMPLETENESS_LAG``.
    """
    instrument_id = _calendar_daily_instrument_id(series_key)
    if instrument_id is not None:
        return recordable_coverage_end(instrument_id, now, Frequency.D_1)
    return now - BAR_COMPLETENESS_LAG
