"""Annualization factor for the engine's snapshot-return Sharpe.

Snapshot cadence is ``max(primary bar, SNAPSHOT_MIN_INTERVAL)``. Continuous venues annualize on a
252-day year; calendar-bound intraday runs use their own observed snapshots per session.
Calendar-bound daily runs take one snapshot per session.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Collection, Optional

from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.market_data.trading_calendar import (
    MarketCalendar,
    is_calendar_bound_instrument,
    resolve_market_calendar,
)
from rivus.core.trading.engine.constant import SNAPSHOT_MIN_INTERVAL, TRADING_DAYS_PER_YEAR


def instrument_calendar(instrument_id: str) -> MarketCalendar:
    """Calendar for one engine instrument, by the engine's session-gate rule.

    ``is_calendar_bound_instrument`` is what the engine already uses to decide
    whether a session gate applies; anything it does not mark calendar-bound is
    traded as 24/7, so annualization and session gating cannot disagree.
    """
    if is_calendar_bound_instrument(instrument_id):
        return resolve_market_calendar(instrument_id)
    return MarketCalendar.CONTINUOUS


def snapshot_periods_per_year(
    primary_frequency: Frequency,
    calendars: Collection[MarketCalendar],
    trading_snapshots: int,
    trading_session_days: int,
) -> Optional[float]:
    """Snapshots per year for an engine run.

    ``calendars`` are the venue calendars the run's trading universe spanned
    and must be exactly one. ``trading_snapshots`` / ``trading_session_days``
    are the run's own trading-period counts; ``None`` means the run recorded
    no trading snapshot, so it has no snapshot returns and no Sharpe to
    annualize (e.g. an engine stopped before its first bar).
    """
    if trading_snapshots == 0:
        return None
    if len(calendars) != 1:
        raise ValueError(
            "engine Sharpe annualization needs exactly one venue calendar per run, "
            f"got {sorted(c.value for c in calendars)!r}"
        )
    (calendar,) = calendars
    cadence = max(FREQUENCY_DELTAS[primary_frequency], SNAPSHOT_MIN_INTERVAL)
    if calendar is MarketCalendar.CONTINUOUS:
        return TRADING_DAYS_PER_YEAR * (timedelta(days=1) / cadence)
    if primary_frequency is Frequency.D_1:
        return float(TRADING_DAYS_PER_YEAR)
    return TRADING_DAYS_PER_YEAR * trading_snapshots / trading_session_days
