"""``PublicationCalendar``: when FINRA and the SEC publish something new, as data.

Rules, not a hand-typed list, so there is no table to go stale; the output is the
``RefreshPolicy.publication_dates`` tuple a source declares. Each date is the first day a
06:00 UTC run can see the publication (``PUBLICATION_VISIBLE_AFTER_DAYS`` after it
appears). FINRA's dates follow NYSE sessions and are the ones the finra job stamps. The 13F
and HK rules are weekday rules (the 13F one mirrors the 13F job): an unmodeled holiday makes
a date one or two days off, which the source's safety sweep absorbs.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pandas as pd

from rivus.core.market_data.fields.ingestion.constant import (
    FINRA_DISSEMINATION_LAG_BUSINESS_DAYS,
    HK_HOLD_QUARTERLY_PUBLICATION_LAG_NORTHBOUND_DAYS,
    PUBLICATION_CALENDAR_FIRST_YEAR,
    PUBLICATION_CALENDAR_LAST_YEAR,
    PUBLICATION_VISIBLE_AFTER_DAYS,
    SEC_13F_PUBLICATION_LAG_DAYS,
    SEC_13F_WINDOW_MONTHS,
)
from rivus.core.market_data.trading_calendar import MarketCalendar, calendar_through

_SATURDAY = 5
_SUNDAY = 6
_MID_MONTH_DAY = 15
_QUARTER_END_MONTHS = (3, 6, 9, 12)


def _last_day_of_month(year: int, month: int) -> date:
    first_of_next = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    return first_of_next - timedelta(days=1)


def _roll_back_to_weekday(day: date) -> date:
    if day.weekday() == _SATURDAY:
        return day - timedelta(days=1)
    if day.weekday() == _SUNDAY:
        return day - timedelta(days=2)
    return day


def _add_business_days(start: date, count: int) -> date:
    current = start
    remaining = count
    while remaining > 0:
        current += timedelta(days=1)
        if current.weekday() < _SATURDAY:
            remaining -= 1
    return current


def _nyse_session(day: date, offset: int) -> date:
    """The ``offset``-th NYSE session after ``day`` (rolled back to a session first)."""
    calendar = calendar_through(
        MarketCalendar.XNYS, datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    )
    session = calendar.date_to_session(pd.Timestamp(day), direction="previous")
    return calendar.session_offset(session, offset).date()


def previous_session(day: date) -> date:
    """``day``, or the last NYSE session before it."""
    return _nyse_session(day, 0)


def finra_publication_date(settlement_date: date) -> date:
    """FINRA publishes on the 7th NYSE session after settlement."""
    return _nyse_session(settlement_date, FINRA_DISSEMINATION_LAG_BUSINESS_DAYS)


class PublicationCalendar:
    """The publication dates of the sources that publish on a schedule."""

    @staticmethod
    def finra_short_interest() -> tuple[date, ...]:
        """FINRA short interest: settles mid-month (the 15th) and month-end, each rolled
        back to a session; disseminated on the 7th session after."""
        visible: list[date] = []
        for year in range(PUBLICATION_CALENDAR_FIRST_YEAR, PUBLICATION_CALENDAR_LAST_YEAR + 1):
            for month in range(1, 13):
                for nominal in (date(year, month, _MID_MONTH_DAY), _last_day_of_month(year, month)):
                    published = finra_publication_date(nominal)
                    visible.append(published + timedelta(days=PUBLICATION_VISIBLE_AFTER_DAYS))
        return tuple(sorted(visible))

    @staticmethod
    def sec_13f() -> tuple[date, ...]:
        """SEC Form 13F bulk datasets: one per quarter, whose filing-received window runs
        from the quarter-end month for 3 months; published once that window has closed."""
        return tuple(
            sorted(
                PublicationCalendar.sec_13f_visible_date(date(year, month, 1))
                for year in range(
                    PUBLICATION_CALENDAR_FIRST_YEAR, PUBLICATION_CALENDAR_LAST_YEAR + 1
                )
                for month in _QUARTER_END_MONTHS
            )
        )

    @staticmethod
    def sec_13f_visible_date(quarter_end: date) -> date:
        """First day the bulk dataset for ``quarter_end`` is visible: after its
        3-month filing-received window (starting the quarter-end month) closes plus SEC's
        empirical bulk-ZIP publication lag and the 06:00 UTC visibility buffer.

        Only ``quarter_end``'s year and month are read."""
        end_month_index = quarter_end.month + SEC_13F_WINDOW_MONTHS - 1
        window_end = _last_day_of_month(
            quarter_end.year + (end_month_index - 1) // 12, (end_month_index - 1) % 12 + 1
        )
        return window_end + timedelta(
            days=SEC_13F_PUBLICATION_LAG_DAYS + PUBLICATION_VISIBLE_AFTER_DAYS
        )

    @staticmethod
    def hk_hold_quarterly() -> tuple[date, ...]:
        """Stock Connect northbound quarterly holdings: quarter-ends rolled back off a weekend,
        disseminated 5 trading days later and visible to the next 06:00 UTC daily run."""
        visible: list[date] = []
        for year in range(PUBLICATION_CALENDAR_FIRST_YEAR, PUBLICATION_CALENDAR_LAST_YEAR + 1):
            for month in _QUARTER_END_MONTHS:
                quarter_end = _roll_back_to_weekday(_last_day_of_month(year, month))
                published = _add_business_days(
                    quarter_end, HK_HOLD_QUARTERLY_PUBLICATION_LAG_NORTHBOUND_DAYS
                )
                visible.append(published + timedelta(days=PUBLICATION_VISIBLE_AFTER_DAYS))
        return tuple(sorted(visible))
