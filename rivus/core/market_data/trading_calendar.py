"""Venue -> trading-calendar resolution for the bar-cache tail-freshness gate."""

from __future__ import annotations

import logging
import threading
from datetime import date, datetime, timezone
from enum import StrEnum
from typing import Sequence

import exchange_calendars as xcals
import pandas as pd
from exchange_calendars.exchange_calendar import ExchangeCalendar

from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.infra.process.state import ProcessCache
from rivus.core.market_data.bars.sources.ashare_bar_source import ASHARE_INSTRUMENT_PREFIXES
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    GENERIC_US_EQUITY_PREFIX,
    us_equity_instrument_prefixes,
)

logger = logging.getLogger(__name__)

# Fixed, so a session window never depends on the day it is computed.
_SESSIONS_START = pd.Timestamp("1960-01-01")
_SESSIONS_END = pd.Timestamp("2100-12-31")


class _CalendarPrefixRegistry:
    """Thread-safe container holding registered instrument venue calendar prefixes."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.entries: tuple[tuple[str, MarketCalendar], ...] = ()


_CALENDAR_PREFIX_REGISTRY = _CalendarPrefixRegistry()


def register_calendar_prefix(prefix: str, calendar: MarketCalendar) -> None:
    """Register an additional instrument venue prefix onto a trading calendar."""
    cleaned = prefix.strip().rstrip(":")
    if not cleaned or ":" in cleaned:
        raise ValueError(f"calendar prefix must be a single non-empty venue prefix, got {prefix!r}")
    builtin_bound = (
        ASHARE_INSTRUMENT_PREFIXES
        | us_equity_instrument_prefixes()
        | frozenset({GENERIC_US_EQUITY_PREFIX})
    )
    if cleaned in builtin_bound:
        raise ValueError(f"cannot override built-in calendar-bound prefix {cleaned!r}")
    with _CALENDAR_PREFIX_REGISTRY.lock:
        updated = dict(_CALENDAR_PREFIX_REGISTRY.entries)
        updated[cleaned] = calendar
        _CALENDAR_PREFIX_REGISTRY.entries = tuple(sorted(updated.items()))


def unregister_calendar_prefix(prefix: str) -> None:
    """Remove a previously registered instrument calendar prefix (idempotent)."""
    cleaned = prefix.strip().rstrip(":")
    with _CALENDAR_PREFIX_REGISTRY.lock:
        updated = dict(_CALENDAR_PREFIX_REGISTRY.entries)
        updated.pop(cleaned, None)
        _CALENDAR_PREFIX_REGISTRY.entries = tuple(sorted(updated.items()))


def _registered_calendar_for_prefix(prefix: str) -> MarketCalendar | None:
    for registered_prefix, calendar in _CALENDAR_PREFIX_REGISTRY.entries:
        if registered_prefix == prefix:
            return calendar
    return None


# ``GENERIC_US_EQUITY_PREFIX`` is the generic (not vendor-pinned) id a bare US symbol
# resolves to. It trades on the same NYSE calendar as the vendor-prefixed ids.
def calendar_bound_instrument_prefixes() -> frozenset[str]:
    registered_bound = frozenset(
        prefix
        for prefix, cal in _CALENDAR_PREFIX_REGISTRY.entries
        if cal is not MarketCalendar.CONTINUOUS
    )
    return (
        ASHARE_INSTRUMENT_PREFIXES
        | us_equity_instrument_prefixes()
        | frozenset({GENERIC_US_EQUITY_PREFIX})
        | registered_bound
    )


class MarketCalendar(StrEnum):
    """Trading-calendar regime for an instrument."""

    CONTINUOUS = "continuous"
    XSHG = "XSHG"
    XNYS = "XNYS"


# Weekday closures from official notices, used for years the library does not record yet.
# 2027: State Council notice 国办发明电〔2026〕10号,
# https://www.gov.cn/zhengce/content/202611/content_7085101.htm
# This is not the exchange's own closure notice, which can close extra days.
_ANNOUNCED_CLOSURES = {
    MarketCalendar.XSHG: pd.DatetimeIndex(
        [
            "2027-01-01",
            "2027-02-05",
            "2027-02-08",
            "2027-02-09",
            "2027-02-10",
            "2027-02-11",
            "2027-02-12",
            "2027-04-05",
            "2027-05-03",
            "2027-05-04",
            "2027-05-05",
            "2027-06-09",
            "2027-09-15",
            "2027-10-01",
            "2027-10-04",
            "2027-10-05",
            "2027-10-06",
            "2027-10-07",
        ]
    )
}


def resolve_market_calendar(instrument_id: str) -> MarketCalendar:
    """Resolve an instrument id to its trading-calendar regime.

    Raises ``ValueError`` for a venue prefix this resolver does not recognize
    — there is no default calendar and no silent fallback.
    """
    prefix = instrument_id.partition(":")[0]
    registered = _registered_calendar_for_prefix(prefix)
    if registered is not None:
        return registered
    if prefix in require_venue_descriptors().continuous_calendar_prefixes():
        return MarketCalendar.CONTINUOUS
    if prefix in ASHARE_INSTRUMENT_PREFIXES:
        return MarketCalendar.XSHG
    if prefix in us_equity_instrument_prefixes() or prefix == GENERIC_US_EQUITY_PREFIX:
        return MarketCalendar.XNYS
    raise ValueError(
        f"No trading calendar mapping for instrument id {instrument_id!r} "
        f"(unrecognized venue prefix {prefix!r})"
    )


def resolve_universe_market_calendar(instrument_ids: Sequence[str]) -> MarketCalendar:
    """The single expected-bar grid for a whole universe: every id must resolve to the same
    calendar. A mixed universe (e.g. XSHG plus 24/7 crypto) or an empty one raises.
    """
    if not instrument_ids:
        raise ValueError("resolve_universe_market_calendar: instrument_ids must not be empty")
    calendars = {resolve_market_calendar(inst) for inst in instrument_ids}
    if len(calendars) > 1:
        raise ValueError(
            "resolve_universe_market_calendar: mixed trading calendars in universe "
            f"{sorted(calendars)!r} -- no single expected-bar grid exists for a panel "
            "spanning multiple venues"
        )
    return next(iter(calendars))


def is_calendar_bound_instrument(instrument_id: str) -> bool:
    """True when the instrument's tail-freshness gate must use a named exchange
    calendar (A-share, US equity). False for continuous (24/7) markets and for
    any venue this module doesn't cover — callers keep their existing
    fixed-slack behavior for those, this predicate only opts calendar-bound
    venues into the new session-aware gate.
    """
    return instrument_id.partition(":")[0] in calendar_bound_instrument_prefixes()


_SESSION_CALENDARS: ProcessCache[MarketCalendar, tuple[ExchangeCalendar, pd.Timestamp]] = (
    ProcessCache("rivus.core.market_data.trading_calendar._SESSION_CALENDARS")
)
_KNOWN_CALENDARS: ProcessCache[MarketCalendar, ExchangeCalendar] = ProcessCache(
    "rivus.core.market_data.trading_calendar._KNOWN_CALENDARS"
)
_UNRECORDED_WARNED: ProcessCache[tuple[MarketCalendar, date], None] = ProcessCache(
    "rivus.core.market_data.trading_calendar._UNRECORDED_WARNED"
)


def _session_calendar(calendar_code: MarketCalendar) -> tuple[ExchangeCalendar, pd.Timestamp]:
    return _SESSION_CALENDARS.memo(calendar_code, lambda: _build_session_calendar(calendar_code))


def _build_session_calendar(
    calendar_code: MarketCalendar,
) -> tuple[ExchangeCalendar, pd.Timestamp]:
    """``(calendar over fixed bounds, last date its holidays are known)``.

    The library's default calendar spans 20 years before to 1 year after the day it is built,
    and some exchanges' holiday lists stop at a year end (``bound_max``), past which every
    query raises. Announced closures extend the list; past them every weekday stands in for a
    session, holidays included.
    """
    kind = type(xcals.get_calendar(calendar_code.value))
    first, last = kind.bound_min(), kind.bound_max()
    start = _SESSIONS_START if first is None else max(first, _SESSIONS_START)
    if last is None:
        full = xcals.get_calendar(calendar_code.value, start=start, end=_SESSIONS_END)
        return full, _SESSIONS_END
    listed = _ANNOUNCED_CLOSURES[calendar_code]
    announced = listed[listed > last]
    holidays = pd.DatetimeIndex(kind.precomputed_holidays()).append(announced)
    stand_in = type(
        f"{kind.__name__}WeekdayStandIn",
        (kind,),
        {
            "bound_max": classmethod(lambda cls: _SESSIONS_END),
            "precomputed_holidays": classmethod(lambda cls: holidays),
        },
    )
    known = last if announced.empty else announced[-1] + pd.offsets.YearEnd(0)
    return stand_in(start, _SESSIONS_END), known


def _warn_unrecorded_session(calendar_code: MarketCalendar, day: date) -> None:
    if (calendar_code, day) in _UNRECORDED_WARNED:
        return
    _UNRECORDED_WARNED[(calendar_code, day)] = None
    logger.error(
        "trading_calendar.weekdays_stand_in_for_sessions: no holiday record, "
        "an exchange holiday is treated as a trading day",
        extra={"calendar": calendar_code.value, "date": day.isoformat()},
    )


def calendar_through(calendar_code: MarketCalendar, through: datetime) -> ExchangeCalendar:
    """The calendar to query for dates up to ``through``; logs once per date past the record."""
    calendar, recorded_end = _session_calendar(calendar_code)
    if through.date() > recorded_end.date():
        _warn_unrecorded_session(calendar_code, through.date())
    return calendar


def session_dates_through(calendar_code: MarketCalendar, through: pd.Timestamp) -> pd.DatetimeIndex:
    """Every session date of ``calendar_code`` (naive midnight), for a read reaching ``through``."""
    return calendar_through(calendar_code, through).sessions


def exchange_calendar(calendar_code: MarketCalendar) -> ExchangeCalendar:
    """The sessions recorded or announced, for callers that must refuse rather than stand in:
    a date past them raises ``DateOutOfBounds``.
    """
    calendar, known_end = _session_calendar(calendar_code)
    if known_end == _SESSIONS_END:  # holidays by rule: the library's own span
        return xcals.get_calendar(calendar_code.value)
    return _KNOWN_CALENDARS.memo(
        calendar_code, lambda: type(calendar)(calendar.first_session, known_end)
    )


def last_expected_session(instrument_id: str, end: datetime) -> datetime:
    """The last real trading session on/before ``end`` for ``instrument_id``.

    Calendar-bound instruments get midnight UTC of the session date (the daily bar's nominal stamp).
    """
    calendar_code = resolve_market_calendar(instrument_id)
    if calendar_code is MarketCalendar.CONTINUOUS:
        return end
    calendar = calendar_through(calendar_code, end)
    session = calendar.date_to_session(pd.Timestamp(end.date()), direction="previous")
    return datetime(session.year, session.month, session.day, tzinfo=timezone.utc)


def session_close(instrument_id: str, session: datetime) -> datetime:
    """Close instant (tz-aware UTC) of ``session`` for a calendar-bound instrument."""
    calendar = calendar_through(resolve_market_calendar(instrument_id), session)
    return calendar.session_close(pd.Timestamp(session.date())).to_pydatetime()


def last_session_open(instrument_id: str, moment: datetime) -> datetime:
    """The newest session open at or before ``moment`` for a calendar-bound instrument (UTC)."""
    calendar = calendar_through(resolve_market_calendar(instrument_id), moment)
    after = pd.Timestamp(moment).floor("min") + pd.Timedelta(minutes=1)
    return calendar.previous_open(after).to_pydatetime()


def last_session_close(instrument_id: str, moment: datetime) -> datetime:
    """The newest session close before ``moment`` for a calendar-bound instrument (UTC)."""
    calendar = calendar_through(resolve_market_calendar(instrument_id), moment)
    return calendar.previous_close(pd.Timestamp(moment)).to_pydatetime()


def next_expected_session(instrument_id: str, start: datetime) -> datetime:
    """The next trading session on/after ``start`` for ``instrument_id`` (used by the bar
    cache HEAD-depth gate).

    24/7 instruments return ``start`` unchanged; calendar-bound ones the session date at
    UTC midnight, like ``last_expected_session``.
    """
    calendar_code = resolve_market_calendar(instrument_id)
    if calendar_code is MarketCalendar.CONTINUOUS:
        return start
    calendar = calendar_through(calendar_code, start)
    session = calendar.date_to_session(pd.Timestamp(start.date()), direction="next")
    return datetime(session.year, session.month, session.day, tzinfo=timezone.utc)


def expected_session_dates(
    start: datetime, end: datetime, market_calendar: MarketCalendar
) -> list[datetime]:
    """Every session date in ``[start, end]`` of a calendar-bound market, as UTC midnight.
    ``CONTINUOUS`` raises: its grid is a frequency walk owned by the caller.
    """
    if market_calendar is MarketCalendar.CONTINUOUS:
        raise ValueError(
            "expected_session_dates: continuous calendars have no session dates; "
            "use the frequency-delta grid instead"
        )
    calendar = calendar_through(market_calendar, end)
    # exchange_calendars works in session dates and rejects tz-aware inputs
    # (its tz normalization expects a ``.key``-bearing tzinfo); the returned
    # sessions are naive dates, converted back to the repo's UTC-midnight
    # nominal-date convention below.
    sessions = calendar.sessions_in_range(
        pd.Timestamp(start).tz_localize(None), pd.Timestamp(end).tz_localize(None)
    )
    return [
        datetime(session.year, session.month, session.day, tzinfo=timezone.utc)
        for session in sessions
    ]


def is_trading_session(instrument_id: str, moment: datetime) -> bool:
    """Whether ``moment``'s date is a trading session (order-submission gate): holidays and
    weekends are ``False``, 24/7 instruments always ``True``.

    A session-date check, not intraday hours. An unrecognized venue prefix raises (no
    default calendar); callers filter with ``is_calendar_bound_instrument`` first.
    """
    calendar_code = resolve_market_calendar(instrument_id)
    if calendar_code is MarketCalendar.CONTINUOUS:
        return True
    calendar = calendar_through(calendar_code, moment)
    return bool(calendar.is_session(pd.Timestamp(moment.date())))


def is_trading_now(instrument_id: str, moment: datetime) -> bool:
    """Whether ``moment`` (an instant, not just a date) falls inside the
    instrument's active trading session.
    """
    calendar_code = resolve_market_calendar(instrument_id)
    if calendar_code is MarketCalendar.CONTINUOUS:
        return True
    calendar = calendar_through(calendar_code, moment)
    return bool(calendar.is_open_on_minute(pd.Timestamp(moment)))
