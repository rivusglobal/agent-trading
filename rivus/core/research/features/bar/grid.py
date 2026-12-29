"""The expected-bar grid a panel lives on, as a typed value.

The sole authority for panel timestamps, lookback windows and session positions, so labels and
features cannot disagree about what a bar is.
For an index universe it also says which (row, name) panel cells exist (:meth:`members_only`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from rivus.core.infra.process.state import ProcessCache
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.market_data.catalog.index_membership import MembershipSchedule
from rivus.core.market_data.trading_calendar import (
    MarketCalendar,
    is_calendar_bound_instrument,
    resolve_market_calendar,
    session_dates_through,
)


def membership_cells(
    membership: MembershipSchedule | None, index: pd.Index, columns: pd.Index
) -> pd.DataFrame:
    """True where ``columns``' name was a member on the date of ``index``'s row; all True
    without a membership."""
    cells = np.ones((len(index), len(columns)), dtype=bool)
    if membership is not None:
        days = np.array([stamp.date() for stamp in index], dtype="datetime64[D]")
        for column, name in enumerate(columns):
            held = np.zeros(len(index), dtype=bool)
            for first, until in membership.spans_of(str(name)):
                after = days >= np.datetime64(first)
                held |= after if until is None else after & (days < np.datetime64(until))
            cells[:, column] = held
    return pd.DataFrame(cells, index=index, columns=columns)


@dataclass(frozen=True)
class BarGrid:
    """The expected-bar grid of a panel: interval plus trading calendar. ``bar_delta`` is
    derived from ``FREQUENCY_DELTAS``.

    Calendar-bound grids require ``D_1`` (exchange calendars are date sequences);
    intraday ones raise rather than fall back to elapsed time.
    """

    bar_frequency: Frequency
    market_calendar: MarketCalendar
    #: Per-day index membership of the panel's names; None: every name is in every row.
    membership: MembershipSchedule | None = field(default=None, hash=False)

    @staticmethod
    def supports(bar_frequency: Frequency, market_calendar: MarketCalendar) -> bool:
        """Whether this grid exists: exchange calendars are date sequences, so only ``D_1``."""
        return market_calendar is MarketCalendar.CONTINUOUS or bar_frequency is Frequency.D_1

    def __post_init__(self) -> None:
        if not self.supports(self.bar_frequency, self.market_calendar):
            raise ValueError(
                f"BarGrid: calendar-bound market_calendar {self.market_calendar!r} requires "
                f"bar_frequency={Frequency.D_1!r} (exchange_calendars has no intraday session "
                f"support); got bar_frequency={self.bar_frequency!r}"
            )

    def nominal_stamp(
        self,
        timestamp: datetime,
        day_cache: dict[date, datetime | None] | None = None,
    ) -> datetime:
        """The grid's nominal point for ``timestamp``'s UTC date (so session-close stamps
        project onto their session).

        Assumes no adapter stamps local midnight east of UTC. Returns the input for
        continuous grids and non-sessions; naive timestamps raise. ``day_cache`` memoises.
        """
        if timestamp.tzinfo is None:
            raise ValueError(
                f"naive timestamp {timestamp.isoformat()!r}; bar timestamps must be "
                "timezone-aware (UTC)"
            )
        if self.market_calendar is MarketCalendar.CONTINUOUS:
            return timestamp
        stamped = timestamp.astimezone(timezone.utc)
        day = stamped.date()
        if day_cache is not None and day in day_cache:
            cached = day_cache[day]
            return timestamp if cached is None else cached
        day_start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
        points = self.points_in_range(day_start, day_start)
        nominal = points[0] if points else None
        if day_cache is not None:
            day_cache[day] = nominal
        return timestamp if nominal is None else nominal

    def session_points_by_date(self, start: datetime, end: datetime) -> dict[date, datetime]:
        """Every session point in ``[start, end]`` keyed by its UTC date."""
        if self.market_calendar is MarketCalendar.CONTINUOUS:
            return {}
        return {
            point.astimezone(timezone.utc).date(): point
            for point in self.points_in_range(start, end)
        }

    def member_cells(self, index: pd.Index, columns: pd.Index) -> pd.DataFrame:
        """True where ``columns``' name was a member on the date of ``index``'s row."""
        return membership_cells(self.membership, index, columns)

    def members_only(self, panel: pd.DataFrame) -> pd.DataFrame:
        """``panel`` with every non-member cell NaN; unchanged without a membership."""
        if self.membership is None:
            return panel
        return panel.where(self.member_cells(panel.index, panel.columns))

    @property
    def bar_delta(self) -> timedelta:
        return FREQUENCY_DELTAS[self.bar_frequency]

    def points_in_range(self, start: datetime, end: datetime) -> list[datetime]:
        """Every expected grid point in ``[start, end]``, oldest first: a dense ``bar_delta``
        walk when continuous, else real sessions at UTC midnight.
        """
        if end < start:
            return []
        if self.market_calendar is MarketCalendar.CONTINUOUS:
            delta = self.bar_delta
            points: list[datetime] = []
            ts = start
            while ts <= end:
                points.append(ts)
                ts = ts + delta
            return points
        bounds = self._session_dates(pd.DatetimeIndex([start, end]))
        sessions = _sessions_between(self.market_calendar, bounds[0], bounds[1])
        return [_session_to_utc_midnight(session) for session in sessions]

    def points_ending_at_tuple(self, asof: datetime, count: int) -> tuple[datetime, ...]:
        """Immutable tuple form of :meth:`points_ending_at`, shared across reads at a step."""
        if count < 1:
            raise ValueError(f"BarGrid.points_ending_at: count must be >= 1, got {count}")
        if self.market_calendar is MarketCalendar.CONTINUOUS:
            return _continuous_points_ending_at(asof, self.bar_delta, count)
        session_date = self._session_dates(pd.DatetimeIndex([asof]))[0]
        return _session_window(self.market_calendar, session_date, count)

    def points_ending_at(self, asof: datetime, count: int) -> list[datetime]:
        """The ``count`` grid points ending at ``asof`` (inclusive), oldest first.

        Calendar-bound: ``asof`` must be a session and the calendar must reach back far
        enough, else raise, so a window never silently starts elsewhere.
        """
        return list(self.points_ending_at_tuple(asof, count))

    def instrument_window(self, instrument_id: str, asof: datetime) -> tuple[BarGrid, datetime]:
        """``(grid, window end)`` of a trailing lookback on one instrument.

        A daily read of an exchange-calendar venue walks its sessions even on an engine's
        CONTINUOUS grid, ending at the first session on or after ``asof``'s date: the same
        bars an evaluation reads at that session. Everything else is ``(self, asof)``.
        """
        if (
            self.market_calendar is not MarketCalendar.CONTINUOUS
            or self.bar_frequency is not Frequency.D_1
            or not is_calendar_bound_instrument(instrument_id)
        ):
            return self, asof
        if asof.tzinfo is None:
            raise ValueError("BarGrid.instrument_window: asof must be tz-aware")
        calendar = resolve_market_calendar(instrument_id)
        end = _session_on_or_after(calendar, asof.astimezone(timezone.utc).date())
        return BarGrid(self.bar_frequency, calendar, self.membership), end

    def session_positions(self, index: pd.DatetimeIndex) -> np.ndarray:
        """Position of each entry in the exchange session sequence, ``-1`` for non-sessions.
        Calendar-bound grids only.
        """
        if len(index) == 0:
            return np.array([], dtype=np.int64)
        session_dates = self._session_dates(index)
        sessions = _sessions_between(self.market_calendar, session_dates[0], session_dates[-1])
        return sessions.get_indexer(session_dates)

    def _session_dates(self, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        """Normalise ``index`` to naive-midnight session dates (daily bars are UTC midnight of
        the nominal date). A naive index raises: assuming UTC could shift every row a session
        and still look like a plausible IC.
        """
        if index.tz is None:
            raise ValueError(
                "BarGrid: tz-naive timestamps on a calendar-bound BarGrid "
                f"(market_calendar={self.market_calendar!r}). Daily calendar-bound "
                "Bar.timestamp values are tz-aware UTC by convention; a tz-naive value "
                "must not be silently localized under an assumed timezone."
            )
        return index.tz_convert("UTC").tz_localize(None).normalize()


def _sessions_between(
    calendar: MarketCalendar, first: pd.Timestamp, last: pd.Timestamp
) -> pd.DatetimeIndex:
    sessions = session_dates_through(calendar, last)
    return sessions[sessions.searchsorted(first) : sessions.searchsorted(last, side="right")]


_CONTINUOUS_WINDOW_CACHE_MAX = 64
_CONTINUOUS_WINDOWS: ProcessCache[tuple[datetime, timedelta, int], tuple[datetime, ...]] = (
    ProcessCache("rivus.core.research.features.bar.grid._CONTINUOUS_WINDOWS")
)


def _continuous_points_ending_at(
    asof: datetime, delta: timedelta, count: int
) -> tuple[datetime, ...]:
    key = (asof, delta, count)
    cached = _CONTINUOUS_WINDOWS.get(key)
    if cached is not None:
        return cached
    if len(_CONTINUOUS_WINDOWS) >= _CONTINUOUS_WINDOW_CACHE_MAX:
        _CONTINUOUS_WINDOWS.clear()
    points = tuple(asof - delta * i for i in range(count - 1, -1, -1))
    _CONTINUOUS_WINDOWS[key] = points
    return points


_SESSION_ON_OR_AFTER: ProcessCache[tuple[MarketCalendar, date], datetime] = ProcessCache(
    "rivus.core.research.features.bar.grid._SESSION_ON_OR_AFTER"
)
_SESSION_WINDOWS: ProcessCache[tuple[MarketCalendar, pd.Timestamp, int], tuple[datetime, ...]] = (
    ProcessCache("rivus.core.research.features.bar.grid._SESSION_WINDOWS")
)


def _session_on_or_after(calendar: MarketCalendar, day: date) -> datetime:
    return _SESSION_ON_OR_AFTER.memo(
        (calendar, day), lambda: _compute_session_on_or_after(calendar, day)
    )


def _compute_session_on_or_after(calendar: MarketCalendar, day: date) -> datetime:
    wanted = pd.Timestamp(day)
    sessions = session_dates_through(calendar, wanted)
    return _session_to_utc_midnight(sessions[sessions.searchsorted(wanted)])


def _session_window(
    calendar: MarketCalendar, session_date: pd.Timestamp, count: int
) -> tuple[datetime, ...]:
    return _SESSION_WINDOWS.memo(
        (calendar, session_date, count),
        lambda: _compute_session_window(calendar, session_date, count),
    )


def _compute_session_window(
    calendar: MarketCalendar, session_date: pd.Timestamp, count: int
) -> tuple[datetime, ...]:
    """The ``count`` sessions ending at ``session_date``, shared by every name read at a bar."""
    sessions = session_dates_through(calendar, session_date)
    end_position = int(sessions.get_indexer([session_date])[0])
    if end_position < 0:
        raise ValueError(
            f"BarGrid.points_ending_at: {session_date.date()} is not a trading session "
            f"on calendar {calendar!r}; a trailing window can only end on a real session."
        )
    start_position = end_position - count + 1
    if start_position < 0:
        raise ValueError(
            f"BarGrid.points_ending_at: calendar {calendar!r} has only "
            f"{end_position + 1} sessions on or before {session_date.date()}, fewer than the "
            f"{count} requested."
        )
    return tuple(
        _session_to_utc_midnight(session) for session in sessions[start_position : end_position + 1]
    )


def _session_to_utc_midnight(session: pd.Timestamp) -> datetime:
    """A tz-naive ``exchange_calendars`` session date as tz-aware UTC midnight."""
    return datetime(session.year, session.month, session.day, tzinfo=timezone.utc)


def member_day_coverage(
    membership: MembershipSchedule,
    bar_days: Mapping[str, set[date]],
    start: datetime,
    end: datetime,
) -> float | None:
    """Share of member sessions in ``[start, end)`` with a bar; None with no member session.

    A leaver also owes one bar to sell on, after its first non-member session, so a position
    that would be stuck never reads complete.
    Counts every member of the schedule, including one the run never loaded. ``bar_days`` is the
    dates with a bar per canonical symbol. XNYS: only US basket ETFs have a schedule. Truncated,
    so only a complete window reads 1.0.
    """
    grid = BarGrid(Frequency.D_1, MarketCalendar.XNYS)
    sessions = [p.date() for p in grid.points_in_range(start, end) if p.date() < end.date()]
    expected = covered = 0
    for name in membership.spans:
        member_days = {day for day in sessions if membership.is_member(name, day)}
        expected += len(member_days)
        traded = bar_days[name] if name in bar_days else set()
        covered += len(member_days & traded)
        for first, until in membership.spans[name]:
            if until is None or not any(first <= day < until for day in member_days):
                continue
            # The exit is queued on the first session outside and fills on a later bar.
            fills_on = [day for day in sessions if day >= until][1:]
            if fills_on:
                expected += 1
                covered += not traded.isdisjoint(fills_on)
    return None if expected == 0 else (covered * 1_000_000 // expected) / 1_000_000
