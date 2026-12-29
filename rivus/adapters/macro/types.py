"""Small value types of the ``macro_release`` source."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime


@dataclass(frozen=True)
class HttpPage:
    """A fetched document and the server's ``Last-Modified`` instant, when it states one."""

    content: bytes
    last_modified: datetime | None


# None means the publisher has no such document (HTTP 404).
HttpGet = Callable[[str], HttpPage | None]


@dataclass(frozen=True)
class FirstPrint:
    """A headline figure as its publisher first released it.

    ``actual`` is a percent change, ``ref_period`` the first day of the month or quarter it
    describes, ``release_ts`` the publisher's release instant (UTC).
    """

    release_ts: datetime
    ref_period: date
    actual: float


@dataclass(frozen=True)
class MacroSeriesSpec:
    """One release series: its instrument, publisher reader and trend history.

    ``fetch(since, now, get)`` returns the first prints released up to ``now`` that a window
    needs. ``history_years`` before the window's year are read so its surprise has a full trend,
    and ``since`` is that year's first day; None means the reader counts prior releases itself
    and ``since`` is the window's start.
    """

    instrument_id: str
    history_years: int | None
    fetch: Callable[[date, datetime, HttpGet], tuple[FirstPrint, ...]]


@dataclass(frozen=True)
class FomcMeeting:
    """One FOMC statement: its release instant (UTC) and whether the meeting was unscheduled."""

    statement_ts: datetime
    unscheduled: bool
