"""The one timestamp-uniqueness rule of the ``sg_*`` field series."""

from __future__ import annotations

from datetime import datetime, timedelta

_STAMP_STEP = timedelta(microseconds=1)


def strictly_increasing_stamp(stamp: datetime, previous: datetime | None) -> datetime:
    """``stamp``, or ``previous`` plus one microsecond when it does not pass ``previous``.

    The field store rejects an equal or earlier stamp; call it in row order.
    """
    if previous is not None and stamp <= previous:
        return previous + _STAMP_STEP
    return stamp
