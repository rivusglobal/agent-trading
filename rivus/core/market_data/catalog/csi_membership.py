"""Point-in-time CSI index membership as dated spans, and the diff that maintains them.

``MembershipSpan`` is the maintained series: one row per (index, name, continuous stay). A new
CSIndex list is applied with :func:`apply_constituent_list`; the one-time load from the monthly
seed is :func:`spans_from_seed`. Pure functions, no I/O.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Final

import pandas as pd

from rivus.core.market_data.catalog.seed_data import CsiMembershipSnapshot
from rivus.core.market_data.trading_calendar import MarketCalendar, calendar_through

INDEX_SIZE: Final[Mapping[str, int]] = {"300": 300, "500": 500}
# A list differing from the stored one by more than this share of the index is a bad fetch.
MAX_CHANGED_SHARE: Final = 0.2
# Longest A-share closure (Golden Week) plus a weekend; an older list is a stale file.
MAX_LIST_AGE_DAYS: Final = 14
# Seed changes of at least this many names are scheduled rebalances; ad hoc swaps move 1-2.
MIN_REBALANCE_CHANGES: Final = 5
_REBALANCE_MONTHS: Final = (6, 12)
_MIN_XSHG_DATE: Final = dt.date(1990, 12, 3)
_MAX_XSHG_DATE: Final = dt.date(2100, 12, 31)


class MembershipSource(StrEnum):
    """Evidence for the latest boundary of a span (its close once closed, else its open)."""

    SEED_MONTHLY = "seed_monthly"
    SEED_REBALANCE = "seed_rebalance"
    CSINDEX_DIFF = "csindex_diff"


class MembershipListError(ValueError):
    """A constituent list that must not be applied: wrong size, too many changes, or stale."""


@dataclass(frozen=True)
class MembershipSpan:
    """``instrument_id`` was a member of ``index_code`` on ``[effective_from, effective_to)``;
    ``effective_to`` None means still a member. ``announced_at`` is None when unknown."""

    index_code: str
    instrument_id: str
    effective_from: dt.date
    effective_to: dt.date | None
    source: MembershipSource
    announced_at: dt.date | None


@dataclass(frozen=True)
class RebalanceNotice:
    """A published scheduled rebalance: in force after the close on ``after_close``, swapping
    ``changed`` (index code, names swapped) names."""

    announced_at: dt.date
    after_close: dt.date
    changed: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        if self.announced_at > self.after_close:
            raise ValueError(
                f"RebalanceNotice announced_at {self.announced_at} "
                f"is after after_close {self.after_close}"
            )
        seen: set[str] = set()
        for code, count in self.changed:
            if code in seen:
                raise ValueError(f"RebalanceNotice has duplicate index code {code!r}")
            if count <= 0:
                raise ValueError(
                    f"RebalanceNotice count for {code!r} must be positive, got {count}"
                )
            seen.add(code)


@dataclass(frozen=True)
class MembershipStamp:
    """Provenance of a constituent list update: effective date, source, and announcement date."""

    effective: dt.date
    source: MembershipSource
    announced_at: dt.date | None = None

    def __post_init__(self) -> None:
        if self.announced_at is not None and self.announced_at > self.effective:
            raise ValueError(
                f"MembershipStamp announced_at {self.announced_at} "
                f"is after effective {self.effective}"
            )


@dataclass(frozen=True)
class ChangeCounts:
    """Number of names added to and removed from an index in one update."""

    added: int
    removed: int


@dataclass(frozen=True)
class MembershipChange:
    index_code: str
    instrument_id: str
    effective: dt.date
    added: bool


def rebalance_effective_date(year: int, month: int) -> dt.date:
    """First trading day after the second Friday of ``month`` (the CSI June/December rule)."""
    first = dt.date(year, month, 1)
    return _session_after(first + dt.timedelta(days=(4 - first.weekday()) % 7 + 7))


def _session_after_in_bounds(day: dt.date) -> dt.date | None:
    if day >= _MAX_XSHG_DATE:
        return None
    next_day = day + dt.timedelta(days=1)
    if next_day < _MIN_XSHG_DATE:
        return None
    after = pd.Timestamp(next_day)
    calendar = calendar_through(MarketCalendar.XSHG, after.to_pydatetime())
    if after > calendar.last_session:
        return None
    result = calendar.date_to_session(after, direction="next").date()
    return result if result > day else None


def _session_after(day: dt.date) -> dt.date:
    result = _session_after_in_bounds(day)
    if result is None:
        raise ValueError(f"Date {day} is outside the XSHG trading calendar bounds")
    return result


def _last_boundary(spans: Sequence[MembershipSpan], index_code: str) -> dt.date:
    return max(
        (
            b
            for s in spans
            if s.index_code == index_code
            for b in (s.effective_from, s.effective_to)
            if b is not None
        ),
        default=dt.date.min,
    )


def _instrument_id(code: str) -> str:
    return f"ashare_equity:{code}"


def apply_constituent_list(
    spans: Sequence[MembershipSpan],
    *,
    index_code: str,
    members: Iterable[str],
    stamp: MembershipStamp,
) -> tuple[tuple[MembershipSpan, ...], tuple[MembershipChange, ...]]:
    """Close the stays of names missing from ``members`` and open stays for new names.

    ``members`` are fetch symbols (``600519.SH``). ``stamp.effective`` must be strictly after
    every boundary already stored for the index, so history is never rewritten.
    """
    if stamp.announced_at is not None and stamp.announced_at > stamp.effective:
        raise MembershipListError(
            f"CSI {index_code} announced_at {stamp.announced_at} is after effective "
            f"{stamp.effective}"
        )
    wanted = frozenset(_instrument_id(code) for code in members)
    mine = [s for s in spans if s.index_code == index_code]
    open_by_id = {s.instrument_id: s for s in mine if s.effective_to is None}
    changes = tuple(
        MembershipChange(index_code, name, stamp.effective, added=False)
        for name in sorted(open_by_id.keys() - wanted)
    ) + tuple(
        MembershipChange(index_code, name, stamp.effective, added=True)
        for name in sorted(wanted - open_by_id.keys())
    )
    if not changes:
        return tuple(spans), ()
    last = _last_boundary(spans, index_code)
    if stamp.effective <= last:
        raise MembershipListError(
            f"CSI {index_code} change dated {stamp.effective} is not after stored boundary {last}"
        )
    removed = {c.instrument_id for c in changes if not c.added}
    out = [
        replace(
            s,
            effective_to=stamp.effective,
            source=stamp.source,
            announced_at=stamp.announced_at,
        )
        if s.index_code == index_code and s.effective_to is None and s.instrument_id in removed
        else s
        for s in spans
    ]
    out.extend(
        MembershipSpan(
            index_code,
            c.instrument_id,
            stamp.effective,
            None,
            stamp.source,
            stamp.announced_at,
        )
        for c in changes
        if c.added
    )
    return tuple(out), changes


def check_list_plausible(
    spans: Sequence[MembershipSpan],
    index_code: str,
    members: Sequence[str],
    *,
    list_date: dt.date,
    today: dt.date,
) -> None:
    """Circuit breaker: reject a future or stale list, an empty or short list, and a list that
    rewrites the index."""
    if not 0 <= (today - list_date).days <= MAX_LIST_AGE_DAYS:
        raise MembershipListError(f"CSI {index_code} list dated {list_date} on {today}")
    expected = INDEX_SIZE[index_code]
    if len(members) != expected or len(set(members)) != expected:
        raise MembershipListError(
            f"CSI {index_code} list has {len(members)} rows and {len(set(members))} distinct "
            f"names, expected {expected}"
        )
    held = {s.instrument_id for s in spans if s.index_code == index_code and s.effective_to is None}
    changed = held ^ {_instrument_id(code) for code in members}
    if held and len(changed) > MAX_CHANGED_SHARE * 2 * expected:
        raise MembershipListError(
            f"CSI {index_code} list changes {len(changed)} names against the stored list"
        )


def membership_diff(
    spans: Sequence[MembershipSpan], index_code: str, members: Iterable[str]
) -> tuple[frozenset[str], frozenset[str]]:
    """(added, removed) instrument ids of ``members`` against the stored current members."""
    held = {s.instrument_id for s in spans if s.index_code == index_code and s.effective_to is None}
    wanted = {_instrument_id(code) for code in members}
    return frozenset(wanted - held), frozenset(held - wanted)


def announced_change(
    spans: Sequence[MembershipSpan],
    index_code: str,
    *,
    counts: ChangeCounts,
    list_date: dt.date,
    notices: Sequence[RebalanceNotice],
) -> tuple[dt.date, dt.date] | None:
    """(effective, announced_at) of the one published rebalance that explains the change:
    announced on or before ``after_close``, in force after the last stored boundary, by
    ``list_date``, swapping exactly this many names. None when no notice, or more than one,
    does; a date is never inferred."""
    if counts.added <= 0 or counts.added != counts.removed:
        return None
    last = _last_boundary(spans, index_code)
    matches: list[tuple[dt.date, dt.date]] = []
    for notice in notices:
        if notice.announced_at > notice.after_close or notice.after_close >= list_date:
            continue
        if (index_code, counts.added) not in notice.changed:
            continue
        effective = _session_after_in_bounds(notice.after_close)
        if effective is None or not (notice.after_close < effective <= list_date):
            continue
        if last < effective:
            matches.append((effective, notice.announced_at))
    return matches[0] if len(matches) == 1 else None


def _latest_rebalance_between(after: dt.date, before: dt.date) -> dt.date | None:
    found = [
        d
        for y in range(after.year, before.year + 1)
        for m in _REBALANCE_MONTHS
        if after < (d := rebalance_effective_date(y, m)) < before
    ]
    return max(found, default=None)


def spans_from_seed(
    snapshots: Sequence[CsiMembershipSnapshot],
) -> tuple[MembershipSpan, ...]:
    """One-time load of the monthly seed. A change first visible in the snapshot stamped ``b``
    is dated to ``b`` (the latest it can have taken effect) unless it moves at least
    ``MIN_REBALANCE_CHANGES`` names and a scheduled rebalance falls after the stored boundaries
    and before ``b``: then it is that rebalance (the vendor stamp lags it by up to a few months)."""
    spans: tuple[MembershipSpan, ...] = ()
    for index_code in sorted({s.index_code for s in snapshots}):
        own = [s for s in snapshots if s.index_code == index_code]
        spans, _ = apply_constituent_list(
            spans,
            index_code=index_code,
            members=own[0].members,
            stamp=MembershipStamp(
                effective=own[0].month,
                source=MembershipSource.SEED_MONTHLY,
            ),
        )
        for previous, snap in zip(own, own[1:], strict=False):
            changed = len(set(previous.members) ^ set(snap.members))
            rebalance = (
                _latest_rebalance_between(_last_boundary(spans, index_code), snap.month)
                if changed >= 2 * MIN_REBALANCE_CHANGES
                else None
            )
            spans, _ = apply_constituent_list(
                spans,
                index_code=index_code,
                members=snap.members,
                stamp=MembershipStamp(
                    effective=snap.month if rebalance is None else rebalance,
                    source=(
                        MembershipSource.SEED_MONTHLY
                        if rebalance is None
                        else MembershipSource.SEED_REBALANCE
                    ),
                ),
            )
    return spans


def members_over(
    spans: Sequence[MembershipSpan], index_code: str, start: dt.date, end: dt.date
) -> frozenset[str]:
    """Members on at least one day of ``[start, end)``."""
    return frozenset(
        s.instrument_id
        for s in spans
        if s.index_code == index_code
        and s.effective_from < end
        and (s.effective_to is None or start < s.effective_to)
    )


def members_on(spans: Sequence[MembershipSpan], index_code: str, day: dt.date) -> frozenset[str]:
    return frozenset(
        s.instrument_id
        for s in spans
        if s.index_code == index_code
        and s.effective_from <= day
        and (s.effective_to is None or day < s.effective_to)
    )
