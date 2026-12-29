"""Point-in-time membership of one declared index; the protocol through which
``universe_asof`` sees it without importing the basket store.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from rivus.core.market_data.catalog.canonical import canonical_symbol

#: The eval job meta / config key a frozen :class:`MembershipSchedule` travels under.
UNIVERSE_MEMBERSHIP_KEY = "universe_membership"
#: Job record and result keys naming which membership a run used and what filings it came from.
UNIVERSE_MEMBERSHIP_VERSION_KEY = "universe_membership_version"
UNIVERSE_MEMBERSHIP_SOURCE_KEY = "universe_membership_source"
#: Result key: share of member sessions in the window that had a price bar.
UNIVERSE_MEMBER_DAY_COVERAGE_KEY = "universe_member_day_coverage"


class IndexMembership(Protocol):
    """Members of one index, as of a date or over a window."""

    def members_at(self, as_of: dt.date) -> frozenset[str]:
        """Members of the snapshot effective at ``as_of`` (latest filed at or before it)."""
        ...

    def members_over(self, start: dt.date, end: dt.date) -> frozenset[str]:
        """Union of members of every snapshot effective at some point in ``[start, end]``."""
        ...


@dataclass(frozen=True)
class MembershipSchedule:
    """The days each name was a member: canonical symbol to half-open ``[first, until)`` spans.

    ``until`` None means still a member at the last snapshot read. Frozen into a run at dispatch,
    so the net-isolated child reads membership from its config, never from a store.
    """

    spans: Mapping[str, tuple[tuple[dt.date, dt.date | None], ...]]

    @classmethod
    def from_snapshots(
        cls, snapshots: Sequence[tuple[dt.date, frozenset[str]]]
    ) -> MembershipSchedule:
        """``snapshots``: ``(effective day, members)`` in strictly increasing day order."""
        spans: dict[str, list[tuple[dt.date, dt.date | None]]] = {}
        previous: frozenset[str] = frozenset()
        for day, members in snapshots:
            for name in members - previous:
                spans.setdefault(name, []).append((day, None))
            for name in previous - members:
                spans[name][-1] = (spans[name][-1][0], day)
            previous = members
        return cls({name: tuple(held) for name, held in spans.items()})

    @property
    def version(self) -> str:
        """Content hash: equal exactly when two runs used the same member days."""
        text = json.dumps(self.to_config(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def members_ever(self) -> frozenset[str]:
        return frozenset(self.spans)

    def spans_of(self, instrument_id: str) -> tuple[tuple[dt.date, dt.date | None], ...]:
        name = canonical_symbol(instrument_id)
        return self.spans[name] if name in self.spans else ()

    def is_member(self, instrument_id: str, day: dt.date) -> bool:
        return any(
            first <= day and (until is None or day < until)
            for first, until in self.spans_of(instrument_id)
        )

    def is_member_during(self, instrument_id: str, first_day: dt.date, last_day: dt.date) -> bool:
        """A member on at least one day of ``[first_day, last_day]``."""
        return any(
            first <= last_day and (until is None or first_day < until)
            for first, until in self.spans_of(instrument_id)
        )

    def to_config(self) -> dict[str, list[list[str | None]]]:
        return {
            name: [
                [first.isoformat(), None if until is None else until.isoformat()]
                for first, until in held
            ]
            for name, held in sorted(self.spans.items())
        }

    @classmethod
    def from_config(cls, raw: Mapping[str, Sequence[Sequence[str | None]]]) -> MembershipSchedule:
        return cls(
            {
                name: tuple(
                    (
                        dt.date.fromisoformat(str(first)),
                        None if until is None else dt.date.fromisoformat(until),
                    )
                    for first, until in held
                )
                for name, held in raw.items()
            }
        )
