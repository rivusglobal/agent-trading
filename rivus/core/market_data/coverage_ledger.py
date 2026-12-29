"""What we hold, as proven intervals: the types and interval algebra of the coverage ledger.

One representation of coverage per series (concept: ``bar-data-platform.md`` "Coverage"). A
``PRESENT`` interval covers ``[start, end)`` backed by durable bars (tail remedies
``TAIL_TOPUP`` and ``COLD_MISS`` clamp ``PRESENT.end`` to the newest proven bar boundary). A
``PROVEN_EMPTY`` interval says the vendor holds no bars there (a missing head before the first bar
or a missing tail past the newest proven bar) and expires, so the question is asked again later.
The absence of an interval is the only other state.

Intervals are written after the bytes they describe, so the ledger can only under-claim: an
interrupted write leaves a window uncovered and the next ensure fetches it again. A window that ends
inside :data:`BAR_COMPLETENESS_LAG` is never recorded, because the vendor may still revise it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Protocol

from rivus.core.market_data.bars.freshness import series_key_recordable_end
from rivus.core.market_data.catalog.canonical import canonical_field_instrument_id

_FIELD_SERIES = "field:"
ABSENT_CONTENT = "absent"
_FIELD_CHECKED = "field-checked:"
_FIELD_SEED = "field-seed:"


class CoverageKind(StrEnum):
    PRESENT = "PRESENT"
    PROVEN_EMPTY = "PROVEN_EMPTY"


class SeriesConvention(StrEnum):
    """Whether the series' timestamps are proven start-aligned. A read of ``UNVERIFIED`` refuses."""

    VERIFIED = "VERIFIED"
    UNVERIFIED = "UNVERIFIED"


class SeriesVendorConflictError(ValueError):
    """A series is pinned to one vendor; a record naming another is a bug, never a merge."""


class UnrecordableCoverageError(ValueError):
    """The interval ends inside the completeness lag, or mixes vendors, or is malformed."""


@dataclass(frozen=True)
class SeriesPin:
    """What the ledger remembers of a series: its vendor, its epoch and its convention.

    A detected basis break bumps ``epoch`` before any shard is deleted; coverage is read per
    epoch, so the previous epoch's coverage is orphaned rather than deleted.
    """

    vendor: str
    epoch: int
    convention: SeriesConvention


@dataclass(frozen=True)
class CoverageInterval:
    start: datetime
    end: datetime
    kind: CoverageKind
    vendor: str | None
    fetched_at: datetime
    expires_at: datetime | None

    def __post_init__(self) -> None:
        for name in ("start", "end", "fetched_at"):
            if getattr(self, name).tzinfo is None:
                raise UnrecordableCoverageError(f"coverage {name} must be timezone-aware")
        if self.start >= self.end:
            raise UnrecordableCoverageError(f"empty coverage interval [{self.start}, {self.end})")
        if (self.kind is CoverageKind.PROVEN_EMPTY) != (self.expires_at is not None):
            raise UnrecordableCoverageError("exactly a PROVEN_EMPTY interval carries expires_at")

    def touches(self, other: CoverageInterval) -> bool:
        """Overlapping or adjacent: the union of the two is one interval."""
        return self.start <= other.end and other.start <= self.end


@dataclass(frozen=True)
class SeriesContent:
    """The identity of a series' stored file, recorded by the writer that renames it into place.

    ``accepted`` holds the states the file may be in: one digest normally; the replaced state
    (a digest, or ``ABSENT_CONTENT``) and the new digest while the file is renamed into place and
    until the writer confirms it, so a writer that dies in between leaves a file that still
    passes. ``rows`` and ``last_ts`` describe the newest of them. No digest at all: only the
    shape is known.
    """

    accepted: tuple[str, ...]
    rows: int
    last_ts: datetime


class CoverageLedger(Protocol):
    """What ensure needs of the ledger: pins, the current epoch's coverage, the post-write
    record and the identity of a stored series file."""

    def series(self, series_key: str) -> SeriesPin | None:
        """The pin of ``series_key``, or ``None`` for a series no writer has pinned yet."""
        ...

    def current_coverage(self, series_key: str) -> tuple[CoverageInterval, ...]:
        """Every interval of ``series_key`` in its pinned epoch (0 before the first record)."""
        ...

    def coverage_of(self, series_keys: Sequence[str]) -> dict[str, tuple[CoverageInterval, ...]]:
        """``current_coverage`` of many series in one read; a series with none is absent."""
        ...

    def record(
        self,
        series_key: str,
        convention: SeriesConvention,
        interval: CoverageInterval,
        now: datetime,
    ) -> SeriesPin:
        """Merge ``interval`` after its bytes landed; the first call pins the series."""
        ...

    def content_of(self, series_keys: Sequence[str]) -> dict[str, SeriesContent]:
        """The recorded file identity of each series that has one."""
        ...

    def all_content(self) -> dict[str, SeriesContent]:
        """Every recorded file identity, by series key."""
        ...

    def record_content(self, series_key: str, content: SeriesContent) -> None:
        """Set the file identity of ``series_key``, replacing any earlier one."""
        ...

    def swap_content(
        self, series_key: str, expected: SeriesContent | None, content: SeriesContent
    ) -> bool:
        """Set the identity only while it is still ``expected`` (``None``: no identity); ``False``,
        nothing changed, otherwise. The writer's form: its claim expires, so a stalled writer
        must not replace a successor's identity."""
        ...

    def forget_content(self, series_key: str) -> None:
        """Drop the file identity, so the series is next written as a new one."""
        ...

    def pin(self, series_key: str, vendor: str, convention: SeriesConvention) -> SeriesPin:
        """Pin ``series_key`` to ``vendor`` if it has no pin; raise if another vendor holds it."""
        ...

    def bump_epoch(self, series_key: str, vendor: str, convention: SeriesConvention) -> SeriesPin:
        """Open the next epoch of the series after a basis break (pinning it first when new).

        The previous epoch's coverage is orphaned: nothing reads it again. The caller bumps BEFORE
        it deletes or rewrites any byte, so the ledger can never claim a basis that is going away.
        """
        ...


def field_series_key(field_name: str, instrument_id: str) -> str:
    """The days the field series file ``fields/<field_name>/<instrument>.parquet`` holds
    observations for."""
    return f"{_FIELD_SERIES}{field_name}:{canonical_field_instrument_id(instrument_id)}"


def field_check_key(client: str, field_name: str, instrument_id: str) -> str:
    """The days ``client`` completed a check of the series through, found or not."""
    return f"{_FIELD_CHECKED}{client}:{field_name}:{canonical_field_instrument_id(instrument_id)}"


def field_seed_key(field_name: str, instrument_id: str) -> str:
    """The dates prewarm dispatches asked the source for: the seeding window, extended back by
    an older-history fetch to the date it asked from (even when it found nothing, so it is not
    repeated). Its start is the earliest date the series was ever fetched from."""
    return f"{_FIELD_SEED}{field_name}:{canonical_field_instrument_id(instrument_id)}"


def parse_field_series_key(series_key: str) -> tuple[str, str]:
    """``(field, canonical instrument id)`` of a :func:`field_series_key`."""
    if not series_key.startswith(_FIELD_SERIES):
        raise ValueError(f"not a field series key: {series_key!r}")
    field_name, instrument_id = series_key.removeprefix(_FIELD_SERIES).split(":", 1)
    return field_name, instrument_id


def is_field_series_key(series_key: str) -> bool:
    return series_key.startswith((_FIELD_SERIES, _FIELD_CHECKED, _FIELD_SEED))


def ensure_recordable(series_key: str, interval: CoverageInterval, now: datetime) -> None:
    """Refuse a bar interval whose end exceeds the finality horizon at ``now``.

    Calendar-bound daily bar series follow exchange-close finality
    (:func:`series_key_recordable_end`); continuous and intraday bar series keep
    :data:`BAR_COMPLETENESS_LAG`. A field series file is append-only: what is stored is never
    revised, so the lag does not apply to field keys.
    """
    if is_field_series_key(series_key):
        return
    limit = series_key_recordable_end(series_key, now)
    if interval.end > limit:
        raise UnrecordableCoverageError(
            f"coverage ending {interval.end.isoformat()} is past the recordable horizon "
            f"{limit.isoformat()} at {now.isoformat()}; the vendor may still revise it"
        )


def merge_interval(touching: Iterable[CoverageInterval], new: CoverageInterval) -> CoverageInterval:
    """The one interval that replaces ``new`` and every same-kind interval in ``touching``.

    ``touching`` must all touch ``new`` and share its kind. Their vendors must agree; an interval
    seeded from the shard listing has none and takes the vendor of what it merges with. A merged
    ``PROVEN_EMPTY`` expires with its earliest live part, so a merge never extends an unexpired
    proof, while an older proof already expired by ``new.fetched_at`` is superseded by ``new``.
    """
    touching_list = list(touching)
    all_parts = [new, *touching_list]
    for part in all_parts:
        if part.kind is not new.kind:
            raise UnrecordableCoverageError("cannot merge intervals of different kinds")
        if not part.touches(new):
            raise UnrecordableCoverageError("cannot merge an interval that does not touch")
    vendors = {part.vendor for part in all_parts if part.vendor is not None}
    if len(vendors) > 1:
        raise SeriesVendorConflictError(f"coverage from vendors {sorted(vendors)} cannot merge")
    active_parts = [
        new,
        *(
            part
            for part in touching_list
            if not (
                part.kind is CoverageKind.PROVEN_EMPTY
                and part.expires_at is not None
                and part.fetched_at < new.fetched_at
                and part.expires_at <= new.fetched_at
            )
        ),
    ]
    expiries = [part.expires_at for part in active_parts if part.expires_at is not None]
    return CoverageInterval(
        start=min(part.start for part in active_parts),
        end=max(part.end for part in active_parts),
        kind=new.kind,
        vendor=next(iter(vendors), None),
        fetched_at=max(part.fetched_at for part in active_parts),
        expires_at=min(expiries) if expiries else None,
    )


def uncovered(
    window_start: datetime,
    window_end: datetime,
    intervals: Iterable[CoverageInterval],
    now: datetime,
) -> tuple[tuple[datetime, datetime], ...]:
    """The parts of ``[window_start, window_end)`` that no usable interval covers, in order.

    ``PRESENT`` always covers; ``PROVEN_EMPTY`` covers only until it expires. Where the two kinds
    overlap, ``PRESENT`` wins by being a cover too: the answer is the window minus their union.
    """
    usable = sorted(
        (i.start, i.end)
        for i in intervals
        if i.kind is CoverageKind.PRESENT or (i.expires_at is not None and i.expires_at > now)
    )
    gaps: list[tuple[datetime, datetime]] = []
    cursor = window_start
    for start, end in usable:
        if end <= cursor:
            continue
        if start >= window_end:
            break
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
        if cursor >= window_end:
            break
    if cursor < window_end:
        gaps.append((cursor, window_end))
    return tuple(gaps)
