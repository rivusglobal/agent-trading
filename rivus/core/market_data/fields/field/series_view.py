"""SeriesView — one series' columns, built once and reused by every read of it.

A :class:`SeriesView` is the oldest-first ``(timestamp, value)`` columns a
:class:`~rivus.core.market_data.fields.field.store.FieldStore` read bisects: tz-aware UTC
timestamps, one float per timestamp. A read costs the caller's declared window, never the
position in history, because the view is built when its source changes and not on every call:

- :class:`ExternalViews` serves an ingested field's parquet. The file is revalidated against
  its ``(inode, mtime, size)`` on every read (one ``open`` + ``fstat``, never a parse) so a
  replaced file is read on the next call; a frozen store never revalidates.
- :class:`LiveBarViews` serves the engine's own append-only bar lists, extending a view by the
  bars appended since the last read and rebuilding it only when the list was replaced or
  trimmed.
- :class:`ProviderBarViews` serves a :class:`BarProvider` (shard-backed reads); a frozen store
  parses each (instrument, frequency) once.
"""

from __future__ import annotations

import io
import math
import threading
from array import array
from datetime import datetime, timedelta, timezone
from operator import attrgetter
from pathlib import Path
from typing import BinaryIO, Final, Mapping, MutableSequence, Protocol

import pandas as pd

from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.market_data.bars.provider import BarProvider
from rivus.core.market_data.fields.constant import (
    BUILTIN_BAR_FIELD_TO_BAR_ATTR,
    FIELD_PARQUET_TIMESTAMP_COL,
    FIELD_PARQUET_VALUE_COL,
    NAN_COVERAGE_CHECKED_BAR_FIELDS,
)
from rivus.core.market_data.local_file_io import require_local_file_io


class SeriesView:
    """Columns of one series. Append-only: ``version`` advances whenever rows are added."""

    __slots__ = (
        "timestamps",
        "values",
        "traded_bars",
        "uncovered_traded_bars",
        "version",
        "projections",
        "uniform_delta",
        "uniform_start",
    )

    def __init__(
        self,
        timestamps: list[datetime],
        values: MutableSequence[float],
        traded_bars: int,
        uncovered_traded_bars: int,
    ) -> None:
        self.timestamps = timestamps
        self.values = values
        # Traded bars (volume > 0) and how many of them read NaN: the coverage evidence of the
        # NaN-checked bar fields (quote_volume, base_volume, vwap). Zero for every other series.
        self.traded_bars = traded_bars
        self.uncovered_traded_bars = uncovered_traded_bars
        self.version = 0
        # Calendar value -> (row count, this series projected onto that calendar's sessions).
        self.projections: dict[str, tuple[int, SeriesView]] = {}
        # Longest trailing contiguous run with identical positive step ``uniform_delta``,
        # starting at ``uniform_start``. Maintained by ``_append_bars`` and ``_all_bar_views``;
        # left unverified (``uniform_delta=None, uniform_start=len(timestamps)``) for direct
        # construction.
        self.uniform_delta: timedelta | None = None
        self.uniform_start: int = len(timestamps)


_BAR_FIELD_GETTERS = {
    name: attrgetter(attr) for name, attr in BUILTIN_BAR_FIELD_TO_BAR_ATTR.items()
}


def _utc(ts: datetime) -> datetime:
    if ts.tzinfo is timezone.utc:
        return ts
    return ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)


def _append_bars(view: SeriesView, bars: list[Bar], name: str) -> None:
    get = _BAR_FIELD_GETTERS[name]
    checked = name in NAN_COVERAGE_CHECKED_BAR_FIELDS
    timestamps = view.timestamps
    values = view.values
    prev_ts = timestamps[-1] if timestamps else None
    uniform_delta = view.uniform_delta
    uniform_start = view.uniform_start
    idx = len(timestamps)
    utc = timezone.utc
    for bar in bars:
        ts = bar.timestamp
        if ts.tzinfo is not utc:
            ts = _utc(ts)
        if prev_ts is not None:
            step = ts - prev_ts
            if uniform_delta is None or step != uniform_delta:
                uniform_delta = step
                uniform_start = idx - 1
        prev_ts = ts
        value = float(get(bar))
        timestamps.append(ts)
        values.append(value)
        if checked and float(bar.volume) > 0.0:
            view.traded_bars += 1
            if math.isnan(value):
                view.uncovered_traded_bars += 1
        idx += 1
    view.uniform_delta = uniform_delta
    view.uniform_start = uniform_start
    view.version += 1


def _bar_view(bars: list[Bar], name: str) -> SeriesView:
    view = SeriesView([], array("d"), 0, 0)
    _append_bars(view, bars, name)
    return view


#: Resident bytes per bar of a frozen series: one shared datetime list entry (pointer plus the
#: datetime object) and one 8-byte float per built-in field. Python lists of floats cost 32.
_STAMP_BYTES: Final[int] = 56
_VALUE_BYTES: Final[int] = array("d").itemsize

#: Frozen views a run may keep resident. A run is refused past it, with the counts, rather than
#: killed by the container's OOM killer; 2 GiB leaves the rest of a 4 GiB eval container for the
#: replay and the IC measurement.
MAX_RESIDENT_VIEW_BYTES: Final[int] = 2 * 1024**3


class SeriesViewsTooLargeError(RuntimeError):
    """The frozen series views would exceed the eval container; refused with the estimate."""

    def __init__(self, *, series: int, bars: int, estimate_bytes: int, limit: int) -> None:
        super().__init__(
            f"series views too large for the eval container: {series} series holding {bars} bars "
            f"need an estimated {estimate_bytes} bytes, above the {limit} limit; use a coarser "
            f"bar_frequency, a shorter window or fewer instruments"
        )


def _all_bar_views(bars: list[Bar]) -> dict[str, SeriesView]:
    """Every built-in bar field of ``bars`` in one pass; the views share one timestamp list."""
    timestamps: list[datetime] = []
    prev_ts: datetime | None = None
    uniform_delta: timedelta | None = None
    uniform_start = 0
    utc = timezone.utc
    for idx, bar in enumerate(bars):
        ts = bar.timestamp
        if ts.tzinfo is not utc:
            ts = _utc(ts)
        if prev_ts is not None:
            step = ts - prev_ts
            if uniform_delta is None or step != uniform_delta:
                uniform_delta = step
                uniform_start = idx - 1
        prev_ts = ts
        timestamps.append(ts)
    views: dict[str, SeriesView] = {}
    for name, get in _BAR_FIELD_GETTERS.items():
        values = array("d", (float(get(bar)) for bar in bars))
        view = SeriesView(timestamps, values, 0, 0)
        view.uniform_delta = uniform_delta
        view.uniform_start = uniform_start
        if name in NAN_COVERAGE_CHECKED_BAR_FIELDS:
            for bar, value in zip(bars, values, strict=True):
                if float(bar.volume) > 0.0:
                    view.traded_bars += 1
                    view.uncovered_traded_bars += math.isnan(value)
        view.version = 1
        views[name] = view
    return views


class BarViews(Protocol):
    """Source of the built-in bar fields' views."""

    def view(self, instrument_id: str, frequency: str, name: str) -> SeriesView | None:
        """The view of built-in bar field ``name``, ``None`` when there are no bars."""
        ...


class _LiveEntry:
    __slots__ = ("source", "first_bar", "last_bar", "size", "view")

    def __init__(self, source: list[Bar], view: SeriesView) -> None:
        self.source = source
        self.first_bar = source[0]
        self.last_bar = source[-1]
        self.size = len(source)
        self.view = view

    def extends(self, bars: list[Bar]) -> bool:
        """Whether ``bars`` is the list this entry consumed, possibly with bars appended."""
        return (
            bars is self.source
            and len(bars) >= self.size
            and bars[0] is self.first_bar
            and bars[self.size - 1] is self.last_bar
        )


class LiveBarViews:
    """Views over the engine's live ``{instrument: {frequency: [Bar, ...]}}`` cache.

    The engine appends sealed bars to its lists and replaces a list when it trims or
    reconciles one. A read extends a view by the appended tail; a replaced list, or one whose
    first or last consumed bar changed, rebuilds it. Reads and appends are serialized by the
    caller's engine thread; the lock only keeps two readers of one store from extending twice.
    """

    def __init__(self, bars: Mapping[str, Mapping[str, list[Bar]]]) -> None:
        self._bars = bars
        self._entries: dict[tuple[str, str, str], _LiveEntry] = {}
        self._lock = threading.Lock()

    def view(self, instrument_id: str, frequency: str, name: str) -> SeriesView | None:
        by_frequency = self._bars.get(instrument_id)
        if by_frequency is None:
            return None
        bars = by_frequency.get(frequency)
        if not bars:
            return None
        key = (instrument_id, frequency, name)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or not entry.extends(bars):
                entry = _LiveEntry(bars, _bar_view(bars, name))
                self._entries[key] = entry
            elif len(bars) > entry.size:
                _append_bars(entry.view, bars[entry.size :], name)
                entry.size = len(bars)
                entry.last_bar = bars[-1]
            return entry.view


class ProviderBarViews:
    """Views over a :class:`BarProvider`. Frozen: parse once per series; otherwise every call.

    A frozen series is parsed once into all its field views and its ``Bar`` list is dropped, so a
    run holds compact columns, not the ~376-byte-per-bar objects; the total is bounded by
    :data:`MAX_RESIDENT_VIEW_BYTES`.
    """

    def __init__(self, provider: BarProvider, frozen: bool) -> None:
        self._provider = provider
        self._frozen = frozen
        self._series: dict[tuple[str, str], dict[str, SeriesView]] = {}
        self._resident_bars = 0

    def view(self, instrument_id: str, frequency: str, name: str) -> SeriesView | None:
        if not self._frozen:
            bars = self._provider.get_bars(instrument_id, 0, frequency)
            return _bar_view(bars, name) if bars else None
        key = (instrument_id, frequency)
        if key not in self._series:
            bars = self._provider.get_bars(instrument_id, 0, frequency)
            self._series[key] = _all_bar_views(bars) if bars else {}
            self._resident_bars += len(bars)
            estimate = self._resident_bars * (
                _STAMP_BYTES + len(BUILTIN_BAR_FIELD_TO_BAR_ATTR) * _VALUE_BYTES
            )
            if estimate > MAX_RESIDENT_VIEW_BYTES:
                raise SeriesViewsTooLargeError(
                    series=len(self._series),
                    bars=self._resident_bars,
                    estimate_bytes=estimate,
                    limit=MAX_RESIDENT_VIEW_BYTES,
                )
        return self._series[key].get(name)


class ExternalViews:
    """Views over ingested field parquets, one file per series."""

    def __init__(self, frozen: bool) -> None:
        self._frozen = frozen
        self._views: dict[Path, tuple[tuple[int, int, int], SeriesView]] = {}
        self._invalidation_gen: dict[Path, int] = {}
        self._lock = threading.Lock()

    def _invalidation_gen_locked(self, key: Path) -> int:
        return self._invalidation_gen[key] if key in self._invalidation_gen else 0

    def invalidate(self, path: Path) -> None:
        """Drop the view of ``path``: its writer is this process, which knows it changed."""
        key = path.resolve(strict=False)
        with self._lock:
            self._views.pop(key, None)
            self._invalidation_gen[key] = self._invalidation_gen_locked(key) + 1

    def view(self, path: Path) -> SeriesView | None:
        """The view of the series file at ``path``, ``None`` when the file does not exist."""
        key = path.resolve(strict=False)
        with self._lock:
            cached = self._views.get(key)
            gen_before = self._invalidation_gen_locked(key)
        if cached is not None and self._frozen:
            return cached[1]
        # The writer only ever replaces a series atomically, so absence is stable here.
        file_port = require_local_file_io()
        token = file_port.file_token(key)
        if token is None:
            return None
        if cached is not None and cached[0] == token:
            return cached[1]
        view = _external_view(io.BytesIO(file_port.read_bytes(key)))
        with self._lock:
            if self._invalidation_gen_locked(key) == gen_before:
                self._views[key] = (token, view)
        return view


def _external_view(handle: BinaryIO) -> SeriesView:
    frame = pd.read_parquet(handle)
    ts_series = pd.to_datetime(frame[FIELD_PARQUET_TIMESTAMP_COL], utc=True)
    frame = frame.assign(**{FIELD_PARQUET_TIMESTAMP_COL: ts_series}).sort_values(
        FIELD_PARQUET_TIMESTAMP_COL
    )
    return SeriesView(
        [ts.to_pydatetime() for ts in frame[FIELD_PARQUET_TIMESTAMP_COL]],
        array("d", frame[FIELD_PARQUET_VALUE_COL].astype(float)),
        0,
        0,
    )
