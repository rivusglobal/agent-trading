"""``PeriodFetchSource``: the client contract for ``PeriodCacheCoordinator``.

An ABC, not a Protocol, so a subclass missing a method fails at instantiation.
Deliberately no ``**kwargs`` on ``fetch_period``: venue knobs (API key, timeouts, base
URL) live in the concrete client's frozen-dataclass ``__init__``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

import pyarrow as pa


class PeriodGrain(StrEnum):
    """The calendar granularity a `PeriodFetchSource` is keyed on."""

    DAY = "day"
    MONTH = "month"
    QUARTER = "quarter"
    YEAR = "year"


@dataclass(frozen=True)
class CachePeriod:
    """One calendar period, keyed by AVAILABILITY period — never fiscal period.

    A document available after its
    nominal fiscal period (e.g. a Q3 transcript published in November) must be
    keyed under the period it actually became available in. Fiscal period is a
    data column a source may choose to carry, never part of this key.

    ``index`` is 1-based within the grain: always 1 for YEAR; 1-4 for QUARTER;
    1-12 for MONTH; 1-366 for DAY (ordinal day-of-year -- DAY carries no
    separate month field, so a full calendar date is only representable as
    ``(year, ordinal-day)``; recover the calendar date via
    ``date(year, 1, 1) + timedelta(days=index - 1)``).
    """

    grain: PeriodGrain
    year: int
    index: int

    def __post_init__(self) -> None:
        bounds = {
            PeriodGrain.YEAR: 1,
            PeriodGrain.QUARTER: 4,
            PeriodGrain.MONTH: 12,
            PeriodGrain.DAY: 366,
        }
        max_index = bounds[self.grain]
        if not (1 <= self.index <= max_index):
            raise ValueError(
                f"CachePeriod(grain={self.grain!r}, index={self.index!r}) out of "
                f"range: index must be in [1, {max_index}] for grain {self.grain!r}"
            )

    @property
    def key(self) -> str:
        """One canonical key string per grain, e.g. ``"2025Q3"``, ``"2025M03"``,
        ``"2025"``, ``"2025D015"``."""
        if self.grain is PeriodGrain.YEAR:
            return f"{self.year}"
        if self.grain is PeriodGrain.QUARTER:
            return f"{self.year}Q{self.index}"
        if self.grain is PeriodGrain.MONTH:
            return f"{self.year}M{self.index:02d}"
        return f"{self.year}D{self.index:03d}"


def quarter_span(start: date, end: date) -> list[CachePeriod]:
    """Every QUARTER `CachePeriod` whose bounds intersect ``[start, end]``, oldest first."""
    periods: list[CachePeriod] = []
    year, quarter_index = start.year, (start.month - 1) // 3 + 1
    while True:
        quarter_start_month = (quarter_index - 1) * 3 + 1
        if date(year, quarter_start_month, 1) > end:
            break
        periods.append(CachePeriod(grain=PeriodGrain.QUARTER, year=year, index=quarter_index))
        quarter_index += 1
        if quarter_index > 4:
            quarter_index = 1
            year += 1
    return periods


class PeriodFetchSource(ABC):
    """A vendor client `PeriodCacheCoordinator` can drive generically.

    Every concrete client is a ``@dataclass(frozen=True)`` subclass declaring
    ``source_id``, ``period_grain``, ``artifact_suffix`` as dataclass fields
    (satisfying the abstract properties below) plus its own venue-specific
    config fields (API key, timeouts, base URL, shared client pool, ...).

    ``source_id`` namespaces this source's cold-store prefix and coalescing
    claim key. ``period_grain`` declares the calendar granularity this source
    is queried at. ``artifact_suffix`` declares the serialization format the
    coordinator globs on and (de)serializes with -- ``".parquet"`` is the
    convention default; a numeric-columnar source may declare ``".feather"``.
    """

    @property
    @abstractmethod
    def source_id(self) -> str: ...

    @property
    @abstractmethod
    def period_grain(self) -> PeriodGrain: ...

    @property
    @abstractmethod
    def artifact_suffix(self) -> str: ...

    @abstractmethod
    def fetch_period(self, symbol: str, period: CachePeriod) -> pa.Table:
        """Fetch this source's raw data for ``symbol`` over ``period`` from the
        live vendor API. Raises on failure -- no fixture/fallback."""

    @abstractmethod
    def is_period_satisfied(self, symbol: str, period: CachePeriod, table: pa.Table) -> bool:
        """Return True when ``table`` is a trustworthy, final answer for this
        ``(symbol, period)`` -- including a genuinely empty table for a period
        with confirmed-no-data (e.g. no filing that quarter), per the
        producer-declares-confirmation model. Returning False (even for a
        non-empty table) tells the coordinator this candidate is not yet a
        durable hit and a live fetch is still required.

        This is also the disposition read-rule: one hook serves
        both "is this a confirmed-empty artifact" and "is this candidate
        trustworthy enough to serve as a cache hit" -- not two.
        """
