"""Small value types and enums of ``rivus.core.market_data.fields``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from rivus.core.market_data.fields.instrument_meta import InstrumentMeta


class AlignmentPolicy(StrEnum):
    """How :class:`FieldStore` projects native observations onto a grid.

    - ``FFILL`` — state-like value (e.g. options IV, a fundamental ratio). Each
      observation carries forward until the next; grid slots before the first
      observation stay NaN (leading NaN is never back-filled — that would inject
      a future value into an earlier slot).
    - ``LAST_IN_GRID`` — the last observation strictly within each grid bucket
      (e.g. an intraday snapshot sampled onto a coarser grid); empty buckets are
      NaN and are NOT carried forward.
    - ``SUM_IN_GRID`` — the sum of all observations within each grid bucket
      (e.g. event counts, traded volume); empty buckets are ``0.0``.
    """

    FFILL = "ffill"
    LAST_IN_GRID = "last_in_grid"
    SUM_IN_GRID = "sum_in_grid"


class CarryRoute(StrEnum):
    """Which consumer reads a field: the carry bound a dataset declares differs per route."""

    ENGINE = "engine"  # backtest, paper and live engine reads
    EVAL = "eval"  # alpha IC evaluation reads


@dataclass(frozen=True)
class Carry:
    """How many consecutive missing grid bars a forward-filled field is carried across.

    One bound per :class:`CarryRoute`; ``None`` is unbounded. ``one_native_period`` bounds, on
    every grid, an observation's carry to the gap that preceded it in its own series: a daily
    stretch carries a row for a day, an hourly one for an hour, and a name that stopped
    publishing reads NaN after that rather than as live for ever.
    Flipping a route's value on a dataset's row is the whole change: the store and the IC trail
    logic read nothing else.
    A bounded carry is meaningful only for ``AlignmentPolicy.FFILL`` (the dataset enforces it).
    """

    engine_max_gap_bars: int | None
    eval_max_gap_bars: int | None
    one_native_period: bool = False

    def __post_init__(self) -> None:
        for route in CarryRoute:
            bound = self.max_gap_bars(route)
            if bound is not None and bound < 0:
                raise ValueError(f"carry bound for route {route.value} must be >= 0, got {bound}")

    def max_gap_bars(self, route: CarryRoute) -> int | None:
        if route is CarryRoute.ENGINE:
            return self.engine_max_gap_bars
        return self.eval_max_gap_bars

    @property
    def is_bounded(self) -> bool:
        return (
            self.engine_max_gap_bars is not None
            or self.eval_max_gap_bars is not None
            or self.one_native_period
        )


@dataclass(frozen=True)
class ResolvedUniverse:
    """Immutable universe membership + per-instrument metadata at one instant.

    Parameters
    ----------
    full_instruments:
        Every instrument in scope for the run, in a stable order.
    active_instruments:
        The subset tradeable at the context clock, in the same relative order as
        ``full_instruments``. Must be a subset of ``full_instruments``.
    metas:
        Mapping instrument_id -> :class:`InstrumentMeta`. Must cover every id in
        ``full_instruments``.
    """

    full_instruments: tuple[str, ...]
    active_instruments: tuple[str, ...]
    metas: dict[str, InstrumentMeta]

    def __post_init__(self) -> None:
        full_set = set(self.full_instruments)
        if len(full_set) != len(self.full_instruments):
            raise ValueError("ResolvedUniverse.full_instruments contains duplicates")
        missing_active = set(self.active_instruments) - full_set
        if missing_active:
            raise ValueError(
                f"active_instruments not a subset of full_instruments: {sorted(missing_active)!r}"
            )
        missing_meta = full_set - set(self.metas)
        if missing_meta:
            raise ValueError(f"metas missing entries for instruments: {sorted(missing_meta)!r}")

    def full(self) -> list[str]:
        """Return every instrument in scope for the run."""
        return list(self.full_instruments)

    def active(self) -> list[str]:
        """Return the subset tradeable at the context clock."""
        return list(self.active_instruments)

    def meta(self, instrument_id: str) -> InstrumentMeta:
        """Return the static metadata for ``instrument_id``.

        Raises :class:`KeyError` when the instrument is not in the universe —
        there is no default metadata.
        """
        if instrument_id not in self.metas:
            raise KeyError(
                f"Instrument {instrument_id!r} is not in this universe; "
                f"known instruments: {sorted(self.metas)!r}"
            )
        return self.metas[instrument_id]
