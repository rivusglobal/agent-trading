"""Fail loud on a replay window in which no order could ever fill.

Zero-volume bars cannot fill price-triggered orders, so a source with no share volume at all
would complete with entries and no protective exits: a plausible but wrong report. The guard
detects that property, not a named source.

Some zero-volume bars are legitimate (densified forward fills, ``empty_gap_fill``
placeholders; a densified series always opens with a fillable bar). It raises only when
EVERY bar of an instrument/frequency has zero volume. A series with no bars at all is not its
concern (``WindowedBarSource.assert_prewarmed``).

Only the primary frequency is audited: fills consult only the primary bar, and context series
may legitimately carry no volume. It is driven from the replay boundary
(``UnifiedBacktestEngine.replay`` / ``replay_streaming``), not a loader, so eager and
streaming paths are both covered.
"""

from __future__ import annotations

from datetime import datetime
from typing import Iterable, List, Optional, Set, Tuple

from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.trading.engine.market.bar_liquidity import bar_has_tradeable_liquidity


class FillableBarAudit:
    """Tracks whether each replayed series contained a bar that could trade.

    Accumulates incrementally so the eager path (whole window available upfront)
    and the streaming path (one UTC day at a time) share one rule rather than
    reimplementing it. Call :meth:`observe_series` for each instrument/frequency
    slice as it is replayed, then :meth:`assert_every_series_is_fillable` once
    the window is exhausted.
    """

    def __init__(self) -> None:
        self._series_with_bars: Set[Tuple[str, str]] = set()
        self._series_with_fillable_bars: Set[Tuple[str, str]] = set()

    def observe_series(self, instrument_id: str, frequency: str, bars: Iterable[Bar]) -> None:
        """Record one instrument/frequency slice of the replay window.

        Safe to call repeatedly for a pair; evidence accumulates.
        """
        key = (instrument_id, frequency)
        if key in self._series_with_fillable_bars:
            return
        for bar in bars:
            self._series_with_bars.add(key)
            if bar_has_tradeable_liquidity(bar):
                self._series_with_fillable_bars.add(key)
                return

    def unfillable_series(self) -> List[Tuple[str, str]]:
        """Instrument/frequency pairs that produced bars, none of them fillable."""
        return sorted(self._series_with_bars - self._series_with_fillable_bars)

    def assert_every_series_is_fillable(
        self,
        start: Optional[datetime],
        end: Optional[datetime],
    ) -> None:
        """Raise unless every observed series contained at least one fillable bar."""
        offenders = self.unfillable_series()
        if not offenders:
            return

        window = (
            f"[{start.isoformat()}, {end.isoformat()}]"
            if start is not None and end is not None
            else "the replay window"
        )
        listed = ", ".join(
            f"{instrument_id} @ {frequency}" for instrument_id, frequency in offenders
        )
        raise RuntimeError(
            f"Every bar is unfillable (zero traded volume) over {window} for: {listed}. "
            "No limit, stop, or stop-limit order can execute against a bucket in which "
            "nothing traded, so this run is structurally incapable of trading "
            "those instruments and would report entries with no protective exits. The "
            "usual cause is a bar source that carries no share volume — for example the "
            "opt-in Polymarket clob_baseline source, whose price history "
            "returns midpoints only and is documented as unsuitable for strategy "
            "evaluation. Re-run against a trade-derived bar source, or, if you are "
            "deliberately evaluating volume-less data, do not draw execution conclusions "
            "from the result."
        )
