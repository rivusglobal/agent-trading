"""The series registry and the first-print-vs-trend surprise."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from typing import Final

from rivus.adapters.macro.bea import fetch_gdp, fetch_pce
from rivus.adapters.macro.bls import fetch_cpi, fetch_nfp, fetch_ppi
from rivus.adapters.macro.census import fetch_retail_sales
from rivus.adapters.macro.constant import (
    MACRO_CPI_INSTRUMENT,
    MACRO_GDP_INSTRUMENT,
    MACRO_NFP_INSTRUMENT,
    MACRO_PCE_INSTRUMENT,
    MACRO_PPI_INSTRUMENT,
    MACRO_RETAIL_INSTRUMENT,
    SURPRISE_MIN_PRIOR,
    SURPRISE_TREND_WINDOW,
)
from rivus.adapters.macro.types import FirstPrint, MacroSeriesSpec

# A new publisher series is one reader plus one row here and in its source's scope.
MACRO_SERIES: Final[tuple[MacroSeriesSpec, ...]] = (
    MacroSeriesSpec(MACRO_CPI_INSTRUMENT, None, fetch_cpi),
    MacroSeriesSpec(MACRO_PPI_INSTRUMENT, None, fetch_ppi),
    MacroSeriesSpec(MACRO_NFP_INSTRUMENT, None, fetch_nfp),
    MacroSeriesSpec(MACRO_GDP_INSTRUMENT, 4, fetch_gdp),
    MacroSeriesSpec(MACRO_PCE_INSTRUMENT, 2, fetch_pce),
    MacroSeriesSpec(MACRO_RETAIL_INSTRUMENT, 2, fetch_retail_sales),
)


def surprise_z(prints: Sequence[FirstPrint]) -> tuple[float | None, ...]:
    """Each print of ``prints`` (oldest first) scored against the previous 12 first prints.

    None under ``SURPRISE_MIN_PRIOR`` priors or when the priors do not vary.
    """
    scores: list[float | None] = []
    for i, current in enumerate(prints):
        prior = [p.actual for p in prints[max(0, i - SURPRISE_TREND_WINDOW) : i]]
        spread = statistics.stdev(prior) if len(prior) >= SURPRISE_MIN_PRIOR else 0.0
        scores.append((current.actual - statistics.fmean(prior)) / spread if spread > 0 else None)
    return tuple(scores)
