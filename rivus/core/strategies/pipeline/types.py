"""Small value types and enums of ``rivus.core.strategies.pipeline``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rivus.core.research.analysis.instrument_key import InstrumentSkip


@dataclass(frozen=True)
class BarAlphaScores:
    """Per-instrument alpha values at one decision instant.

    ``values`` maps an instrument to one float per alpha, in the blend's
    ``alpha_ids`` order; NaN means that alpha has no score for the instrument.
    ``skipped`` maps an instrument no score could be looked up for (SO-13) to why.
    Every active instrument is in exactly one of the two.
    """

    values: dict[str, np.ndarray]
    skipped: dict[str, InstrumentSkip]
